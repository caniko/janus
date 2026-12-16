"""End-to-end cross-repo integration tests for Janus <-> Sorrel (`janus-bundle/v1` & `janus-refit/v1`)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
import zipfile

import numpy as np

from gensort.bundle import export_bundle, import_curation, reconstruct_voltage, validate_bundle
from gensort.contracts import Block, Clock
from gensort.inference.wideband import production, residual


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.generate_sorrel_fixture import make_fixture


def _resolve_sorrel_bundle_env(tmp_root: Path) -> tuple[bool, dict[str, str]]:
    """Locate Phase C `sorrel-py` bindings (`sorrel.open_bundle`).

    Returns `(in_process, env)`:
    - If the currently imported `sorrel` module already exposes `open_bundle`,
      run in-process (`in_process=True`).
    - Otherwise, check `SORREL_BUNDLE_PYTHONPATH` or `SORREL_BUNDLE_WHEEL` so
      `scripts/task.py test` can keep `runs/sorrel-051` for legacy `test_phy.py`
      while exercising the updated `sorrel-py` bindings with 0 skips.
    """
    try:
        import sorrel

        if hasattr(sorrel, "open_bundle"):
            return True, dict(os.environ)
    except ImportError:
        pass

    extra_py = os.environ.get("SORREL_BUNDLE_PYTHONPATH")
    if extra_py and Path(extra_py).exists():
        env = dict(os.environ)
        env["PYTHONPATH"] = f"{extra_py}{os.pathsep}{ROOT / 'src'}{os.pathsep}{ROOT}"
        return False, env

    wheel = os.environ.get("SORREL_BUNDLE_WHEEL")
    if wheel and Path(wheel).is_file():
        unpacked = tmp_root / "_sorrel_bundle_pkg"
        unpacked.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(wheel) as zf:
            zf.extractall(unpacked)
        env = dict(os.environ)
        env["PYTHONPATH"] = f"{unpacked}{os.pathsep}{ROOT / 'src'}{os.pathsep}{ROOT}"
        return False, env

    raise AssertionError(
        "Updated sorrel-py with `open_bundle` is required for E2E tests. "
        "Install the Phase C sorrel-ephys wheel on PYTHONPATH, or set "
        "SORREL_BUNDLE_PYTHONPATH / SORREL_BUNDLE_WHEEL."
    )


def _run_sorrel_script(code: str, args: list[str], tmp_root: Path) -> dict:
    in_process, env = _resolve_sorrel_bundle_env(tmp_root)
    if in_process:
        ns: dict = {"__name__": "__main__", "ARGS": args}
        exec(compile(code, "<sorrel_e2e_helper>", "exec"), ns)
        return ns["RESULT"]
    wrapper = (
        "import json, sys\n"
        "ARGS = json.loads(sys.argv[1])\n"
        f"{code}\n"
        "print('__E2E_JSON__' + json.dumps(RESULT, allow_nan=False))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", wrapper, json.dumps(args)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"sorrel-py helper failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("__E2E_JSON__"):
            return json.loads(line[len("__E2E_JSON__") :])
    raise AssertionError(f"missing __E2E_JSON__ marker in helper output:\n{proc.stdout}\n{proc.stderr}")


def _make_collision_burst_block() -> Block:
    """Deterministic multi-unit synthetic collision and burst recording."""
    rate = 20000.0
    length = 6000
    channels = ("L0", "L1", "R0", "R1")
    groups = ("left", "left", "right", "right")
    rng = np.random.default_rng(20261216)
    voltage = rng.normal(0.0, 1.0, size=(length, 4))

    t = np.arange(31, dtype=np.float64) - 15.0
    w0 = -np.exp(-0.5 * (t / 2.2) ** 2) + 0.35 * np.exp(-0.5 * ((t - 4.0) / 3.0) ** 2)
    w1 = -np.exp(-0.5 * (t / 1.9) ** 2) + 0.42 * np.exp(-0.5 * ((t + 3.5) / 2.6) ** 2)
    tpl0 = np.stack([w0 * 52.0, w0 * 24.0, w0 * 6.0, w0 * 2.0], axis=1)
    tpl1 = np.stack([w1 * 5.0, w1 * 3.0, w1 * 55.0, w1 * 28.0], axis=1)

    def inject(tpl: np.ndarray, center: int, amp: float) -> None:
        start = center - 15
        voltage[start : start + 31] += amp * tpl

    for tick in range(300, 5600, 340):
        inject(tpl0, tick, 1.0)
        if tick % 680 == 300:
            inject(tpl0, tick + 42, 0.72)
    for tick in range(470, 5600, 340):
        inject(tpl1, tick, 1.0)
    for tick in (1200, 2500, 3800):
        inject(tpl0, tick, 1.05)
        inject(tpl1, tick + 3, 0.95)

    clock = Clock("synth-e2e", "adc", length, 0.0, rate)
    return Block(clock, 0, channels, groups, voltage, np.ones_like(voltage, bool), (1.0,) * 4, (0.0,) * 4)


class BundleSorrelE2ETests(unittest.TestCase):
    def test_production_collision_burst_export_and_sorrel_parity(self):
        block = _make_collision_burst_block()
        fit = production(block)
        self.assertGreater(len(fit.refinement.events), 0)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bundle_dir = tmp_path / "prod_bundle"
            export_bundle(fit, (block,), bundle_dir)
            manifest = validate_bundle(bundle_dir)
            self.assertEqual(manifest["schema"], "janus-bundle/v1")

            native_res = residual(block, fit)
            pred, wire_res = reconstruct_voltage(bundle_dir, 0, 0, block.clock.length)
            self.assertEqual(pred.shape, (block.clock.length, 4))
            rel_l2 = float(np.linalg.norm(wire_res - native_res) / max(np.linalg.norm(native_res), 1e-12))
            self.assertLess(rel_l2, 1e-4)

            code = """
import sorrel
b = sorrel.open_bundle(ARGS[0])
RESULT = {
    "n_events": len(b.events()),
    "n_templates": len(b.templates()),
    "n_versions": len(b.template_versions()),
    "n_components": len(b.components()),
    "suggest_keys": sorted(b.suggest().keys()),
}
"""
            info = _run_sorrel_script(code, [str(bundle_dir)], tmp_path)
            self.assertEqual(info["n_events"], len(fit.refinement.events))
            self.assertGreaterEqual(info["n_templates"], 1)
            self.assertEqual(info["n_templates"], info["n_versions"])
            self.assertIn("generative", info["suggest_keys"])

    def test_full_closed_loop_mixed_curation_live_refit_and_deterministic_replay(self):
        fit, blocks = make_fixture()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            runs = []
            for label in ("run_a", "run_b"):
                bundle_dir = tmp_path / label
                export_bundle(fit, blocks, bundle_dir)
                validate_bundle(bundle_dir)

                for sid, (ring, block) in enumerate(zip(fit, blocks, strict=True)):
                    native_res = residual(block, ring)
                    _, wire_res = reconstruct_voltage(bundle_dir, sid, 0, block.clock.length)
                    rel_l2 = float(np.linalg.norm(wire_res - native_res) / max(np.linalg.norm(native_res), 1e-12))
                    self.assertLess(rel_l2, 1e-4)

                refit_cmd = f"env PYTHONPATH={ROOT / 'src'} {sys.executable} -m gensort refit-serve {bundle_dir} --stdio"
                code = """
import sorrel
bundle_dir, refit_cmd = ARGS
b = sorrel.open_bundle(bundle_dir, refit_cmd=refit_cmd)

comps = b.components()
statuses = [c["status"] for c in comps]
assert "ambiguous" in statuses and "truncated" in statuses and "abstained" in statuses
sugg = b.suggest()["generative"]
sugg_kinds = [s["kind"] for s in sugg]
assert "truncated_component" in sugg_kinds and "ambiguous_component" in sugg_kinds

b.apply_command("label", unit_idx=0, label="good", author="e2e")
b.apply_command("label", unit_idx=1, label="mua", author="e2e")

b.apply_command("select_alternative", component_id=0, alt_idx=1, author="e2e")
assert any(e["event_id"] == 2 for e in b.events()) and not any(e["event_id"] == 0 for e in b.events())
b.undo()
assert any(e["event_id"] == 0 for e in b.events())
b.redo()
assert any(e["event_id"] == 2 for e in b.events())

ev2_before = next(e for e in b.events() if e["event_id"] == 2)
b.apply_command("merge", source_unit_idxs=[0, 1], target_unit_idx=0, author="e2e")
b.apply_command("split", source_unit_idx=0, event_ids=[1, 4, 7], new_unit_idx=2, author="e2e")
ev2_after = next(e for e in b.events() if e["event_id"] == 2)
for k in ("event_id", "segment_id", "sample_index", "fractional_offset", "amplitude_rel", "template_version_idx"):
    assert ev2_before[k] == ev2_after[k], f"relabel altered {k}"

b.apply_command("set_note", target_kind="unit", target_id=2, text="Split cluster lineage", author="e2e")
b.apply_command("set_note", target_kind="component", target_id=2, text="Truncated burst checked", author="e2e")
b.apply_command("set_note", target_kind="event", target_id=2, text="Selected rival alternative", author="e2e")

b.apply_command("promote_abstention", component_id=1, rejected_seed_id=3, target_unit_idx=0, author="e2e")
b.apply_command("request_rescue_spike", segment_id=0, sample_index=150, channel_hint=0, target_unit_idx=0, author="e2e")
b.apply_command("request_delete_event", event_id=5, author="e2e")
assert len(b.pending_requests()) == 0, f"expected 0 pending after live refit, got {b.pending_requests()}"

events_after = b.events()
assert not any(e["event_id"] == 5 for e in events_after)

b.undo()
assert any(e["event_id"] == 5 for e in b.events())
b.redo()
assert b.events() == events_after

b.save_journal()
reopened = sorrel.open_bundle(bundle_dir)
assert reopened.events() == events_after
assert reopened.notes() == b.notes()
assert reopened.labels() == b.labels()

patches = [r["payload"] for r in reopened.journal() if r["kind"] == "ApplyRefitPatch"]
RESULT = {
    "events": events_after,
    "notes": reopened.notes(),
    "labels": reopened.labels(),
    "patch_sha256s": [p["patch_sha256"] for p in patches],
    "new_residual_l2s": [p["new_residual_l2"] for p in patches],
    "n_records": len(reopened.journal()),
}
del b
"""
                session_out = _run_sorrel_script(code, [str(bundle_dir), refit_cmd], tmp_path)
                self.assertEqual(len(session_out["patch_sha256s"]), 3)

                curated = import_curation(fit, bundle_dir, allow_deferred_physical=False, blocks=blocks)
                self.assertEqual(len(curated.deferred_physical), 0)
                self.assertEqual(curated.labels, {0: "good", 1: "mua"})
                self.assertEqual(len(curated.notes), 3)
                self.assertIn(2, curated.unit_assignments)
                self.assertNotIn(0, curated.unit_assignments)
                self.assertEqual(curated.unit_assignments[1], 2)
                self.assertEqual(curated.unit_assignments[7], 2)
                # Deleting collision partner 5 re-solves component 2's window, allocating fresh IDs
                # for the surviving unit-2 spike near tick 95 while preserving untouched events.
                self.assertTrue(
                    any(
                        e["segment_id"] == 1 and e["unit_idx"] == 2 and abs(e["sample_index"] - 95) <= 2
                        for e in session_out["events"]
                    )
                )
                curated_events = {
                    (sid, e.event_id): e
                    for sid, ring in enumerate(curated.fit)
                    for e in ring.refinement.events
                }
                self.assertEqual(len(curated_events), len(session_out["events"]))
                unit2_versions = {
                    u.template_version
                    for ring in curated.fit
                    for u in ring.units
                    if u.unit_id == curated.unit_ids[2]
                }
                self.assertTrue(any(v.startswith("origin:") for v in unit2_versions), unit2_versions)

                residuals = [residual(blk, ring) for blk, ring in zip(blocks, curated.fit, strict=True)]
                for r in residuals:
                    self.assertTrue(np.all(np.isfinite(r)))

                runs.append((session_out, curated, residuals))

            (out_a, cur_a, res_a), (out_b, cur_b, res_b) = runs
            self.assertEqual(out_a["patch_sha256s"], out_b["patch_sha256s"])
            self.assertEqual(out_a["new_residual_l2s"], out_b["new_residual_l2s"])
            self.assertEqual(cur_a.unit_assignments, cur_b.unit_assignments)
            for ra, rb in zip(res_a, res_b, strict=True):
                np.testing.assert_allclose(ra, rb, rtol=0.0, atol=0.0)

    def test_unix_socket_python_callback_and_offline_deferral(self):
        fit, blocks = make_fixture()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            sock_bundle = tmp_path / "sock_bundle"
            export_bundle(fit, blocks, sock_bundle)
            sock_path = Path(f"/tmp/janus-e2e-{os.getpid()}-{int(time.time() * 1000) % 100000}.sock")
            if sock_path.exists():
                sock_path.unlink()
            proc = subprocess.Popen(
                [sys.executable, "-m", "gensort", "refit-serve", str(sock_bundle), "--socket", str(sock_path)],
                env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                for _ in range(100):
                    if sock_path.exists():
                        break
                    time.sleep(0.05)
                if not sock_path.exists():
                    proc.terminate()
                    self.fail(f"socket missing; stderr={proc.stderr.read() if proc.stderr else ''}")
                sock_code = """
import sorrel
bundle_dir, sock_path = ARGS
b = sorrel.open_bundle(bundle_dir, refit_socket=sock_path)
patch = b.refit_window(
    segment_id=0, t_start=80, t_stop=116,
    pinned_events=[{"event_id": 0, "unit_idx": 0}],
    forbidden_event_ids=[1],
    component_id=0,
)
b.save_journal()
del b
RESULT = {"patch_sha256": patch["patch_sha256"], "replaced": patch["replaced_event_ids"]}
"""
                sock_out = _run_sorrel_script(sock_code, [str(sock_bundle), str(sock_path)], tmp_path)
                self.assertEqual(len(sock_out["patch_sha256"]), 64)
                self.assertIn(1, sock_out["replaced"])
                curated_sock = import_curation(fit, sock_bundle, allow_deferred_physical=False, blocks=blocks)
                self.assertNotIn(1, curated_sock.unit_assignments)
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
                if proc.stderr is not None:
                    proc.stderr.close()
                if sock_path.exists():
                    sock_path.unlink()

            cb_bundle = tmp_path / "cb_bundle"
            export_bundle(fit, blocks, cb_bundle)
            cb_code = """
import sorrel
from gensort.inference.local_refit import refit_window
bundle_dir = ARGS[0]
b = sorrel.open_bundle(bundle_dir)
def handler(params):
    p = refit_window(
        bundle_dir,
        segment_id=params["segment_id"],
        t_start=params["t_start"],
        t_stop=params["t_stop"],
        pinned_events=params.get("pinned_events", ()),
        forbidden_event_ids=params.get("forbidden_event_ids", ()),
        rescue_hints=params.get("rescue_hints", ()),
        active_unit_ids=params.get("active_unit_idxs"),
        current_events=params.get("current_events"),
        min_next_event_id=params.get("min_next_event_id"),
        component_id=params.get("component_id"),
    )
    return {
        "refit_id": p.refit_id,
        "replaced_event_ids": list(p.replaced_event_ids),
        "new_events": list(p.new_events),
        "alternatives": list(p.alternatives),
        "residual_l2_before": p.residual_l2_before,
        "residual_l2_after": p.residual_l2_after,
        "patch_sha256": p.patch_sha256,
    }
b.set_refit_handler(handler)
b.apply_command("request_delete_event", event_id=4, author="e2e-cb")
b.save_journal()
RESULT = {"event_ids": [e["event_id"] for e in b.events()]}
del b
"""
            cb_out = _run_sorrel_script(cb_code, [str(cb_bundle)], tmp_path)
            self.assertNotIn(4, cb_out["event_ids"])
            curated_cb = import_curation(fit, cb_bundle, allow_deferred_physical=False, blocks=blocks)
            self.assertNotIn(4, curated_cb.unit_assignments)

            off_bundle = tmp_path / "off_bundle"
            export_bundle(fit, blocks, off_bundle)
            off_code = """
import sorrel
b = sorrel.open_bundle(ARGS[0])
b.apply_command("request_delete_event", event_id=5, author="e2e-off")
b.apply_command("promote_abstention", component_id=1, rejected_seed_id=3, target_unit_idx=1, author="e2e-off")
assert len(b.pending_requests()) == 2
b.save_journal()
RESULT = {"pending": len(b.pending_requests())}
del b
"""
            off_out = _run_sorrel_script(off_code, [str(off_bundle)], tmp_path)
            self.assertEqual(off_out["pending"], 2)
            curated_off = import_curation(fit, off_bundle, allow_deferred_physical=True, blocks=blocks)
            self.assertEqual(len(curated_off.refit_receipts), 2)
            self.assertNotIn(5, curated_off.unit_assignments)


if __name__ == "__main__":
    unittest.main()
