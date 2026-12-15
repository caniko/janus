#!/usr/bin/env python3
"""Reproduce the handoff's tests and a truth-free separate-process replay.

Writes small evidence files only; generated voltage fixtures live in a temporary
directory. This verifies the known-template reference, not biological accuracy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New evidence directory")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env.update({"PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    env["PYTHONPATH"] = str(ROOT / "src")
    test = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py", "-v"],
                          cwd=ROOT, env=env, text=True, capture_output=True)
    (args.output / "unittest.txt").write_text(test.stdout + test.stderr, encoding="utf-8")
    if test.returncode:
        print("Reference tests failed; see unittest.txt", file=sys.stderr)
        return test.returncode
    # NumPy is used only for comparing stored outputs; fit subprocesses receive
    # their numerical controls above before numerical imports.
    import numpy as np
    import scipy

    with tempfile.TemporaryDirectory(prefix="gensort-verification-") as temporary:
        temporary = Path(temporary)
        first, second = temporary / "demo", temporary / "replay"
        base = [sys.executable, "-m", "gensort"]
        subprocess.run(base + ["demo", "--output", str(first), "--config", "configs/smoke.json"],
                       cwd=ROOT, env=env, check=True, text=True, capture_output=True)
        # Delete only the generated temporary truth; the fit must work without it.
        (first / "truth.npz").unlink()
        subprocess.run(base + ["fit", "--recording", str(first / "recording.npz"),
                        "--templates", str(first / "templates.npz"), "--output", str(second),
                        "--config", "configs/smoke.json"], cwd=ROOT, env=env, check=True, text=True, capture_output=True)
        hashes = {}
        with np.load(first / "events.npz", allow_pickle=False) as one, np.load(second / "events.npz", allow_pickle=False) as two:
            if set(one.files) != set(two.files):
                raise AssertionError("Event field sets differ")
            for key in sorted(one.files):
                if one[key].dtype != two[key].dtype or one[key].shape != two[key].shape or not np.array_equal(one[key], two[key]):
                    raise AssertionError(f"Scientific output mismatch: {key}")
                digest = hashlib.sha256()
                digest.update(key.encode())
                digest.update(one[key].dtype.str.encode())
                digest.update(json.dumps(one[key].shape).encode())
                digest.update(one[key].tobytes(order="C"))
                hashes[key] = digest.hexdigest()
        for name in ["metrics.json", "diagnostics.json", "provenance.json", "fixture_manifest.json"]:
            (args.output / name).write_bytes((first / name).read_bytes())
        repeat = {"status": "pass", "truth_removed_before_replay": True,
                  "scientific_arrays_equal": True, "scientific_array_hashes": hashes,
                  "npz_bytes_equal": (first / "events.npz").read_bytes() == (second / "events.npz").read_bytes(),
                  "scope": "Same-runtime known-template fixture only; no cross-platform or biological guarantee"}
        (args.output / "repeatability.json").write_text(json.dumps(repeat, indent=2, sort_keys=True) + "\n")
    environment = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                   "system": platform.system(), "machine": platform.machine(), "executable": sys.executable,
                   "source": "local repository", "fit_thread_environment": {k: env[k] for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]}}
    (args.output / "environment.json").write_text(json.dumps(environment, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": "pass", "evidence_directory": str(args.output.resolve()),
                      "separate_process_replay": True, "truth_unavailable_during_replay": True}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
