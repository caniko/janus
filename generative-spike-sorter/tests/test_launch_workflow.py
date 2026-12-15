"""Exercise launch and delivery checks in disposable project copies."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from scripts.check_package import verify_delivery_manifest


ROOT = Path(__file__).resolve().parents[1]
IGNORED = {".git", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache",
           "build", "dist", "runs", "data", "checkpoints", "model_weights"}


def copy_project(destination: Path) -> Path:
    def ignore(directory, names):
        return [name for name in names if name in IGNORED or name.endswith((".egg-info", ".pyc", ".pyo"))]
    shutil.copytree(ROOT, destination, ignore=ignore)
    return destination


def write_snapshot(project: Path) -> None:
    files = sorted(path for path in project.rglob("*") if path.is_file()
                   and path.name != "MANIFEST.json"
                   and not any(part in IGNORED for part in path.relative_to(project).parts))
    manifest = {"hash_algorithm": "SHA-256", "manifest_self_excluded": True,
                "files": [{"path": path.relative_to(project).as_posix(),
                           "bytes": path.stat().st_size,
                           "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for path in files]}
    (project / "MANIFEST.json").write_text(json.dumps(manifest), encoding="utf-8")


class LaunchWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="gensort-launch-test-")
        self.addCleanup(self.temporary.cleanup)
        self.project = copy_project(Path(self.temporary.name) / "project")

    def run_task(self, *arguments):
        return subprocess.run([sys.executable, "scripts/task.py", *arguments],
                              cwd=self.project, text=True, capture_output=True, check=False)

    def test_two_default_demos_are_new_and_explicit_reuse_preserves_output(self):
        first = self.run_task("demo")
        self.assertEqual(first.returncode, 0, first.stderr)
        first_path = Path(json.loads(first.stdout)["output"])
        first_files = {path.name: path.read_bytes() for path in first_path.iterdir()}
        second = self.run_task("demo")
        self.assertEqual(second.returncode, 0, second.stderr)
        second_path = Path(json.loads(second.stdout)["output"])
        self.assertNotEqual(first_path, second_path)
        self.assertEqual(first_path.parent, self.project / "runs")
        self.assertEqual(second_path.parent, self.project / "runs")
        self.assertEqual(first_files["events.npz"], (second_path / "events.npz").read_bytes())
        rejected = self.run_task("demo", "--output", str(first_path))
        self.assertNotEqual(rejected.returncode, 0)
        self.assertIn("File exists", rejected.stderr)
        self.assertEqual(first_files, {path.name: path.read_bytes() for path in first_path.iterdir()})

    def test_development_edits_pass_default_check_and_fail_delivery_check(self):
        write_snapshot(self.project)
        initial = self.run_task("check", "--verify-delivery-manifest")
        self.assertEqual(initial.returncode, 0, initial.stdout + initial.stderr)
        self.assertEqual(json.loads(initial.stdout)["delivery_manifest"]["status"], "pass")
        readme = self.project / "README.md"
        readme.write_text(readme.read_text() + "\nLocal development note.\n")
        state_path = self.project / "planning/state.json"
        state = json.loads(state_path.read_text())
        state["tasks"]["P0-01"]["notes"] += " Local inventory note."
        state_path.write_text(json.dumps(state))
        development = self.run_task("check")
        self.assertEqual(development.returncode, 0, development.stdout + development.stderr)
        self.assertEqual(json.loads(development.stdout)["delivery_manifest"]["status"], "not_requested")
        delivery = self.run_task("check", "--verify-delivery-manifest")
        self.assertNotEqual(delivery.returncode, 0)
        self.assertIn("Delivery manifest mismatch: README.md", delivery.stdout)
        self.assertIn("Delivery manifest mismatch: planning/state.json", delivery.stdout)

    def test_manifest_verification_flag_is_not_accepted_by_demo(self):
        result = self.run_task("demo", "--verify-delivery-manifest")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("only valid for check", result.stderr)
        self.assertFalse((self.project / "runs").exists())

    def test_only_maintained_metadata_is_in_generic_json_syntax_scope(self):
        for relative in ("data/session/private_metadata.json",
                         "tests/fixtures/invalid_reader_metadata.json",
                         "build/generated/partial.json"):
            path = self.project / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{ deliberately incomplete JSON", encoding="utf-8")
        excluded = self.run_task("check")
        self.assertEqual(excluded.returncode, 0, excluded.stdout + excluded.stderr)
        scope = json.loads(excluded.stdout)["json_validation_scope"]
        self.assertIn("configs/**/*.json", scope)
        self.assertNotIn("tests/**/*.json", scope)
        (self.project / "configs/smoke.json").write_text("{ incomplete maintained config", encoding="utf-8")
        included = self.run_task("check")
        self.assertNotEqual(included.returncode, 0)
        self.assertIn("configs/smoke.json: invalid JSON", included.stdout)

    def test_manifest_rejects_invalid_paths_duplicates_and_hash_metadata(self):
        write_snapshot(self.project)
        path = self.project / "MANIFEST.json"
        original = json.loads(path.read_text())
        for bad_path in ("../outside", "/absolute", "folder//file", "./README.md", "folder\\file", "MANIFEST.json"):
            with self.subTest(path=bad_path):
                changed = json.loads(json.dumps(original))
                changed["files"][0]["path"] = bad_path
                path.write_text(json.dumps(changed))
                report = verify_delivery_manifest(self.project)
                self.assertEqual(report["status"], "fail")
                self.assertTrue(any("Invalid delivery path" in e for e in report["errors"]))
        changed = json.loads(json.dumps(original))
        changed["files"].append(dict(changed["files"][0]))
        path.write_text(json.dumps(changed))
        self.assertTrue(any("Duplicate delivery path" in e for e in verify_delivery_manifest(self.project)["errors"]))
        changed = json.loads(json.dumps(original))
        changed["files"][0]["bytes"] = True
        changed["files"][1]["sha256"] = "not-a-hash"
        path.write_text(json.dumps(changed))
        self.assertEqual(verify_delivery_manifest(self.project)["status"], "fail")


if __name__ == "__main__":
    unittest.main()
