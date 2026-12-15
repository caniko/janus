"""Negative controls for accidental execution beyond the scientific review gates."""
import importlib.util
import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("task_readiness", ROOT / "scripts/task_readiness.py")
readiness = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(readiness)


class ScientificReviewGateTests(unittest.TestCase):
    def setUp(self):
        self.backlog = json.loads((ROOT / "planning/backlog.json").read_text())
        self.state = json.loads((ROOT / "planning/state.json").read_text())
        self.reviews = json.loads((ROOT / "planning/review_gates.json").read_text())
        for entry in self.state["tasks"].values():
            entry["status"] = "todo"
        for gate in self.reviews["gates"].values():
            gate.update(status="not_ready", decision=None, review_kind=None)
        self.reviews["gates"]["A"]["data_requirement"].update(availability="not_provided", recording_manifest=None)

    def complete_through(self, phase):
        for task in self.backlog["tasks"]:
            if int(task["phase"][1:]) <= phase:
                self.state["tasks"][task["id"]]["status"] = "done"

    def approve_fixture(self, gate_id):
        # Test-only fictitious metadata. Never written into actual planning state.
        self.reviews["gates"][gate_id].update(status="approved", decision="approved", review_kind="human", reviewer="test fixture", decided_at="2026-12-12T12:00:00+00:00", authorization_reference="test-only-authorization", evidence=[{"path": "test-only-packet.json", "sha256": "a" * 64}], evidence_source_sha256="b" * 64)
        if gate_id == "A":
            self.reviews["gates"]["A"]["data_requirement"].update(availability="provided", recording_manifest="test-only-ncs-manifest.json")

    def test_initial_state_only_allows_environment_inventory(self):
        self.assertEqual(readiness.ready_tasks(self.backlog, self.state, self.reviews), ["P0-01"])

    def test_completed_phase_one_still_stops_at_gate_a(self):
        self.complete_through(1)
        self.assertEqual(readiness.ready_tasks(self.backlog, self.state, self.reviews), [])
        self.assertIn("Human Gate A is not_ready", readiness.blocking_reasons("P2-05", self.backlog, self.state, self.reviews))

    def test_gate_a_only_opens_the_colored_noise_task(self):
        self.complete_through(1)
        self.approve_fixture("A")
        self.assertEqual(readiness.ready_tasks(self.backlog, self.state, self.reviews), ["P2-05"])

    def test_empty_approval_cannot_unlock_work(self):
        self.complete_through(1)
        self.approve_fixture("A")
        self.reviews["gates"]["A"]["authorization_reference"] = ""
        with self.assertRaisesRegex(ValueError, "authorization_reference"):
            readiness.ready_tasks(self.backlog, self.state, self.reviews)

    def test_marking_p2_in_progress_does_not_bypass_gate(self):
        self.complete_through(1)
        self.state["tasks"]["P2-05"]["status"] = "in_progress"
        with self.assertRaisesRegex(ValueError, "outside approved"):
            readiness.validate_review_contract(self.backlog, self.state, self.reviews)

    def test_task_gate_requirement_cannot_be_removed(self):
        self.backlog["tasks"][next(i for i,t in enumerate(self.backlog["tasks"]) if t["id"] == "P2-05")]["required_gates"] = []
        with self.assertRaisesRegex(ValueError, "required_gates"):
            readiness.validate_review_contract(self.backlog, self.state, self.reviews)

    def test_gate_a_cannot_be_approved_without_real_reader_milestone(self):
        self.approve_fixture("A")
        with self.assertRaisesRegex(ValueError, "milestones are incomplete"):
            readiness.validate_review_contract(self.backlog, self.state, self.reviews)

    def test_phase_two_stops_until_second_review(self):
        self.complete_through(2)
        self.approve_fixture("A")
        self.assertEqual(readiness.ready_tasks(self.backlog, self.state, self.reviews), [])
        self.approve_fixture("B")
        allowed = readiness.ready_tasks(self.backlog, self.state, self.reviews)
        self.assertIn("P3-01", allowed)
        self.assertIn("P4-03", allowed)

    def test_gate_b_cannot_replace_gate_a(self):
        self.complete_through(2)
        self.approve_fixture("B")
        with self.assertRaisesRegex(ValueError, "before Gate A"):
            readiness.validate_review_contract(self.backlog, self.state, self.reviews)

    def test_malformed_phase_cannot_remove_review_requirement(self):
        task = next(t for t in self.backlog["tasks"] if t["id"] == "P2-05")
        task.update(phase="Q1", required_gates=[])
        with self.assertRaisesRegex(ValueError, "invalid phase"):
            readiness.validate_review_contract(self.backlog, self.state, self.reviews)

    def test_duplicate_task_cannot_collapse_into_unreviewed_entry(self):
        self.backlog["tasks"].append(dict(self.backlog["tasks"][0]))
        with self.assertRaisesRegex(ValueError, "Duplicate task"):
            readiness.validate_review_contract(self.backlog, self.state, self.reviews)

    def test_standalone_readiness_rejects_dependency_cycle(self):
        self.backlog["tasks"][0]["depends_on"] = ["P0-02"]
        with self.assertRaisesRegex(ValueError, "Dependency cycle"):
            readiness.ready_tasks(self.backlog, self.state, self.reviews)

    def test_gate_a_cannot_be_approved_without_recorded_local_input(self):
        self.complete_through(1)
        self.approve_fixture("A")
        self.reviews["gates"]["A"]["data_requirement"].update(availability="not_provided", recording_manifest=None)
        with self.assertRaisesRegex(ValueError, "local NCS recording manifest"):
            readiness.validate_review_contract(self.backlog, self.state, self.reviews)

    def test_public_nwb_cannot_silently_replace_gate_a_source(self):
        self.reviews["gates"]["A"]["data_requirement"].update(mode="public_nwb", public_nwb_fallback=True)
        with self.assertRaisesRegex(ValueError, "input policy"):
            readiness.validate_review_contract(self.backlog, self.state, self.reviews)


if __name__ == "__main__":
    unittest.main()
