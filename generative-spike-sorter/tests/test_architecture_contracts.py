"""Executable architecture and reference-only schema migration safeguards."""
from __future__ import annotations

from dataclasses import FrozenInstanceError
import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np

from gensort.core import Event, Recording, Segment
from gensort.io import load_events
from gensort.legacy_v1 import load_events_v1, migrate_events_v1, write_events_v2
from scripts.check_import_boundaries import check_import_boundaries


ROOT = Path(__file__).resolve().parents[1]


class ImportBoundaryTests(unittest.TestCase):
    def check_sources(self, sources: dict[str, str]):
        with tempfile.TemporaryDirectory() as directory:
            source_root = Path(directory) / "src"
            defaults = {"__init__.py": "", "core.py": "VALUE = 1\n"}
            for name, source in (defaults | sources).items():
                path = source_root / "gensort" / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(source, encoding="utf-8")
            return check_import_boundaries(source_root)

    def test_existing_tree_passes_and_absent_targets_are_not_claimed_checked(self):
        report = check_import_boundaries(ROOT / "src")
        self.assertEqual(report.errors, ())
        self.assertTrue({"gensort.core", "gensort.priors", "gensort.io"}.issubset(report.protected_present))
        self.assertNotIn("gensort.legacy_v1", report.reachable_modules)
        self.assertTrue(any("file-based truth" in item for item in report.as_dict()["not_checked"]))
        small = self.check_sources({"io.py": "from .core import VALUE\n", "priors.py": "PRIOR = 1\n"})
        self.assertEqual(set(small.protected_present), {"gensort.core", "gensort.priors", "gensort.io"})
        self.assertEqual(set(small.protected_absent), {"gensort.model", "gensort.objective", "gensort.inference"})

    def test_static_inspection_does_not_execute_sources(self):
        report = self.check_sources({"core.py": "raise RuntimeError('must never execute')\n"})
        self.assertEqual(report.errors, ())

    def test_direct_aliases_and_truth_module_conventions_fail(self):
        for source in (
            "import gensort.evaluation as score\n",
            "from . import synthetic as synth\n",
            "from .legacy_v1 import load_events_v1 as ingress\n",
            "from tests.fixtures import make_recording\n",
            "from gensort.truth_loader import hidden\n",
        ):
            with self.subTest(source=source):
                report = self.check_sources({"core.py": source})
                self.assertTrue(report.errors)
                self.assertIn("forbidden dependency", "\n".join(report.errors))
                self.assertIn("gensort/core.py:1", "\n".join(report.errors))

    def test_hidden_transitive_relative_import_is_rejected(self):
        report = self.check_sources({
            "inference/__init__.py": "",
            "inference/fit.py": "from ..helpers import bridge as worker\n",
            "helpers/__init__.py": "",
            "helpers/bridge.py": "def calculate():\n    from ..evaluation import evaluate_events as score\n",
        })
        errors = "\n".join(report.errors)
        self.assertIn("gensort.inference.fit -> gensort.helpers.bridge -> gensort.evaluation", errors)
        self.assertIn("gensort/helpers/bridge.py:2", errors)

    def test_root_package_initializer_side_effect_is_rejected(self):
        report = self.check_sources({"__init__.py": "from . import evaluation as score\n"})
        self.assertIn("gensort.core -> gensort -> gensort.evaluation", "\n".join(report.errors))

    def test_intermediate_package_initializer_side_effect_is_rejected(self):
        report = self.check_sources({
            "core.py": "from .helpers.worker import calculate\n",
            "helpers/__init__.py": "from ..synthetic import make_fixture\n",
            "helpers/worker.py": "def calculate(): return 1\n",
        })
        self.assertIn("gensort.helpers.worker -> gensort.helpers -> gensort.synthetic", "\n".join(report.errors))

    def test_every_planned_protected_submodule_is_checked(self):
        report = self.check_sources({
            "model/__init__.py": "",
            "model/unimported.py": "from gensort.evaluation import metric\n",
            "objective.py": "from .synthetic import generator\n",
            "inference/unused.py": "from gensort.legacy_v1 import load_events_v1\n",
        })
        errors = "\n".join(report.errors)
        for name in ("gensort.model.unimported", "gensort.objective", "gensort.inference.unused"):
            self.assertIn(name, errors)
        self.assertEqual(report.protected_absent, ("gensort.priors", "gensort.io"))

    def test_dynamic_import_exec_eval_and_aliases_are_rejected_transitively(self):
        attempts = (
            "import importlib as loader\nloader.import_module('gensort.evaluation')\n",
            "from importlib import import_module as load\nsecond = load\nsecond('gensort' + '.synthetic')\n",
            "import importlib as loader\ngetattr(loader, 'import_module')('.synthetic', 'gensort')\n",
            "load = __import__\nload('gensort.truth')\n",
            "from builtins import __import__ as load\nload('gensort.synthetic')\n",
            "import builtins as b\ngetattr(b, '__import__')('gensort.evaluation')\n",
            "import builtins as b\nfrom builtins import getattr as lookup\nload, unused = (lookup(b, '__import__'), 0)\nload('gensort.synthetic')\n",
            "__builtins__['__import__']('gensort.synthetic')\n",
            "globals()['__builtins__']['__import__']('gensort.synthetic')\n",
            "import builtins as b\nvars(b)['__import__']('gensort.synthetic')\n",
            "import sys as runtime\nruntime.modules['importlib'].import_module('gensort.evaluation')\n",
            "exec('from gensort import synthetic')\n",
            "evaluate = eval\nevaluate('1 + 1')\n",
            "import runpy as runner\nrunner.run_module('gensort.synthetic')\n",
            "def load_unknown(name):\n    return __import__(name)\n",
        )
        for attempt in attempts:
            with self.subTest(attempt=attempt):
                report = self.check_sources({"core.py": "from .helper import result\n", "helper.py": attempt})
                errors = "\n".join(report.errors)
                self.assertIn("dynamic", errors)
                self.assertIn("gensort.core -> gensort.helper", errors)

    def test_nonreachable_evaluation_or_migration_imports_are_allowed(self):
        report = self.check_sources({
            "legacy_v1.py": "from .core import VALUE\n",
            "evaluation.py": "from .synthetic import make_fixture\n",
            "synthetic.py": "import importlib\n",
            "orchestration.py": "from .legacy_v1 import load_events_v1\n",
        })
        self.assertEqual(report.errors, ())
        self.assertEqual(set(report.reachable_modules), {"gensort.core", "gensort"})

    def test_unresolved_local_import_and_missing_source_root_fail(self):
        report = self.check_sources({"core.py": "import gensort.unavailable_adapter\n"})
        self.assertIn("unresolved local import", "\n".join(report.errors))
        with tempfile.TemporaryDirectory() as directory:
            missing = check_import_boundaries(Path(directory) / "missing")
            self.assertIn("no protected Python modules", "\n".join(missing.errors))
        invalid = self.check_sources({"model.py": "def broken(:\n"})
        self.assertIn("cannot inspect Python source", "\n".join(invalid.errors))
        self.assertIn("gensort.model", invalid.protected_present)
        self.assertNotIn("gensort.model", invalid.protected_absent)


class LegacyMigrationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.recording = Recording(
            np.zeros((9, 2)), np.ones((9, 2), dtype=bool), np.ones(2), 1000.0,
            (Segment(0, 4, 1.5), Segment(4, 9, 10.0)),
        )
        self.events = (Event(0, 0, 0.0, 0.0), Event(1, 3, 0.49, 5.0),
                       Event(0, 4, 0.0, 6.0), Event(1, 8, 0.25, 7.0))

    def write_source(self, events=None, **changes):
        events = self.events if events is None else events
        count = len(events)
        fields = {
            "schema_version": np.array(1, dtype=np.int64),
            "unit_id": np.array([event.unit_id for event in events], dtype=np.int64),
            "sample_index": np.array([event.sample_index for event in events], dtype=np.int64),
            "segment_id": np.array([0 if event.sample_index < 4 else 1 for event in events], dtype=np.int64),
            "fractional_offset": np.array([event.fractional_offset for event in events], dtype=np.float64),
            "amplitude_uv": np.array([event.amplitude_uv for event in events], dtype=np.float64),
            "time_seconds": np.array([self.recording.time_seconds(event.position) for event in events], dtype=np.float64),
            "confidence_status": np.array("uncalibrated"),
            "conditional_leave_one_out_delta_nll": np.arange(count, dtype=np.float64),
            "evidence_semantics": np.array("conditional_loo_not_probability"),
            "event_labels": np.array([f"label-{i}" for i in range(count)], dtype="U20"),
            "additional_scores": np.arange(count, dtype=np.float32),
            "evidence_version": np.array(7, dtype=np.int16),
        }
        fields.update(changes)
        path = self.root / "events-v1.npz"
        np.savez_compressed(path, **fields)
        return path, fields

    def test_gap_first_last_rows_and_reverse_mapping_preserve_originals(self):
        source, fields = self.write_source()
        original_bytes = source.read_bytes()
        destination = self.root / "events-v2.npz"
        table = migrate_events_v1(source, destination, self.recording)
        self.assertEqual(table.to_legacy_events(), self.events)
        np.testing.assert_array_equal(table.sample_index, [0, 3, 0, 4])
        np.testing.assert_array_equal(table.segment_id, [0, 0, 1, 1])
        self.assertGreater(table.time_seconds[2] - table.time_seconds[1], 8.0)
        self.assertEqual(source.read_bytes(), original_bytes)
        self.assertEqual(table.source_events_sha256, hashlib.sha256(original_bytes).hexdigest())
        self.assertEqual(load_events(source), self.events)
        with np.load(destination, allow_pickle=False) as migrated:
            self.assertEqual(migrated["schema_version"].item(), 2)
            self.assertEqual(migrated["sample_index_scope"].item(), "segment_local")
            self.assertEqual(migrated["amplitude_gauge"].item(), "unit_l2_norm")
            self.assertEqual(migrated["amplitude_unit"].item(), "uV")
            self.assertEqual(migrated["migration_scope"].item(), "reference_v1_fixture_only")
            for name in ("unit_id", "sample_index", "segment_id", "source_segment_start", "source_segment_stop"):
                self.assertEqual(migrated[name].dtype, np.dtype(np.int64))
            for name in ("fractional_offset", "amplitude_uv", "time_seconds", "source_sampling_rate_hz", "source_segment_start_time_seconds"):
                self.assertEqual(migrated[name].dtype, np.dtype(np.float64))
            for name in fields.keys() - {"schema_version", "sample_index"}:
                self.assertEqual(migrated[name].dtype, fields[name].dtype)
                np.testing.assert_array_equal(migrated[name], fields[name])
            restored_indices = migrated["sample_index"] + migrated["source_segment_start"][migrated["segment_id"]]
            np.testing.assert_array_equal(restored_indices, fields["sample_index"])
        with self.assertRaisesRegex(ValueError, "Unsupported fixture schema"):
            load_events(destination)

    def test_fractional_negative_half_tie_is_retained_within_segment(self):
        events = (Event(0, 1, -0.5, 2.0), Event(0, 5, -0.5, 2.0))
        source, _ = self.write_source(events)
        table = load_events_v1(source, self.recording)
        np.testing.assert_array_equal(table.sample_index, [1, 1])
        np.testing.assert_array_equal(table.fractional_offset, [-0.5, -0.5])
        self.assertEqual(table.to_legacy_events(), events)

    def test_bad_clock_segment_and_out_of_bounds_events_are_rejected(self):
        cases = (
            {"time_seconds": np.array([1.5, 1.50349, 10.001, 10.00425])},
            {"segment_id": np.array([0, 0, 0, 1], dtype=np.int64)},
            {"segment_id": np.array([0, 0, 2, 1], dtype=np.int64)},
            {"sample_index": np.array([0, 3, 4, 9], dtype=np.int64)},
            {"sample_index": np.array([-1, 3, 4, 8], dtype=np.int64)},
            {"fractional_offset": np.array([-0.25, 0.49, 0.0, 0.25])},
            {"fractional_offset": np.array([0.0, 0.49, -0.25, 0.25])},
            {"fractional_offset": np.array([0.0, 0.5, 0.0, 0.25])},
        )
        for changes in cases:
            with self.subTest(changes=changes):
                source, _ = self.write_source(**changes)
                with self.assertRaises(ValueError):
                    load_events_v1(source, self.recording)

    def test_v1_structural_validation_and_index_scope_cannot_be_bypassed(self):
        cases = (
            {"sample_index": np.array([0.0, 3.0, 4.0, 8.0])},
            {"segment_id": np.array([0, 0, 1, 1], dtype=np.int32)},
            {"time_seconds": np.array([1, 2, 3, 4], dtype=np.int64)},
            {"time_seconds": np.array([np.nan, 1.50349, 10.0, 10.00425])},
            {"schema_version": np.array(2, dtype=np.int64)},
            {"sample_index_scope": np.array("segment_local")},
            {"sample_index_scope": np.array(["storage_global"])},
            {"conditional_leave_one_out_delta_nll": np.array([-1.0, 0.0, 1.0, 2.0])},
            {"amplitude_gauge": np.array("relative_amplitude")},
            {"amplitude_unit": np.array("V")},
            {"migration_scope": np.array("conflicting_source_metadata")},
            {"extra_label": np.array({"unsafe": "pickle"}, dtype=object)},
        )
        for changes in cases:
            with self.subTest(changes=changes):
                source, _ = self.write_source(**changes)
                with self.assertRaises(ValueError):
                    load_events_v1(source, self.recording)
        source, _ = self.write_source(sample_index_scope=np.array("storage_global"))
        self.assertEqual(load_events_v1(source, self.recording).sample_index_scope, "segment_local")

    def test_validated_recording_and_matching_source_clock_are_required(self):
        source, _ = self.write_source()
        with self.assertRaises(TypeError):
            load_events_v1(source, None)
        other = Recording(np.zeros((9, 2)), np.ones((9, 2), dtype=bool), np.ones(2), 1000.0,
                          (Segment(0, 4, 1.5), Segment(4, 9, 11.0)))
        with self.assertRaisesRegex(ValueError, "time_seconds disagrees"):
            load_events_v1(source, other)

    def test_immutable_table_and_overwrite_refusal(self):
        source, _ = self.write_source()
        table = load_events_v1(source, self.recording)
        with self.assertRaises(FrozenInstanceError):
            table.sample_index = np.zeros(4, dtype=np.int64)
        with self.assertRaises(ValueError):
            table.sample_index[0] = 9
        with self.assertRaises(ValueError):
            table.sample_index.flags.writeable = True
        with self.assertRaises(TypeError):
            table.extra_fields["confidence_status"] = np.array("calibrated")
        with self.assertRaises(ValueError):
            table.extra_fields["event_labels"][0] = "changed"
        original = source.read_bytes()
        with self.assertRaises(FileExistsError):
            write_events_v2(source, table)
        with self.assertRaises(FileExistsError):
            migrate_events_v1(source, source, self.recording)
        self.assertEqual(source.read_bytes(), original)

    def test_empty_event_table_keeps_clock_and_evidence_metadata(self):
        source, fields = self.write_source(())
        table = migrate_events_v1(source, self.root / "empty-v2.npz", self.recording)
        self.assertEqual(len(table), 0)
        self.assertEqual(table.to_legacy_events(), ())
        self.assertEqual(table.sample_index.shape, (0,))
        self.assertEqual(table.sample_index.dtype, np.dtype(np.int64))
        self.assertEqual(table.source_segments, self.recording.segments)
        self.assertEqual(table.extra_fields["evidence_version"].dtype, fields["evidence_version"].dtype)


if __name__ == "__main__":
    unittest.main()
