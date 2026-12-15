"""Prevent partial legacy coordinates and amplitude gauges posing as production v2."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

try:
    from jsonschema import Draft202012Validator, ValidationError
except ImportError:
    Draft202012Validator = None


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipIf(Draft202012Validator is None, "Install the dev extra for JSON Schema contract tests")
class ProposedProductionContractTests(unittest.TestCase):
    def setUp(self):
        self.event = json.loads((ROOT / "configs/production_event.example.json").read_text())
        self.unit = json.loads((ROOT / "configs/production_unit.example.json").read_text())
        self.event_validator = Draft202012Validator(json.loads((ROOT / "schemas/production_event.schema.json").read_text()))
        self.unit_validator = Draft202012Validator(json.loads((ROOT / "schemas/production_unit.schema.json").read_text()))

    def test_all_local_schemas_and_positive_examples(self):
        for path in (ROOT / "schemas").glob("*.schema.json"):
            Draft202012Validator.check_schema(json.loads(path.read_text()))
        self.event_validator.validate(self.event)
        self.unit_validator.validate(self.unit)
        validator = Draft202012Validator(json.loads((ROOT / "schemas/research_config.schema.json").read_text()))
        for name in ("research_tetrode.example.json", "research_dense.example.json"):
            validator.validate(json.loads((ROOT / "configs" / name).read_text()))

    def test_legacy_amplitude_and_partial_migration_are_not_production_events(self):
        for mutation in ({"amplitude_uv":30.0}, {"migration_scope":"reference_v1_fixture_only"}, {"sample_index_scope":"storage_global"}):
            with self.subTest(mutation=mutation):
                candidate = deepcopy(self.event)
                candidate.update(mutation)
                with self.assertRaises(ValidationError):
                    self.event_validator.validate(candidate)
        candidate = deepcopy(self.event)
        del candidate["amplitude_rel"]
        with self.assertRaises(ValidationError):
            self.event_validator.validate(candidate)

    def test_nonpositive_active_amplitudes_or_missing_baseline_gauge_fail(self):
        for value in (0,-1):
            candidate=deepcopy(self.event);candidate["amplitude_rel"]=value
            with self.assertRaises(ValidationError):
                self.event_validator.validate(candidate)
            candidate=deepcopy(self.unit);candidate["baseline_amplitude_uv"]=value
            with self.assertRaises(ValidationError):
                self.unit_validator.validate(candidate)
        for key in ("baseline_amplitude_uv","amplitude_gauge_id","reference_grid_id","template_version","calibration_record_id"):
            candidate=deepcopy(self.unit);del candidate[key]
            with self.assertRaises(ValidationError):
                self.unit_validator.validate(candidate)

    def test_initializer_backend_identity_cannot_silently_change(self):
        candidate=json.loads((ROOT / "configs/research_tetrode.example.json").read_text())
        validator=Draft202012Validator(json.loads((ROOT / "schemas/research_config.schema.json").read_text()))
        candidate["clustering"]["initializer_id"]="si_isosplit_numba_0_106_0"
        with self.assertRaises(ValidationError):
            validator.validate(candidate)
        candidate["clustering"].update(method="whitened_pca_si_isosplit_numba", package="spikeinterface==0.106.0")
        validator.validate(candidate)


if __name__ == "__main__":
    unittest.main()
