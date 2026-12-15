"""Meaningful reference invariants; also runnable with stdlib unittest."""

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np

from gensort.core import (Event, Recording, Segment, SolverConfig, counts_to_voltage_uv,
                          fit_fixed_templates, masked_gaussian_loss, normalize_templates,
                          synthesize)
from gensort.evaluation import evaluate_events
from gensort.io import load_events, load_recording, load_templates, save_events, save_recording, save_templates
from gensort.priors import (graph_laplacian, mechanical_penalty,
                           project_group_relative_displacements, temporal_acceleration_penalty)
from gensort.synthetic import make_fixture


class ReferenceCoreTests(unittest.TestCase):
    def test_fractional_superposition(self):
        templates = np.array([[[0.0], [1.0], [0.0]]])
        segments = (Segment(0, 30, 0.0),)
        first, second = Event(0, 10, 0.25, 2.0), Event(0, 10, 0.0, 3.0)
        output = synthesize(templates, (first, second), 30, segments)
        self.assertEqual(output[10, 0], 4.5)
        self.assertEqual(output[11, 0], 0.5)
        np.testing.assert_array_equal(output, synthesize(templates, (first,), 30, segments) + synthesize(templates, (second,), 30, segments))

    def test_masked_nan_does_not_contaminate_objective(self):
        voltage = np.array([[2.0], [np.nan], [3.0]])
        recording = Recording(voltage, [[True], [False], [True]], [1.0], 30_000.0, (Segment(0, 3, 0.0),))
        prediction = np.array([[1.0], [10000.0], [1.0]])
        self.assertEqual(masked_gaussian_loss(recording, prediction), 2.5)
        with self.assertRaises(ValueError):
            Recording(voltage, np.ones((3, 1), dtype=bool), [1.0], 30_000.0, (Segment(0, 3, 0.0),))

    def test_numeric_or_nonfinite_masks_are_rejected(self):
        for mask in (np.array([[np.nan], [0.0], [1.0]]), np.array([[1], [0], [1]])):
            with self.subTest(mask=mask), self.assertRaises(ValueError):
                Recording(np.zeros((3, 1)), mask, [1.0], 1000.0, (Segment(0, 3, 0.0),))

    def test_gaps_preserve_physical_time_and_reject_crossing_stencil(self):
        segments = (Segment(0, 50, 0.0), Segment(50, 100, 1.0))
        recording = Recording(np.zeros((100, 1)), np.ones((100, 1), dtype=bool), [1.0], 1000.0, segments)
        self.assertEqual(recording.time_seconds(50.0), 1.0)
        self.assertEqual(recording.time_seconds(51.5), 1.0015)
        with self.assertRaises(ValueError):
            synthesize(np.array([[[0.0], [1.0], [0.0]]]), (Event(0, 49, 0.0, 1.0),), 100, segments)
        with self.assertRaises(ValueError):
            replace(recording, segments=(Segment(0, 50, 0.0), Segment(50, 100, 0.01)))
        with self.assertRaises(ValueError):
            replace(recording, segments=(Segment(0, 49, 0.0), Segment(50, 100, 1.0)))

    def test_refractory_uses_acquisition_time_across_segments(self):
        templates = np.array([[[0.0], [1.0], [0.0]]])
        segments = (Segment(0, 50, 0.0), Segment(50, 100, 1.0))
        truth = (Event(0, 47, 0.0, 20.0), Event(0, 52, 0.0, 19.0))
        voltage = synthesize(templates, truth, 100, segments)
        recording = Recording(voltage, np.ones_like(voltage, dtype=bool), [1.0], 1000.0, segments)
        config = SolverConfig(min_gain=1.0, refractory_ms=6.0)
        result = fit_fixed_templates(recording, templates, config)
        self.assertEqual([event.sample_index for event in result.events], [47, 52])
        # A true 5 ms interval on the same clock is excluded, even across a segment boundary.
        adjacent = replace(recording, segments=(Segment(0, 50, 0.0), Segment(50, 100, 0.05)))
        self.assertEqual(len(fit_fixed_templates(adjacent, templates, config).events), 1)

    def test_event_matching_respects_recording_clock_gaps(self):
        segments = (Segment(0, 50, 0.0), Segment(50, 100, 1.0))
        recording = Recording(np.zeros((100, 1)), np.ones((100, 1), dtype=bool), [1.0], 1000.0, segments)
        truth, predicted = (Event(0, 47, 0.0, 20.0),), (Event(0, 52, 0.0, 19.0),)
        metrics = evaluate_events(truth, predicted, 1000.0, tolerance_samples=6.0, recording=recording)
        self.assertEqual(metrics["true_positive"], 0)
        self.assertEqual(metrics["matching_time_domain"], "acquisition_seconds")
        adjacent = replace(recording, segments=(Segment(0, 50, 0.0), Segment(50, 100, 0.05)))
        self.assertEqual(evaluate_events(truth, predicted, 1000.0, tolerance_samples=6.0, recording=adjacent)["true_positive"], 1)

    def test_raw_counts_scaling_is_explicit_and_nonmutating(self):
        counts = np.array([[100, -100], [200, -200]], dtype=np.int16)
        original = counts.copy()
        converted = counts_to_voltage_uv(counts, np.array([0.2, 0.5]), np.array([1.0, -1.0]))
        np.testing.assert_array_equal(converted, [[21.0, -51.0], [41.0, -101.0]])
        np.testing.assert_array_equal(counts, original)

    def test_configuration_rejects_nonfinite_and_nonpositive_values(self):
        for kwargs in ({"min_gain": np.nan}, {"refractory_ms": 0}, {"max_events": -1},
                       {"min_valid_fraction": 1.1}, {"fractional_tolerance": np.inf}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                SolverConfig(**kwargs)
        with self.assertRaises(ValueError):
            Event(0, 10, 0.5, 1.0)

    def test_template_amplitude_gauge(self):
        templates = normalize_templates(np.array([[[0.0], [2.0], [0.0]]]))
        self.assertEqual(float(np.linalg.norm(templates)), 1.0)
        with self.assertRaises(ValueError):
            synthesize(2 * templates, (), 30, (Segment(0, 30, 0.0),))

    def test_repeatable_recovery_including_simultaneous_units(self):
        recording, templates, truth = make_fixture()
        first = fit_fixed_templates(recording, templates)
        second = fit_fixed_templates(recording, templates)
        self.assertEqual(first, second)
        self.assertEqual(len(first.events), len(truth))
        metrics = evaluate_events(truth, first.events, recording.sampling_rate_hz, recording=recording)
        self.assertEqual(metrics["f1"], 1.0)
        self.assertLess(metrics["max_timing_error_samples"], 0.25)
        self.assertTrue(np.all(np.diff(first.objective_history) <= 1e-7))
        self.assertEqual(first.stopped_reason, "gain_below_threshold")
        self.assertTrue(all(value >= 0 and np.isfinite(value) for value in first.event_delta_nll))
        self.assertFalse(recording.voltage_uv.flags.writeable)

    def test_empty_mask_and_short_segments_produce_no_events(self):
        templates = np.array([[[0.0], [1.0], [0.0]]])
        recording = Recording(np.full((3, 1), np.nan), np.zeros((3, 1), dtype=bool), [1.0], 1000.0, (Segment(0, 3, 0.0),))
        result = fit_fixed_templates(recording, templates)
        self.assertEqual(result.events, ())
        self.assertEqual(result.objective_history, (0.0, 0.0))

    def test_native_io_roundtrip_and_overwrite_refusal(self):
        recording, templates, truth = make_fixture()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_recording(root / "recording.npz", recording)
            restored = load_recording(root / "recording.npz")
            np.testing.assert_array_equal(restored.voltage_uv, recording.voltage_uv)
            self.assertEqual(restored.segments, recording.segments)
            save_templates(root / "templates.npz", templates)
            np.testing.assert_array_equal(load_templates(root / "templates.npz"), templates)
            save_events(root / "truth.npz", truth, recording, templates)
            self.assertEqual(load_events(root / "truth.npz"), truth)
            with self.assertRaises(FileExistsError):
                save_recording(root / "recording.npz", recording)

    def test_recording_reader_rejects_malformed_metadata(self):
        recording, _, _ = make_fixture()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_recording(root / "valid.npz", recording)
            with np.load(root / "valid.npz", allow_pickle=False) as archive:
                base = {key: archive[key] for key in archive.files}
            cases = [
                ("channel_ids", np.array([999, 998], dtype=np.int64)),
                ("channel_ids", np.array([0, 1, 2, 3], dtype=np.float64)),
                ("channel_ids", np.array([3, 2, 1, 0], dtype=np.int64)),
                ("channel_ids", np.array([0, 1, 2, 3], dtype=np.int32)),
                ("schema_version", np.float64(1.5)),
                ("schema_version", np.array([1], dtype=np.int64)),
                ("voltage_unit", np.array(["uV"])),
                ("segment_start", base["segment_start"].astype(np.float64)),
            ]
            for index, (field, malformed) in enumerate(cases):
                with self.subTest(field=field, value=malformed):
                    payload = dict(base)
                    payload[field] = malformed
                    path = root / f"invalid-{index}.npz"
                    np.savez(path, **payload)
                    with self.assertRaises(ValueError):
                        load_recording(path)

    def test_event_reader_rejects_malformed_metadata(self):
        recording, templates, truth = make_fixture()
        truth = truth[:2]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_events(root / "valid.npz", truth, recording, templates)
            with np.load(root / "valid.npz", allow_pickle=False) as archive:
                base = {key: archive[key] for key in archive.files}
            cases = [
                ("time_seconds", np.array([np.nan])),
                ("time_seconds", np.array([np.nan, 0.1])),
                ("time_seconds", np.array([0, 1], dtype=np.int64)),
                ("segment_id", np.array([-999.5])),
                ("segment_id", np.array([-1, 0], dtype=np.int64)),
                ("segment_id", np.array([0, 0], dtype=np.float64)),
                ("unit_id", np.array([-1, 0], dtype=np.int64)),
                ("sample_index", np.array([1.0, 2.0])),
                ("fractional_offset", np.array([np.inf, 0.0])),
                ("amplitude_uv", np.array([np.inf, 0.0])),
                ("confidence_status", np.array(["uncalibrated"])),
                ("confidence_status", np.array("calibrated")),
                ("schema_version", np.float64(1.5)),
                ("conditional_leave_one_out_delta_nll", np.array([-1.0, 0.0])),
                ("conditional_leave_one_out_delta_nll", np.array([np.nan, 0.0])),
                ("conditional_leave_one_out_delta_nll", np.array([1.0])),
            ]
            for index, (field, malformed) in enumerate(cases):
                with self.subTest(field=field, value=malformed):
                    payload = dict(base)
                    payload[field] = malformed
                    path = root / f"invalid-{index}.npz"
                    np.savez(path, **payload)
                    with self.assertRaises(ValueError):
                        load_events(path)

    def test_recording_writer_emits_typed_clock_scalars(self):
        recording = Recording(np.zeros((5, 1)), np.ones((5, 1), dtype=bool), [1.0], 1000, (Segment(0, 5, 0),))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "integer-clock-input.npz"
            save_recording(path, recording)
            self.assertEqual(load_recording(path).sampling_rate_hz, 1000.0)

    def test_unit_metrics_ignore_arbitrary_label_permutation(self):
        truth = (Event(0, 10, 0.0, 1.0), Event(1, 20, 0.0, 1.0))
        predicted = (Event(77, 10, 0.0, 1.0), Event(13, 20, 0.0, 1.0))
        self.assertEqual(evaluate_events(truth, predicted, 1000.0)["f1"], 1.0)
        duplicate = predicted + (Event(77, 10, 0.1, 1.0),)
        metrics = evaluate_events(truth, duplicate, 1000.0)
        self.assertEqual(metrics["true_positive"], 2)
        self.assertEqual(metrics["false_positive"], 1)

    def test_graph_psd_and_component_translation_nullspace(self):
        laplacian = graph_laplacian(4, [(0, 1, 2.0), (2, 3, 3.0)])
        self.assertGreaterEqual(float(np.linalg.eigvalsh(laplacian).min()), -1e-12)
        np.testing.assert_array_equal(laplacian @ np.ones(4), np.zeros(4))
        displacement = np.array([[[1.0, 2.0], [1.0, 2.0], [4.0, 5.0], [4.0, 5.0]]])
        self.assertEqual(mechanical_penalty(displacement, laplacian), 0.0)
        displacement[0, 0, 0] += 1
        self.assertGreater(mechanical_penalty(displacement, laplacian), 0.0)
        projected = project_group_relative_displacements(displacement, np.array([0, 0, 1, 1]))
        np.testing.assert_allclose(projected[:, :2].mean(axis=1), 0.0, atol=1e-14)
        np.testing.assert_allclose(projected[:, 2:].mean(axis=1), 0.0, atol=1e-14)

    def test_temporal_prior_is_separate_and_respects_time_spacing(self):
        times = np.array([0.0, 0.5, 1.5, 3.0])
        linear = times[:, None, None] * np.ones((1, 4, 3))
        self.assertEqual(temporal_acceleration_penalty(linear, times), 0.0)
        curved = times[:, None, None] ** 2 * np.ones((1, 4, 3))
        self.assertGreater(temporal_acceleration_penalty(curved, times), 0.0)
        with self.assertRaises(ValueError):
            temporal_acceleration_penalty(curved, times[::-1])


if __name__ == "__main__":
    unittest.main()
