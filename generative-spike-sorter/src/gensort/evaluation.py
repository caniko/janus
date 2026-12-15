"""Small-fixture evaluation with one-to-one event and unit assignment.

This is not a large-recording evaluation engine. Unit Hungarian assignment rewards
one matched predicted unit per true unit; split/merged labels therefore incur errors.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from .core import Event, Recording


def _match_times(truth: np.ndarray, predicted: np.ndarray, tolerance: float) -> list[tuple[int, int]]:
    n, m = len(truth), len(predicted)
    if n == 0 or m == 0:
        return []
    distance = np.abs(truth[:, None] - predicted[None, :])
    cost = np.zeros((n + m, n + m))
    reward = n + m + 1.0
    cost[:n, :m] = np.where(distance <= tolerance, -reward + distance / tolerance, reward)
    rows, columns = linear_sum_assignment(cost)
    return [(int(i), int(j)) for i, j in zip(rows, columns) if i < n and j < m and distance[i, j] <= tolerance]


def evaluate_events(truth: tuple[Event, ...], predicted: tuple[Event, ...],
                    sampling_rate_hz: float, tolerance_samples: float = 0.75,
                    *, recording: Recording | None = None) -> dict:
    """Evaluate on acquisition times when a Recording is supplied.

    The no-recording convenience path assumes a single continuous sample clock.
    Multi-segment/gapped recordings must pass their Recording clock map.
    """
    if not np.isfinite(tolerance_samples) or tolerance_samples <= 0 or not np.isfinite(sampling_rate_hz) or sampling_rate_hz <= 0:
        raise ValueError("Positive finite matching tolerance and sampling rate required")
    if recording is not None and sampling_rate_hz != recording.sampling_rate_hz:
        raise ValueError("Evaluation sampling rate must match the recording clock")
    event_time = recording.time_seconds if recording is not None else lambda position: position / sampling_rate_hz
    tolerance_seconds = tolerance_samples / sampling_rate_hz
    true_ids = sorted({event.unit_id for event in truth})
    predicted_ids = sorted({event.unit_id for event in predicted})
    true_by_id = {unit: np.array([event_time(event.position) for event in truth if event.unit_id == unit]) for unit in true_ids}
    predicted_by_id = {unit: np.array([event_time(event.position) for event in predicted if event.unit_id == unit]) for unit in predicted_ids}
    counts = np.zeros((len(true_ids), len(predicted_ids)), dtype=np.int64)
    matches = {}
    for i, true_id in enumerate(true_ids):
        for j, predicted_id in enumerate(predicted_ids):
            match = _match_times(true_by_id[true_id], predicted_by_id[predicted_id], tolerance_seconds)
            counts[i, j] = len(match)
            matches[i, j] = match
    rows, columns = linear_sum_assignment(-counts)
    total = 0
    errors = []
    unit_mapping = []
    for i, j in zip(rows, columns):
        true_id, predicted_id = true_ids[i], predicted_ids[j]
        match = matches[i, j]
        total += len(match)
        unit_mapping.append({"true_unit_id": true_id, "predicted_unit_id": predicted_id, "matched_events": len(match)})
        errors.extend(abs(true_by_id[true_id][a] - predicted_by_id[predicted_id][b]) for a, b in match)
    precision = total / len(predicted) if predicted else (1.0 if not truth else 0.0)
    recall = total / len(truth) if truth else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "scope": "toy known-template fixture; not a real-data performance claim",
        "matching": "maximum-cardinality one-to-one temporal matches, then one-to-one unit Hungarian assignment",
        "matching_time_domain": "acquisition_seconds" if recording is not None else "single_continuous_sample_clock",
        "tolerance_samples": tolerance_samples,
        "true_events": len(truth), "predicted_events": len(predicted),
        "true_positive": total, "false_positive": len(predicted) - total, "false_negative": len(truth) - total,
        "precision": precision, "recall": recall, "f1": f1,
        "max_timing_error_samples": float(max(errors) * sampling_rate_hz) if errors else None,
        "median_timing_error_microseconds": float(np.median(errors) * 1e6) if errors else None,
        "unit_mapping": unit_mapping,
        "confidence_calibration": "not implemented; objective differences are not posterior probabilities",
    }
