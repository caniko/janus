"""Deterministic toy fixtures; the dictionary is supplied, so this is not full sorting."""

from __future__ import annotations

import numpy as np

from .core import Event, Recording, Segment, normalize_templates, synthesize


def make_fixture(seed: int = 17) -> tuple[Recording, np.ndarray, tuple[Event, ...]]:
    fs = 30_000.0
    n_samples = 12_000
    # Stored samples are concatenated; a 50 ms physical gap follows segment 0.
    segments = (Segment(0, 6000, 0.0), Segment(6000, 12000, 0.25))
    x = np.arange(-20, 21, dtype=np.float64)
    wave_a = -np.exp(-0.5 * (x / 2.4) ** 2) + 0.33 * np.exp(-0.5 * ((x - 6) / 4.0) ** 2)
    wave_b = -np.exp(-0.5 * ((x + 1) / 3.2) ** 2) + 0.42 * np.exp(-0.5 * ((x - 7) / 3.2) ** 2)
    tap = np.hanning(len(x))
    raw = np.stack([
        wave_a[:, None] * tap[:, None] * np.array([1.0, 0.48, 0.12, -0.08]),
        wave_b[:, None] * tap[:, None] * np.array([0.11, -0.08, 0.58, 1.0]),
    ])
    templates = normalize_templates(raw)
    truth = (
        Event(0, 500, 0.25, 180.0), Event(1, 1200, -0.3, 170.0),
        Event(0, 2100, -0.2, 190.0), Event(1, 2103, 0.35, 185.0),
        Event(0, 3500, 0.4, 160.0), Event(1, 4500, 0.1, 180.0),
        Event(1, 6500, -0.4, 165.0), Event(0, 7600, 0.1, 185.0),
        Event(1, 7600, 0.35, 175.0), Event(0, 9000, -0.3, 170.0),
        Event(1, 10400, 0.2, 190.0), Event(0, 11300, -0.15, 180.0),
    )
    noise = np.array([0.8, 1.0, 0.9, 1.1])
    rng = np.random.default_rng(seed)  # Only synthetic generation uses randomness.
    voltage = synthesize(templates, truth, n_samples, segments) + rng.standard_normal((n_samples, 4)) * noise
    mask = np.ones_like(voltage, dtype=bool)
    mask[5200:5260] = False
    voltage[~mask] = np.nan
    recording = Recording(voltage, mask, noise, fs, segments)
    return recording, templates, truth
