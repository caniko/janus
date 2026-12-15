"""Deterministic Sorrel replay fixture; no discovery, optimization or live refit."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from gensort.contracts import Block, Clock, Event, Unit
from gensort.inference.refine import Refinement, _hypotheses
from gensort.inference.wideband import Ring
from gensort.model import fit_coefficients, render
from gensort.objective import Noise


CHANNELS = ('L0', 'L1', 'R0', 'R1')
GROUPS = ('left', 'left', 'right', 'right')
POSITIONS_UM = [[0., 0., 0.], [0., 20., 5.], [60., 0., 10.], [60., 20., 15.]]
RATE = 20000.


def _bank():
    bank = {}
    lag = np.arange(-12, 13)[:, None] - np.array([0., .3, -.2, .5])
    for uid, version, baseline, width, gains in (
        ('bank:left:0', 'initial-1', 60., 1.6, [1., .62, .13, -.08]),
        ('bank:left:0', 'origin:bank:left:2:initial-1', 58., 1.7, [1., .68, .11, -.09]),
        ('bank:right:1', 'initial-1', 74., 2.1, [.09, -.12, .72, 1.]),
    ):
        unit = Unit(unit_id=uid, template_version=version, baseline_amplitude_uv=baseline,
                    reference_grid_id=f'measured_uv:{RATE}Hz:lags=-12:12:no_motion',
                    baseline_status='declared_reference', calibration_record_id=f'{uid}:{version}',
                    support_channel_ids=CHANNELS, group_ids=('left', 'right'))
        trough = np.exp(-.5 * (lag / width)**2)
        rebound = np.exp(-.5 * ((lag - 5.) / 2.4)**2)
        nodes = (.42 * rebound - trough) * gains
        bank[unit.key] = unit, fit_coefficients(nodes / np.linalg.norm(nodes))
    return bank


def _component(clock, bank, voltage, status, candidates):
    """Mix specified source waveforms, then score fixed subsets on identical support."""
    seeds = [event for event, _ in candidates]
    half = len(bank[seeds[0].key][1]) // 2 + 2
    start = min(e.sample_index for e in seeds) - half
    stop = max(e.sample_index for e in seeds) + half + 1
    local = Clock(clock.segment_id, clock.clock_id, stop - start, clock.seconds(start), clock.rate_hz)
    observed = voltage[start:stop]
    if status == 'ambiguous':
        # Preserve the near-tie between the two versions without random tie-breaking.
        observed.fill(0.)
    waves = []
    for event, weight in candidates:
        unit, coeff = bank[event.key]
        wave = render(local, torch.tensor([event.sample_index - start]),
                      torch.tensor([event.fractional_offset], dtype=torch.float64),
                      torch.tensor([event.amplitude_rel], dtype=torch.float64),
                      torch.tensor([unit.baseline_amplitude_uv], dtype=torch.float64),
                      torch.from_numpy(coeff[None])).numpy()
        waves.append(wave)
        if weight:
            observed += weight * wave

    count = len(seeds)
    budget = 7 if status == 'truncated' else 2**count
    alternatives = []
    for subset in _hypotheses(count, budget):
        diff = observed.copy()
        for i in subset:
            diff -= waves[i]
        events = [seeds[i] for i in subset]
        alternatives.append(dict(ids=[e.event_id for e in events], events=events,
                                 score=float(.5 * np.square(diff).sum())))
    before = alternatives[1]['score']  # Native proposal order starts with null, then all seeds.
    alternatives.sort(key=lambda alt: alt['score'])
    best = alternatives[0]
    return dict(ids=[e.event_id for e in seeds], selected=best['ids'], status=status,
                truncated=len(alternatives) < 2**count, alternatives=alternatives,
                t_start=start, t_stop=stop, before=before, after=best['score'],
                ambiguity_margin=alternatives[1]['score'] - best['score'],
                unexplained_residual_energy=2. * best['score'], n_primary_seeds=count)


def _segment(clock, bank, rng, components):
    voltage = rng.standard_normal((clock.length, len(CHANNELS)))
    seeds, active, rejected, trace = [], [], [], []
    for status, candidates in components:
        row = _component(clock, bank, voltage, status, candidates)
        trace.append(row)
        for event, _ in candidates:
            seeds.append(event)
            (active if event.event_id in row['selected'] else rejected).append(event)
    block = Block(clock, 0, CHANNELS, GROUPS, voltage, np.ones_like(voltage, bool),
                  (1.,) * len(CHANNELS), (0.,) * len(CHANNELS))
    result = Refinement(tuple(active), tuple(rejected), tuple(trace), score_type='half_squared_residual_uv2')
    units, coefficients = zip(*bank.values())
    # Declared white background, not an estimated noise model.
    n = len(CHANNELS)
    noise = Noise(np.eye(n), np.zeros((n, 0)), np.eye(n))
    return Ring((), noise, 0, units, coefficients, tuple(seeds), result), block


def make_fixture() -> tuple[tuple[Ring, ...], tuple[Block, ...]]:
    """Return independent regular segments with one shared physical coefficient bank."""
    bank = _bank()
    left, variant, right = bank
    rng = np.random.default_rng(6259)
    first = Clock('take-A', 'amp-A:spike-band', 384, 2., RATE)
    second = Clock('take-B', 'amp-B:spike-band', 448, 9., RATE)

    def event(clock, name, key, sample, offset, amplitude):
        return Event(event_id=f'{clock.segment_id}:{name}', segment_id=clock.segment_id,
                     clock_id=clock.clock_id, unit_id=key[0], template_version=key[1],
                     sample_index=sample, fractional_offset=offset, amplitude_rel=amplitude,
                     time_seconds=clock.seconds(sample, offset), status='provisional')

    # Weights mix the observations only; hypotheses replay the exact Event rows.
    a, block_a = _segment(first, bank, rng, [
        ('ambiguous', [
            (event(first, 'left', left, 96, -.21436587913, 1.11728394561), .51),
            (event(first, 'rival', variant, 96, -.12754321987, 1.13975132649), .49),
            (event(first, 'right', right, 98, .32581937461, .93716548231), 1.),
        ]),
        ('abstained', [(event(first, 'weak', right, 248, -.31876, .53), 0.)]),
    ])
    b, block_b = _segment(second, bank, rng, [
        ('truncated', [
            (event(second, 'early', left, 92, .17319, .81), 0.),
            (event(second, 'right', right, 95, -.37219, .72), 1.),
            (event(second, 'left', variant, 96, .18429753186, 1.21357986421), 1.),
        ]),
        ('resolved', [
            (event(second, 'pair-left', left, 248, .291753, .918735), 1.),
            (event(second, 'pair-right', right, 251, -.159357, 1.03851), 1.),
        ]),
    ])
    return (a, b), (block_a, block_b)


def _write_label(journal: Path):
    label = {'seq': 1, 'timestamp_utc': '2026-12-15T06:00:01Z', 'author': 'curator',
             'class': 'topological', 'kind': 'LabelUnit', 'payload': {'unit_idx': 0, 'label': 'good'}}
    # The exporter may have created an empty journal. Never truncate an existing log.
    with journal.open('a', encoding='utf-8') as stream:
        if stream.tell():
            raise FileExistsError(journal)
        stream.write(json.dumps(label, separators=(',', ':')) + '\n')


def generate_fixture(out_dir: str | Path) -> Path:
    """Export a janus-bundle/v1 fixture and one non-physical curation command."""
    out_dir = Path(out_dir)
    journal = out_dir / 'curation_journal.jsonl'
    if journal.exists():
        raise FileExistsError(journal)

    from gensort.bundle import export_bundle

    fit, blocks = make_fixture()
    export_bundle(fit, blocks, out_dir, metadata={'channel_positions_um': POSITIONS_UM})
    _write_label(journal)
    return out_dir


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out_dir', type=Path)
    print(generate_fixture(parser.parse_args().out_dir))
