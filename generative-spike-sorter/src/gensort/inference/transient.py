"""Equal-loading nuisance and unresolved synchronous alternatives on a fixed bank."""
from collections import defaultdict
from dataclasses import asdict

import numpy as np
from scipy.linalg import helmert


def contrasts(channels):
    """Remove a free common voltage per frame before fitting AR in retained coordinates."""
    if channels < 2:
        raise ValueError('shared transient requires at least two channels')
    return helmert(channels)


def resolve_aliases(group, bank, best, trace):
    """Never prefer the cheaper null solely because the render has a nuisance alias.

    At a common phase a rank-one sum of spline coefficients is exactly one
    pulse with unknown contact gains. Check synchronous candidates *before*
    independent sub-sample shifts can turn noise into apparent separation.
    Only an equal loading may also erase an isolated atom. Keep unrelated
    events in both alternatives, even inside a long connected component.
    """
    trace['nuisance'] = 'shared_transient'
    selected = {e.event_id for e in best}
    by_center = defaultdict(list)
    for event in group:
        by_center[event.sample_index, event.fractional_offset].append(event)
    withheld = set()
    for events in by_center.values():
        active = [e for e in events if e.event_id in selected]
        trial = active or events
        wave = np.zeros_like(bank[trial[0].key][1])
        for event in trial:
            unit, coeff = bank[event.key]
            wave += coeff*(unit.baseline_amplitude_uv*event.amplitude_rel)
        peak = np.max(abs(wave))
        if peak == 0:
            continue
        common = np.max(abs(wave-wave[:, :1])) <= 1e-10*peak
        if not common:
            if len(active) < 2:
                continue
            singular = np.linalg.svd(wave, compute_uv=False)
            if singular[1] > 1e-10*singular[0]:
                continue
        ids = {e.event_id for e in trial}
        withheld.update(ids)
        trace.setdefault('flags', []).append(dict(
            kind='ambiguous_shared_transient', loading='equal' if common else 'unknown',
            alternatives=[dict(kind='shared_transient', ids=sorted(selected-ids)),
                          dict(kind='synchrony' if len(trial)>1 else 'spike', ids=sorted(selected|ids),
                               contested=[asdict(e) for e in trial])]))
    if withheld:
        trace['profile_selected'] = trace['selected']
        trace['selected'] = sorted(selected-withheld)
        return [e for e in best if e.event_id not in withheld]
    return best
