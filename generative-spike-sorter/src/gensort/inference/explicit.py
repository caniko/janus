"""Frozen, voltage-only transductive route for complete regular segments."""
from dataclasses import dataclass
import numpy as np

from . import discover, Result
from .proposal_bank import proposal_bank
from .refine import refine, Refinement
from .transfer import matched_seeds
from .transient import contrasts
from ..objective import fit_noise


@dataclass(frozen=True)
class Fit:
    discovery: Result
    seeds: tuple
    refinement: Refinement


def background(block, candidates):
    clean = np.ones(len(block.raw),bool)
    width = max(32,int(np.ceil(.001*block.clock.rate_hz))+8)
    for c in candidates:
        t = c.get('trigger_index',c['sample_index'])-block.start
        clean[max(0,t-width):t+width+1] = False
    return clean


def fit(block, *, align=True, shared_transient=False):
    r = discover(block,shared_windows=True,align_extrema=align)
    if not r.units:
        return Fit(r,(),Refinement((),(),()))
    coordinates = contrasts(len(block.channel_ids)) if shared_transient else None
    noise,_ = fit_noise(block.voltage(),block.valid,background(block,r.candidates),coordinates=coordinates)
    indices,audit = proposal_bank(block,r) if align else (range(len(r.units)),[])
    r.diagnostics.extend(audit)
    seeds = matched_seeds(block,[r.units[i] for i in indices],[r.coefficients[i] for i in indices])
    result = refine(block,noise,r.units,r.coefficients,seeds,hypotheses=4,iterations=16,
                    backend='quadratic',shared_transient=shared_transient)
    return Fit(r,tuple(seeds),result)
