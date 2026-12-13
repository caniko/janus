"""Frozen, voltage-only transductive route for complete regular segments."""
from dataclasses import dataclass
import numpy as np

from . import discover, Result
from .refine import refine, Refinement
from .transfer import matched_seeds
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


def fit(block, *, align=True):
    r = discover(block,shared_windows=True,align_extrema=align)
    if not r.units:
        return Fit(r,(),Refinement((),(),()))
    noise,_ = fit_noise(block.voltage(),block.valid,background(block,r.candidates))
    seeds = matched_seeds(block,r.units,r.coefficients)
    result = refine(block,noise,r.units,r.coefficients,seeds,hypotheses=4,iterations=16)
    return Fit(r,tuple(seeds),result)
