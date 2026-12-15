"""Runnable fixed-template reference; unknown units and motion are future work."""

from .core import Event, Recording, Segment, SolverConfig, fit_fixed_templates

__all__ = ["Event", "Recording", "Segment", "SolverConfig", "fit_fixed_templates"]
__version__ = "0.1.2"
