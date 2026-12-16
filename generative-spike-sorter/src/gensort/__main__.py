"""CLI for a deliberately restricted reference kernel; no training or download occurs."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import platform
import sys

import numpy as np
import scipy

from . import __version__, refit_rpc
from .core import FitResult, Recording, SolverConfig, fit_fixed_templates
from .evaluation import evaluate_events
from .io import file_sha256, load_recording, load_templates, save_events, save_recording, save_templates
from .synthetic import make_fixture


def _write_json(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def _source_hash() -> str:
    digest = hashlib.sha256()
    for source in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(source.name.encode("utf-8"))
        digest.update(source.read_bytes())
    return digest.hexdigest()


def _write_fit(output: Path, recording_path: Path, templates_path: Path,
                recording: Recording, templates: np.ndarray, config: SolverConfig) -> FitResult:
    result = fit_fixed_templates(recording, templates, config)
    save_events(output / "events.npz", result.events, recording, templates, result.event_delta_nll)
    _write_json(output / "diagnostics.json", {
        "solver": "known-template deterministic pursuit plus conditional fractional-time/amplitude refinement",
        "event_count": len(result.events), "stopped_reason": result.stopped_reason,
        "objective": "0.5 * sum(valid * ((voltage_uv - prediction_uv) / noise_std_uv)^2)",
        "objective_history": result.objective_history,
        "uncertainty_status": "uncalibrated; delta_nll is conditional objective evidence, not a posterior",
        "limitations": ["Dictionary is supplied, not inferred", "Unit count is dictionary size, not inferred",
                        "No fitted motion, source locations, waveform change, or background fields",
                        "No hardware adapters", "No global-optimum guarantee", "No streaming or real-time claim"],
    })
    _write_json(output / "provenance.json", {
        "package_version": __version__, "source_sha256": _source_hash(),
        "inputs": {"recording_sha256": file_sha256(recording_path), "templates_sha256": file_sha256(templates_path)},
        "solver_config": asdict(config), "truth_used_by_solver": False,
        "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
        "platform": {"system": platform.system(), "machine": platform.machine()},
        "float_dtype": "float64", "device": "CPU", "solver_uses_rng": False,
        "thread_environment": {key: os.environ.get(key) for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
        "determinism_contract": "Repeated execution in the same pinned runtime; no cross-platform bitwise guarantee",
        "capabilities": {"known_template_fit": True, "fractional_sample_interpolation": True,
                         "masked_gaussian_loss": True, "mechanical_prior_evaluation": True,
                         "unknown_template_learning": False, "motion_inference": False,
                         "calibrated_posteriors": False, "neural_amortization": False,
                         "hardware_readers": False, "NWB_export": False},
    })
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="Generate a tiny synthetic fixture and fit a supplied dictionary")
    demo.add_argument("--output", type=Path, required=True, help="New output directory; existing paths are rejected")
    demo.add_argument("--config", type=Path)
    demo.add_argument("--seed", type=int, default=17)
    fit = commands.add_parser("fit", help="Fit native NPZ recording/templates; no truth file is accepted")
    fit.add_argument("--recording", type=Path, required=True)
    fit.add_argument("--templates", type=Path, required=True)
    fit.add_argument("--output", type=Path, required=True, help="New output directory")
    fit.add_argument("--config", type=Path)
    serve = commands.add_parser("refit-serve", allow_abbrev=False, help="Serve local refits for a Janus bundle")
    refit_rpc.add_arguments(serve)
    args = parser.parse_args(argv)
    if args.command == "refit-serve":
        return refit_rpc.run(serve, args)
    try:
        config = SolverConfig(**json.loads(args.config.read_text(encoding="utf-8"))) if args.config else SolverConfig()
        if args.command == "demo":
            recording, templates, truth = make_fixture(args.seed)
            args.output.mkdir(parents=True, exist_ok=False)
            recording_path, templates_path = args.output / "recording.npz", args.output / "templates.npz"
            save_recording(recording_path, recording)
            save_templates(templates_path, templates)
            save_events(args.output / "truth.npz", truth, recording, templates)
            _write_json(args.output / "fixture_manifest.json", {"generator": "gensort.synthetic.make_fixture", "seed": args.seed,
                        "sampling_rate_hz": recording.sampling_rate_hz, "n_samples": len(recording.voltage_uv),
                        "scope": "Two supplied templates, 12 spikes including overlaps; NOT a blind sorting benchmark"})
            # Read back the exact public fixture formats; truth is not passed into fitting.
            result = _write_fit(args.output, recording_path, templates_path,
                                load_recording(recording_path), load_templates(templates_path), config)
            metrics = evaluate_events(truth, result.events, recording.sampling_rate_hz, recording=recording)
            _write_json(args.output / "metrics.json", metrics)
            print(json.dumps({"output": str(args.output.resolve()), "event_count": len(result.events),
                              "synthetic_f1": metrics["f1"], "status": result.stopped_reason}, sort_keys=True))
        else:
            recording, templates = load_recording(args.recording), load_templates(args.templates)
            args.output.mkdir(parents=True, exist_ok=False)
            result = _write_fit(args.output, args.recording, args.templates, recording, templates, config)
            print(json.dumps({"output": str(args.output.resolve()), "event_count": len(result.events),
                              "status": result.stopped_reason}, sort_keys=True))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.exit(2, f"gensort: {exc}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
