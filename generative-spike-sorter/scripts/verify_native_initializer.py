#!/usr/bin/env python3
"""Probe one optional native initializer fixture in fresh interpreter processes.

No package installation or download occurs. Imports of NumPy and isosplit5 are
confined to an explicitly executed worker. This is a build/import and narrow
repeatability smoke probe, not the Chapter 04 initializer qualification suite.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys


THREAD_ENV = {
    "PYTHONHASHSEED": "0",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
}
SCOPE = (
    "One fixed well-conditioned 3-by-600 feature fixture in fresh processes; "
    "not full P1 initializer qualification, production sorting accuracy, "
    "cross-platform determinism, or optional environment validation."
)


def _worker() -> int:
    import numpy as np
    import isosplit5

    # Keep these operations identical to the v1.2 native build smoke fixture.
    x = np.random.default_rng(20261212).normal(size=(3, 600))
    x[:, :300] -= 4.0
    x[:, 300:] += 4.0
    x = np.asfortranarray(x, dtype=np.float64)
    labels = np.asarray(isosplit5.isosplit5(x))
    finite = bool(np.isfinite(labels).all())
    sane = labels.shape == (600,) and labels.dtype == np.dtype("int32") and finite
    result = {
        "numpy": np.__version__,
        "isosplit5": importlib.metadata.version("isosplit5"),
        "feature_shape": [3, 600],
        "feature_byte_encoding": "little-endian float64, Fortran order, values only",
        "feature_sha256": hashlib.sha256(x.astype("<f8", copy=False).tobytes(order="F")).hexdigest(),
        "label_shape": list(labels.shape),
        "label_dtype": str(labels.dtype),
        "label_byte_encoding": "little-endian int32, C order, values only",
        "labels_sha256": hashlib.sha256(labels.astype("<i4", copy=False).tobytes(order="C")).hexdigest(),
        "finite": finite,
        "cluster_count": int(np.unique(labels).size),
        "sanity_passed": sane,
    }
    print(json.dumps(result, sort_keys=True))
    return 0 if sane else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New JSON evidence file; existing files are refused")
    parser.add_argument("--repeats", type=int, default=10, help="Fresh processes (default: 10)")
    parser.add_argument("--timeout", type=float, default=30.0, help="Seconds allowed per worker (default: 30)")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        return _worker()
    if not 2 <= args.repeats <= 100:
        parser.error("--repeats must be between 2 and 100")
    if not 0 < args.timeout <= 300:
        parser.error("--timeout must be positive and no greater than 300 seconds")
    if args.output is not None and args.output.exists():
        parser.error("--output must be a new file")
    env = os.environ.copy()
    env.update(THREAD_ENV)
    runs = []
    failure = None
    for index in range(args.repeats):
        try:
            process = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--worker"],
                env=env, text=True, capture_output=True, timeout=args.timeout,
            )
        except subprocess.TimeoutExpired:
            failure = {"worker": index + 1, "reason": "timeout", "timeout_seconds": args.timeout}
            break
        if process.returncode:
            failure = {"worker": index + 1, "reason": "worker_failed", "returncode": process.returncode,
                       "stdout_tail": process.stdout[-4000:], "stderr_tail": process.stderr[-4000:]}
            break
        try:
            runs.append(json.loads(process.stdout))
        except json.JSONDecodeError:
            failure = {"worker": index + 1, "reason": "non_json_worker_output",
                       "stdout_tail": process.stdout[-4000:], "stderr_tail": process.stderr[-4000:]}
            break
    equal = len(runs) == args.repeats and all(run == runs[0] for run in runs)
    passed = equal and all(run["sanity_passed"] for run in runs)
    result = {
        "status": "pass" if passed else "fail",
        "python": platform.python_version(), "system": platform.system(), "machine": platform.machine(),
        "executable": sys.executable, "thread_environment": THREAD_ENV,
        "requested_fresh_processes": args.repeats, "completed_fresh_processes": len(runs),
        "all_output_equal": equal, "one_run": runs[0] if runs else None,
        "scope": SCOPE,
    }
    if failure is not None:
        result["failure"] = failure
    payload = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(payload)
    print(payload, end="")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
