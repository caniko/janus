#!/usr/bin/env python3
"""Portable project actions; set numerical process controls before child imports."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["test", "demo", "doctor", "check", "readiness"])
    parser.add_argument("--output", type=Path, help="New directory for demo output")
    parser.add_argument("--verify-delivery-manifest", action="store_true",
                        help="For check only: verify the original delivery snapshot hashes")
    args = parser.parse_args()
    if args.output is not None and args.action != "demo":
        parser.error("--output is only valid for demo")
    if args.verify_delivery_manifest and args.action != "check":
        parser.error("--verify-delivery-manifest is only valid for check")
    venv_python = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    executable = str(venv_python) if venv_python.exists() else sys.executable
    env = os.environ.copy()
    env.update({"PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1"})
    env["PYTHONPATH"] = str(ROOT / "src") + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    if args.action == "test":
        command = [executable, "-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py", "-v"]
    elif args.action == "demo":
        output = args.output or ROOT / "runs" / ("demo-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
        command = [executable, "-m", "gensort", "demo", "--output", str(output), "--config", "configs/smoke.json"]
    elif args.action == "readiness":
        command = [executable, "scripts/task_readiness.py"]
    elif args.action == "check":
        command = [executable, "scripts/check_package.py"]
        if args.verify_delivery_manifest:
            command.append("--verify-delivery-manifest")
    else:
        code = """import importlib.metadata as m, importlib.util as u, json, os, platform, sys
packages = {}
for name in ['numpy', 'scipy', 'torch', 'spikeinterface', 'pynwb']:
    try: packages[name] = m.version(name)
    except m.PackageNotFoundError: packages[name] = None
print(json.dumps({'python': sys.version, 'executable': sys.executable,
 'system': platform.system(), 'machine': platform.machine(), 'packages': packages,
 'thread_environment': {k: os.environ.get(k) for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},
 'source_importable': u.find_spec('gensort') is not None}, indent=2, sort_keys=True))
"""
        command = [executable, "-c", code]
    return subprocess.run(command, cwd=ROOT, env=env, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
