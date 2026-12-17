#!/usr/bin/env python3
"""Provision hash-verified local comparator packages and Kilosort4 wTEMP.npz."""
from __future__ import annotations

import argparse
from hashlib import sha256
import ssl
from pathlib import Path
import subprocess
import sys
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
REQUIREMENTS = ROOT / "requirements-comparators-linux-x86_64.txt"
CONSTRAINTS = ROOT / "constraints-research.txt"
DEFAULT_TARGET = ROOT / "runs" / "comparators"
WTEMP_URL = "https://osf.io/download/6807fb5958b763aae139aa60/"
WTEMP_SHA256 = "cae1c96f8f4150be0a39627515750b70c4bc3548177cf487ae3c013f1ca6abd8"


def _fetch_wtemp(templates_dir: Path) -> Path:
    templates_dir.mkdir(parents=True, exist_ok=True)
    target = templates_dir / "wTEMP.npz"
    if target.is_file() and sha256(target.read_bytes()).hexdigest() == WTEMP_SHA256:
        return target
    ctx = None
    try:
        import certifi
        ctx = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        pass
    req = urllib.request.Request(WTEMP_URL, headers={"User-Agent": "janus-provision/1"})
    with urllib.request.urlopen(req, timeout=30, context=ctx) as response:
        data = response.read()
    digest = sha256(data).hexdigest()
    if digest != WTEMP_SHA256:
        raise ValueError(f"wTEMP.npz SHA-256 mismatch: expected {WTEMP_SHA256}, got {digest}")
    tmp = templates_dir / "wTEMP.npz.tmp"
    tmp.write_bytes(data)
    tmp.replace(target)
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, default=DEFAULT_TARGET,
                        help="Destination directory for isolated comparator stack and templates/wTEMP.npz")
    parser.add_argument("--templates-only", action="store_true",
                        help="Verify/download templates/wTEMP.npz without reinstalling packages")
    args = parser.parse_args(argv)
    target = args.target.resolve()
    venv_python = ROOT / ".venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    executable = str(venv_python) if venv_python.exists() else sys.executable
    if not args.templates_only:
        target.mkdir(parents=True, exist_ok=True)
        cmd = [
            executable, "-m", "pip", "install",
            "--no-deps", "--require-hashes", "--upgrade",
            "--build-constraint", str(CONSTRAINTS),
            "--target", str(target),
            "-r", str(REQUIREMENTS),
        ]
        subprocess.run(cmd, cwd=ROOT, check=True)
    wtemp = _fetch_wtemp(target / "templates")
    print(f"provisioned: {target} (wTEMP.npz sha256={WTEMP_SHA256} at {wtemp})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
