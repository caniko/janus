#!/usr/bin/env python3
"""Custodian only: project one immutable hc-1 DAT/XML pair to a fresh directory.

The input digest covers the mixed file. Keep the receipt on the custodian side.
No command-line or environment override of the repository freeze is permitted.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import stat
import xml.etree.ElementTree as ET

import numpy as np


STATE = Path(__file__).resolve().parents[2] / 'planning/state.json'
FRAME_BYTES = 14 * 2
CHUNK_FRAMES = 65536


def _require_approval():
    def unique(pairs):
        fields = dict(pairs)
        if len(fields) != len(pairs):
            raise ValueError('duplicate planning state field')
        return fields

    state = json.loads(STATE.read_bytes(), object_pairs_hook=unique)
    status = state['pre_seal_v6']['status']
    if status != 'UNFROZEN':
        raise PermissionError(f'Sealed v6: {status}; staging not approved')


def _checked_path(path: Path) -> Path:
    path = path.absolute()
    for part in path.parts:
        name = part.casefold()
        if name.split('.', 1)[0] == 'units' or any(ext in name for ext in ('.res', '.clu', '.spk', '.fet')):
            raise ValueError('forbidden sidecar or units path')
    if path.resolve() != path:
        raise ValueError('use direct paths without symlinks or traversal')
    return path


def _one(parent, tag):
    matches = parent.findall(tag)
    if len(matches) != 1:
        raise ValueError(f'expected one {tag}')
    return matches[0]


def _number(element, kind):
    if len(element) or not element.text:
        raise ValueError(f'invalid {element.tag}')
    return kind(element.text)


def _metadata(xml: bytes) -> dict:
    root = ET.fromstring(xml)
    if root.tag != 'parameters':
        raise ValueError('expected NeuroScope parameters')
    acquisition = _one(root, 'acquisitionSystem')
    for field, expected in (('nBits', 16), ('nChannels', 14), ('samplingRate', 20000)):
        if _number(_one(acquisition, field), int) != expected:
            raise ValueError(f'expected {field}={expected}')
    volts, gain, offset = (_number(_one(acquisition, field), float)
                           for field in ('voltageRange', 'amplification', 'offset'))
    if not all(map(isfinite, (volts, gain, offset))) or volts <= 0 or gain <= 0:
        raise ValueError('invalid ADC calibration')
    scale = volts * 1e6 / (65536 * gain)
    if not isfinite(scale) or scale <= 0:
        raise ValueError('invalid ADC scale')

    groups = _one(_one(root, 'anatomicalDescription'), 'channelGroups')
    extracellular = []
    for group in groups:
        if group.tag != 'group' or any(c.tag != 'channel' for c in group):
            raise ValueError('unexpected anatomical group structure')
        channels = [_number(c, int) for c in group]
        if sorted(channels) != [12, 13]:
            extracellular.append(channels)
    if (len(groups) != len(extracellular) + 1
            or list(map(len, extracellular)) not in ([6, 6], [12])
            or sorted(c for group in extracellular for c in group) != list(range(12))):
        raise ValueError('expected extracellular 0..11 and a separate group for 12,13')
    layout = 'split_2x6' if len(extracellular) == 2 else 'ungrouped_12_requires_wiring_map'
    return dict(sampling_rate_hz=20000, voltage_range=volts, amplification=gain, offset=offset,
                uv_per_count=scale, extracellular_groups=extracellular, shank_layout_status=layout,
                xml_sha256=sha256(xml).hexdigest())


def extract(dat: Path, xml: Path, output: Path) -> dict:
    """Keep ADC order regardless of anatomical order. Never decode the final two words."""
    _require_approval()
    dat, xml, output = map(_checked_path, (dat, xml, output))
    if dat.suffix != '.dat' or xml.name != dat.with_suffix('.xml').name:
        raise ValueError('expected matching .dat and .xml names')
    for source in (dat, xml):
        if output.is_relative_to(source.parent) or source.is_relative_to(output):
            raise ValueError('output overlaps input archive')
        info = source.stat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError('expected unaliased regular input files')
    if output.exists():
        raise FileExistsError(output)
    receipt = _metadata(xml.read_bytes())
    binary = output / 'voltage.bin'
    record = output / 'staging_receipt.json'
    input_hash, output_hash = sha256(), sha256()
    with dat.open('rb') as src, ExitStack() as cleanup:
        size = os.fstat(src.fileno()).st_size
        frames, remainder = divmod(size, FRAME_BYTES)
        if not frames or remainder:
            raise ValueError('expected a positive whole number of 28-byte frames')
        output.mkdir(mode=0o700)
        cleanup.callback(output.rmdir)
        with binary.open('xb') as dst:
            cleanup.callback(binary.unlink)
            capacity = min(CHUNK_FRAMES, frames)
            buffer = memoryview(bytearray(capacity * FRAME_BYTES))
            # Only bytes [28*t, 28*t+24) are addressable as samples.
            view = np.ndarray((capacity, 12), dtype='<i2', buffer=buffer, strides=(FRAME_BYTES, 2))
            packed = np.empty(view.shape, dtype=view.dtype)
            for start in range(0, frames, capacity):
                n = min(capacity, frames - start)
                chunk = buffer[:n * FRAME_BYTES]
                if src.readinto(chunk) != len(chunk):
                    raise ValueError('input truncated during extraction')
                input_hash.update(chunk)
                voltage = packed[:n]
                voltage[:] = view[:n]
                dst.write(voltage)
                output_hash.update(voltage)
            if src.read(1):
                raise ValueError('input grew during extraction')
        _require_approval()
        receipt.update(frame_count=frames, stripped_channels=[12, 13],
                       input_sha256=input_hash.hexdigest(), output_sha256=output_hash.hexdigest())
        with record.open('x', encoding='utf-8') as out:
            cleanup.callback(record.unlink)
            json.dump(receipt, out, sort_keys=True, indent=2, allow_nan=False)
            out.write('\n')
        cleanup.pop_all()
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dat', type=Path)
    parser.add_argument('xml', type=Path)
    parser.add_argument('output', type=Path, help='new directory outside both input trees')
    args = parser.parse_args()
    try:
        extract(args.dat, args.xml, args.output)
    except (OSError, ValueError, KeyError, TypeError, ET.ParseError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
