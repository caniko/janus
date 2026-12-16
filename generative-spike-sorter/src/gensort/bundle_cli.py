"""Export, validate or replay a janus-bundle/v1 directory. Results go to stdout as JSON."""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from importlib import import_module
import json
from pathlib import Path
import sys


def _source(spec: str):
    module, _, name = spec.partition(":")
    if not name.isidentifier() or not all(part.isidentifier() for part in module.split(".")):
        raise ValueError("expected --factory module:callable")
    # Keep factory progress messages separate from the JSON result.
    with redirect_stdout(sys.stderr):
        factory = getattr(import_module(module), name)
        if not callable(factory):
            raise TypeError(f"{spec} is not callable")
        pair = factory()
    if not isinstance(pair, tuple) or len(pair) != 2:
        raise ValueError(f"{spec} must return (fit, blocks) or (fits, blocks)")
    return pair


def _write_report(curated) -> None:
    # Stream active rows: a recording can have millions of assignments.
    encoder = json.JSONEncoder(allow_nan=False, separators=(",", ":"))
    out = sys.stdout
    out.write('{"assignments":[')
    for row, (i, unit) in enumerate(curated.unit_assignments.items()):
        if row:
            out.write(",")
        out.write(encoder.encode(dict(event_id=i, source_event_id=curated.event_ids[i],
                                      segment_id=curated.segment_ids[i], unit_idx=unit,
                                      template_version_idx=curated.template_assignments[i])))
    out.write("]")
    for field in ("unit_ids", "template_keys", "labels", "notes", "deferred_physical", "refit_receipts"):
        out.write(f',"{field}":')
        json.dump(getattr(curated, field), out, allow_nan=False, separators=(",", ":"))
    out.write("}\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="gensort-bundle", description=__doc__,
        epilog="Example from the sorter checkout: PYTHONPATH=. gensort-bundle export bundle "
               "--factory scripts.generate_sorrel_fixture:make_fixture")
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export", allow_abbrev=False, help="Write a new bundle from native data")
    export.add_argument("--metadata", type=Path, metavar="JSON",
                        help="JSON object with optional channel_positions_um (in block channel order), "
                             "event_flags and additional bundle metadata")
    validate = commands.add_parser("validate", help="Check the bundle and print its manifest")
    replay = commands.add_parser(
        "import", allow_abbrev=False,
        help="Replay against the original native fit without modifying the bundle",
        description="Replay edits and recorded refit patches. Print assignments, unit and template identities, "
                    "labels, notes, deferred physical requests and generated refit receipts.")
    for command in (export, validate, replay):
        command.add_argument("bundle", type=Path, help="Bundle directory")
    for command in (export, replay):
        command.add_argument(
            "--factory", required=True, metavar="MODULE:CALLABLE",
            help="Execute a trusted zero-argument Python factory on your import path returning "
                 "(fit, blocks) or (fits, blocks): a Ring or tuple of Rings and corresponding Block(s). "
                 "Use the original native data for import. Never use a factory supplied by a bundle.")
    replay.add_argument("--journal", type=Path, help="Replay this file instead of the bundle's curation_journal.jsonl")
    replay.add_argument("--allow-deferred-physical", action="store_true",
                        help="Run local refits for unpatched physical requests and report ApplyRefitPatch receipts")
    args = parser.parse_args(argv)

    from .bundle import _decode, export_bundle, import_curation, validate_bundle

    try:
        if args.command == "export":
            metadata = _decode(args.metadata.read_bytes()) if args.metadata else {}
            if not isinstance(metadata, dict):
                raise ValueError("--metadata must contain a JSON object")
            fit, blocks = _source(args.factory)
            output = export_bundle(fit, blocks, args.bundle, metadata=metadata)
            result = {"output": str(output.resolve())}
        elif args.command == "validate":
            result = validate_bundle(args.bundle)
        else:
            fit, blocks = _source(args.factory)
            curated = import_curation(fit, args.bundle, journal_path=args.journal,
                                      allow_deferred_physical=args.allow_deferred_physical, blocks=blocks)
            _write_report(curated)
            return 0
        json.dump(result, sys.stdout, allow_nan=False, sort_keys=True)
        print()
    except (ImportError, AttributeError, OSError, TypeError, ValueError, KeyError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
