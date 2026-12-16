"""Serve janus-refit/v1 JSON-RPC over newline-delimited UTF-8 streams."""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import socket
import sys
import traceback
from typing import BinaryIO

from . import bundle


_REQUIRED = {"segment_id", "t_start", "t_stop"}
_PARAMS = _REQUIRED | {"pinned_events", "forbidden_event_ids", "rescue_hints", "active_unit_idxs",
                       "current_events", "min_next_event_id", "component_id"}


def _refit(opened: bundle._Bundle, params: object) -> dict:
    if not isinstance(params, dict) or not _REQUIRED <= params.keys() <= _PARAMS:
        raise ValueError("expected segment_id, t_start, t_stop and only public refit options")
    if "current_events" in params and not isinstance(params["current_events"], list):
        raise ValueError("expected current_events list")
    if "min_next_event_id" in params and params["min_next_event_id"] is None:
        raise ValueError("expected integer min_next_event_id")
    from .inference.local_refit import refit_window

    # The numerical API validates ticks, IDs, event constraints and segment bounds.
    active = params.pop("active_unit_idxs", None)
    return vars(refit_window(opened, active_unit_ids=active, **params))


def _dispatch(opened: bundle._Bundle, method: str, params: object) -> dict:
    if method == "janus.refit_window":
        try:
            return {"result": _refit(opened, params)}
        except (ValueError, OverflowError) as exc:
            return {"error": {"code": -32602, "message": str(exc)}}
    if method not in ("janus.health", "janus.shutdown"):
        return {"error": {"code": -32601, "message": "Method not found"}}
    if params is not None and params != {}:
        return {"error": {"code": -32602, "message": "Expected empty params"}}
    if method == "janus.shutdown":
        return {"result": {"ok": True}}
    return {"result": {"protocol": "janus-refit/v1", "bundle_schema": bundle._SCHEMA,
                       "single_thread_deterministic": True}}


def _encode(request_id, **body) -> bytes:
    return (json.dumps({"jsonrpc": "2.0", "id": request_id, **body}, allow_nan=False,
                       separators=(",", ":")) + "\n").encode("utf-8")


def _reply(opened: bundle._Bundle, line: bytes) -> tuple[bytes | None, bool]:
    try:
        if not line.endswith(b"\n"):
            raise ValueError("unterminated request")
        request = bundle._decode(line.decode("utf-8"))
    except (ValueError, RecursionError):
        return _encode(None, error={"code": -32700, "message": "Parse error"}), False
    if (not isinstance(request, dict) or request.get("jsonrpc") != "2.0"
            or not isinstance(request.get("method"), str)
            or type(request.get("id")) not in (str, int, float, type(None))):
        return _encode(None, error={"code": -32600, "message": "Invalid Request"}), False

    request_id = request.get("id")
    method = request["method"]
    try:
        body = _dispatch(opened, method, request.get("params"))
        shutdown = method == "janus.shutdown" and "result" in body
        # Notifications omit id; an explicit null id still gets a reply.
        return (_encode(request_id, **body) if "id" in request else None), shutdown
    except Exception:
        # Keep serving after a solver or result-encoding failure.
        traceback.print_exc(file=sys.stderr)
        if "id" not in request:
            return None, False
        return _encode(request_id, error={"code": -32603, "message": "Internal error"}), False


def _session(opened: bundle._Bundle, reader: BinaryIO, writer: BinaryIO) -> bool:
    for line in reader:
        reply, shutdown = _reply(opened, line)
        if reply is not None:
            writer.write(reply)
            writer.flush()
        if shutdown:
            return True
    return False


def _serve_socket(opened: bundle._Bundle, path: Path) -> None:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        listener.bind(str(path))
        try:
            listener.listen()
            while True:
                client, _ = listener.accept()
                try:
                    with client, client.makefile("rb") as reader, client.makefile("wb") as writer:
                        if _session(opened, reader, writer):
                            return
                except ConnectionError:
                    continue
        finally:
            path.unlink(missing_ok=True)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("bundle_dir", type=Path, help="Validated Janus bundle directory")
    transport = parser.add_mutually_exclusive_group()
    transport.add_argument("--stdio", action="store_true", help="Use stdin/stdout (default)")
    transport.add_argument("--socket", type=Path, metavar="PATH", help="Listen on a Unix domain socket")


def run(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    output = sys.stdout
    with redirect_stdout(sys.stderr):
        try:
            from .inference.local_refit import configure_threads

            configure_threads()
            opened = bundle._open_bundle(args.bundle_dir)
            if args.socket is None:
                _session(opened, sys.stdin.buffer, output.buffer)
            else:
                _serve_socket(opened, args.socket)
        except (ImportError, *bundle._BAD_INPUT) as exc:
            parser.exit(2, f"{parser.prog}: {exc}\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    add_arguments(parser)
    return run(parser, parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
