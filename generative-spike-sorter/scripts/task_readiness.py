#!/usr/bin/env python3
"""Validate dependency and review metadata, not human identity or scientific merit.

An operator-authorized transition is distinct from a manual scientific review.
This command never creates decisions or changes task state.
"""
from __future__ import annotations

import argparse
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
_SHA = re.compile(r"^[0-9a-f]{64}$")
_TASK_STATES = {"todo", "in_progress", "blocked", "done"}
_GATE_STATES = {"not_ready", "pending_review", "approved", "changes_requested"}


def _nonempty(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def validate_review_contract(backlog: dict, state: dict, reviews: dict) -> None:
    """Reject contradictory gate records and progress beyond an unapproved gate."""
    tasks = {item["id"]: item for item in backlog["tasks"]}
    if len(tasks) != len(backlog["tasks"]):
        raise ValueError("Duplicate task IDs")
    task_states = state["tasks"]
    gates = reviews["gates"]
    if reviews.get("schema_version") != 1 or set(gates) != {"A", "B"}:
        raise ValueError("Review contract must contain schema-v1 gates A and B")
    if set(task_states) != set(tasks):
        raise ValueError("Backlog/state task sets differ")
    for task_id, task in tasks.items():
        if not re.fullmatch(r"P[0-7]-[0-9]{2}", task_id) or task.get("phase") != task_id.split("-")[0]:
            raise ValueError(f"{task_id}: invalid phase or task ID")
        expected = [] if int(task["phase"][1:]) < 2 else (["A"] if task["phase"] == "P2" else ["A", "B"])
        if task.get("required_gates") != expected:
            raise ValueError(f"{task_id}: required_gates must be {expected}")
        if task_states[task_id]["status"] not in _TASK_STATES:
            raise ValueError(f"{task_id}: invalid task status")
        if any(dependency not in tasks for dependency in task["depends_on"]):
            raise ValueError(f"{task_id}: unknown dependency")
    active: set[str] = set()
    checked: set[str] = set()

    def visit(task_id: str) -> None:
        if task_id in active:
            raise ValueError(f"Dependency cycle at {task_id}")
        if task_id in checked:
            return
        active.add(task_id)
        for dependency in tasks[task_id]["depends_on"]:
            visit(dependency)
        active.remove(task_id)
        checked.add(task_id)

    for task_id in tasks:
        visit(task_id)
    data = gates["A"].get("data_requirement", {})
    if (data.get("mode") != "local_neuralynx_ncs" or data.get("minimum_acquired_duration_seconds") != 10
            or data.get("required_tetrode_channels") != 4 or data.get("public_nwb_fallback") is not False):
        raise ValueError("Gate A: default local NCS input policy is missing or changed; record an explicit user-approved policy revision")
    if data.get("availability") not in {"not_provided", "provided", "unavailable"}:
        raise ValueError("Gate A: invalid data availability status")
    if gates["A"]["status"] in {"pending_review", "approved"}:
        if data["availability"] != "provided" or not _nonempty(data.get("recording_manifest")):
            raise ValueError("Gate A: a validated local NCS recording manifest is required before review")
    for gate_id, gate in gates.items():
        if gate["status"] not in _GATE_STATES:
            raise ValueError(f"Gate {gate_id}: invalid status")
        required = gate["required_completed_tasks"]
        expected_required = ["P1-02", "P1-03"] if gate_id == "A" else ["P2-03"]
        if required != expected_required or any(item not in tasks for item in required):
            raise ValueError(f"Gate {gate_id}: required review milestones changed")
        if gate["status"] in {"pending_review", "approved"}:
            if any(task_states[item]["status"] != "done" for item in required):
                raise ValueError(f"Gate {gate_id}: review milestones are incomplete")
        if gate["status"] == "approved":
            delegated = gate.get("review_kind") == "operator_authorized"
            if gate.get("decision") != "approved" or (gate.get("review_kind") != "human" and not delegated):
                raise ValueError(f"Gate {gate_id}: explicit authorization is required")
            if delegated and (state.get("gate_policy") != "AUTO_ADVANCE_ON_PASS"
                              or state.get("gate_decisions", {}).get(gate_id) != gate.get("authorization_reference")):
                raise ValueError(f"Gate {gate_id}: operator authorization mismatch")
            for key in ("reviewer", "decided_at", "authorization_reference"):
                if not _nonempty(gate.get(key)):
                    raise ValueError(f"Gate {gate_id}: missing {key}")
            try:
                instant = datetime.fromisoformat(gate["decided_at"].replace("Z", "+00:00"))
                if instant.utcoffset() is None:
                    raise ValueError("timezone missing")
            except ValueError as exc:
                raise ValueError(f"Gate {gate_id}: invalid approval timestamp") from exc
            if not isinstance(gate.get("evidence_source_sha256"), str) or not _SHA.fullmatch(gate["evidence_source_sha256"]):
                raise ValueError(f"Gate {gate_id}: missing reviewed source hash")
            evidence = gate.get("evidence")
            if not isinstance(evidence, list) or not evidence:
                raise ValueError(f"Gate {gate_id}: missing evidence packet")
            for artifact in evidence:
                if not isinstance(artifact, dict) or not _nonempty(artifact.get("path")) or not isinstance(artifact.get("sha256"), str) or not _SHA.fullmatch(artifact["sha256"]):
                    raise ValueError(f"Gate {gate_id}: evidence requires path and SHA-256")
                if delegated:
                    path = (ROOT / artifact["path"]).resolve()
                    if (not path.is_relative_to(ROOT / "verification") or not path.is_file()
                            or sha256(path.read_bytes()).hexdigest() != artifact["sha256"]):
                        raise ValueError(f"Gate {gate_id}: missing or changed evidence")
            if delegated and gate_id == "A" and data["recording_manifest"] not in [e["path"] for e in evidence]:
                raise ValueError("Gate A: unverified NCS manifest")
        elif gate.get("decision") == "approved":
            raise ValueError(f"Gate {gate_id}: approval decision/status disagree")
    if gates["B"]["status"] == "approved" and gates["A"]["status"] != "approved":
        raise ValueError("Gate B cannot be approved before Gate A")
    for task_id, task in tasks.items():
        if task_states[task_id]["status"] in {"in_progress", "done"}:
            pending = [g for g in task["required_gates"] if gates[g]["status"] != "approved"]
            unfinished = [d for d in task["depends_on"] if task_states[d]["status"] != "done"]
            if pending or unfinished:
                raise ValueError(f"{task_id}: progress is outside approved dependencies/gates: {unfinished + pending}")


def blocking_reasons(task_id: str, backlog: dict, state: dict, reviews: dict) -> list[str]:
    tasks = {item["id"]: item for item in backlog["tasks"]}
    if task_id not in tasks:
        return [f"Unknown task: {task_id}"]
    task = tasks[task_id]
    reasons = [f"Dependency {d} is {state['tasks'][d]['status']}" for d in task["depends_on"] if state["tasks"][d]["status"] != "done"]
    reasons += [f"Human Gate {g} is {reviews['gates'][g]['status']}" for g in task["required_gates"] if reviews["gates"][g]["status"] != "approved"]
    if state["tasks"][task_id]["status"] == "done":
        reasons.append("Task is already done")
    if state["tasks"][task_id]["status"] == "blocked":
        reasons.append("Task has an explicit blocker; resolve and update its state first")
    return reasons


def ready_tasks(backlog: dict, state: dict, reviews: dict) -> list[str]:
    validate_review_contract(backlog, state, reviews)
    return [task["id"] for task in backlog["tasks"] if state["tasks"][task["id"]]["status"] == "todo" and not blocking_reasons(task["id"], backlog, state, reviews)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", metavar="TASK_ID", help="Exit nonzero when this task cannot start/continue")
    args = parser.parse_args()
    try:
        backlog = json.loads((ROOT / "planning/backlog.json").read_text())
        state = json.loads((ROOT / "planning/state.json").read_text())
        reviews = json.loads((ROOT / "planning/review_gates.json").read_text())
        validate_review_contract(backlog, state, reviews)
        if args.check:
            reasons = blocking_reasons(args.check, backlog, state, reviews)
            print(json.dumps({"task": args.check, "allowed": not reasons, "blockers": reasons}, indent=2))
            return int(bool(reasons))
        print(json.dumps({"ready_tasks": ready_tasks(backlog, state, reviews), "gates": {g: v["status"] for g, v in reviews["gates"].items()}, "gate_a_data": reviews["gates"]["A"]["data_requirement"], "scope": "metadata and execution-order guard, not scientific validation"}, indent=2))
        return 0
    except (OSError, KeyError, TypeError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
