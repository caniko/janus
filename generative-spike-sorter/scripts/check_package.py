#!/usr/bin/env python3
"""Check handoff integrity and task dependency consistency without network access."""
from __future__ import annotations

import ast
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re

if __package__:
    from .check_import_boundaries import check_import_boundaries
    from .task_readiness import ready_tasks, validate_review_contract
else:
    from check_import_boundaries import check_import_boundaries
    from task_readiness import ready_tasks, validate_review_contract


ROOT = Path(__file__).resolve().parents[1]
JSON_METADATA_DIRECTORIES = ("docs", "configs", "planning", "schemas", "verification")


def verify_delivery_manifest(root: Path) -> dict:
    """Verify listed payload files only when explicitly requested.

    A manifest is a delivery snapshot, not a development lock or an authenticity
    signature. Unlisted local files are outside this check's scope.
    """
    errors: list[str] = []
    checked = 0
    try:
        manifest = json.loads((root / "MANIFEST.json").read_text(encoding="utf-8"))
        if manifest.get("hash_algorithm") != "SHA-256" or manifest.get("manifest_self_excluded") is not True:
            raise ValueError("Expected SHA-256 manifest with manifest_self_excluded=true")
        entries = manifest.get("files")
        if not isinstance(entries, list) or not entries:
            raise ValueError("Manifest files must be a nonempty array")
        seen: set[str] = set()
        root = root.resolve()
        for entry in entries:
            if not isinstance(entry, dict):
                errors.append("Manifest file entry is not an object")
                continue
            name, size, expected = entry.get("path"), entry.get("bytes"), entry.get("sha256")
            if not isinstance(name, str) or not name:
                errors.append("Manifest entry is missing its path")
                continue
            relative = PurePosixPath(name)
            if (relative.is_absolute() or relative.as_posix() != name
                    or any(part in {".", ".."} for part in relative.parts)
                    or "\\" in name or ":" in name or name == "MANIFEST.json"):
                errors.append(f"Invalid delivery path: {name!r}")
                continue
            if name in seen:
                errors.append(f"Duplicate delivery path: {name}")
                continue
            seen.add(name)
            if type(size) is not int or size < 0 or not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
                errors.append(f"Invalid size/hash metadata: {name}")
                continue
            path = root.joinpath(*relative.parts)
            chain = [root.joinpath(*relative.parts[:i]) for i in range(1, len(relative.parts) + 1)]
            if any(part.is_symlink() for part in chain) or not path.resolve().is_relative_to(root):
                errors.append(f"Delivery path is a symlink or escapes the project: {name}")
                continue
            if not path.is_file():
                errors.append(f"Missing delivery file: {name}")
                continue
            digest = hashlib.sha256()
            observed_size = 0
            try:
                with path.open("rb") as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        observed_size += len(block)
                        digest.update(block)
            except OSError as exc:
                errors.append(f"Cannot read delivery file {name}: {exc}")
                continue
            checked += 1
            if observed_size != size or digest.hexdigest() != expected:
                errors.append(f"Delivery manifest mismatch: {name}")
    except (OSError, TypeError, ValueError, AttributeError) as exc:
        errors.append(f"Invalid delivery manifest: {exc}")
    return {"status": "fail" if errors else "pass", "checked_files": checked,
            "scope": "Listed delivery files only; unlisted files and authenticity are not checked",
            "errors": errors}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-delivery-manifest", action="store_true",
                        help="Compare listed delivery file sizes/hashes; omit during normal development")
    args = parser.parse_args()
    failures: list[str] = []
    delivery = {"status": "not_requested", "scope": "Delivery snapshot hashes are opt-in during development"}
    if args.verify_delivery_manifest:
        delivery = verify_delivery_manifest(ROOT)
        failures.extend(delivery["errors"])
    import_boundaries = check_import_boundaries(ROOT / "src")
    failures.extend(import_boundaries.errors)
    # Reader tests deliberately include malformed files; real lab/cache payloads
    # are not package metadata. Their own adapters/fixtures validate those inputs.
    json_files = sorted(set(ROOT.glob("*.json")) | {
        path for directory in JSON_METADATA_DIRECTORIES
        for path in (ROOT / directory).rglob("*.json") if path.is_file()
    })
    for path in json_files:
        try:
            json.loads(path.read_text(encoding="utf-8"), parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
        except (ValueError, OSError) as exc:
            failures.append(f"{path.relative_to(ROOT)}: invalid JSON: {exc}")
    for path in sorted((ROOT / "src").rglob("*.py")) + sorted((ROOT / "scripts").glob("*.py")):
        try:
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except (SyntaxError, OSError) as exc:
            failures.append(f"{path.relative_to(ROOT)}: {exc}")
    required = ["README.md", "AGENTS.md", "IMPLEMENTATION_STATUS.md", "prompts/START_HERE.md",
                "planning/backlog.json", "planning/state.json", "planning/review_gates.json",
                "scripts/task_readiness.py", "scripts/verify_native_initializer.py", "t3.json", "verification/REPORT.md",
                "schemas/production_event.schema.json", "schemas/production_unit.schema.json",
                "configs/production_event.example.json", "configs/production_unit.example.json",
                "tests/fixtures/README.md", "constraints-research.txt"]
    required += [f"docs/{name}" for name in [
        "00_product_scope.md", "01_scientific_basis.md", "02_mathematical_model.md", "03_architecture.md",
        "04_inference_algorithm.md", "05_data_contracts_and_integrations.md", "06_validation_and_benchmarks.md",
        "07_amortization_and_training.md", "08_implementation_roadmap.md", "09_t3code_execution.md",
        "10_reproducibility_and_operations.md", "11_configuration_and_results.md", "12_decisions_and_risks.md",
        "13_review_amendments.md", "14_environment_and_launch.md"]]
    failures += [f"Missing required file: {name}" for name in required if not (ROOT / name).is_file()]
    try:
        backlog = json.loads((ROOT / "planning/backlog.json").read_text())
        tasks = backlog["tasks"]
        by_id = {task["id"]: task for task in tasks}
        if len(by_id) != len(tasks):
            failures.append("Duplicate task IDs")
        visiting, visited = set(), set()

        def visit(task_id: str) -> None:
            if task_id in visiting:
                raise ValueError(f"Dependency cycle at {task_id}")
            if task_id in visited:
                return
            if task_id not in by_id:
                raise ValueError(f"Unknown dependency {task_id}")
            visiting.add(task_id)
            task = by_id[task_id]
            if not task["acceptance"] or not task["deliverables"]:
                raise ValueError(f"Task lacks reviewable output: {task_id}")
            for dependency in task["depends_on"]:
                visit(dependency)
            visiting.remove(task_id)
            visited.add(task_id)

        for task_id in by_id:
            visit(task_id)
        state = json.loads((ROOT / "planning/state.json").read_text())
        for task_id, entry in state["tasks"].items():
            if task_id not in by_id or entry["status"] not in {"todo", "in_progress", "blocked", "done"}:
                failures.append(f"Invalid state task: {task_id}")
        if set(by_id) != set(state["tasks"]):
            failures.append("Backlog/state task sets differ")
        reviews = json.loads((ROOT / "planning/review_gates.json").read_text())
        validate_review_contract(backlog, state, reviews)
        task_readiness = {"ready_tasks": ready_tasks(backlog, state, reviews),
                          "gates": {key: value["status"] for key, value in reviews["gates"].items()},
                          "scope": "review metadata and execution order; actual human review is not authenticated"}
        t3 = json.loads((ROOT / "t3.json").read_text())
        allowed = {"name", "command", "icon", "runOnWorktreeCreate", "async", "stopOnSettle", "runOnSettle", "previewUrl", "autoOpenPreview"}
        for action in t3["scripts"]:
            if set(action) - allowed or not action.get("name") or not action.get("command"):
                failures.append("T3 action uses undocumented/empty fields")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        failures.append(f"Contract check failed: {exc}")
    if failures:
        print("\n".join(failures))
        return 1
    checks = ["required artifacts", "JSON syntax", "Python syntax", "acyclic dependency graph",
              "state/backlog agreement", "documented T3 action fields", "AST transitive import boundaries",
              "scientific review gate contract"]
    not_checked = ["live T3 integration", "full remote JSON Schema", "future unimplemented capabilities"]
    if args.verify_delivery_manifest:
        checks.append("opt-in delivery manifest sizes and SHA-256 hashes")
    else:
        not_checked.append("delivery snapshot hashes; use --verify-delivery-manifest on an untouched delivery")
    print(json.dumps({"status": "pass", "json_files": len(json_files), "backlog_tasks": len(tasks),
                      "json_validation_scope": ["root *.json"] + [f"{name}/**/*.json" for name in JSON_METADATA_DIRECTORIES],
                      "checks": checks,
                      "import_boundaries": import_boundaries.as_dict(),
                      "task_readiness": task_readiness,
                      "delivery_manifest": delivery,
                      "not_checked": not_checked}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
