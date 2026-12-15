#!/usr/bin/env python3
"""Conservative AST import policy for fitting code; never imports inspected code.

Every existing protected module (including submodules) is an entry point. Follow
its local gensort dependencies and package initializers, including imports inside
functions, conditionals and TYPE_CHECKING blocks. Fixture/truth module names use
underscore-delimited tokens; evaluation, synthetic and legacy_v1 are explicit
forbidden trees. Aliases do not change import edges.

Reachable code must use ordinary imports: importing importlib/runpy, referring to
the builtin import/exec/eval facilities, or calling their resolvable aliases is
rejected even for a constant or apparently harmless target. Alias analysis is a
conservative union across scopes, not a Python interpreter. This check is not a
sandbox or a proof against arbitrary reflection, third-party import side effects,
runtime mutation, or opening label files directly. Source review and truth-free
runtime tests remain necessary.
"""
from __future__ import annotations

import argparse
import ast
from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path


PROTECTED_ROOTS = (
    "gensort.core", "gensort.priors", "gensort.io",
    "gensort.model", "gensort.objective", "gensort.inference",
)
FORBIDDEN_ROOTS = ("gensort.evaluation", "gensort.synthetic", "gensort.legacy_v1")
TRUTH_TOKENS = frozenset({"truth", "fixture", "fixtures"})
DYNAMIC_MODULES = frozenset({"importlib", "runpy"})
DYNAMIC_BUILTINS = frozenset({"__import__", "exec", "eval"})
LIMITATIONS = (
    "Static source policy only; no proof against file-based truth access.",
    "Third-party dependency internals, arbitrary runtime/reflection imports, and monkey-patching are not analyzed.",
    "Absent planned module trees are reported as absent, not checked or implemented.",
)


@dataclass(frozen=True)
class BoundaryReport:
    protected_present: tuple[str, ...]
    protected_absent: tuple[str, ...]
    reachable_modules: tuple[str, ...]
    errors: tuple[str, ...]

    def as_dict(self) -> dict:
        return {
            "status": "fail" if self.errors else "pass",
            "protected_present": self.protected_present,
            "protected_absent": self.protected_absent,
            "reachable_modules": self.reachable_modules,
            "errors": self.errors,
            "policy": "AST local transitive imports plus package initializers; no dynamic import/exec/eval facilities",
            "not_checked": LIMITATIONS,
        }


@dataclass(frozen=True)
class _Module:
    name: str
    path: Path
    package: bool
    tree: ast.Module


def _under(name: str, root: str) -> bool:
    return name == root or name.startswith(root + ".")


def _forbidden(name: str) -> bool:
    return any(_under(name, root) for root in FORBIDDEN_ROOTS) or any(
        token in TRUTH_TOKENS for part in name.split(".") for token in part.lower().split("_")
    )


def _from_base(module: _Module, node: ast.ImportFrom) -> str:
    if not node.level:
        return node.module or ""
    package = module.name if module.package else module.name.rpartition(".")[0]
    parts = package.split(".")
    if node.level > len(parts):
        raise ValueError("relative import escapes the gensort package")
    return ".".join(parts[:len(parts) - node.level + 1] + ([node.module] if node.module else []))


def _imports(module: _Module, known: set[str]) -> list[tuple[str, int, str]]:
    edges = []
    for node in ast.walk(module.tree):
        if isinstance(node, ast.Import):
            edges.extend((alias.name, node.lineno, "import") for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = _from_base(module, node)
            edges.append((base, node.lineno, "from import"))
            # A from-import can load a submodule, rather than a package attribute.
            for alias in node.names:
                candidate = base + "." + alias.name
                if alias.name != "*" and (candidate in known or _forbidden(candidate)):
                    edges.append((candidate, node.lineno, "from import submodule"))
    # Importing any child first executes every existing parent __init__.py.
    parts = module.name.split(".")
    edges.extend((".".join(parts[:i]), 1, "package initialization") for i in range(1, len(parts)))
    return edges


def _dynamic_uses(module: _Module) -> list[tuple[int, str]]:
    aliases: dict[str, set[str]] = {}

    def bind(name: str, values: set[str]) -> bool:
        before = len(aliases.get(name, set()))
        aliases.setdefault(name, set()).update(values)
        return len(aliases[name]) != before

    def lookup(base: str, key: str) -> str:
        if base in {"<namespace>", "sys.modules"}:
            return key
        if base in {"builtins.__dict__", "__builtins__.__dict__"}:
            base = base.removesuffix(".__dict__")
        return base + "." + key

    def resolve(node: ast.AST) -> set[str]:
        if isinstance(node, ast.Name):
            return aliases.get(node.id, {node.id})
        if isinstance(node, ast.Attribute):
            return {base + "." + node.attr for base in resolve(node.value)}
        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
            return {lookup(base, node.slice.value) for base in resolve(node.value)}
        if isinstance(node, ast.Call):
            functions = resolve(node.func)
            if functions & {"globals", "locals", "builtins.globals", "builtins.locals"}:
                return {"<namespace>"}
            if functions & {"vars", "builtins.vars"}:
                return {base + ".__dict__" for base in resolve(node.args[0])} if node.args else {"<namespace>"}
            if isinstance(node.func, ast.Attribute) and node.func.attr in {"get", "__getitem__"} and node.args:
                key = node.args[0]
                if isinstance(key, ast.Constant) and isinstance(key.value, str):
                    return {lookup(base, key.value) for base in resolve(node.func.value)}
        if (isinstance(node, ast.Call) and resolve(node.func) & {"getattr", "builtins.getattr"}
                and len(node.args) >= 2):
            name = node.args[1]
            if isinstance(name, ast.Constant) and isinstance(name.value, str):
                return {base + "." + name.value for base in resolve(node.args[0])}
        return set()

    nodes = list(ast.walk(module.tree))
    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                bind(alias.asname or alias.name.split(".")[0], {alias.name if alias.asname else alias.name.split(".")[0]})
        elif isinstance(node, ast.ImportFrom):
            base = _from_base(module, node)
            for alias in node.names:
                bind(alias.asname or alias.name, {base + "." + alias.name})
    # Fixed point covers assignment aliases even when declared after a function.
    assignments = [node for node in nodes if isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr))]
    for _ in range(len(assignments) + 1):
        changed = False
        for node in assignments:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name) and node.value is not None:
                    changed = bind(target.id, resolve(node.value)) or changed
        if not changed:
            break

    def dangerous(name: str) -> bool:
        return (name in DYNAMIC_BUILTINS or name == "__builtins__"
                or name.split(".")[0] in DYNAMIC_MODULES
                or name in {prefix + "." + item for prefix in ("builtins", "__builtins__") for item in DYNAMIC_BUILTINS})

    issues: set[tuple[int, str]] = set()
    for node in nodes:
        imported = []
        if isinstance(node, ast.Import):
            imported = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = _from_base(module, node)
            imported = [base] + [base + "." + alias.name for alias in node.names]
            if base == "builtins" and any(alias.name == "*" for alias in node.names):
                issues.add((node.lineno, "wildcard import of builtin execution facilities"))
        for name in imported:
            if dangerous(name):
                issues.add((node.lineno, f"dynamic import/execution facility {name!r}"))
        if isinstance(node, (ast.Name, ast.Attribute, ast.Subscript)) and isinstance(node.ctx, ast.Load):
            for name in resolve(node):
                if dangerous(name):
                    issues.add((node.lineno, f"dynamic import/exec/eval reference {name!r}"))
        if isinstance(node, ast.Call):
            for name in resolve(node):
                if dangerous(name):
                    issues.add((node.lineno, f"dynamic import/exec/eval facility lookup {name!r}"))
            for name in resolve(node.func):
                if dangerous(name):
                    target = ""
                    if node.args and isinstance(node.args[0], ast.Constant):
                        target = f" with constant argument {node.args[0].value!r}"
                    issues.add((node.lineno, f"dynamic import/exec/eval call {name!r}{target}"))
    return sorted(issues)


def check_import_boundaries(source_root: str | Path) -> BoundaryReport:
    """Inspect source_root/gensort without executing any inspected module."""
    source_root = Path(source_root)
    modules: dict[str, _Module] = {}
    discovered: set[str] = set()
    errors: list[str] = []
    for path in sorted((source_root / "gensort").rglob("*.py")):
        parts = path.relative_to(source_root).with_suffix("").parts
        package = parts[-1] == "__init__"
        name = ".".join(parts[:-1] if package else parts)
        discovered.add(name)
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            if name in modules:
                errors.append(f"{path}: ambiguous module/package name {name}; remove the duplicate")
            modules[name] = _Module(name, path, package, tree)
        except (OSError, SyntaxError) as exc:
            errors.append(f"{path}: cannot inspect Python source: {exc}")
    known = set(modules)
    # Namespace packages have no source to execute, but still link their children.
    for name in modules:
        parts = name.split(".")
        known.update(".".join(parts[:i]) for i in range(1, len(parts)))
    present = tuple(root for root in PROTECTED_ROOTS if any(_under(name, root) for name in discovered))
    absent = tuple(root for root in PROTECTED_ROOTS if root not in present)
    entries = sorted(name for name in modules if any(_under(name, root) for root in PROTECTED_ROOTS))
    if not entries:
        errors.append(f"{source_root}: no protected Python modules found; check the source path")
    queue = deque((name, (name,)) for name in entries)
    reached: set[str] = set()
    while queue:
        name, chain = queue.popleft()
        if name in reached:
            continue
        reached.add(name)
        module = modules.get(name)
        if module is None:
            continue  # An existing namespace package has no initializer.
        location = str(module.path.relative_to(source_root))
        context = " -> ".join(chain)
        if _forbidden(name):
            errors.append(f"{location}:1: [{context}] forbidden fixture/truth module inside protected tree")
        try:
            for line, reason in _dynamic_uses(module):
                errors.append(f"{location}:{line}: [{context}] {reason}; use an ordinary audited import")
            for target, line, reason in _imports(module, known):
                path = " -> ".join(chain + (target,))
                if _forbidden(target):
                    errors.append(f"{location}:{line}: [{path}] forbidden dependency ({reason}); keep truth/evaluation/legacy ingress outside fitting")
                elif _under(target, "gensort"):
                    if target not in known:
                        errors.append(f"{location}:{line}: [{path}] unresolved local import; its boundary cannot be verified")
                    else:
                        queue.append((target, chain + (target,)))
        except ValueError as exc:
            errors.append(f"{location}: [{context}] {exc}")
    return BoundaryReport(present, absent, tuple(sorted(reached)), tuple(sorted(set(errors))))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=Path(__file__).resolve().parents[1] / "src")
    report = check_import_boundaries(parser.parse_args().source_root)
    print(json.dumps(report.as_dict(), indent=2, sort_keys=True))
    return int(bool(report.errors))


if __name__ == "__main__":
    raise SystemExit(main())
