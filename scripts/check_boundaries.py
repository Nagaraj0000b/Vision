"""AST boundary, file-size, and multi-tenant user_id checker for Vision."""

from __future__ import annotations

import argparse
import ast
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

MAX_FILE_LINES = 250
_STDLIB_MODULES: frozenset[str] = sys.stdlib_module_names - {"sqlite3"}
_STORAGE_LIFECYCLE_METHODS: frozenset[str] = frozenset({"initialize", "close", "claim_due_jobs"})
_STORAGE_USER_DTO_METHODS: dict[str, str] = {"enqueue": "job"}


@dataclass(frozen=True)
class BoundaryViolation:
    """Single architecture or security boundary violation discovered by AST analysis."""

    rule: str
    path: str
    line: int
    message: str

    def format(self) -> str:
        """Format violation as ``path:line [rule] message``."""
        return f"{self.path}:{self.line} [{self.rule}] {self.message}"


def _extract_imports(tree: ast.Module, rel_path: str) -> list[tuple[int, str]]:
    """Return ``(lineno, module_name)`` pairs for all absolute and relative imports."""
    pkg_parts = Path(rel_path).parts[:-1]
    imports: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module is not None:
                imports.append((node.lineno, node.module))
            elif node.level > 0:
                up = node.level - 1
                base = pkg_parts[:-up] if up > 0 and up <= len(pkg_parts) else pkg_parts
                prefix = ".".join(base)
                if node.module is not None:
                    resolved = f"{prefix}.{node.module}" if prefix else node.module
                    imports.append((node.lineno, resolved))
                else:
                    for alias in node.names:
                        resolved = f"{prefix}.{alias.name}" if prefix else alias.name
                        imports.append((node.lineno, resolved))
    return imports


def _check_layer_imports(
    layer: str,
    rel_path: str,
    tree: ast.Module,
) -> list[BoundaryViolation]:
    """Validate imports inside ``src/<layer>/`` against Hexagonal/SOLID dependency laws."""
    violations: list[BoundaryViolation] = []
    for lineno, module in _extract_imports(tree, rel_path):
        top_level = module.split(".")[0]
        if layer == "domain":
            allowed_internal = module == "src.domain" or module.startswith("src.domain.")
            allowed_external = top_level in _STDLIB_MODULES or top_level == "pydantic"
            if not (allowed_internal or allowed_external):
                violations.append(
                    BoundaryViolation(
                        rule="layer-import",
                        path=rel_path,
                        line=lineno,
                        message=(
                            f"src/domain/ must not import '{module}' "
                            "(only stdlib, pydantic, and src.domain are allowed)"
                        ),
                    )
                )
        elif layer == "interfaces":
            allowed_internal = (
                module in {"src.domain", "src.interfaces"}
                or module.startswith("src.domain.")
                or module.startswith("src.interfaces.")
            )
            allowed_external = top_level in _STDLIB_MODULES
            if not (allowed_internal or allowed_external):
                violations.append(
                    BoundaryViolation(
                        rule="layer-import",
                        path=rel_path,
                        line=lineno,
                        message=(
                            f"src/interfaces/ must not import '{module}' "
                            "(only stdlib, src.domain, and src.interfaces are allowed)"
                        ),
                    )
                )
        elif layer == "core":
            allowed_internal = (
                module in {"src.domain", "src.interfaces", "src.core"}
                or module.startswith("src.domain.")
                or module.startswith("src.interfaces.")
                or module.startswith("src.core.")
            )
            allowed_external = top_level in _STDLIB_MODULES
            if not (allowed_internal or allowed_external):
                violations.append(
                    BoundaryViolation(
                        rule="layer-import",
                        path=rel_path,
                        line=lineno,
                        message=(
                            f"src/core/ must not import '{module}' "
                            "(only stdlib, src.domain, src.interfaces, and src.core are allowed)"
                        ),
                    )
                )
        elif layer == "adapters" and (
            module == "src.bootstrap" or module.startswith("src.bootstrap.")
        ):
            violations.append(
                BoundaryViolation(
                    rule="layer-import",
                    path=rel_path,
                    line=lineno,
                    message=f"src/adapters/ must not import upward from '{module}'",
                )
            )
    return violations


def _check_storage_user_id_isolation(
    rel_path: str,
    tree: ast.Module,
) -> list[BoundaryViolation]:
    """Ensure every public method on a ``*Store`` class enforces ``user_id`` scoping."""
    violations: list[BoundaryViolation] = []
    for node in tree.body:
        if not isinstance(node, ast.ClassDef) or not node.name.endswith("Store"):
            continue
        for item in node.body:
            if not isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if item.name.startswith("_") or item.name in _STORAGE_LIFECYCLE_METHODS:
                continue
            arg_names = {arg.arg for arg in item.args.args} | {
                arg.arg for arg in item.args.kwonlyargs
            }
            dto_arg = _STORAGE_USER_DTO_METHODS.get(item.name)
            if "user_id" in arg_names or (dto_arg is not None and dto_arg in arg_names):
                continue
            violations.append(
                BoundaryViolation(
                    rule="user-id-isolation",
                    path=rel_path,
                    line=item.lineno,
                    message=(
                        f"Public storage method '{node.name}.{item.name}()' "
                        "must require 'user_id' parameter for multi-tenant isolation"
                    ),
                )
            )
    return violations


def check_project_boundaries(
    root: Path,
    max_lines: int = MAX_FILE_LINES,
) -> tuple[BoundaryViolation, ...]:
    """Scan ``src/`` and ``scripts/`` under ``root`` and return all boundary violations."""
    violations: list[BoundaryViolation] = []
    src_dir = root / "src"
    scripts_dir = root / "scripts"

    py_files: list[Path] = []
    if src_dir.is_dir():
        py_files.extend(sorted(src_dir.rglob("*.py")))
    if scripts_dir.is_dir():
        py_files.extend(sorted(scripts_dir.rglob("*.py")))

    for file_path in py_files:
        rel_path = file_path.relative_to(root).as_posix()
        source = file_path.read_text(encoding="utf-8")
        line_count = len(source.splitlines())
        if line_count > max_lines:
            violations.append(
                BoundaryViolation(
                    rule="max-lines",
                    path=rel_path,
                    line=line_count,
                    message=f"File has {line_count} lines (exceeds {max_lines}-line limit)",
                )
            )

        tree = ast.parse(source, filename=rel_path)
        parts = Path(rel_path).parts
        if len(parts) >= 2 and parts[0] == "src":
            layer = parts[1]
            violations.extend(_check_layer_imports(layer, rel_path, tree))
            if layer == "interfaces" or (
                layer == "adapters" and len(parts) >= 3 and parts[2] == "storage"
            ):
                violations.extend(_check_storage_user_id_isolation(rel_path, tree))

    return tuple(violations)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``uv run python -m scripts.check_boundaries``."""
    parser = argparse.ArgumentParser(
        description="Verify Vision SOLID boundaries, 250-line file cap, and user_id isolation."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("."),
        help="Project root directory containing src/ (default: current directory)",
    )
    parser.add_argument(
        "--max-lines",
        type=int,
        default=MAX_FILE_LINES,
        help=f"Maximum lines allowed per Python file (default: {MAX_FILE_LINES})",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    violations = check_project_boundaries(args.root.resolve(), max_lines=args.max_lines)
    if not violations:
        print("PASS: 0 SOLID boundary, file-length, or user_id isolation violations found.")
        return 0

    for violation in violations:
        print(f"FAIL: {violation.format()}")
    print(f"Found {len(violations)} violation(s).")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
