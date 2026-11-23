"""Offline unit tests for scripts/check_boundaries.py and workspace skills."""

from pathlib import Path

import pytest

from scripts.check_boundaries import check_project_boundaries, main

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _write_py(root: Path, rel_path: str, content: str) -> None:
    target = root / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")


def test_live_repo_passes_all_boundary_checks() -> None:
    """The real Vision repository must have zero SOLID, line-cap, or user_id violations."""
    violations = check_project_boundaries(_REPO_ROOT)
    assert violations == ()


@pytest.mark.parametrize(
    "skill_name",
    [
        "solid-boundary-checker",
        "sqlite-async-patterns",
        "mcp-builder",
        "ai-security-reviewer",
    ],
)
def test_all_four_workspace_skills_exist_with_frontmatter(skill_name: str) -> None:
    """Each of the 4 workspace skills must have a valid SKILL.md with YAML frontmatter."""
    skill_path = _REPO_ROOT / ".agents" / "skills" / skill_name / "SKILL.md"
    assert skill_path.is_file(), f"Missing skill file: {skill_path}"
    text = skill_path.read_text(encoding="utf-8")
    assert text.startswith("---\n")
    assert f"name: {skill_name}" in text
    assert "description:" in text


def test_detects_vendor_sdk_in_core(tmp_path: Path) -> None:
    """src/core/ must never import vendor SDKs or sqlite3."""
    _write_py(
        tmp_path,
        "src/core/bad_service.py",
        "import aiosqlite\nimport sqlite3\nfrom aiogram import Bot\n",
    )
    violations = check_project_boundaries(tmp_path)
    rules = [(v.rule, v.path, v.line) for v in violations]
    assert ("layer-import", "src/core/bad_service.py", 1) in rules
    assert ("layer-import", "src/core/bad_service.py", 2) in rules
    assert ("layer-import", "src/core/bad_service.py", 3) in rules


def test_detects_forbidden_imports_in_domain_and_interfaces(tmp_path: Path) -> None:
    """src/domain/ cannot import src/core/ and src/interfaces/ cannot import pydantic."""
    _write_py(
        tmp_path,
        "src/domain/bad_dto.py",
        "from pydantic import BaseModel\nfrom src.core.orchestrator import AgentOrchestrator\n"
        "from ..adapters import storage\n",
    )
    _write_py(
        tmp_path,
        "src/interfaces/bad_protocol.py",
        "from typing import Protocol\nfrom pydantic import BaseModel\n",
    )
    violations = check_project_boundaries(tmp_path)
    by_path_line = {(v.path, v.line): v.rule for v in violations}
    assert by_path_line == {
        ("src/domain/bad_dto.py", 2): "layer-import",
        ("src/domain/bad_dto.py", 3): "layer-import",
        ("src/interfaces/bad_protocol.py", 2): "layer-import",
    }


def test_detects_adapter_importing_bootstrap(tmp_path: Path) -> None:
    """src/adapters/ must not import upward from src/bootstrap/."""
    _write_py(
        tmp_path,
        "src/adapters/brains/bad_adapter.py",
        "from src.bootstrap.container import AppContainer\n",
    )
    violations = check_project_boundaries(tmp_path)
    assert len(violations) == 1
    assert violations[0].rule == "layer-import"
    assert violations[0].path == "src/adapters/brains/bad_adapter.py"


def test_detects_file_over_250_lines(tmp_path: Path) -> None:
    """Any Python file in src/ or scripts/ exceeding 250 lines must be flagged."""
    long_source = "\n".join(f"X_{i} = {i}" for i in range(251)) + "\n"
    _write_py(tmp_path, "src/core/bloated.py", long_source)
    violations = check_project_boundaries(tmp_path)
    assert len(violations) == 1
    assert violations[0].rule == "max-lines"
    assert violations[0].line == 251
    assert "251 lines" in violations[0].format()


def test_detects_storage_method_missing_user_id(tmp_path: Path) -> None:
    """Public *Store methods must require user_id (except lifecycle/worker methods)."""
    _write_py(
        tmp_path,
        "src/adapters/storage/sample_store.py",
        "class SampleStore:\n"
        "    async def initialize(self) -> None: ...\n"
        "    async def close(self) -> None: ...\n"
        "    async def claim_due_jobs(self, now: object) -> None: ...\n"
        "    async def enqueue(self, job: object) -> None: ...\n"
        "    async def get_items(self, user_id: str) -> None: ...\n"
        "    async def _helper(self, key: str) -> None: ...\n"
        "    async def leak_all_users(self, limit: int = 10) -> None: ...\n",
    )
    violations = check_project_boundaries(tmp_path)
    assert len(violations) == 1
    assert violations[0].rule == "user-id-isolation"
    assert violations[0].line == 8
    assert "SampleStore.leak_all_users()" in violations[0].message


def test_cli_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """CLI main() returns 0 on clean project and 1 when violations exist."""
    _write_py(tmp_path, "src/domain/clean.py", "from pydantic import BaseModel\n")
    assert main(["--root", str(tmp_path)]) == 0
    assert "PASS:" in capsys.readouterr().out

    _write_py(tmp_path, "src/core/leaking.py", "import httpx\n")
    assert main(["--root", str(tmp_path)]) == 1
    assert "FAIL:" in capsys.readouterr().out
