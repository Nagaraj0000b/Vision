---
trigger: always_on
---

# SOLID Architecture & Engineering Workflow Laws

## Hard Dependency Boundaries (Dependency Inversion)
- `src/domain/` MUST NOT import from `src/core/`, `src/adapters/`, or any third-party SDK other than `pydantic`.
- `src/interfaces/` MUST define abstract contracts using Python `typing.Protocol` and import ONLY `src/domain/` and standard library.
- `src/core/` MUST NEVER import vendor SDKs (`google`, `openai`, `groq`, `anthropic`, `aiogram`, `sqlite3`, `aiosqlite`, `httpx`, `playwright`). It depends ONLY on `src/domain/` and `src/interfaces/`.
- ALL vendor SDK imports MUST live strictly inside `src/adapters/`.
- Swapping an AI model, database, or chat channel MUST require editing ONLY `config.yaml` / `.env` and `src/bootstrap/`—NEVER `src/core/`.

## Scope & Clarity Laws
- Keep every Python file focused (target **under 250 lines**). If a file grows larger, propose splitting responsibilities cleanly.
- **NEVER** add a new third-party dependency to `pyproject.toml` without explaining why and getting explicit user approval first.
- **NEVER** modify unrelated files outside the approved feature plan (exception: updating PROGRESS.md, DECISIONS.md, and ticking completed checkboxes in VISION.md during /polish).
- If a requirement or edge case is ambiguous, **STOP and ask 1–3 concise questions** instead of guessing silently.
