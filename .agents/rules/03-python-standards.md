---
trigger: glob
globs: "src/**/*.py"
---

# Python 3.12+ Implementation Standards

- Target **Python 3.12+** managed with `uv`. Use modern type syntax (`list[str]`, `str | None`, `Protocol`).
- Every function signature MUST have complete type annotations (must pass `uv run mypy src` cleanly).
- Use `Pydantic v2` (`BaseModel`, `ConfigDict(frozen=True)` where appropriate) for all domain DTOs and config schemas.
- Use `async`/`await` for all I/O (Telegram, HTTP APIs, SQLite via `aiosqlite`). Never block the event loop with synchronous `requests` or `time.sleep`.
- Prefer thin native adapters and standard library over heavy black-box frameworks.
- **Quota-Saving Code Pass Rule:** During feature implementation, write clean, self-documenting typed code ONLY. Skip lengthy docstrings, explanatory wall-of-text comments, and README updates—those are handled separately in the `/polish` pass.
