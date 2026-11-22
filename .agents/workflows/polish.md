---
description: Add concise docstrings, missing unit tests, and update PROGRESS.md without altering logic
---

1. Check all files modified on the current branch (`git diff main --name-only`).
2. **DO NOT change any runtime logic, behavior, or public function signatures.**
3. Add concise Google-style docstrings to all public classes, protocols, and methods in changed `src/` files.
4. Check `tests/` and add any missing edge-case unit tests.
5. Update `PROGRESS.md` with 3 brief bullets (Completed, Current Files/State, Next Up).
6. Run `uv run pytest`, `uv run mypy src tests`, and `uv run ruff check src tests` and report results.
