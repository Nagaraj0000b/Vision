---
description: Add concise docstrings, missing unit tests, and update PROGRESS.md, DECISIONS.md, and VISION.md without altering logic
---

You are EXPLICITLY authorized to edit `PROGRESS.md`, `DECISIONS.md` (create it if missing), and tick completed checkboxes in `VISION.md` during this workflow.

1. Check all files modified on the current branch (`git diff main --name-only`).
2. **DO NOT change any runtime logic, behavior, or public function signatures.**
3. Add concise Google-style docstrings to all public classes, protocols, and methods in changed `src/` files.
4. Check `tests/` and add any missing edge-case unit tests.
5. **Update `PROGRESS.md`:** Add the completed feature, key files created, and what is next.
6. **Update `DECISIONS.md`** *(create file if it does not exist)*: Append 3–5 concise bullets capturing the architectural choices, trade-offs, and edge cases solved in this feature (for future reference & technical walkthroughs).
7. **Update `VISION.md`:** Tick `[x]` ONLY on the completed feature checkbox(es)—do NOT alter other sections.
8. Run `uv run python .agents/skills/solid-boundary-checker/scripts/check_boundaries.py`, `uv run pytest`, `uv run mypy src tests`, and `uv run ruff check src tests`.
9. **Mandatory Final Report:** Explicitly confirm the exact updates made to `PROGRESS.md`, `DECISIONS.md`, and `VISION.md` (never skip these 3 files).
