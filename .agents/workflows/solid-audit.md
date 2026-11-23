---
description: Audit the codebase for SOLID boundary violations, security leaks, and code bloat
---

Run `uv run python .agents/skills/solid-boundary-checker/scripts/check_boundaries.py`, then inspect `src/` and `tests/` and report ONLY concrete Pass/Fail findings on:
1. Any vendor SDK imported inside `src/domain/`, `src/interfaces/`, or `src/core/`.
2. Any storage/memory query missing explicit `user_id` isolation.
3. Any secret/token risk (`.env` exposure, prompt leakage, unredacted logging).
4. Any Python file exceeding 250 lines or violating Single Responsibility.
5. Missing unit tests or failing `mypy` / `ruff` checks.
Do NOT edit any files—output the audit table and prioritized fixes only.
