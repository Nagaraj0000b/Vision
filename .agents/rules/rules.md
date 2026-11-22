# Workspace Rules

## Code Quality & Scope

- Keep edits tightly scoped to the user's request; avoid unrelated formatting or refactors.
- Prefer clear, small, single-purpose functions and shallow nesting over clever or duplicated logic.
- Reuse existing helpers, conventions, and patterns in the codebase rather than reimplementing them.
- Preserve existing comments and docstrings that are unrelated to your changes.

## Security & Configuration

- Never hardcode secrets, credentials, API keys, or tokens in code, tests, or documentation.
- Keep environment-specific configuration out of version control (`.env` is ignored; document required variables in `.env.example` when needed).
- Validate external or untrusted inputs at boundaries and fail explicitly rather than swallowing errors silently.

## Git & Documentation Hygiene

- Keep commits focused and descriptive; never commit temporary scratch files, logs, or local AI overrides (`*.local.md`).
- Update `AGENTS.md` and `README.md` when adding new entry points, build/test commands, or architectural components.

## Verification

- Run relevant tests, linters, and type checks after edits whenever configured in the repository.
- Report exact command outcomes and note any unverified parts clearly.
