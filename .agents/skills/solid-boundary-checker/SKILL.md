---
name: solid-boundary-checker
description: >-
  Audits and enforces Vision's 5-layer Hexagonal/SOLID architecture boundaries,
  250-line file limit, and multi-tenant user_id storage isolation using the
  scripts/check_boundaries.py AST verifier. Use whenever creating or modifying
  files in src/, reviewing PRs, or running /solid-audit and /polish.
---

# SOLID Boundary Checker (`solid-boundary-checker`)

Run Vision's deterministic Python AST boundary verifier and inspect any violations across the 5-layer hexagonal architecture.

## 1. Automated AST Check

Run the boundary checker script from the repository root:

```bash
uv run python -m scripts.check_boundaries
```

 Reference implementation: [check_boundaries.py](../../../scripts/check_boundaries.py)

## 2. Hard Architecture Laws Verified

1. **5-Layer Dependency Inversion (`layer-import`):**
   - `src/domain/`: Pure Pydantic DTOs (`frozen=True`). May import **only** Python stdlib (excluding `sqlite3`), `pydantic`, and `src.domain.*`.
   - `src/interfaces/`: Pure `typing.Protocol` contracts. May import **only** Python stdlib (excluding `sqlite3`), `src.domain.*`, and `src.interfaces.*`. Zero `pydantic` or vendor SDKs.
   - `src/core/`: Pure business logic (`AgentOrchestrator`, `FactMemoryService`, `RetryWorker`, guards). May import **only** Python stdlib (excluding `sqlite3`), `src.domain.*`, `src.interfaces.*`, and `src.core.*`. **Zero vendor SDKs** (`google`, `openai`, `groq`, `anthropic`, `aiogram`, `sqlite3`, `aiosqlite`, `sqlite_vec`, `httpx`, `playwright`).
   - `src/adapters/`: Traps all external SDKs and I/O (`brains/`, `channels/`, `storage/`, `tools/`). Must never import upward from `src.bootstrap.*`.
   - `src/bootstrap/`: Composition root reading `config.yaml` + `.env` and injecting concrete adapters into `src/core/`.

2. **Single-Responsibility File Cap (`max-lines`):**
   - Every `.py` file in `src/` and `scripts/` must stay at or below **250 lines**.
   - If a module approaches 250 lines, extract pure helpers or focused collaborator classes rather than compressing formatting.

3. **Multi-Tenant `user_id` Isolation (`user-id-isolation`):**
   - Every public method on a `*Store` protocol (`src/interfaces/`) or storage adapter (`src/adapters/storage/`) must require `user_id: str` (or a user-scoped job DTO such as `RetryJob`), except lifecycle/worker-sweep methods (`initialize`, `close`, `claim_due_jobs`).
   - Every SQL `SELECT`, `UPDATE`, and `DELETE` against tenant data (`chat_messages`, `conversation_summaries`, `facts`, `facts_vec`, `facts_fts`, user-scoped `retry_jobs`) must filter by `WHERE ... user_id = ?`.

## 3. Remediation Workflow

1. Run `uv run python -m scripts.check_boundaries`.
2. If any `FAIL: path:line [rule]` line appears, fix the root architectural violation (move vendor imports to `src/adapters/`, inject via `Protocol` in `src/interfaces/`, add `user_id: str` scoping, or split oversized modules).
3. Confirm with `uv run pytest`, `uv run mypy src tests scripts`, and `uv run ruff check src tests scripts`.
