# Project Progress Log

## Current Stage
- **Active Milestone:** Resilience Upgrade (R1) — Domain Error Classification & Bounded SQLite Retry Queue Implemented & Polished on `feat/r1-retry-queue`

## Completed
- [x] **Setup 1:** Architecture & Vision locked in `VISION.md`, private GitHub repo created, and Antigravity 2.0 context (`AGENTS.md`, `.agents/rules/`, `.agents/workflows/`) configured
- [x] **Setup 2:** Python 3.12 (`uv`) project skeleton, `pyproject.toml`, `uv.lock`, `config.yaml`, `.env.example`, and offline smoke tests (`pytest`, `mypy`, `ruff`)
- [x] **Setup 3:** Telegram Bot created via `@BotFather`, Owner ID configured, and local `.env` locked (`chmod 600`)
- [x] **Setup 4:** Minimal SOLID Telegram AI Agent (`domain/`, `interfaces/`, `core/` with `AuthGuard`, `AgentOrchestrator`, `RedactingLogFilter`, `adapters/` for `aiogram` v3 + `google-genai` + `mock`, `bootstrap/` composition root, and offline `pytest` suite including SOLID Swap Test) — merged to `main`
- [x] **Feature #4:** Multi-Tenant Short-Term Chat Memory + Rolling Auto-Summarization (`ChatMessage`, `ConversationContext`, `MemoryConfig`, `IMemoryStore`, multi-turn `IChatBrain`, `ConversationSummarizer`, `SQLiteMemoryStore` with WAL + `aiosqlite`, `InMemoryStore`, `/clear` command, bootstrap lifecycle wiring, and offline `pytest` suite including Storage Swap Test) — merged to `main`
- [x] **Feature #5:** Long-Term Personal Fact Memory + Hybrid Vector DB (`sqlite-vec` + `FTS5`) + `gemini-embedding-2` + `gemini-decision-1` — merged to `main` (`250dc1d`), plus automatic `set_my_commands` Telegram menu registration in `src/adapters/channels/telegram_adapter.py`
  - **Key files created/updated:** `src/domain/memory.py`, `src/domain/config.py`, `src/interfaces/memory.py`, `src/core/fact_memory.py`, `src/core/orchestrator.py`, `src/adapters/brains/gemini_embedder.py`, `src/adapters/brains/mock_embedder.py`, `src/adapters/brains/gemini_decision_adapter.py`, `src/adapters/brains/mock_decision_adapter.py`, `src/adapters/storage/sqlite_fact_store.py`, `src/adapters/storage/fact_store_helpers.py`, `src/adapters/storage/in_memory_fact_store.py`, `src/adapters/channels/telegram_adapter.py`, `src/bootstrap/container.py`, `src/bootstrap/main.py`, `tests/test_sqlite_fact_store.py`, `tests/test_fact_adapters.py`, `tests/test_fact_memory_service.py`, `tests/test_long_term_memory_swap.py`, `tests/test_adapters.py`
- [x] **Resilience Upgrade (R1):** Domain Error Classification (`TransientBrainError` vs `PermanentBrainError`) + Bounded SQLite Retry Queue (`IRetryQueueStore`, `SQLiteRetryQueueStore`, `InMemoryRetryQueueStore`, `RetryWorker`) + Live `⏳` Telegram `send_message` / `edit_message` UX
  - **Key files created/updated:** `src/domain/errors.py`, `src/domain/retry.py`, `src/domain/config.py`, `src/interfaces/retry_queue.py`, `src/interfaces/channel.py`, `src/core/turn_runner.py`, `src/core/retry_policy.py`, `src/core/orchestrator.py`, `src/core/retry_worker.py`, `src/adapters/brains/gemini_adapter.py`, `src/adapters/channels/telegram_adapter.py`, `src/adapters/storage/sqlite_retry_store.py`, `src/adapters/storage/in_memory_retry_store.py`, `src/bootstrap/retry_container.py`, `src/bootstrap/container.py`, `src/bootstrap/main.py`, `config.yaml`, `tests/retry_fakes.py`, `tests/test_retry_domain.py`, `tests/test_orchestrator_retry.py`, `tests/test_retry_worker.py`, `tests/test_retry_store_contract.py`, `tests/test_sqlite_retry_store.py`, `tests/test_gemini_errors.py`, `tests/test_telegram_delivery.py`

## Current Files / State
- **Branch:** `feat/r1-retry-queue` — R1 implemented, polished, and verified offline (`pytest`, `mypy`, `ruff`).

## Next Up
- [ ] Live test R1 in Telegram (transient error `⏳` -> auto-retry edit, `/clear` cancelling queued jobs), merge `feat/r1-retry-queue` to `main`, and select the next vertical slice from `VISION.md` (e.g., Feature #1 Invite-Only Deep Links or Feature #6 Custom Per-User Persona).
