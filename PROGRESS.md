# Project Progress Log

## Current Stage
- **Active Milestone:** Feature #5 (Long-Term Personal Fact Memory & Hybrid Vector DB) Implemented & Polished on `feat/f5-long-term-vector-memory`

## Completed
- [x] **Setup 1:** Architecture & Vision locked in `VISION.md`, private GitHub repo created, and Antigravity 2.0 context (`AGENTS.md`, `.agents/rules/`, `.agents/workflows/`) configured
- [x] **Setup 2:** Python 3.12 (`uv`) project skeleton, `pyproject.toml`, `uv.lock`, `config.yaml`, `.env.example`, and offline smoke tests (`pytest`, `mypy`, `ruff`)
- [x] **Setup 3:** Telegram Bot created via `@BotFather`, Owner ID configured, and local `.env` locked (`chmod 600`)
- [x] **Setup 4:** Minimal SOLID Telegram AI Agent (`domain/`, `interfaces/`, `core/` with `AuthGuard`, `AgentOrchestrator`, `RedactingLogFilter`, `adapters/` for `aiogram` v3 + `google-genai` + `mock`, `bootstrap/` composition root, and offline `pytest` suite including SOLID Swap Test) — merged to `main`
- [x] **Feature #4:** Multi-Tenant Short-Term Chat Memory + Rolling Auto-Summarization (`ChatMessage`, `ConversationContext`, `MemoryConfig`, `IMemoryStore`, multi-turn `IChatBrain`, `ConversationSummarizer`, `SQLiteMemoryStore` with WAL + `aiosqlite`, `InMemoryStore`, `/clear` command, bootstrap lifecycle wiring, and offline `pytest` suite including Storage Swap Test) — merged to `main`
- [x] **Feature #5:** Long-Term Personal Fact Memory + Hybrid Vector DB (`sqlite-vec` + `FTS5`) + `gemini-embedding-2` + `gemini-decision-1`
  - **Key files created/updated:** `src/domain/memory.py`, `src/domain/config.py`, `src/interfaces/memory.py`, `src/core/fact_memory.py`, `src/core/orchestrator.py`, `src/adapters/brains/gemini_embedder.py`, `src/adapters/brains/mock_embedder.py`, `src/adapters/brains/gemini_decision_adapter.py`, `src/adapters/brains/mock_decision_adapter.py`, `src/adapters/storage/sqlite_fact_store.py`, `src/adapters/storage/fact_store_helpers.py`, `src/adapters/storage/in_memory_fact_store.py`, `src/bootstrap/container.py`, `src/bootstrap/main.py`, `tests/test_sqlite_fact_store.py`, `tests/test_fact_adapters.py`, `tests/test_fact_memory_service.py`, `tests/test_long_term_memory_swap.py`

## Current Files / State
- **Branch:** `feat/f5-long-term-vector-memory` — Feature #5 implemented, polished, and verified offline (`pytest`, `mypy`, `ruff`), ready for live test & merge to `main`.

## Next Up
- [ ] Live test Feature #5 in Telegram (`/memory`, `/forget`, recall across `/clear`), merge `feat/f5-long-term-vector-memory` to `main`, and select the next vertical slice from `VISION.md` (e.g., Feature #1 Invite-Only Deep Links or Feature #6 Custom Per-User Persona).
