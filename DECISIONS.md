# Architectural Decisions Log

## Setup 1–4: Core Foundation & SOLID Smoke Test
- **Strict Hexagonal / SOLID Boundaries:** `src/domain/` holds pure frozen Pydantic v2 DTOs, `src/interfaces/` holds `typing.Protocol` contracts, and `src/core/` (`AuthGuard`, `AgentOrchestrator`, `RedactingLogFilter`) imports only `src.domain` and `src.interfaces`. All vendor SDKs (`aiogram`, `google-genai`, `aiosqlite`) are isolated inside `src/adapters/` and wired in `src/bootstrap/`.
- **Gemini-Only Initial Brain + Mock Swap Test:** Started with a single real brain adapter (`GeminiChatBrain` via `google-genai`) paired with `MockChatBrain` to prove the Dependency Inversion boundary (`IChatBrain`) via offline swap tests without adding premature multi-provider complexity.
- **Zero-Leak Redacting Logger:** Implemented `RedactingLogFilter` in `src/core/redaction.py` to scrub exact configured secrets and regex patterns (Gemini keys, Telegram bot tokens, Bearer tokens) across log messages, formatted exceptions, and stack info before any log output is emitted.

## Feature #4: Multi-Tenant Short-Term Memory & Auto-Summarization
- **Gap-Prevention Config Invariant:** `MemoryConfig` enforces `0 < keep_recent_messages < summarize_after_messages <= max_recent_messages` at startup so `get_context` never misses messages between the rolling summary cutoff and the recent message window.
- **Inline Summarization with Per-User Lock & Timeout:** `ConversationSummarizer.maybe_summarize` runs inline after a turn under a per-user `asyncio.Lock` with a bounded timeout (`30.0s` default) and fails open (returns `False` and logs a warning without crashing the reply path) if the brain call fails or returns empty text.
- **Immutable Tuple DTOs:** `ChatMessage` (with timezone-aware `created_at` validation) and `ConversationContext` (`summary: str | None`, `recent_messages: tuple[ChatMessage, ...]`) use `ConfigDict(frozen=True)` and immutable tuples to prevent accidental in-place mutation across core and adapters.
- **SQLite WAL Mode + Strict `user_id` Isolation:** `SQLiteMemoryStore` (`aiosqlite`) enables `PRAGMA journal_mode=WAL`, `PRAGMA synchronous=NORMAL`, and `PRAGMA busy_timeout=5000`, serializes writes via an `asyncio.Lock`, and validates/filters every read, append, prune, and clear operation by `user_id` so tenants never share state.
