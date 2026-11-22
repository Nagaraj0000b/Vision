---
trigger: glob
globs: "tests/**/*.py"
---

# Testing & Verification Standards

- Use `pytest` and `pytest-asyncio`.
- Unit tests MUST run **100% offline in milliseconds** using fake/mock implementations of `IChatBrain`, `IMessagingChannel`, and `IMemoryStore`—NEVER hit real Telegram or LLM APIs in unit tests.
- Every new module MUST test:
  1. Happy path
  2. At least one failure/edge case (e.g., API timeout, invalid input, quota exceeded)
  3. Multi-tenant isolation (User A cannot access User B's data) whenever storage is involved.
- Whenever brain or channel adapters change, verify the **SOLID Swap Test** passes (swapping providers via config without touching `src/core/`).
