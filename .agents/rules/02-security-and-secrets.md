---
trigger: always_on
---

# Security, Secrets & Multi-Tenant Laws

## Secret Protection (Zero-Leak Policy)
- **NEVER** read, print, echo, log, or edit `.env`, `*.db`, `*.key`, or `credentials.json`. Use `.env.example` and fake test values only.
- **NEVER** hardcode API keys, tokens, passwords, or real Telegram IDs in code, tests, or `config.yaml`.
- **The Blind-Brain Law:** NEVER pass raw API keys, bot tokens, or user OAuth tokens into LLM prompts, memory storage, tool outputs, or future sandbox environments.
- Never send raw Python stack traces to Telegram users; log redacted errors internally and reply with a safe user-facing message.

## Multi-Tenant & Cost Safety
- Every storage, memory, quota, and scheduled-job method MUST explicitly require and filter by `user_id: str`. Never share state across users.
- Unauthenticated or uninvited users MUST be rejected at the gateway layer before invoking any `IChatBrain` call (0 LLM tokens spent).
- Every agentic execution loop MUST enforce a hard `max_steps` limit and respect per-user daily token/request quotas.
- Every state-changing or external tool MUST declare a `RiskTier` (`READ_ONLY=0`, `SAFE_WRITE=1`, `REQUIRES_APPROVAL=2`).
