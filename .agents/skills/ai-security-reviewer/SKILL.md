---
name: ai-security-reviewer
description: >-
  Audits Vision code and plans against the 5-Layer Zero-Leak Security Architecture,
  Blind-Brain Law, Multi-Tenant user_id isolation, 0-token stranger blocking,
  ISecretVault AES-256-GCM encryption, and RiskTier HITL safety gates. Use when
  reviewing security, adding tools/adapters, handling credentials, or auditing logs.
---

# Vision AI Security Reviewer (`ai-security-reviewer`)

Use this checklist to audit every feature, adapter, tool, and prompt against Vision's 5-Layer Zero-Leak Security Architecture.

## 1. The 5-Layer Zero-Leak Audit Checklist

- **Layer 1 — Git Shield:**
  - Verify `.gitignore` blocks `.env`, `*.db`, `*.db-wal`, `*.db-shm`, `*.key`, and `credentials.json`.
  - Confirm zero real API keys, Telegram bot tokens, or personal Telegram user IDs appear in `src/`, `tests/`, `config.yaml`, or `.env.example`.
- **Layer 2 — IDE & Agent Boundary:**
  - Never read, cat, print, log, or edit `.env`, `*.db`, `*.key`, or `credentials.json`.
  - All unit tests in `tests/` must run 100% offline using fake credentials and temporary/in-memory stores.
- **Layer 3 — The Blind-Brain Law:**
  - `IChatBrain`, `IEmbedder`, `IDecisionEngine`, memory stores, tool outputs, and future Docker sandboxes must **never** receive raw API keys, Telegram bot tokens, or user OAuth tokens in prompts or context.
  - Credentials stay encapsulated inside `src/adapters/` (injected via `src/bootstrap/`).
- **Layer 4 — Encrypted Storage (`ISecretVault`):**
  - Multi-user OAuth and third-party tokens must be encrypted with **AES-256-GCM** using a server-only master key before touching SQLite.
  - Never store plaintext user tokens or refresh tokens in SQLite tables.
- **Layer 5 — Runtime Redaction, Isolation & Cost Guards:**
  - **Zero-Token Stranger Gate:** `AuthGuard` must reject unauthenticated/uninvited users at the gateway layer **before** any `IChatBrain`, `IEmbedder`, or `IDecisionEngine` call (`0 LLM tokens` spent).
  - **Redacted Logging & Safe Replies:** All loggers must pass through `RedactingLogFilter` (`[REDACTED]`). Never send raw Python stack traces or internal exception strings to Telegram users.
  - **Strict `user_id` Isolation:** Every storage, memory, fact, retry, quota, and scheduled-job query must validate non-empty `user_id` and filter by `user_id`.
  - **Loop & Quota Circuit Breakers:** Agentic tool loops must enforce a hard `max_steps` limit and per-user daily token/request quotas.

## 2. Tool Risk Tiers & HITL Approval Gate

Every tool registered in Vision's tool/MCP layer must explicitly declare a `RiskTier`:
- `RiskTier.READ_ONLY = 0` — Safe queries (search, read memory, weather, list tasks).
- `RiskTier.SAFE_WRITE = 1` — Reversible user-scoped state (add note/task/expense, set reminder).
- `RiskTier.REQUIRES_APPROVAL = 2` — External side effects or destructive actions (send email, modify calendar event, external checkout, delete records). Must freeze execution and require explicit Telegram HITL `[✅ Approve / ❌ Reject]` confirmation before running.

## 3. Verification Commands

```bash
uv run python -m scripts.check_boundaries
uv run pytest
```
