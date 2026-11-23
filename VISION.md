# Vision — Personal End-to-End AI Agent

> **Status:** Active Build — Setup Phase  
> **Owner / Principal Architect:** [Your Name]  
> **Last Updated:** November 2026

---

## 1. The Vision & Conquest

**Vision** is a personal, end-to-end AI agent built completely from scratch—taking inspiration from next-generation personal agents like **Instinct** and **Meta’s Muse**, without copying them or relying on black-box agent frameworks.

This is **not** a simple chatbot wrapper. **Vision** is a personal digital operating system that:
- Operates seamlessly inside **Telegram** with zero-friction, invite-only deep-link onboarding (`t.me/<Bot>?start=inv_<token>`).
- Remembers each user personally over weeks and months via **Hybrid Vector + Keyword Memory**.
- Takes real-world actions asynchronously across live web research, proactive reminders, personal trackers, connected apps (MCP), and eventually an isolated code & browser sandbox.
- Runs **free-first** today (free APIs + student cloud credits), while keeping every brain, database, search engine, vault, and chat channel **100% swappable in 1 config line** with zero core rewrites when scaling or funded.

---

## 2. Core Engineering Philosophy (Non-Negotiable Laws)

1. **Human as Principal Architect, AI as Builder**
   - I stay 100% in charge of architecture, contracts, security, and merges.
   - AI never "vibe-codes" uncontrolled features I do not understand.
   - Every feature follows: **Plan Artifact -> Human Approval -> Interfaces -> Implementation -> Offline Unit Tests -> `/polish` -> Live Test -> Merge**.

2. **Incremental Vertical Slices (One Feature at a Time)**
   - Never build everything on Day 1.
   - **1 Feature = 1 Git Branch = 1 Fresh Antigravity Chat** (prevents context rot and protects 5-hr/weekly quotas).

3. **Strict SOLID & Hexagonal (Ports & Adapters) Architecture**
   - **Single Responsibility:** Focused modules (target under 250 lines per file).
   - **Open / Closed:** Adding a new AI model, chat channel, database, or MCP tool means *adding* an adapter—never modifying `src/core/`.
   - **Liskov Substitution:** Every `IChatBrain` (`Gemini`, `Groq`, `DeepSeek`, `Ollama`) obeys the exact same typed contract.
   - **Interface Segregation:** Small, clean `Protocol` interfaces (`IChatBrain`, `IMessagingChannel`, `IMemoryStore`, `IVectorStore`, `IEmbedder`, `ISecretVault`, `ISearchProvider`, `ISandboxRunner`).
   - **Dependency Inversion:** `src/core/` **NEVER** imports vendor SDKs (`aiogram`, `google-genai`, `openai`, `groq`, `sqlite3`, `aiosqlite`, `playwright`). Everything is injected via `src/bootstrap/` from `config.yaml` + `.env`.

4. **5-Layer Zero-Leak Security & Multi-Tenant Safety**
   - **Layer 1 (Git Shield):** `.gitignore` strictly blocks `.env`, `*.db`, `*.key`, `credentials.json` (+ optional local `gitleaks` pre-commit check on private repo).
   - **Layer 2 (IDE Boundary):** Antigravity is strictly forbidden from reading, printing, or editing `.env` or `*.db`.
   - **Layer 3 (Blind-Brain Rule):** The LLM Brain and future Docker Sandboxes NEVER see raw API keys, Bot Tokens, or user OAuth tokens.
   - **Layer 4 (Encrypted Storage — `ISecretVault`):** Multi-user OAuth tokens are encrypted with **AES-256-GCM** before touching SQLite using a server-only master key (`chmod 600 .env`); swappable to Azure Key Vault / AWS Secrets Manager later.
   - **Layer 5 (Redacting Logger & Strict Isolation):** All logs scrub secret patterns (`[REDACTED]`), Telegram users never see raw stack traces, every storage/memory/quota query strictly filters by `user_id`, uninvited strangers are blocked at **0 LLM tokens**, and risky actions require **HITL `[✅ Approve / ❌ Reject]`** buttons.

---

## 3. High-Level System Architecture (8 Decoupled Layers)

    ================================================================================
     1. CHANNEL ADAPTER LAYER (IMessagingChannel)
        [ Telegram (v1) ]   [ CLI / Mock (Tests) ]   [ WhatsApp / Web (Future) ]
                     |                 |                          |
                     +-----------------+--------------------------+
                                       v (Normalized IncomingMessage DTO)
    ================================================================================
     2. GATEWAY & SECURITY GUARD
        - Invite-Only Auth (Deep-Link Token & Whitelist — 0 LLM tokens for strangers)
        - Rate Limiter & Per-User Daily Token/Request Quota Guard
        - Media Pre-Processor (Voice -> STT, Image -> Vision Payload)
                                       |
                                       v
    ================================================================================
     3. AGENT ORCHESTRATOR (Custom State Machine — "The Executive")
        Loop: [Load Context] -> [Plan/Decide] -> [Policy Check] -> [Act] -> [Verify]
        - max_steps infinite-loop circuit breaker
        - HITL Approval Gate (Freeze in SQLite -> Inline Buttons -> Resume on Tap)
             |                        |                        |
             v                        v                        v
    ================================================================================
     4. BRAIN LAYER             5. MEMORY & VECTOR LAYER  6. TOOL LAYER (MCP)
     (IChatBrain + Router)      (IMemoryStore/IVector)    (Model Context Protocol)
     - Gemini 4 Hydrogen (Free) - Chat History + Summary  - Live Web Search MCP
     - DeepSeek V4.1 Flash      - Long-Term Facts         - Tasks / Expenses / Notes
     - Groq Free / Ollama       - Hybrid sqlite-vec+FTS5  - Gmail / Calendar / Plugs
                                                                   |
                                                                   v
    ================================================================================
     7. ISOLATED EXECUTION SANDBOX ("Dedicated Mini Computer" — Endgame Phase)
        - Non-root Docker Container + Isolated Playwright Browser
        - Zero secrets in container env; zero host OS access; isolated per user
    ================================================================================
     8. PROACTIVE ENGINE, VAULT & OBSERVABILITY
        - APScheduler (Reminders, Daily Briefings, Background Watchers)
        - ISecretVault (AES-256-GCM -> Azure Key Vault / AWS Secrets Manager)
        - Secret-Redacting Audit Log & Token Ledger (-> Self-Hosted Langfuse)
    ================================================================================

---

## 4. Tech Stack & "Free-First -> Plug-to-Scale" Matrix

**Core Stack:** Python 3.12+ (`uv`, `Pydantic v2`, `Protocol`, `async/await`, `pytest`, `mypy`, `ruff`) on WSL 2 -> Docker Compose.

| Layer | SOLID Interface | Free v1 Plugin (₹0) | Low-Cost Upgrade ($10) | Funded Scale Plugin |
| :--- | :--- | :--- | :--- | :--- |
| **Chat Channel** | `IMessagingChannel` | **Telegram (`aiogram`)** — Polling locally, Webhook on cloud | Telegram (₹0 forever) | Telegram + Official WhatsApp Cloud API + Mobile App |
| **Runtime Brain** | `IChatBrain` | **Fallback Router:** Gemini 4 Hydrogen (Free) + Groq Free | **DeepSeek V4.1 Flash** *(Prepaid Direct API for multi-user; OpenCode Go strictly solo)* | Claude Opus/Sonnet + GPT-6 + DeepSeek Multi-Router |
| **DB & Vector DB** | `IMemoryStore` / `IVectorStore` | **SQLite** (WAL + **`sqlite-vec`** + **`FTS5`** Hybrid Search) | Same (single file, ~0 extra RAM) | PostgreSQL + `pgvector` / Qdrant Cloud |
| **Embeddings** | `IEmbedder` | **Gemini Embeddings Free Tier** (`gemini-embedding-001/2`) or local `fastembed` | Same | OpenAI / Voyage AI Embeddings |
| **Web Search** | `ISearchProvider` | **Tavily Free** / **Exa Free** / Self-hosted **SearXNG** | Brave Search / Firecrawl | Exa Pro / Parallel |
| **Voice (STT/TTS)** | `IVoiceProvider` | **Groq Whisper Free** (STT) + **`edge-tts`** (Free TTS) | Deepgram Nova | Deepgram + ElevenLabs |
| **Secrets Vault** | `ISecretVault` | **AES-256-GCM (`cryptography`)** + `chmod 600 .env` | Same | Azure Key Vault / AWS Secrets Manager |
| **Google Apps** | `IToolRegistry` (MCP) | **Google Cloud OAuth `In Production (Unverified)`** *(no 7-day expiry, up to 100 invite users, ₹0!)* | Same | Verified OAuth + CASA AL1 / Pre-verified Aggregator |
| **Sandbox** | `ISandboxRunner` | Local **Docker + Playwright** | 4 GB VM (Azure/AWS Credits) | **E2B / Modal / Browserbase** MicroVMs |
| **Observability** | `ITelemetrySink` | SQLite Audit Ledger + `/stats` Admin Command | Self-hosted **Langfuse** (Docker) | Langfuse Cloud |

---

## 5. Cloud Hosting Runway (₹0 Out-of-Pocket Strategy)

1. **Stage 1 — Local WSL Dev (₹0):** Telegram Long Polling on laptop inside `~/projects/Vision` (Linux home, never `/mnt/c/`).
2. **Stage 2 — 24/7 Cloud Uptime (₹0 on Azure Free Quota):** Docker Compose on **Azure for Students Free `B1s` Linux VM** (1 GB RAM, 750 hrs/mo free — preserves the entire $100 credit!).
3. **Stage 3 — Sandboxes & Browser Agent (₹0 via Saved Credits):** Move the same `docker-compose.yml` to a **4 GB RAM VM** using saved **$100 Azure Student credit** first, holding the **6-month $200 AWS Free Plan credit** in reserve.

---

## 6. Antigravity 2.0 Development Playbook & Model Routing

- **Workspace Context:** `AGENTS.md` (root), `.agents/rules/` (with `trigger:` frontmatter), `.agents/workflows/` (`/plan-feature`, `/polish`, `/solid-audit`), and `PROGRESS.md`.
- **Chat Hygiene:** **1 Feature = 1 Branch = 1 Fresh Chat**. Stop and reset in a fresh chat after 3 failed debug attempts. Never use `/swarm` during core phases.

| Coding Job (Inside Antigravity) | Primary Model | Fallback (5-Hr / Weekly Cap) |
| :--- | :--- | :--- |
| Architecture, `/plan-feature` & `/solid-audit` | **`Claude Opus 5.5`** | **`Gemini 4 Argon`** |
| Production SOLID Python Code & Multi-File Edits | **`Gemini 4 Neon`** | **`Claude Sonnet 5.5`** |
| Hard Debugging & Root-Cause Tracing | **`Claude Sonnet 5.5`** | **`Claude Opus 5.5`** |
| `/polish`, Unit Tests, `mypy`/`ruff`, Docs & Explanations | **`Gemini 4 Hydrogen`** | **`DeepSeek V4.1 Flash`** |

---

## 7. Master Conquest Roadmap & Feature Backlog

### Locked Core Foundation *(Build First)*
- [x] **Setup 1:** Antigravity 2.0 Rules, Context (`AGENTS.md`, `.agents/rules/`, `.agents/workflows/`) & Private GitHub Repo
- [x] **Setup 2:** Python 3.12 (`uv`), Hexagonal `src/` Skeleton, `config.yaml`, `.env.example` & Smoke Tests
- [x] **Setup 3:** Telegram Bot (`@BotFather`), Owner ID & Locked Local `.env` (`chmod 600`)
- [x] **Setup 4:** Simple SOLID AI Agent Smoke Test via Telegram + **Brain Swap Test** + Redacting Logger
- [x] **U1.** Per-User Message Debouncer, Concurrency Lock & Live Typing Indicator

### Post-Foundation Features *(Select & Order Incrementally)*

#### Access, Multi-User & Owner Controls
- [ ] **1.** Invite-Only Deep Links (`t.me/<Bot>?start=inv_xxx`) + Stranger Blocking *(0 LLM tokens)*
- [ ] **2.** Multi-Tenant `user_id` Isolation + Per-User Daily Token/Request Quota Caps
- [ ] **3.** Owner Admin Telegram Panel (`/invite`, `/revoke`, `/users`, `/stats`, `/switch_model`)

#### Memory & Hybrid Vector Database
- [x] **4.** Short-Term Chat History + Auto-Summarization *(SQLite)*
- [x] **5.** Long-Term Personal Fact Memory + **Hybrid Vector DB** (`sqlite-vec` + `FTS5` + Free Gemini Embeddings) + `/memory` view/delete
- [x] **6.** Custom Per-User Persona & Preferences *(tone, English/Hinglish, timezone, `₹` currency)*

#### Multimodal Mobile UX
- [ ] **7.** Voice Note Input *(Groq Whisper Free STT)*
- [ ] **8.** Voice Note Replies *(`edge-tts` Free neural voice)*
- [ ] **9.** Image / Photo / Screenshot Vision *(receipts, posters, notes, error screenshots)*

#### Agentic Tools & Everyday Superpowers (MCP)
- [x] **10.** Core Tool-Calling Agent Loop + MCP Host + `max_steps` Infinite-Loop Breaker *(prereq for #11–#23)*
- [x] **11.** Live Web Search & Webpage Research *(Tavily / Exa Free or SearXNG)*
- [ ] **12.** Smart Live Utilities *(Weather, Currency, Stocks/Crypto, Flight/Train status)*
- [ ] **13.** Natural-Language Task / To-Do / Habit Tracker *(SQLite)*
- [ ] **14.** Expense & Receipt Tracker + Monthly Summaries *(SQLite + optional #9 Vision)*
- [ ] **15.** Second Brain: Link Summarizer & Personal PDF/Document Q&A *(uses #5 Vector DB)*

#### Proactivity & Background Autonomy
- [ ] **16.** Smart One-Time & Recurring Reminders *(Agent texts YOU first!)*
- [ ] **17.** Scheduled Morning & Evening Personal Briefings
- [ ] **18.** Background Watchers *(prices, exam portals, RSS feeds -> alert on change)*

#### Connected Real-World Apps & Safety Gate
- [ ] **19.** Human-in-the-Loop `[✅ Approve / ❌ Reject]` Safety Gate + `ISecretVault` *(AES-256-GCM)* *(prereq for #20–#23 & #28)*
- [ ] **20.** 1-Tap Google Calendar Integration *(Production Unverified OAuth — no 7-day expiry, MCP)*
- [ ] **21.** 1-Tap Gmail Integration *(summarize, search, draft & approved send via MCP)*
- [ ] **22.** Google Sheets / Drive Integration *(log expenses to Sheets, search Drive via MCP)*
- [ ] **23.** Plug-In Community MCP Hub *(GitHub, Notion, Spotify, Obsidian, etc.)*

#### Hosting, Ops & Future Channels
- [ ] **24.** 24/7 Cloud Hosting on Free Azure Student `B1s` VM *(Docker Compose + Auto Encrypted SQLite Backups)*
- [ ] **25.** Full Cost & Audit Observability Dashboard *(SQLite Ledger -> Self-Hosted Langfuse)*
- [ ] **26.** Extra Messaging Channels *(Official WhatsApp API / Web UI / CLI — zero core rewrite)*

#### The "Instinct / Muse" Endgame (Dedicated Sandbox Computer)
- [ ] **27.** Isolated Docker Python Code Runner *(analyze CSV/Excel files, charts & PDFs)*
- [ ] **28.** Autonomous Sandboxed Browser *(Docker + Playwright MCP — pause before checkout; 4 GB credit VM)*
- [ ] **29.** Persistent Shared Browser Session *(manual login once inside private sandbox)*
- [ ] **30.** Reusable Skill / Workflow Macro Builder *(teach custom multi-step routines in chat)*

---

## 8. Proof of Architecture (Non-Negotiable Verification Tests)

1. **The SOLID Swap Test:** Changing active brain in `config.yaml` (e.g., `gemini` -> `groq` or `deepseek`) switches the live Telegram bot with **zero code edits**.
2. **The Zero-Leak Test:** Uninvited strangers spend **0 tokens**; `.env` is invisible to Git, Antigravity, LLM prompts, and logs; User A can never retrieve User B's memories or tokens.