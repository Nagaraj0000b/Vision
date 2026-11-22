# Project Workspace Guide (`AGENTS.md`)

## Role & Working Style
- The human user is the **Principal Architect** and final decision-maker. You are the **Builder**.
- **NEVER write production code until the user approves an Implementation Plan** for the current feature.
- Work strictly **one small feature / module at a time** on a Git feature branch (never commit directly to `main`).
- Keep explanations crisp, direct, and transparent so the user understands 100% of every file in this repo.

## Architecture Map (Hexagonal / SOLID)
```text
src/
├── domain/      # Pure Pydantic data models (DTOs) — ZERO vendor/framework imports
├── interfaces/  # Pure Python Protocols (IChatBrain, IMessagingChannel, IMemoryStore, etc.)
├── core/        # Orchestrator, Router, Guards — imports ONLY src.domain & src.interfaces
├── adapters/    # ALL external SDKs & I/O trapped here (brains/, channels/, storage/, tools/)
└── bootstrap/   # Composition root: reads config.yaml + .env and injects dependencies
tests/           # Offline pytest suite using mocks/fakes (ZERO real network calls)
```

## Standard Commands (WSL + `uv`)
- Install/sync deps: `uv sync`
- Run tests: `uv run pytest`
- Type check: `uv run mypy src tests`
- Lint & format check: `uv run ruff check src tests`

## Cross-Chat Continuity
- Read `PROGRESS.md` at the start of every new chat to know the exact current state.
- Read `VISION.md` when planning a new feature or checking the Master Feature Backlog.
