---
description: Plan a single feature cleanly before writing any code
---

1. Read `VISION.md` and `PROGRESS.md`.
2. Switch to **Planning Mode** — do **NOT** write or modify any code files yet.
3. Produce a concise Implementation Plan Artifact for the requested feature covering:
   - Exact branch name (`feat/...`)
   - Domain DTOs & `Protocol` interfaces to add/update
   - Exact files to create or modify (confirming zero vendor SDK imports in `src/core/`)
   - Security / `user_id` isolation & failure modes
   - Exact offline `pytest` cases that will prove it works
4. Ask up to 3 clarifying questions if anything is ambiguous, then WAIT for my explicit approval.
