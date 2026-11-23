# `.agents` Workspace Customizations

This directory holds version-controlled AI customizations for the `Vision` repository.

## Structure

- `rules/` — Always-on Markdown rule files (`*.md`) applied across the workspace:
  - `01-solid-and-workflow.md` — Hexagonal dependency boundaries, 250-line file cap, and engineering workflow laws.
  - `02-security-and-secrets.md` — 5-Layer Zero-Leak Security, Blind-Brain Law, `user_id` isolation, and `RiskTier` laws.
- `workflows/` — Repeatable slash workflows (`/plan-feature`, `/polish`, `/solid-audit`).
- `skills/` — Modular, on-demand skills (`<skill-name>/SKILL.md`) loaded progressively when relevant:
  - `solid-boundary-checker/` — Custom skill backed by `scripts/check_boundaries.py` (Python AST verifier for 5-layer imports, 250-line file cap, and `user_id` storage isolation).
  - `sqlite-async-patterns/` — Custom skill for `aiosqlite` + WAL + `busy_timeout=5000` + `sqlite-vec` + `FTS5` + RRF hybrid search patterns.
  - `mcp-builder/` — Official Anthropic MCP server development skill (`anthropics/skills`) for Feature #10+ tool integrations.
  - `ai-security-reviewer/` — Custom skill for auditing Vision's 5-Layer Zero-Leak Security, Blind-Brain rule, `ISecretVault`, and `RiskTier` gates.

## Adding a Skill

Create `.agents/skills/<skill-name>/SKILL.md` with YAML frontmatter:

```markdown
---
name: <skill-name>
description: What this skill does and when an agent should use it.
---
```

Keep `SKILL.md` concise and put bulky reference material in a `reference/` or `references/` subdirectory.
