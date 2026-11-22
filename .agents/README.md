# `.agents` Workspace Customizations

This directory holds version-controlled AI customizations for the `Vision` repository.

## Structure

- `rules/` — Markdown rule files (`*.md`) applied across the workspace.
  - `rules.md` — Core coding, security, git, and verification rules.
- `skills/` — Modular, on-demand skills (`<skill-name>/SKILL.md`) for repeatable project workflows.

## Adding a Skill

Create `.agents/skills/<skill-name>/SKILL.md` with YAML frontmatter:

```markdown
---
name: <skill-name>
description: What this skill does and when an agent should use it.
---
```

Keep `SKILL.md` concise and put bulky reference material in a `references/` subdirectory.
