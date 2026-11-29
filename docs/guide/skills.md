# Skills and AGENTS.md

## AGENTS.md

[AGENTS.md](https://agents.md) is a plain Markdown file that tells a coding agent how
to work on a project: how to build, test, lint, what to avoid. ATROX loads it into
the prompt once, at session start:

- the **nearest** file at or above the workspace root (inside a git repository, up
  to its root), preferring `AGENTS.md`, then `CLAUDE.md`, then `GEMINI.md`;
- a **list** of the nested ones below the workspace, by path only; the agent is told
  to read the closest one before working in such a directory.

Instructions are content, not configuration: they are loaded for untrusted projects
too, inside a block marked as project-provided, and cannot change any setting or
permission. The agent may only *propose* changes to them (a write to `AGENTS.md`
always asks). `atrox doctor` shows which file a session here would load.

## Agent Skills

A skill is a directory with a `SKILL.md` (YAML frontmatter with `name` and
`description`, then Markdown instructions) and optional `scripts/`, `references/`
and `assets/`, as in the [Agent Skills standard](https://agentskills.io). Skills
written for Claude Code, Codex or opencode work unchanged.

```text
~/.atrox/skills/release-notes/
  SKILL.md
  scripts/collect.sh
```

```markdown
---
name: release-notes
description: Write release notes from the git log since the last tag.
---

Run `scripts/collect.sh`, group the commits by type, and write CHANGELOG entries
in Keep a Changelog format.
```

Only the name and description of each skill are in the prompt. When a task matches,
the model calls the `skill` tool to load the instructions, and opens bundled files
with `read` and `bash`.

### Where skills are found

Highest precedence first:

| Root | Scope |
|---|---|
| `<project>/.agents/skills` | project |
| `<project>/.claude/skills` | project |
| `<project>/.atrox/skills` | project |
| `~/.atrox/skills` | user |
| `~/.agents/skills` | user |
| `~/.claude/skills` | user |
| installed plugins | namespaced `plugin:skill` |

A project skill overrides a user skill of the same name. **Project skills load only
once you trust the project** (`atrox trust`): they are instructions written by
whoever wrote the repository. Until then they are listed as held back.

```bash
atrox skills list          # the skills a session here would have, and those held back (--json)
```

`/skills` in the TUI shows the same. `[skills] enabled = false` turns skills off.
