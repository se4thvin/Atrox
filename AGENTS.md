# AGENTS.md

Instructions for AI coding agents working on the ATROX codebase.

- Read `docs/ARCHITECTURE.md` before changing code. Its dependency, state and local-LLM rules are not optional.
- Work items come from the board: https://github.com/users/se4thvin/projects/2. One issue per branch: `<type>/<issue>-<slug>`.
- Before opening a PR, all of these must pass locally:
  `uv run ruff check . && uv run ruff format --check . && uv run mypy src tests && uv run lint-imports && uv run pytest`
- Unit tests must not need network, Docker or a real model — use the fakes in `providers/fake.py`, `sandbox/fake.py` and the fake clock.
- Never add module-level mutable state, singletons, or boolean flags that encode a lifecycle; use `core.statemachine`.
- Keep PRs small and focused. Document decisions in the PR body and post progress on the issue.
