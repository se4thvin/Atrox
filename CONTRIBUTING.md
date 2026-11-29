# Contributing to ATROX

Thanks for helping. Read `docs/ARCHITECTURE.md` first — it is the contract every change must follow — and `docs/DESIGN.md` for the why.

## Setup

```bash
uv sync                       # creates .venv with the dev tools (Python 3.12, see .python-version)
uv run pytest                 # unit tests (no Docker, no model needed); add --cov for coverage
uv run ruff check . && uv run ruff format --check .
uv run mypy src tests
uv run lint-imports           # layer + cycle rules
```

Integration tests are skipped unless enabled: `uv run pytest --run-docker` (needs Docker; or `ATROX_RUN_DOCKER=1`) and `uv run pytest --run-llm` (needs an OpenAI-compatible server at `ATROX_TEST_BASE_URL`, default `http://localhost:1234/v1`; optional `ATROX_TEST_MODEL` and `ATROX_TEST_CONTEXT_TOKENS`; or `ATROX_RUN_LLM=1`) and `uv run pytest --run-anthropic` (calls the Claude API and costs money; needs `ANTHROPIC_API_KEY`; optional `ATROX_TEST_ANTHROPIC_MODEL`, default `claude-haiku-5-5`; or `ATROX_RUN_ANTHROPIC=1`). Add `-m docker` / `-m llm` / `-m anthropic` to run only those tests. The compaction end-to-end test (`tests/engine/test_engine_compaction_llm.py`, a few minutes on a local model) needs at least 14K tokens of context loaded; run it with `-s` to see its cache figures. LM Studio reports no cached tokens, so measure prompt-cache reuse against llama-server.

Evals (`evals/README.md`) measure the agent itself: `uv run atrox eval run --suite protocol --repeat 3` runs the tool-protocol tasks against the configured model in the Docker sandbox and prints pass rates with confidence intervals; `uv run atrox eval compare <before> <after>` compares two runs. Run them before and after a change to the prompt, the tools or the loop. `--replay` needs neither a model nor Docker and is what CI runs. `uv run atrox eval tbench --subset 5` runs Terminal-Bench tasks through Harbor (needs `uv sync --extra tbench`, Python 3.12+ and Docker; see `evals/README.md`).

## Documentation

The user guide is in `docs/guide/`. `docs/guide/config-reference.md` is generated from the configuration models in `atrox.core.config`: after changing a config model or its docstring, run `uv run python scripts/config_reference.py`. `tests/test_docs.py` fails when the reference is stale, when a relative link or `#anchor` in any Markdown file does not resolve, or when a TUI slash command or an `atrox` subcommand is missing from the guide. User-visible changes get a line in `CHANGELOG.md` under `Unreleased`. Releases are described in `docs/RELEASING.md`.

## Workflow

1. Every change starts from an issue on the [ATROX board](https://github.com/users/se4thvin/projects/2).
2. Branch from `main`: `<type>/<issue>-<slug>`, e.g. `feat/12-tool-call-repair`. Types: `feat`, `fix`, `docs`, `refactor`, `test`, `chore`, `ci`.
3. Small PRs: one issue, ideally < 600 changed lines. Split larger work.
4. PR title in Conventional Commits form; body says `Closes #<issue>`, what changed, how it was tested.
5. CI must be green and the PR reviewed before merge. PRs are squash-merged.

## Code rules (summary — the full list is in ARCHITECTURE.md)

- Layers import downward only; L3 peers never import each other; no cycles.
- No module-level mutable state, no singletons; dependencies come in through constructors typed as protocols.
- Lifecycles are explicit `StateMachine`s with a transition table — no state hidden in boolean flags.
- Fully typed (`mypy --strict`), docstrings on public classes and functions.
- Keep the local-LLM rules: append-only history, frozen prompt prefix, deterministic serialisation, all tool output through the output pipeline.
- No print statements in library code; emit events.

## Reviewing

Reviewers check, in order: correctness and tests; architecture rules; local-LLM rules; failure handling (timeouts, cancellation, crash safety); readability. Request changes for any rule break, however small.
