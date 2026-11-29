"""The goal file format: parsing, validation, the canonical form and the digest."""

import pytest
from goals_fixtures import SCRIPT, new_spec

from atrox.goals import (
    Budgets,
    GoalFileError,
    definition_digest,
    format_duration,
    parse_duration,
    parse_goal,
    render_goal,
)

GOAL_ID = "goal_01JDV5Q8K0000000000000000D"

FILE = f"""---
id: {GOAL_ID}
title: Make the test suite pass
created: 2026-11-29T12:00:00Z
status: working
verify: verify.sh
verify_timeout: 5m
budgets:
  wall_clock: 1h30m
  tokens: 2M
  max_sessions: 7
  session_steps: 40
---

# Objective

The tests fail since the refactoring.
Make them pass again.

# Success criteria

- `pytest` passes
- no test is skipped
  or deleted

# Notes

Use the fixtures in tests/conftest.py.
"""


def test_parse_reads_every_field() -> None:
    spec = parse_goal(FILE)
    assert spec.goal_id == GOAL_ID
    assert spec.title == "Make the test suite pass"
    assert spec.status == "working"
    assert spec.objective == "The tests fail since the refactoring.\nMake them pass again."
    assert spec.criteria == ("`pytest` passes", "no test is skipped or deleted")
    assert spec.notes == "Use the fixtures in tests/conftest.py."
    assert spec.has_verifier
    assert spec.budgets == Budgets(
        wall_clock_s=5400,
        tokens=2_000_000,
        max_sessions=7,
        session_steps=40,
        verify_timeout_s=300,
    )


def test_render_is_canonical_and_round_trips() -> None:
    spec = parse_goal(FILE)
    text = render_goal(spec, status="working")
    again = parse_goal(text)
    assert again == spec
    assert render_goal(again, status="working") == text
    assert "status:" not in render_goal(spec)


def test_digest_ignores_the_status_but_not_the_definition_or_script() -> None:
    spec = new_spec()
    base = definition_digest(spec, SCRIPT)
    assert definition_digest(spec.with_status("blocked"), SCRIPT) == base
    assert definition_digest(spec, SCRIPT + b"exit 0\n") != base
    changed = parse_goal(render_goal(spec).replace("pytest passes", "pytest runs"))
    assert definition_digest(changed, SCRIPT) != base


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (("budgets:\n  wall_clock", "budgets:\n  wallclock"), "unknown budget"),
        (("verify: verify.sh", "verify: check.sh"), "verify must be"),
        (("title: Make", "colour: red\ntitle: Make"), "unknown key"),
        (("# Notes", "# Ideas"), "unknown section"),
        (("- `pytest` passes\n- no test is skipped\n  or deleted\n", ""), "success criterion"),
        ((f"id: {GOAL_ID}", "id: goal_nope"), "not a goal id"),
        (("tokens: 2M", "tokens: lots"), "not a token count"),
        (("max_sessions: 7", "max_sessions: 0"), "between"),
    ],
)
def test_invalid_files_are_refused(change: tuple[str, str], message: str) -> None:
    with pytest.raises(GoalFileError, match=message):
        parse_goal(FILE.replace(*change))


def test_unclosed_frontmatter_is_refused() -> None:
    with pytest.raises(GoalFileError, match="not closed"):
        parse_goal("---\nid: x\n")


@pytest.mark.parametrize(
    ("text", "seconds"), [("90", 90), ("90s", 90), ("10m", 600), ("1h30m", 5400), ("2d", 172800)]
)
def test_durations(text: str, seconds: int) -> None:
    assert parse_duration(text) == seconds
    assert parse_duration(format_duration(seconds)) == seconds


def test_bad_duration() -> None:
    with pytest.raises(GoalFileError):
        parse_duration("soon")
