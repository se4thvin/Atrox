"""Matcher semantics and reading exit codes and output by the hook contract (no processes)."""

import json
from typing import Any

import pytest

from atrox.extensions.hooks import (
    MESSAGE_CHARS,
    HookCommand,
    HookEvent,
    HookRunResult,
    combine,
    matcher_error,
    matches,
    read_run,
)


@pytest.mark.parametrize(
    ("matcher", "value", "expected"),
    [
        ("", "bash", True),
        ("*", "anything", True),
        ("  ", None, True),
        ("bash", "bash", True),
        ("Bash", "bash", True),  # Claude Code spelling matches the ATROX tool
        ("Edit|Write", "write", True),
        ("Edit | Write", "edit", True),
        ("edit,write", "write", True),
        ("Edit|Write", "read", False),
        ("bash", "bash_extra", False),  # exact names, not prefixes
        ("mcp__github__.*", "mcp__github__create_issue", True),
        ("mcp__github__.*", "mcp__gitlab__create_issue", False),
        ("^read", "read", True),
        ("^read", "unread", False),
        ("Notebook.*", "notebook_edit", False),  # a regex is case-sensitive
        ("bash", None, False),
        ("(broken", "(broken", False),
    ],
)
def test_matcher_semantics(matcher: str, value: str | None, expected: bool) -> None:
    assert matches(matcher, value) is expected


def test_matcher_errors() -> None:
    assert matcher_error("Edit|Write") is None
    assert matcher_error("mcp__.*") is None
    assert matcher_error("(broken") is not None


def hook(event: HookEvent, name: str = "0") -> HookCommand:
    return HookCommand(id=f"user:{event.value}[{name}][0]", event=event, command="x")


def run(  # noqa: PLR0913 - one keyword per part of a run
    event: HookEvent,
    *,
    exit_code: int = 0,
    stdout: object = b"",
    stderr: bytes = b"",
    name: str = "0",
    timed_out: bool = False,
    truncated: bool = False,
) -> HookRunResult:
    out = stdout if isinstance(stdout, bytes) else json.dumps(stdout).encode()
    return read_run(
        hook(event, name),
        exit_code=exit_code,
        stdout=out,
        stderr=stderr,
        duration_s=0.25,
        timed_out=timed_out,
        truncated=truncated,
    )


PRE = HookEvent.PRE_TOOL_USE


def pre(decision: str, reason: str = "", name: str = "0", **extra: Any) -> HookRunResult:
    specific = {"hookEventName": "PreToolUse", "permissionDecision": decision, **extra}
    if reason:
        specific["permissionDecisionReason"] = reason
    return run(PRE, stdout={"hookSpecificOutput": specific}, name=name)


def test_exit_codes() -> None:
    ok = run(PRE, stdout=b"plain\n")
    assert (ok.status, ok.exit_code, ok.text, ok.duration_ms) == ("success", 0, "plain", 250)
    blocking = run(PRE, exit_code=2, stdout=b'{"ignored": true}', stderr=b"no pushes\n")
    assert (blocking.status, blocking.stderr, blocking.output) == ("blocking", "no pushes", None)
    failed = run(PRE, exit_code=1, stderr=b"boom")
    assert failed.status == "error"
    assert failed.message == "exited with status 1: boom"
    timeout = run(PRE, exit_code=-1, timed_out=True)
    assert timeout.status == "timeout"
    assert timeout.exit_code is None


@pytest.mark.parametrize(
    ("stdout", "problem"),
    [
        (b"{not json", "not valid JSON"),
        (b'{"a": 1} trailing', "not valid JSON"),
        (b'{"hookSpecificOutput": []}', "not an object"),
        (b'{"hookSpecificOutput": {"hookEventName": "Stop"}}', "is for `Stop`"),
        (b'{"hookSpecificOutput": {"updatedInput": "rm -rf"}}', "`updatedInput` is not an object"),
    ],
)
def test_malformed_json_output_is_an_error_and_is_not_used(stdout: bytes, problem: str) -> None:
    result = run(PRE, stdout=stdout)
    assert result.status == "error"
    assert result.message is not None
    assert problem in result.message
    assert combine(PRE, [result]).permission is None


def test_output_over_the_cap_is_not_read_as_json() -> None:
    result = run(PRE, stdout=b'{"decision": "block"', truncated=True)
    assert result.status == "error"
    assert "larger than the limit" in (result.message or "")


def test_long_messages_are_bounded() -> None:
    result = run(PRE, exit_code=2, stderr=b"x" * (MESSAGE_CHARS * 2))
    assert result.message is not None
    assert len(result.message) == MESSAGE_CHARS
    assert len(result.stderr) == MESSAGE_CHARS * 2  # the reason itself is capped downstream


def test_pre_tool_use_decisions_take_the_strongest() -> None:
    assert combine(PRE, []).permission is None
    allow_only = combine(PRE, [pre("allow", "fine")])
    assert (allow_only.permission, allow_only.permission_reason) == ("allow", "fine")
    asked = combine(PRE, [pre("allow", name="0"), pre("ask", "check it", name="1")])
    assert (asked.permission, asked.permission_reason) == ("ask", "check it")
    denied = combine(
        PRE, [pre("ask", "check", name="0"), pre("deny", "never", name="1"), pre("allow", name="2")]
    )
    assert (denied.permission, denied.permission_reason) == ("deny", "never")
    assert denied.deciders == (
        "user:PreToolUse[0][0]",
        "user:PreToolUse[1][0]",
        "user:PreToolUse[2][0]",
    )
    assert combine(PRE, [pre("defer")]).permission is None


def test_exit_two_on_pre_tool_use_denies_with_stderr() -> None:
    outcome = combine(PRE, [pre("allow"), run(PRE, exit_code=2, stderr=b"no", name="1")])
    assert (outcome.permission, outcome.permission_reason) == ("deny", "no")


def test_deprecated_top_level_decisions_still_count() -> None:
    approve = run(PRE, stdout={"decision": "approve", "reason": "ok"})
    block = run(PRE, stdout={"decision": "block", "reason": "no"}, name="1")
    assert combine(PRE, [approve]).permission == "allow"
    assert combine(PRE, [approve, block]).permission_reason == "no"


def test_updated_input_and_context() -> None:
    first = pre("allow", name="0", updatedInput={"command": "ls -la"}, additionalContext="one")
    second = pre("allow", name="1", updatedInput={"command": "rm"}, additionalContext="two")
    outcome = combine(PRE, [first, second])
    assert outcome.updated_input == {"command": "ls -la"}  # first in configuration order
    assert outcome.context == ("one", "two")


@pytest.mark.parametrize(
    "event",
    [
        HookEvent.USER_PROMPT_SUBMIT,
        HookEvent.POST_TOOL_USE,
        HookEvent.POST_TOOL_USE_FAILURE,
        HookEvent.STOP,
        HookEvent.PRE_COMPACT,
    ],
)
def test_events_that_block(event: HookEvent) -> None:
    by_exit = combine(event, [run(event, exit_code=2, stderr=b"held")])
    assert by_exit.blocked
    assert by_exit.reason == "held"
    by_json = combine(event, [run(event, stdout={"decision": "block", "reason": "because"})])
    assert by_json.reasons == ("because",)
    assert not combine(event, [run(event, stdout={"decision": "approve"})]).blocked


@pytest.mark.parametrize(
    "event", [HookEvent.SESSION_START, HookEvent.SESSION_END, HookEvent.NOTIFICATION]
)
def test_events_that_cannot_block(event: HookEvent) -> None:
    outcome = combine(
        event,
        [run(event, exit_code=2, stderr=b"x"), run(event, stdout={"decision": "block"}, name="1")],
    )
    assert not outcome.blocked
    assert outcome.permission is None


def test_plain_text_is_context_only_where_the_contract_says_so() -> None:
    for event in (HookEvent.USER_PROMPT_SUBMIT, HookEvent.SESSION_START):
        assert combine(event, [run(event, stdout=b"remember X\n")]).context == ("remember X",)
    for event in (HookEvent.PRE_TOOL_USE, HookEvent.POST_TOOL_USE, HookEvent.STOP):
        assert combine(event, [run(event, stdout=b"chatter")]).context == ()


def test_continue_false_stops_with_its_reason() -> None:
    outcome = combine(
        HookEvent.POST_TOOL_USE,
        [
            run(HookEvent.POST_TOOL_USE, stdout={"continue": False, "stopReason": "quota"}),
            run(HookEvent.POST_TOOL_USE, stdout={"continue": False}, name="1"),
        ],
    )
    assert outcome.stop
    assert outcome.stop_reason == "quota"


def test_system_message_and_suppress_output() -> None:
    result = run(HookEvent.STOP, stdout={"systemMessage": "lint failed", "suppressOutput": True})
    assert result.status == "success"
    assert result.system_message == "lint failed"
    assert not combine(HookEvent.STOP, [result]).blocked


def test_failed_runs_decide_nothing() -> None:
    outcome = combine(
        PRE,
        [
            run(PRE, exit_code=1, stdout=b'{"decision": "block"}'),
            run(PRE, exit_code=-1, timed_out=True, name="1"),
        ],
    )
    assert outcome.permission is None
    assert outcome.deciders == ()
