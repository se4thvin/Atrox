"""Taint tracking: which outputs are untrusted, and the one-way session state."""

from pathlib import Path
from typing import Any

import pytest

from atrox.core import FakeClock, IllegalTransition, SessionId
from atrox.core.errors import AuditError
from atrox.events import ErrorEvent, EventBus, SessionTainted
from atrox.goals.tools import GOAL_TOOL_NAMES
from atrox.safety import (
    Actor,
    AuditLog,
    TaintKind,
    TaintSource,
    TaintSources,
    TaintState,
    TaintTracker,
)
from atrox.safety.taint import DEFAULT_TRUSTED_TOOLS, TAINT_TRANSITIONS

SESSION = SessionId("ses_taint")


def bash(command: str) -> tuple[str, dict[str, Any]]:
    return "bash", {"command": command}


# --- classification --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        ("read", {"path": "README.md"}),
        ("write", {"path": "a.txt", "content": "x"}),
        ("edit", {"path": "a.txt", "old": "x", "new": "y"}),
        ("grep", {"pattern": "x"}),
        ("glob", {"pattern": "*.py"}),
        ("todo", {}),
        ("memory_read", {"id": "n"}),
        ("memory_search", {"query": "x"}),
        ("memory_write", {}),
        ("tool_search", {"query": "github"}),
        ("skill", {"name": "x"}),
        bash("ls -la && pytest -q"),
        bash("git status && git log --oneline -3 && git commit -m 'x'"),
        bash("pip --version"),
    ],
)
def test_the_workspace_tools_and_local_commands_are_trusted(
    tool: str, arguments: dict[str, Any]
) -> None:
    assert TaintSources().classify(tool, arguments) is None


def test_the_goal_tools_answer_with_harness_text_and_do_not_taint() -> None:
    """#127: ``sleep`` and ``wait_for_job`` were missing, so waiting tainted a goal."""
    assert GOAL_TOOL_NAMES <= DEFAULT_TRUSTED_TOOLS
    sources = TaintSources()
    assert sources.classify("sleep", {"duration_s": 60, "reason": "later"}) is None
    assert sources.classify("wait_for_job", {"job_id": "job-1", "reason": "x"}) is None


@pytest.mark.parametrize(
    "command",
    [
        "curl -s https://example.com/page",
        "wget -qO- https://example.com",
        "git clone https://github.com/someone/repo",
        "git fetch origin && git log origin/main",
        "git pull",
        "cd x && git -C sub submodule update --init",
        "gh issue view 12",
        "glab mr view 3",
        "ssh host cat /etc/motd",
        "rsync -a host:/srv/data .",
        "http GET example.com",
        "lynx -dump https://example.com",
        "cat < /dev/tcp/example.com/80",
        "echo $(curl -s https://example.com)",
        "bash -c 'wget https://example.com/x'",
        "sudo -u nobody curl https://example.com",
    ],
)
def test_shell_commands_that_fetch_network_content_taint(command: str) -> None:
    source = TaintSources().classify(*bash(command), tool_call_id="call_1")
    assert source is not None
    assert source.kind is TaintKind.SHELL
    assert source.name == "bash"
    assert source.tool_call_id == "call_1"


def test_a_shell_line_that_cannot_be_read_taints_conservatively() -> None:
    source = TaintSources().classify(*bash("f() { curl x; }; f"))
    assert source is not None
    assert "could not be read" in source.detail


def test_mcp_tools_taint_unless_the_user_trusts_them() -> None:
    source = TaintSources().classify("mcp__github__get_issue", {"number": 1})
    assert source is not None
    assert source.kind is TaintKind.MCP
    assert "'github'" in source.detail

    trusted = TaintSources(["mcp__docs__*"])
    assert trusted.classify("mcp__docs__search", {}) is None
    assert trusted.classify("mcp__docsx__search", {}) is not None
    assert trusted.user_trusted("mcp__docs__search")


@pytest.mark.parametrize("tool", ["web_fetch", "web_search", "fetch", "plugin_thing"])
def test_web_and_unknown_tools_taint(tool: str) -> None:
    source = TaintSources().classify(tool, {"url": "https://example.com"})
    assert source is not None
    assert source.kind is TaintKind.TOOL
    assert TaintSources(["web_*"]).classify("web_fetch", {}) is None


def test_the_user_may_trust_the_shell_too() -> None:
    assert TaintSources(["bash"]).classify(*bash("curl https://example.com")) is None


def test_an_untrusted_workspace_is_a_source() -> None:
    source = TaintSources.workspace("/work/repo")
    assert (source.kind, source.name) == (TaintKind.WORKSPACE, "/work/repo")


def test_sources_round_trip_as_json() -> None:
    source = TaintSource(TaintKind.MCP, "mcp__x__y", "why", "call_9")
    assert TaintSource.from_json(source.to_json()) == source
    assert source.describe() == "mcp mcp__x__y: why"
    with pytest.raises(ValueError, match="kind, name and detail"):
        TaintSource.from_json({"kind": "mcp", "name": 3, "detail": "x"})
    with pytest.raises(ValueError, match="tool_call_id"):
        TaintSource.from_json({"kind": "mcp", "name": "n", "detail": "x", "tool_call_id": 1})
    with pytest.raises(ValueError, match="nonsense"):
        TaintSource.from_json({"kind": "nonsense", "name": "n", "detail": "x"})


# --- the tracker -----------------------------------------------------------------------


def tracker(
    tmp_path: Path, *, initial: TaintSource | None = None, inherited: bool = False
) -> tuple[TaintTracker, EventBus, AuditLog]:
    clock = FakeClock()
    bus = EventBus(SESSION, clock)
    audit = AuditLog(tmp_path / "audit", clock=clock, workspace_id="ws_test")
    return (
        TaintTracker(
            TaintSources(),
            bus=bus,
            session_id=SESSION,
            audit=audit,
            initial=initial,
            inherited=inherited,
        ),
        bus,
        audit,
    )


def test_the_taint_machine_is_one_way() -> None:
    assert TAINT_TRANSITIONS[TaintState.CLEAN] == frozenset({TaintState.TAINTED})
    assert TAINT_TRANSITIONS[TaintState.TAINTED] == frozenset()


def test_observing_an_untrusted_call_taints_once_publishes_and_audits(tmp_path: Path) -> None:
    taint, bus, audit = tracker(tmp_path)
    events = bus.subscribe()
    assert taint.observe("read", {"path": "x"}) is None
    assert not taint.machine.can(TaintState.CLEAN)

    first = taint.observe("mcp__web__fetch", {}, tool_call_id="call_1")
    second = taint.observe(*bash("curl https://example.com"), tool_call_id="call_2")

    assert first is not None
    assert second is not None
    assert (taint.tainted, taint.source, taint.machine.state) == (
        True,
        first,
        TaintState.TAINTED,
    )
    with pytest.raises(IllegalTransition):
        taint.machine.transition(TaintState.CLEAN)
    published = [e.event for e in events.drain() if isinstance(e.event, SessionTainted)]
    assert published == [
        SessionTainted(
            source_kind="mcp",
            source="mcp__web__fetch",
            detail=first.detail,
            tool_call_id="call_1",
        )
    ]
    (record,) = [r for r in audit.records() if r.action == "session.tainted"]
    assert record.actor is Actor.RULE
    assert record.session_id == SESSION
    assert record.details["kind"] == "mcp"
    assert record.details["tool_call_id"] == "call_1"
    assert record.details["guardrails"] == "on"


def test_listeners_are_called_once_when_their_condition_first_holds(tmp_path: Path) -> None:
    taint, _, _ = tracker(tmp_path)
    tainted: list[TaintSource] = []
    gated: list[TaintSource] = []
    taint.set_gating(False)
    taint.when_tainted(tainted.append)
    taint.when_gated(gated.append)

    source = TaintSource(TaintKind.TOOL, "web_fetch", "why")
    assert taint.taint(source)
    assert not taint.taint(TaintSource(TaintKind.TOOL, "other", "why"))
    assert (tainted, gated) == ([source], [])

    taint.set_gating(True)
    taint.set_gating(False)
    taint.set_gating(True)
    assert gated == [source]

    late: list[TaintSource] = []
    taint.when_tainted(late.append)
    taint.when_gated(late.append)
    assert late == [source, source]


def test_with_guardrails_off_the_taint_is_tracked_but_not_gated(tmp_path: Path) -> None:
    taint, bus, audit = tracker(tmp_path)
    events = bus.subscribe()
    taint.set_gating(False)
    taint.observe("web_fetch", {})
    (event,) = [e.event for e in events.drain() if isinstance(e.event, SessionTainted)]
    assert event.gated is False
    assert taint.tainted
    assert not taint.gating
    (record,) = [r for r in audit.records() if r.action == "session.tainted"]
    assert record.details["guardrails"] == "off"


def test_a_session_tainted_from_the_start_is_announced_once(tmp_path: Path) -> None:
    source = TaintSource(TaintKind.MCP, "mcp__x__y", "why", "call_old")
    taint, bus, audit = tracker(tmp_path, initial=source, inherited=True)
    events = bus.subscribe()
    assert taint.tainted
    assert taint.source == source
    assert events.drain() == []

    taint.announce()
    taint.announce()

    (event,) = [e.event for e in events.drain()]
    assert isinstance(event, SessionTainted)
    assert event.inherited is True
    assert len([r for r in audit.records() if r.action == "session.tainted"]) == 1


def test_a_failed_audit_write_does_not_stop_the_taint(tmp_path: Path) -> None:
    class Broken(AuditLog):
        def append(self, **fields: Any) -> Any:
            raise AuditError("disk full")

    clock = FakeClock()
    bus = EventBus(SESSION, clock)
    events = bus.subscribe()
    taint = TaintTracker(
        TaintSources(),
        bus=bus,
        session_id=SESSION,
        audit=Broken(tmp_path / "audit", clock=clock, workspace_id="ws"),
    )
    taint.observe("web_fetch", {})
    assert taint.tainted
    errors = [e.event for e in events.drain() if isinstance(e.event, ErrorEvent)]
    assert [e.code for e in errors] == ["taint.audit_failed"]


def test_a_tracker_without_an_audit_log_still_publishes() -> None:
    bus = EventBus(SESSION, FakeClock())
    events = bus.subscribe()
    taint = TaintTracker(TaintSources(), bus=bus, session_id=SESSION)
    long = "x" * 1000
    taint.taint(TaintSource(TaintKind.TOOL, "web_fetch", long))
    (event,) = [e.event for e in events.drain()]
    assert isinstance(event, SessionTainted)
    assert len(event.detail) == 300
    assert taint.sources.classify("read", {}) is None
