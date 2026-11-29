"""The ``explore`` subagent: isolation, read-only tools, caps, report, events, cancel, resume."""

import asyncio
import dataclasses
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import pytest
from engine_fixtures import (
    CREATED_AT,
    MODEL,
    GateTool,
    assert_valid_history,
    fixed_ids,
    simple_spec,
    wait_until,
)

from atrox.context import MemoryOutputSink, OutputPipeline
from atrox.core import (
    ContextConfig,
    EngineConfig,
    ExploreConfig,
    FakeClock,
    SessionId,
    SystemMessage,
    ToolCallId,
    ToolCallPart,
    ToolMessage,
    ToolResult,
    TurnId,
    Usage,
    UserMessage,
)
from atrox.core.testing import assert_transition_table
from atrox.engine import (
    CANCELLED_TEXT,
    EXPLORE_SYSTEM_PROMPT,
    EXPLORE_TRANSITIONS,
    Agent,
    AgentDeps,
    ApprovalGate,
    ApprovalRequest,
    ApprovalVerdict,
    ExploreDeps,
    ExploreGate,
    ExploreState,
    ExploreTool,
    LoopState,
    ReadOnlyBash,
    SessionHeader,
    SessionLog,
    SessionStore,
    StaticSlot,
    TaintRelay,
    build_prefix,
    cap_report,
    new_explore_machine,
)
from atrox.events import (
    Event,
    EventBus,
    SessionStarted,
    SubagentEnded,
    SubagentEvent,
    SubagentStarted,
    ToolCallCompleted,
    ToolCallDenied,
    decode,
    encode,
)
from atrox.events.types import Envelope
from atrox.extensions.hooks import HookEvent, HookOutcome
from atrox.providers import (
    QWEN3,
    ModelProfile,
    ReasoningDelta,
    ThinkingEffort,
    estimate_text_tokens,
)
from atrox.providers.fake import RawToolCall, ScriptedProvider, ScriptStep, response
from atrox.safety import TaintSources, TaintTracker
from atrox.tools import (
    BaseTool,
    BashTool,
    GlobTool,
    GrepTool,
    ReadTool,
    Tool,
    ToolContext,
    default_registry,
)
from atrox.tools.testing import FakeSandbox

PARENT: Final[SessionId] = SessionId("ses_parent")
FILES: Final[dict[str, str]] = {
    "src/retry.py": "DELAY_S = 2.5\n\ndef backoff(n):\n    return DELAY_S * n\n",
    "README.md": "# demo\n",
}
REPORT: Final[str] = "## Answer\nThe delay is DELAY_S.\n\n## Evidence\n- `src/retry.py:1` - DELAY_S"


def call(name: str, **arguments: Any) -> RawToolCall:
    return RawToolCall(name, json.dumps(arguments))


def explore(task: str = "Where is the retry delay set?", **more: Any) -> RawToolCall:
    return call("explore", task=task, **more)


@dataclass
class Relay:
    """A taint tracker that records what it is told."""

    seen: list[tuple[str, dict[str, Any], str | None]] = field(default_factory=list)

    def observe(
        self,
        tool: str,
        arguments: Mapping[str, Any],
        *,
        tool_call_id: str | None = None,
        paths: Sequence[str] = (),
    ) -> object:
        self.seen.append((tool, dict(arguments), tool_call_id))
        return None


class AskingGate:
    """A parent gate that wants a person for every call and records what it saw."""

    def __init__(self) -> None:
        self.checked: list[str] = []

    async def check(self, request: ApprovalRequest) -> ApprovalVerdict:
        self.checked.append(request.call.name)
        return ApprovalVerdict.ask(rule="test.ask", reason="a person decides")

    async def wait(self, request: ApprovalRequest, approval_id: str) -> ApprovalVerdict:
        return ApprovalVerdict.allow(by="user")


@dataclass
class Rig:
    agent: Agent
    tool: ExploreTool
    provider: ScriptedProvider
    sandbox: FakeSandbox
    bus: EventBus
    clock: FakeClock
    envelopes: list[Envelope] = field(default_factory=list)

    def drain(self) -> list[Envelope]:
        self.envelopes.extend(self._subscription.drain())
        return self.envelopes

    def events(self) -> list[Event]:
        return [envelope.event for envelope in self.drain()]

    def of(self, kind: type[Any]) -> list[Any]:
        return [event for event in self.events() if isinstance(event, kind)]

    def child_events(self) -> list[Event]:
        return [decode(json.dumps(event.envelope)).event for event in self.of(SubagentEvent)]

    _subscription: Any = None


def make_rig(  # noqa: PLR0913 - one keyword per thing a test changes
    scripts: Iterable[Sequence[ScriptStep]],
    *,
    settings: ExploreConfig | None = None,
    child_tools: Sequence[Tool] | None = None,
    approval: ApprovalGate | None = None,
    store: SessionStore | None = None,
    log: SessionLog | None = None,
    taint: TaintRelay | None = None,
    engine: EngineConfig | None = None,
    history: Sequence[Any] = (),
    header: SessionHeader | None = None,
    agents_md: str | None = None,
    hooks: Any = None,
    profile: ModelProfile | None = None,
) -> Rig:
    clock = FakeClock()
    sandbox = FakeSandbox(FILES, clock=clock)
    provider = ScriptedProvider(scripts, clock=clock)
    bus = EventBus(PARENT, clock)
    subscription = bus.subscribe(name="test", maxsize=100_000)
    context = ContextConfig()
    pipeline = OutputPipeline(context, MemoryOutputSink("/workspace/.agent/logs/out"))
    tool = ExploreTool(
        ExploreDeps(
            provider=provider,
            bus=bus,
            clock=clock,
            ids=fixed_ids(),
            pipeline=pipeline,
            tools=(
                child_tools
                if child_tools is not None
                else (ReadTool(), GrepTool(), GlobTool(), BashTool())
            ),
            parent_session_id=PARENT,
            model=MODEL,
            settings=settings if settings is not None else ExploreConfig(),
            context=context,
            approval=approval,
            store=store,
            workspace="/workspace",
            agents_md=StaticSlot(agents_md) if agents_md is not None else None,
            taint=taint,
            hooks=hooks,
            profile=profile,
        )
    )
    registry = default_registry().extended((tool,))
    header = (
        header
        if header is not None
        else SessionHeader(
            session_id=PARENT,
            created_at=CREATED_AT,
            model=MODEL,
            prefix=build_prefix(registry.specs()),
            workspace="/workspace",
        )
    )
    deps = AgentDeps(
        provider=provider,
        registry=registry,
        tool_context=ToolContext(backend=sandbox.backend, clock=clock),
        pipeline=pipeline,
        bus=bus,
        clock=clock,
        ids=fixed_ids(),
        config=engine if engine is not None else EngineConfig(),
        context=context,
    )
    agent = Agent(deps, header, history=history, log=log, resumed=bool(history))
    rig = Rig(agent=agent, tool=tool, provider=provider, sandbox=sandbox, bus=bus, clock=clock)
    rig._subscription = subscription
    return rig


def system_of(messages: Sequence[Any]) -> str:
    first = messages[0]
    assert isinstance(first, SystemMessage)
    return first.text


def explore_result(rig: Rig) -> ToolMessage:
    results = [m for m in rig.agent.history if isinstance(m, ToolMessage)]
    assert len(results) == 1
    return results[0]


# --- the state machine --------------------------------------------------------------


def test_explore_machine_walks_its_table() -> None:
    assert_transition_table(new_explore_machine, EXPLORE_TRANSITIONS)


# --- isolation ----------------------------------------------------------------------


async def test_the_helper_works_in_a_fresh_context_and_only_its_report_comes_back() -> None:
    rig = make_rig(
        [
            response("Let me ask the helper.", tool_calls=[explore(paths=["src"])]),
            response(tool_calls=[call("grep", pattern="DELAY")]),
            response(tool_calls=[call("read", path="src/retry.py")]),
            response(REPORT),
            response("The delay is 2.5 s, set in src/retry.py."),
        ]
    )

    result = await rig.agent.run_turn("What is the retry delay?")

    assert result.completed
    assert result.text == "The delay is 2.5 s, set in src/retry.py."
    calls = rig.provider.calls
    # The helper's requests: its own prompt, its own tools, the task, no parent history.
    for child in calls[1:4]:
        assert system_of(child.messages) == EXPLORE_SYSTEM_PROMPT
        assert [spec.name for spec in child.tools] == ["read", "grep", "glob", "bash"]
        assert not any("What is the retry delay?" in m.text for m in child.messages[1:])
    task = calls[1].messages[1]
    assert isinstance(task, UserMessage)
    assert "Where is the retry delay set?" in task.text
    assert "`src`" in task.text
    # The parent's next request has the report, not what the helper read.
    parent_next = calls[4].messages
    assert system_of(parent_next) != EXPLORE_SYSTEM_PROMPT
    assert not any("def backoff" in m.text for m in parent_next)
    report = explore_result(rig)
    assert report.text.startswith(REPORT)
    assert "[explore: completed, 3 steps, 2 tool calls]" in report.text
    assert not report.is_error
    assert_valid_history(rig.agent.history)
    assert len(rig.agent.history) == 4  # user, call, report, answer


async def test_the_helper_prompt_takes_agents_md_only_when_asked() -> None:
    off = make_rig([], agents_md="Use pnpm.")
    on = make_rig([], agents_md="Use pnpm.", settings=ExploreConfig(agents_md=True))

    assert "Use pnpm." not in off.tool.child_system_prompt
    assert "Use pnpm." in on.tool.child_system_prompt
    assert off.tool.child_system_prompt.startswith(EXPLORE_SYSTEM_PROMPT.strip())


def test_the_explore_tool_is_read_only_and_bounded_by_its_settings() -> None:
    rig = make_rig([], settings=ExploreConfig(max_steps=7))

    assert rig.tool.read_only
    assert not rig.tool.is_outward_facing
    schema = rig.tool.spec.parameters
    assert schema["required"] == ["task"]
    assert schema["properties"]["max_steps"]["maximum"] == 7


# --- read-only tools and no nesting -------------------------------------------------


def test_the_helper_gets_read_only_tools_and_no_explore() -> None:
    rig = make_rig([])
    child = ExploreTool(
        ExploreDeps(
            provider=rig.provider,
            bus=rig.bus,
            clock=rig.clock,
            ids=fixed_ids(),
            pipeline=OutputPipeline(ContextConfig(), MemoryOutputSink("/x")),
            tools=(*default_registry(), rig.tool),
            parent_session_id=PARENT,
            model=MODEL,
        )
    )

    assert child.child_tools == ("bash", "read", "grep", "glob")


async def test_a_write_or_a_mutating_command_is_refused_and_changes_nothing() -> None:
    rig = make_rig(
        [
            response(tool_calls=[explore()]),
            response(
                tool_calls=[
                    call("write", path="README.md", content="pwned"),
                    call("bash", command="rm -rf src"),
                    call("bash", command="ls src | wc -l"),
                ]
            ),
            response(tool_calls=[call("explore", task="nested?")]),
            response(REPORT),
            response("done"),
        ]
    )

    await rig.agent.run_turn("go")

    assert rig.sandbox.text("README.md") == "# demo\n"
    assert rig.sandbox.text("src/retry.py") == FILES["src/retry.py"]
    child = rig.child_events()
    completed = {e.tool_call_id: e for e in child if isinstance(e, ToolCallCompleted)}
    denied = [e for e in child if isinstance(e, ToolCallDenied)]
    assert [d.rule for d in denied] == ["explore.read_only_command"]
    assert "explore helper's bash runs only" in denied[0].reason
    unknown = [e for e in completed.values() if e.name in ("write", "explore")]
    assert len(unknown) == 2
    assert all(e.is_error and "unknown tool" in e.content.lower() for e in unknown)
    ran = [c.cmd for c in rig.sandbox.backend.calls if isinstance(c.cmd, str)]
    assert any("ls src | wc -l" in cmd for cmd in ran)
    assert not any("rm -rf" in cmd for cmd in ran)


async def test_the_parents_gate_decides_and_a_question_for_a_person_becomes_a_denial() -> None:
    gate = AskingGate()
    rig = make_rig(
        [
            response(tool_calls=[explore()]),
            response(tool_calls=[call("read", path="README.md")]),
            response(REPORT),
            response("done"),
        ],
        approval=gate,
    )

    await rig.agent.run_turn("go")

    assert gate.checked == ["read"]
    (denied,) = [e for e in rig.child_events() if isinstance(e, ToolCallDenied)]
    assert denied.rule == "test.ask"
    assert "cannot ask" in denied.reason


async def test_the_gate_refuses_tools_that_are_not_read_only_and_everything_when_reporting() -> (
    None
):
    machine = new_explore_machine()
    gate = ExploreGate(None, machine)

    def request(tool: Tool, **arguments: Any) -> ApprovalRequest:
        return ApprovalRequest(
            turn_id=TurnId("turn_1"),
            call=ToolCallPart(
                id=ToolCallId("c1"), name=tool.spec.name, arguments=json.dumps(arguments)
            ),
            tool=tool,
            arguments=arguments,
        )

    write = default_registry().get("write")
    assert (await gate.check(request(write, path="a", content="b"))).rule == "explore.read_only"
    assert (await gate.check(request(ReadTool(), path="a"))).rule == "explore.read_only"
    assert (await gate.check(request(ReadTool(), path="a"))).outcome.value == "allow"
    machine.transition(ExploreState.REPORTING)
    verdict = await gate.check(request(ReadTool(), path="a"))
    assert verdict.outcome.value == "deny"
    assert verdict.rule == "explore.reporting"
    assert (await gate.wait(request(ReadTool(), path="a"), "a1")).outcome.value == "deny"


async def test_read_only_bash_runs_readers_and_refuses_the_rest() -> None:
    sandbox = FakeSandbox(FILES)
    ctx = ToolContext(backend=sandbox.backend, clock=FakeClock())
    bash = ReadOnlyBash(BashTool())

    assert bash.read_only
    assert set(bash.spec.parameters["properties"]) == {"command", "timeout_s"}
    refused = await bash.run({"command": 'python -c \'open("x","w")\''}, ctx)
    assert refused.is_error
    assert "`python` is not one of the allowed commands" in refused.content
    assert not sandbox.backend.calls
    ran = await bash.run({"command": "ls src"}, ctx)
    assert not ran.is_error
    (ran_call,) = sandbox.backend.calls
    command = str(ran_call.cmd)
    # git's repository settings that can run programs are switched off first.
    assert command.endswith("ls src")
    assert "core.fsmonitor" in command
    assert "--no-ext-diff --no-textconv" in command


# --- caps and the report --------------------------------------------------------------


async def test_a_helper_stopped_by_its_step_cap_is_asked_for_its_report() -> None:
    rig = make_rig(
        [
            # Three steps in all: two to explore, the last one for the report.
            response(tool_calls=[explore(max_steps=3)]),
            response(tool_calls=[call("grep", pattern="DELAY")]),
            response(tool_calls=[call("read", path="src/retry.py")]),
            response(REPORT),
            response("done"),
        ]
    )

    await rig.agent.run_turn("go")

    report = explore_result(rig)
    assert report.text.startswith(REPORT)
    assert "[explore: step_limit, 3 steps, 2 tool calls]" in report.text
    report_turn = rig.provider.calls[3].messages
    assert "Exploring is over (you used all your steps)" in report_turn[-1].text
    (ended,) = rig.of(SubagentEnded)
    assert ended.reason == "step_limit"
    assert ended.steps == 3


async def test_without_any_report_the_harness_writes_one() -> None:
    always_calling = response(tool_calls=[call("glob", pattern="*")])
    rig = make_rig(
        [
            response(tool_calls=[explore(max_steps=2)]),
            response(tool_calls=[call("grep", pattern="DELAY")]),
            # The report turn has the one step left: its call is refused.
            always_calling,
            response("I could not get an answer."),
        ]
    )

    await rig.agent.run_turn("go")

    denied = [e for e in rig.child_events() if isinstance(e, ToolCallDenied)]
    assert [d.rule for d in denied] == ["explore.reporting"]
    assert rig.provider.remaining == 0

    report = explore_result(rig)
    assert report.is_error
    assert report.text.startswith("The explore helper stopped without a report (step_limit")
    assert "- grep: pattern=DELAY" in report.text
    (ended,) = rig.of(SubagentEnded)
    assert (ended.reason, ended.report_tokens) == ("step_limit", 0)


async def test_a_long_report_is_cut_to_the_limit() -> None:
    long = "## Answer\n" + "\n".join(f"- `src/retry.py:{n}` - line {n}" for n in range(2000))
    rig = make_rig(
        [response(tool_calls=[explore()]), response(long), response("done")],
        settings=ExploreConfig(report_max_tokens=300),
    )

    await rig.agent.run_turn("go")

    report = explore_result(rig)
    body = report.text.rsplit("\n\n[explore:", 1)[0]
    assert estimate_text_tokens(body) <= 300
    assert body.endswith("[report cut by the harness to its size limit]")
    (completed,) = [e for e in rig.of(ToolCallCompleted) if e.name == "explore"]
    assert completed.pinned
    (ended,) = rig.of(SubagentEnded)
    assert ended.truncated
    assert 0 < ended.report_tokens <= 300


def test_cap_report_leaves_short_text_and_cuts_at_a_line() -> None:
    assert cap_report("short", 100) == ("short", False)
    text = "\n".join("x" * 40 for _ in range(100))
    cut, truncated = cap_report(text, 120)
    assert truncated
    assert estimate_text_tokens(cut) <= 120
    assert cut.split("\n")[-2] == "x" * 40


async def test_the_token_cap_holds_for_the_helper() -> None:
    heavy = Usage(input_tokens=5_000, output_tokens=10)
    rig = make_rig(
        [
            response(tool_calls=[explore()]),
            response(tool_calls=[call("grep", pattern="a")], usage=heavy),
            response(tool_calls=[call("grep", pattern="b")], usage=heavy),
            response(REPORT),
            response("done"),
        ],
        settings=ExploreConfig(max_tokens=8_000),
    )

    await rig.agent.run_turn("go")

    (ended,) = rig.of(SubagentEnded)
    assert ended.reason == "token_limit"
    assert explore_result(rig).text.startswith(REPORT)


# --- events -------------------------------------------------------------------------


async def test_the_helpers_events_arrive_nested_in_the_parents_stream() -> None:
    rig = make_rig(
        [
            response(tool_calls=[explore()]),
            response("thinking aloud", tool_calls=[call("grep", pattern="DELAY")]),
            response(REPORT),
            response("done"),
        ]
    )

    await rig.agent.run_turn("go")

    envelopes = rig.drain()
    assert {e.session_id for e in envelopes} == {PARENT}
    seqs = [e.seq for e in envelopes]
    assert seqs == list(range(1, len(seqs) + 1))
    types = [e.type for e in envelopes]
    first, last = types.index("subagent.started"), types.index("subagent.ended")
    assert set(types[first + 1 : last]) == {"subagent.event"}
    assert types[last + 1] == "tool.completed"
    (started,) = rig.of(SubagentStarted)
    explore_call = rig.agent.history[1].tool_calls[0]  # type: ignore[union-attr]
    assert started.tool_call_id == explore_call.id
    assert started.task == "Where is the retry delay set?"
    wrapped = rig.of(SubagentEvent)
    assert {w.child_session_id for w in wrapped} == {started.child_session_id}
    child = rig.child_events()
    hello = child[0]
    assert isinstance(hello, SessionStarted)
    assert hello.parent_session_id == PARENT
    assert hello.parent_relation == "subagent"
    assert not any(e.STREAM_DELTA or e.type == "state.changed" for e in child)
    child_seqs = [w.envelope["seq"] for w in wrapped]
    assert child_seqs == sorted(child_seqs)
    assert {w.envelope["session_id"] for w in wrapped} == {started.child_session_id}
    for envelope in envelopes:  # every line is valid protocol
        assert encode(decode(encode(envelope))) == encode(envelope)


# --- cancellation and resume ---------------------------------------------------------


async def test_interrupting_the_parent_cancels_the_helper_cleanly(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    blocker = GateTool("probe", read_only=True)
    rig = make_rig(
        [
            response(tool_calls=[explore()]),
            response(tool_calls=[call("probe", value="x")]),
        ],
        child_tools=(ReadTool(), blocker),
        store=store,
    )
    turn = asyncio.create_task(rig.agent.run_turn("go"))
    await wait_until(blocker.started.is_set)

    assert rig.agent.interrupt("user pressed Esc")
    result = await turn

    assert result.reason == "interrupted"
    assert rig.agent.state is LoopState.INTERRUPTED
    assert blocker.finished == 0
    assert_valid_history(rig.agent.history)
    assert explore_result(rig).text.startswith(CANCELLED_TEXT)
    (started,) = rig.of(SubagentStarted)
    (ended,) = rig.of(SubagentEnded)
    assert ended.reason == "interrupted"
    stored = store.load(started.child_session_id)
    assert stored.header.parent_relation == "subagent"
    assert stored.turns[-1].reason == "interrupted"
    assert_valid_history(stored.messages)
    # The child's session file was closed (its lock released).
    _, log = store.resume(started.child_session_id)
    log.close()


async def test_cancelling_the_parent_task_cancels_the_helper() -> None:
    blocker = GateTool("probe", read_only=True)
    rig = make_rig(
        [response(tool_calls=[explore()]), response(tool_calls=[call("probe")])],
        child_tools=(blocker,),
    )
    turn = asyncio.create_task(rig.agent.run_turn("go"))
    await wait_until(blocker.started.is_set)

    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn

    assert_valid_history(rig.agent.history)
    (ended,) = rig.of(SubagentEnded)
    assert ended.reason == "interrupted"


async def test_a_parent_resumes_after_an_explore_call(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    header = SessionHeader(
        session_id=PARENT,
        created_at=CREATED_AT,
        model=MODEL,
        prefix=make_rig([]).agent.prefix,
        workspace="/workspace",
    )
    log = store.create(header)
    first = make_rig(
        [response(tool_calls=[explore()]), response(REPORT), response("noted")],
        store=store,
        log=log,
        header=header,
    )
    await first.agent.run_turn("go")
    first.agent.close()

    stored, log = store.resume(PARENT)
    second = make_rig(
        [response("The delay is 2.5 s.")],
        store=store,
        log=log,
        header=stored.header,
        history=stored.messages,
    )
    result = await second.agent.run_turn("and the delay?")
    second.agent.close()

    assert result.text == "The delay is 2.5 s."
    (request,) = second.provider.calls
    assert any(REPORT in m.text for m in request.messages if isinstance(m, ToolMessage))
    children = [sid for sid in store.list() if sid != PARENT]
    assert len(children) == 1
    child = store.header(children[0])
    assert (child.parent_session_id, child.parent_relation) == (PARENT, "subagent")


# --- taint and concurrency ------------------------------------------------------------


async def test_what_the_helper_ran_is_relayed_to_the_parents_taint_tracker() -> None:
    relay = Relay()
    rig = make_rig(
        [
            response(tool_calls=[explore()]),
            response(tool_calls=[call("read", path="README.md"), call("bash", command="rm x")]),
            response(REPORT),
            response("done"),
        ],
        taint=relay,
    )

    await rig.agent.run_turn("go")

    assert [(tool, args) for tool, args, _ in relay.seen] == [("read", {"path": "README.md"})]


async def test_explorations_asked_for_at_once_run_one_after_another() -> None:
    rig = make_rig(
        [
            response(tool_calls=[explore("first"), explore("second")]),
            response(tool_calls=[call("grep", pattern="one")]),
            response("report one"),
            response(tool_calls=[call("grep", pattern="two")]),
            response("report two"),
            response("done"),
        ]
    )

    await rig.agent.run_turn("go")

    tasks = [
        next(m.text for m in c.messages if isinstance(m, UserMessage))
        for c in rig.provider.calls[1:5]
    ]
    assert ["first" in t for t in tasks] == [True, True, False, False]
    results = [m for m in rig.agent.history if isinstance(m, ToolMessage)]
    assert [r.text.split("\n")[0] for r in results] == ["report one", "report two"]
    ended = rig.of(SubagentEnded)
    assert len({e.child_session_id for e in ended}) == 2


async def test_the_parent_is_tainted_when_the_helper_read_something_that_taints() -> None:
    clean_bus = EventBus(PARENT, FakeClock())
    tracker = TaintTracker(TaintSources(), bus=clean_bus, session_id=PARENT)
    # The explore call itself brings nothing: what the helper ran is relayed.
    assert TaintSources().classify("explore", {"task": "x"}) is None
    rig = make_rig(
        [
            response(tool_calls=[explore()]),
            response(tool_calls=[call("read", path="src/retry.py")]),
            response(tool_calls=[call("bash", command="grep -rn DELAY .")]),
            response(REPORT),
            response("done"),
        ],
        taint=tracker,
    )

    await rig.agent.run_turn("go")

    assert tracker.tainted
    source = tracker.source
    assert source is not None
    assert (source.kind.value, source.name) == ("memory_inbox", "bash")


# --- review round: budgets, host, hooks, slots, forks ----------------------------------


async def test_the_report_turn_shares_the_remaining_budget() -> None:
    heavy = Usage(input_tokens=5_000, output_tokens=10)
    rig = make_rig(
        [
            response(tool_calls=[explore()]),
            response(tool_calls=[call("grep", pattern="a")], usage=heavy),
            response(tool_calls=[call("grep", pattern="b")], usage=heavy),
            # The report turn: its call is refused and the budget is spent, so no
            # second request is made (a fresh budget would allow 12 more).
            response(tool_calls=[call("glob", pattern="*")], usage=heavy),
            response("done"),
        ],
        settings=ExploreConfig(max_tokens=8_000),
    )

    await rig.agent.run_turn("go")

    assert rig.provider.remaining == 0
    (ended,) = rig.of(SubagentEnded)
    assert (ended.reason, ended.steps) == ("token_limit", 3)
    assert explore_result(rig).is_error


async def test_the_report_turn_never_gets_more_than_two_steps() -> None:
    keeps_calling = response(tool_calls=[call("glob", pattern="*")])
    rig = make_rig(
        [
            response(tool_calls=[explore()]),
            # Three refused calls in a row end the exploring turn (denial_limit).
            response(tool_calls=[call("bash", command=f"rm f{n}") for n in range(3)]),
            keeps_calling,
            keeps_calling,
            response("done"),
        ]
    )

    await rig.agent.run_turn("go")

    assert rig.provider.remaining == 0
    (ended,) = rig.of(SubagentEnded)
    assert (ended.reason, ended.steps) == ("denial_limit", 3)  # 1 exploring + 2 reporting


def test_on_the_host_the_helper_has_no_shell() -> None:
    rig = make_rig([])
    host = ExploreTool(
        ExploreDeps(
            provider=rig.provider,
            bus=rig.bus,
            clock=rig.clock,
            ids=fixed_ids(),
            pipeline=OutputPipeline(ContextConfig(), MemoryOutputSink("/x")),
            tools=(ReadTool(), GrepTool(), GlobTool(), BashTool()),
            parent_session_id=PARENT,
            model=MODEL,
            shell=False,
        )
    )

    assert host.child_tools == ("read", "grep", "glob")


class _Waiting(BaseTool):
    """A read-only tool that moves the fake clock, like a slow search."""

    def __init__(self, seconds: float) -> None:
        super().__init__(simple_spec("wait"), read_only=True)
        self._seconds = seconds

    async def _run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        assert isinstance(ctx.clock, FakeClock)
        ctx.clock.advance(self._seconds)
        return ToolResult.ok("waited")


class ScriptedHooks:
    """PreToolUse hooks with a fixed answer per tool; every other event is unhandled."""

    def __init__(self, answers: Mapping[str, HookOutcome]) -> None:
        self.answers = answers
        self.seen: list[tuple[str, dict[str, Any]]] = []

    def handles(self, event: HookEvent) -> bool:
        return event is HookEvent.PRE_TOOL_USE

    async def run(
        self,
        event: HookEvent,
        payload: Mapping[str, Any],
        *,
        match: str | None = None,
        tool_call_id: str | None = None,
    ) -> HookOutcome:
        self.seen.append((str(match), dict(payload["tool_input"])))
        return self.answers.get(str(match), HookOutcome(event=event))


async def test_the_users_pre_tool_use_hooks_can_deny_the_helpers_calls() -> None:
    event = HookEvent.PRE_TOOL_USE
    hooks = ScriptedHooks(
        {
            "read": HookOutcome(event=event, permission="deny", permission_reason="no .env"),
            "grep": HookOutcome(event=event, permission="ask", permission_reason="check"),
            "glob": HookOutcome(event=event, updated_input={"pattern": "**"}),
            "bash": HookOutcome(event=event, permission="allow"),
        }
    )
    rig = make_rig(
        [
            response(tool_calls=[explore()]),
            response(
                tool_calls=[
                    call("read", path=".env"),
                    call("grep", pattern="KEY"),
                    call("glob", pattern="*"),
                    call("bash", command="ls"),
                ]
            ),
            response(REPORT),
            response("done"),
        ],
        hooks=hooks,
    )

    await rig.agent.run_turn("go")

    assert [tool for tool, _ in hooks.seen] == ["read", "grep", "glob", "bash"]
    denied = {e.tool_call_id: e for e in rig.child_events() if isinstance(e, ToolCallDenied)}
    assert [d.rule for d in denied.values()] == ["hook.pre_tool_use"] * 3
    reasons = [d.reason for d in denied.values()]
    assert reasons[0] == "no .env"
    assert "cannot ask" in reasons[1]
    assert "change this call's arguments" in reasons[2]
    (ended,) = rig.of(SubagentEnded)
    assert ended.tool_calls == 1  # only the bash call the hook let through ran


async def test_waiting_for_the_explore_slot_does_not_use_up_the_call_timeout() -> None:
    rig = make_rig(
        [
            response(tool_calls=[explore("first"), explore("second")]),
            response(tool_calls=[call("wait", value="1")]),
            response("report one"),
            response(tool_calls=[call("wait", value="2")]),
            response("report two"),
            response("done"),
        ],
        engine=EngineConfig(tool_timeout_s=100),
        child_tools=(_Waiting(60),),
    )

    # Each exploration takes 60 s of the 100 s limit; the second waits 60 s first.
    await rig.agent.run_turn("go")

    results = [m for m in rig.agent.history if isinstance(m, ToolMessage)]
    assert [r.text.split("\n")[0] for r in results] == ["report one", "report two"]
    assert not any(r.is_error for r in results)


async def test_an_overrun_of_the_helper_is_retried_and_its_tokens_are_counted() -> None:
    thinking = [
        ReasoningDelta(f"Looking at file {n} for the retry setting now. ") for n in range(150)
    ]
    rig = make_rig(
        [
            response(tool_calls=[explore()]),
            thinking,
            response(REPORT),
            response("done"),
        ],
        profile=dataclasses.replace(QWEN3, reasoning_budget_tokens=500),
    )

    result = await rig.agent.run_turn("go")

    assert result.completed
    (ended,) = rig.of(SubagentEnded)
    assert ended.reason == "completed"
    # The helper's stopped response is charged to it.
    assert ended.output_tokens > 500
    nested = [e.envelope for e in rig.of(SubagentEvent)]
    discarded = [e for e in nested if e["type"] == "model.response_discarded"]
    assert [(e["reason"], e["retry_effort"]) for e in discarded] == [("reasoning_budget", "off")]
    helper_efforts = [c.settings.thinking for c in rig.provider.calls[1:3]]
    assert helper_efforts == [ThinkingEffort.LOW, ThinkingEffort.OFF]
    assert explore_result(rig).text.startswith(REPORT)
