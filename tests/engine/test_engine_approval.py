"""Tool dispatch and the approval gate: allow, deny, ask, time out, interrupt."""

import asyncio
import json
from typing import Any

import pytest
from engine_fixtures import GateTool, Rig, StaticTool, assert_valid_history, make_rig, wait_until

from atrox.core import EngineConfig, ToolCallId, TurnId
from atrox.engine import (
    CANCELLED_TEXT,
    AllowAll,
    ApprovalOutcome,
    ApprovalRequest,
    ApprovalVerdict,
    CallOutcome,
    LoopState,
    ToolDispatcher,
    new_loop_machine,
)
from atrox.events import (
    ApprovalRequested,
    ApprovalResolved,
    ErrorEvent,
    InterruptRequested,
    StateChanged,
    ToolCallApproved,
    ToolCallAwaitingApproval,
    ToolCallCompleted,
    ToolCallDenied,
    ToolCallRequested,
)
from atrox.providers import ToolCallComplete
from atrox.providers.fake import RawToolCall, response
from atrox.providers.toolcalls import CallFormat, CallSource, CallStatus, ParsedToolCall


def call(name: str, **arguments: Any) -> RawToolCall:
    return RawToolCall(name, json.dumps(arguments))


class ScriptedGate:
    """Decides by tool name; ``ask`` verdicts wait for ``answer``."""

    def __init__(self, verdicts: dict[str, ApprovalVerdict]) -> None:
        self.verdicts = verdicts
        self.requests: list[ApprovalRequest] = []
        self.asked: list[str] = []
        self.waiting = asyncio.Event()
        self.answer: asyncio.Future[ApprovalVerdict] = asyncio.get_running_loop().create_future()

    async def check(self, request: ApprovalRequest) -> ApprovalVerdict:
        self.requests.append(request)
        return self.verdicts.get(request.call.name, ApprovalVerdict.allow(rule="default"))

    async def wait(self, request: ApprovalRequest, approval_id: str) -> ApprovalVerdict:
        self.asked.append(approval_id)
        self.waiting.set()
        return await self.answer


def loop_states(rig: Rig) -> list[str]:
    return [e.new for e in rig.of(StateChanged) if e.machine == "agent_loop"]


async def test_the_default_gate_allows_everything() -> None:
    rig = make_rig([response(tool_calls=[call("bash", command="ls")]), response("Done.")])

    await rig.agent.run_turn("go")

    approved = rig.of(ToolCallApproved)[0]
    assert (approved.by, approved.rule) == ("policy", "allow_all")
    gate = AllowAll()
    request = ApprovalRequest(
        turn_id=approved.turn_id,
        call=rig.agent.history[1].tool_calls[0],  # type: ignore[union-attr]
        tool=rig.deps.registry.get("bash"),
        arguments={"command": "ls"},
    )
    assert (await gate.wait(request, "apr_1")).outcome is ApprovalOutcome.ALLOW
    assert request.summary == "bash: command=ls"


async def test_the_gate_sees_the_call_the_tool_and_the_paths_it_touches() -> None:
    gate = ScriptedGate({})
    rig = make_rig(
        [
            response(tool_calls=[call("write", path="src/a.py", content="x = 1\n" * 40)]),
            response("Done."),
        ],
        approval=gate,
        config=EngineConfig(verify_nudge=False),
    )

    await rig.agent.run_turn("go")

    (request,) = gate.requests
    assert request.call.name == "write"
    assert request.tool is rig.deps.registry.get("write")
    assert request.arguments["path"] == "src/a.py"
    assert request.touched_paths == ("src/a.py",)
    assert request.summary.startswith("write: path=src/a.py, content=x = 1 x = 1")
    assert request.summary.endswith("…")
    assert rig.of(ToolCallApproved)[0].rule == "default"


async def test_a_denied_call_is_not_run_and_the_model_is_told_why() -> None:
    gate = ScriptedGate(
        {"bash": ApprovalVerdict.deny("pushing needs approval", rule="deny.git_push")}
    )
    rig = make_rig(
        [response(tool_calls=[call("bash", command="git push")]), response("I cannot push.")],
        approval=gate,
    )

    result = await rig.agent.run_turn("push it")

    assert result.completed
    assert rig.sandbox.backend.calls == []
    (message,) = rig.tool_messages()
    assert message.is_error
    assert message.text.startswith("Denied: pushing needs approval. This call was not run.")
    denied = rig.of(ToolCallDenied)[0]
    assert (denied.by, denied.rule, denied.reason) == (
        "policy",
        "deny.git_push",
        "pushing needs approval",
    )
    assert [e.type for e in rig.events() if e.type.startswith("tool.")] == [
        "tool.requested",
        "tool.denied",
        "tool.completed",
    ]
    assert rig.of(ToolCallAwaitingApproval) == []
    assert "awaiting_approval" not in loop_states(rig)


async def test_asking_a_person_parks_the_loop_until_they_approve() -> None:
    gate = ScriptedGate({"bash": ApprovalVerdict.ask(rule="ask.shell")})
    rig = make_rig(
        [response(tool_calls=[call("bash", command="rm -rf build")]), response("Removed.")],
        approval=gate,
    )

    task = asyncio.create_task(rig.agent.run_turn("clean"))
    await wait_until(gate.waiting.is_set)
    assert rig.agent.state is LoopState.AWAITING_APPROVAL
    assert rig.sandbox.backend.calls == []
    requested = rig.of(ApprovalRequested)[0]
    assert (requested.kind, requested.summary) == ("tool_call", "bash: command=rm -rf build")
    assert requested.payload == {
        "name": "bash",
        "arguments": {"command": "rm -rf build"},
        "rule": "ask.shell",
        "reason": None,
    }
    assert requested.approval_id == gate.asked[0]
    assert rig.of(ToolCallAwaitingApproval)[0].approval_id == requested.approval_id
    gate.answer.set_result(ApprovalVerdict.allow(by="user"))
    result = await task

    assert result.completed
    assert [c.cmd for c in rig.sandbox.backend.calls] == ["rm -rf build"]
    resolved = rig.of(ApprovalResolved)[0]
    assert (resolved.approval_id, resolved.decision, resolved.by) == (
        requested.approval_id,
        "approved",
        "user",
    )
    assert rig.of(ToolCallApproved)[0].by == "user"
    assert loop_states(rig) == [
        "awaiting_model",
        "running_tools",
        "awaiting_approval",
        "running_tools",
        "awaiting_model",
        "done",
    ]


async def test_a_person_can_deny() -> None:
    gate = ScriptedGate({"bash": ApprovalVerdict.ask()})
    rig = make_rig(
        [response(tool_calls=[call("bash", command="rm -rf /")]), response("Fine.")],
        approval=gate,
    )

    task = asyncio.create_task(rig.agent.run_turn("clean"))
    await wait_until(gate.waiting.is_set)
    gate.answer.set_result(ApprovalVerdict.deny("no way", by="user"))
    result = await task

    assert result.completed
    assert rig.sandbox.backend.calls == []
    assert rig.tool_messages()[0].text.startswith("Denied: no way.")
    assert rig.of(ApprovalResolved)[0].decision == "denied"
    assert rig.of(ToolCallDenied)[0].by == "user"


async def test_an_unanswered_approval_times_out_as_a_denial() -> None:
    gate = ScriptedGate({"bash": ApprovalVerdict.ask()})
    rig = make_rig(
        [response(tool_calls=[call("bash", command="deploy")]), response("Not deployed.")],
        approval=gate,
        config=EngineConfig(approval_timeout_s=120),
    )

    task = asyncio.create_task(rig.agent.run_turn("deploy"))
    await wait_until(gate.waiting.is_set)
    await rig.clock.run_for(120)
    result = await task

    assert result.completed
    resolved = rig.of(ApprovalResolved)[0]
    assert (resolved.decision, resolved.by) == ("denied", "timeout")
    assert "nobody answered the approval request within 120 s" in rig.tool_messages()[0].text
    assert gate.answer.cancelled()


async def test_a_gate_that_does_not_decide_counts_as_a_denial() -> None:
    gate = ScriptedGate({"bash": ApprovalVerdict.ask()})
    rig = make_rig(
        [response(tool_calls=[call("bash", command="x")]), response("Ok.")], approval=gate
    )

    task = asyncio.create_task(rig.agent.run_turn("go"))
    await wait_until(gate.waiting.is_set)
    gate.answer.set_result(ApprovalVerdict.ask())
    await task

    assert "the approval gate gave no decision" in rig.tool_messages()[0].text


async def test_interrupt_while_waiting_for_approval() -> None:
    gate = ScriptedGate({"bash": ApprovalVerdict.ask()})
    rig = make_rig(
        [response(tool_calls=[call("bash", command="x"), call("bash", command="y")])],
        approval=gate,
    )

    task = asyncio.create_task(rig.agent.run_turn("go"))
    await wait_until(gate.waiting.is_set)
    assert rig.agent.interrupt()
    result = await task

    assert (result.reason, result.state) == ("interrupted", LoopState.INTERRUPTED)
    assert rig.of(InterruptRequested)[0].during == "approval"
    assert [m.text for m in rig.tool_messages()] == [CANCELLED_TEXT, CANCELLED_TEXT]
    resolved = rig.of(ApprovalResolved)[0]
    assert (resolved.decision, resolved.by) == ("denied", "interrupt")
    assert rig.sandbox.backend.calls == []
    assert_valid_history(rig.agent.history)
    assert loop_states(rig)[-2:] == ["awaiting_approval", "interrupted"]


async def test_each_call_is_approved_just_before_it_runs() -> None:
    # So that a decision can depend on what the earlier calls did.
    rig = make_rig(
        [
            response(tool_calls=[call("bash", command="one"), call("bash", command="two")]),
            response("Ok."),
        ],
        approval=ScriptedGate({}),
    )

    await rig.agent.run_turn("go")

    assert [e.type for e in rig.events() if e.type in ("tool.approved", "tool.completed")] == [
        "tool.approved",
        "tool.completed",
        "tool.approved",
        "tool.completed",
    ]


async def test_parallel_calls_are_all_approved_before_any_runs() -> None:
    first, second = GateTool("look_a", read_only=True), StaticTool("look_b")
    gate = ScriptedGate({"look_b": ApprovalVerdict.deny("not this one")})
    rig = make_rig(
        [response(tool_calls=[call("look_a"), call("look_b")]), response("Ok.")],
        extra_tools=[first, second],
        approval=gate,
    )

    task = asyncio.create_task(rig.agent.run_turn("go"))
    await wait_until(first.started.is_set)
    # The second call was already decided (denied) while the first is still running.
    assert len(rig.of(ToolCallDenied)) == 1
    first.release.set()
    await task

    passed, denied = rig.tool_messages()
    assert passed.text == "gate passed: "
    assert denied.text.startswith("Denied: not this one.")
    assert second.runs == []


async def test_a_failing_gate_fails_the_turn_but_every_call_still_gets_a_result() -> None:
    class Exploding(ScriptedGate):
        async def check(self, request: ApprovalRequest) -> ApprovalVerdict:
            if request.arguments["command"] == "two":
                raise RuntimeError("policy engine crashed")
            return await super().check(request)

    rig = make_rig(
        [response(tool_calls=[call("bash", command="one"), call("bash", command="two")])],
        approval=Exploding({}),
    )

    result = await rig.agent.run_turn("go")

    assert (result.reason, result.state) == ("error", LoopState.FAILED)
    assert result.detail == "internal error: RuntimeError: policy engine crashed"
    ran, abandoned = rig.tool_messages()
    assert not ran.is_error
    assert abandoned.text == (
        "Not run: the harness failed while handling this response (RuntimeError)."
    )
    assert_valid_history(rig.agent.history)
    assert rig.of(ErrorEvent)[0].code == "engine.internal"


async def test_a_call_for_a_tool_the_registry_does_not_have_is_answered_not_run() -> None:
    # The provider validates names against the tools it was given, so this needs a
    # call built by hand: a provider that lets an unknown name through.
    rig = make_rig([])
    ghost = ToolCallComplete(
        index=0,
        id=ToolCallId("call_9"),
        call=ParsedToolCall(
            name="ghost",
            arguments="{}",
            parsed={},
            status=CallStatus.OK,
            source=CallSource.NATIVE,
            format=CallFormat.NATIVE,
        ),
    )
    seen: list[CallOutcome] = []

    dispatcher = ToolDispatcher(
        registry=rig.deps.registry,
        tool_context=rig.deps.tool_context,
        pipeline=rig.deps.pipeline,
        gate=AllowAll(),
        bus=rig.bus,
        clock=rig.clock,
        ids=rig.deps.ids,
        config=rig.deps.config,
        loop=new_loop_machine(),
    )
    (outcome,) = await dispatcher.run(TurnId("turn_1"), [ghost], seen.append)

    assert seen == [outcome]
    assert outcome.malformed
    assert outcome.result.is_error
    assert outcome.result.content.startswith("Invalid tool call: there is no tool named `ghost`.")
    assert "bash, read, edit" in outcome.result.content
    assert [e.type for e in rig.events()] == ["tool.requested", "tool.completed"]
    assert rig.of(ToolCallRequested)[0].name == "ghost"
    assert rig.of(ToolCallCompleted)[0].is_error


@pytest.mark.parametrize(
    ("verdict", "outcome"),
    [
        (ApprovalVerdict.allow(), ApprovalOutcome.ALLOW),
        (ApprovalVerdict.deny("no"), ApprovalOutcome.DENY),
        (ApprovalVerdict.ask(reason="risky"), ApprovalOutcome.ASK),
    ],
)
def test_verdict_constructors(verdict: ApprovalVerdict, outcome: ApprovalOutcome) -> None:
    assert verdict.outcome is outcome
    assert verdict.by == "policy"
