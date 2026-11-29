"""The policy engine behind the engine's approval seam, end to end over fakes."""

import asyncio
import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from engine_fixtures import SESSION, Rig, assert_valid_history, make_rig, wait_until

from atrox.core import EngineConfig, FakeClock, PermissionsConfig
from atrox.engine import LoopState, PolicyApprovalGate
from atrox.events import (
    ApprovalRequested,
    ApprovalResolved,
    EventBus,
    InterruptRequested,
    ToolCallApproved,
    ToolCallDenied,
    TurnEnded,
)
from atrox.providers.fake import RawToolCall, ScriptStep, response
from atrox.safety import (
    ApprovalChoice,
    ApprovalOrigin,
    ApprovalPrompt,
    ApprovalResponse,
    AuditError,
    AuditLog,
    AuditRecord,
    Decision,
    PermissionMode,
    Policy,
    PolicyGate,
)


def call(name: str, **arguments: Any) -> RawToolCall:
    return RawToolCall(name, json.dumps(arguments))


class Desk:
    """A responder a test answers by hand."""

    def __init__(self) -> None:
        self.prompts: list[ApprovalPrompt] = []
        self.waiting = asyncio.Event()
        self.answer: asyncio.Future[ApprovalResponse] = asyncio.get_running_loop().create_future()

    async def respond(self, prompt: ApprovalPrompt) -> ApprovalResponse:
        self.prompts.append(prompt)
        self.waiting.set()
        return await self.answer


class Setup:
    def __init__(  # noqa: PLR0913 - one keyword per thing a test may set
        self,
        tmp_path: Path,
        scripts: Iterable[Sequence[ScriptStep]],
        *,
        desk: Desk | None = None,
        guardrails: bool = True,
        config: EngineConfig | None = None,
        files: dict[str, str] | None = None,
        **permissions: Any,
    ) -> None:
        clock = FakeClock()
        self.audit = AuditLog(tmp_path / "home" / "audit", clock=clock, workspace_id="ws_test")
        self.gate = PolicyGate(
            Policy(PermissionsConfig(**permissions)),
            audit=self.audit,
            bus=EventBus(SESSION, clock),
            session_id=SESSION,
            responder=desk,
            guardrails=guardrails,
        )
        self.rig: Rig = make_rig(
            scripts, approval=PolicyApprovalGate(self.gate), config=config, files=files
        )

    def decisions(self) -> list[AuditRecord]:
        return [r for r in self.audit.records() if r.action == "policy.decision"]


async def test_the_adapter_exposes_the_gate(tmp_path: Path) -> None:
    setup = Setup(tmp_path, [])
    adapter = setup.rig.deps.approval
    assert isinstance(adapter, PolicyApprovalGate)
    assert adapter.policy_gate is setup.gate


async def test_shell_in_the_sandbox_runs_and_is_audited(tmp_path: Path) -> None:
    setup = Setup(tmp_path, [response(tool_calls=[call("bash", command="ls")]), response("Done.")])

    result = await setup.rig.agent.run_turn("go")

    assert result.completed
    approved = setup.rig.of(ToolCallApproved)[0]
    assert (approved.by, approved.rule) == ("policy", "default.shell-in-sandbox")
    assert setup.rig.of(ApprovalRequested) == []
    (record,) = setup.decisions()
    assert (record.decision, record.rule_id, record.target) == (
        Decision.ALLOW,
        "default.shell-in-sandbox",
        "bash: ls",
    )
    assert record.details["tool_call_id"] == approved.tool_call_id
    assert record.session_id == SESSION


async def test_an_always_ask_command_shows_the_exact_payload_and_waits(tmp_path: Path) -> None:
    desk = Desk()
    setup = Setup(
        tmp_path,
        [
            response(tool_calls=[call("bash", command="git push origin  main", timeout_s=30)]),
            response("Pushed."),
        ],
        desk=desk,
        allow=["bash"],
    )
    rig = setup.rig

    task = asyncio.create_task(rig.agent.run_turn("ship it"))
    await wait_until(desk.waiting.is_set)

    assert rig.agent.state is LoopState.AWAITING_APPROVAL
    assert rig.sandbox.backend.calls == []
    requested = rig.of(ApprovalRequested)[0]
    assert requested.payload == {
        "name": "bash",
        "arguments": {"command": "git push origin  main", "timeout_s": 30},
        "rule": "builtin.git-remote-write",
        "reason": "git push",
    }
    prompt = desk.prompts[0]
    assert prompt.approval_id == requested.approval_id
    assert prompt.action.arguments == {"command": "git push origin  main", "timeout_s": 30}
    assert prompt.action.tool_call_id == requested.tool_call_id

    desk.answer.set_result(ApprovalResponse(ApprovalChoice.ALLOW_ONCE, ApprovalOrigin.HUMAN))
    result = await task

    assert result.completed
    resolved = rig.of(ApprovalResolved)[0]
    assert (resolved.decision, resolved.by) == ("approved", "user")
    approved = rig.of(ToolCallApproved)[0]
    assert (approved.by, approved.rule) == ("user", "builtin.git-remote-write")
    assert [c.cmd for c in rig.sandbox.backend.calls] == ["git push origin  main"]
    assert [(r.decision, r.approver) for r in setup.decisions()] == [
        (Decision.ASK, None),
        (Decision.ALLOW, "user"),
    ]


async def test_a_denial_with_feedback_reaches_the_model(tmp_path: Path) -> None:
    desk = Desk()
    setup = Setup(
        tmp_path,
        [response(tool_calls=[call("bash", command="npm publish")]), response("Understood.")],
        desk=desk,
    )
    rig = setup.rig

    task = asyncio.create_task(rig.agent.run_turn("release"))
    await wait_until(desk.waiting.is_set)
    desk.answer.set_result(
        ApprovalResponse(
            ApprovalChoice.DENY, ApprovalOrigin.HUMAN, feedback="bump the version first"
        )
    )
    result = await task

    assert result.completed
    denied = rig.of(ToolCallDenied)[0]
    assert (denied.by, denied.rule, denied.reason) == (
        "user",
        "builtin.package-publish",
        "bump the version first",
    )
    assert rig.tool_messages()[0].text.startswith("Denied: bump the version first.")
    assert rig.sandbox.backend.calls == []
    assert_valid_history(rig.agent.history)


async def test_an_unanswered_approval_times_out_and_is_recorded(tmp_path: Path) -> None:
    desk = Desk()
    setup = Setup(
        tmp_path,
        [response(tool_calls=[call("bash", command="git push")]), response("Not pushed.")],
        desk=desk,
        config=EngineConfig(approval_timeout_s=120),
    )
    rig = setup.rig

    task = asyncio.create_task(rig.agent.run_turn("push"))
    await wait_until(desk.waiting.is_set)
    await rig.clock.run_for(120)
    result = await task

    assert result.completed
    resolved = rig.of(ApprovalResolved)[0]
    assert (resolved.decision, resolved.by) == ("denied", "timeout")
    assert rig.of(ToolCallDenied)[0].by == "timeout"
    assert desk.answer.cancelled()
    assert rig.sandbox.backend.calls == []
    last = setup.decisions()[-1]
    assert (last.decision, last.details["outcome"]) == (Decision.DENY, "abandoned")
    assert setup.gate.session_rules == ()


async def test_interrupt_while_awaiting_approval_cancels_cleanly(tmp_path: Path) -> None:
    desk = Desk()
    setup = Setup(
        tmp_path,
        [response(tool_calls=[call("bash", command="git push"), call("bash", command="ls")])],
        desk=desk,
    )
    rig = setup.rig

    task = asyncio.create_task(rig.agent.run_turn("go"))
    await wait_until(desk.waiting.is_set)
    assert rig.agent.interrupt()
    result = await task

    assert (result.reason, result.state) == ("interrupted", LoopState.INTERRUPTED)
    assert rig.of(InterruptRequested)[0].during == "approval"
    resolved = rig.of(ApprovalResolved)[0]
    assert (resolved.decision, resolved.by) == ("denied", "interrupt")
    assert desk.answer.cancelled()
    assert rig.sandbox.backend.calls == []
    assert_valid_history(rig.agent.history)
    assert setup.decisions()[-1].details["outcome"] == "abandoned"
    assert setup.audit.verify().ok


async def test_cancelling_the_turn_while_awaiting_approval(tmp_path: Path) -> None:
    desk = Desk()
    setup = Setup(tmp_path, [response(tool_calls=[call("bash", command="git push")])], desk=desk)

    task = asyncio.create_task(setup.rig.agent.run_turn("go"))
    await wait_until(desk.waiting.is_set)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)

    assert task.cancelled()
    assert setup.rig.agent.state is LoopState.INTERRUPTED
    assert desk.answer.cancelled()
    assert_valid_history(setup.rig.agent.history)
    assert setup.decisions()[-1].details["outcome"] == "abandoned"


async def test_allow_for_session_does_not_ask_again(tmp_path: Path) -> None:
    desk = Desk()
    push = call("bash", command="git push")
    setup = Setup(
        tmp_path,
        [response(tool_calls=[push]), response(tool_calls=[push]), response("Done.")],
        desk=desk,
        config=EngineConfig(verify_nudge=False),
    )
    rig = setup.rig

    task = asyncio.create_task(rig.agent.run_turn("go"))
    await wait_until(desk.waiting.is_set)
    desk.answer.set_result(ApprovalResponse(ApprovalChoice.ALLOW_SESSION, ApprovalOrigin.HUMAN))
    result = await task

    assert result.completed
    assert len(rig.of(ApprovalRequested)) == 1
    assert [(e.by, e.rule) for e in rig.of(ToolCallApproved)] == [
        ("user", "builtin.git-remote-write"),
        ("policy", "session.1"),
    ]
    assert len(rig.sandbox.backend.calls) == 2


async def test_unattended_runs_deny_what_needs_a_person_and_stop_after_three(
    tmp_path: Path,
) -> None:
    pushes = [
        response(tool_calls=[call("bash", command=f"git push origin b{n}")]) for n in range(5)
    ]
    setup = Setup(tmp_path, pushes)
    rig = setup.rig

    result = await rig.agent.run_turn("push everything")

    assert (result.reason, result.state) == ("denial_limit", LoopState.INTERRUPTED)
    assert result.detail is not None
    assert "3 tool calls in a row were denied" in result.detail
    assert result.steps == 3
    assert len(rig.provider.calls) == 3
    ended = rig.of(TurnEnded)[0]
    assert (ended.reason, ended.detail) == ("denial_limit", result.detail)
    denied = rig.of(ToolCallDenied)
    assert [d.by for d in denied] == ["unattended"] * 3
    assert "nobody can be asked in this unattended run" in rig.tool_messages()[0].text
    assert rig.sandbox.backend.calls == []
    assert_valid_history(rig.agent.history)
    assert result.resumable


async def test_twenty_denials_in_all_stop_the_turn(tmp_path: Path) -> None:
    steps = [
        response(
            tool_calls=[call("write", path=f"out{n}.txt", content="x"), call("read", path="a.txt")]
        )
        for n in range(25)
    ]
    setup = Setup(
        tmp_path,
        steps,
        mode="plan",
        files={"a.txt": "hello"},
        config=EngineConfig(loop_guard_nudge_after=98, loop_guard_stop_after=99),
    )

    result = await setup.rig.agent.run_turn("go")

    assert result.reason == "denial_limit"
    assert result.detail == "stopped: 20 tool calls were denied in this run"
    assert result.steps == 20
    assert len(setup.rig.of(ToolCallDenied)) == 20
    assert {d.rule for d in setup.rig.of(ToolCallDenied)} == {"mode.plan"}


async def test_the_denial_count_starts_afresh_each_turn(tmp_path: Path) -> None:
    push = response(tool_calls=[call("bash", command="git push")])
    setup = Setup(tmp_path, [push, push, response("Stuck."), push, push, response("Still stuck.")])

    first = await setup.rig.agent.run_turn("one")
    second = await setup.rig.agent.run_turn("two")

    assert (first.reason, second.reason) == ("completed", "completed")
    assert len(setup.rig.of(ToolCallDenied)) == 4


async def test_plan_mode_and_mode_changes_through_the_engine(tmp_path: Path) -> None:
    setup = Setup(
        tmp_path,
        [
            response(tool_calls=[call("write", path="a.txt", content="x")]),
            response("Here is the plan."),
            response(tool_calls=[call("write", path="a.txt", content="x")]),
            response("Written."),
        ],
        mode="plan",
        config=EngineConfig(verify_nudge=False),
    )
    rig = setup.rig

    await rig.agent.run_turn("plan it")
    assert "plan mode allows read-only tools only" in rig.tool_messages()[0].text
    await setup.gate.set_mode(PermissionMode.ACCEPT_EDITS)
    await rig.agent.run_turn("do it")

    assert [e.rule for e in rig.of(ToolCallApproved)] == ["mode.accept-edits"]
    assert rig.sandbox.backend.files["/workspace/a.txt"] == b"x"
    assert [r.details["mode"] for r in setup.decisions()] == ["plan", "accept-edits"]


async def test_guardrails_off_runs_everything_without_asking_but_still_audits(
    tmp_path: Path,
) -> None:
    desk = Desk()
    setup = Setup(
        tmp_path,
        [
            response(
                tool_calls=[
                    call("bash", command="git push --force"),
                    call("write", path=".git/hooks/pre-commit", content="#!/bin/sh\n"),
                ]
            ),
            response("Done."),
        ],
        desk=desk,
        guardrails=False,
        mode="plan",
        deny=["bash", "write"],
        config=EngineConfig(verify_nudge=False),
    )
    rig = setup.rig

    result = await rig.agent.run_turn("go")

    assert result.completed
    assert desk.prompts == []
    assert rig.of(ApprovalRequested) == []
    assert rig.of(ToolCallDenied) == []
    assert [(e.by, e.rule) for e in rig.of(ToolCallApproved)] == [
        ("guardrails_off", "guardrails.off")
    ] * 2
    assert rig.sandbox.backend.files["/workspace/.git/hooks/pre-commit"] == b"#!/bin/sh\n"
    records = setup.decisions()
    assert [(r.decision, r.rule_id) for r in records] == [(Decision.ALLOW, "guardrails.off")] * 2
    assert [r.target for r in records] == [
        "bash: git push --force",
        "write: .git/hooks/pre-commit",
    ]
    assert setup.audit.verify().ok


async def test_guardrails_off_leaves_the_loop_guard_and_step_cap_on(tmp_path: Path) -> None:
    same = response(tool_calls=[call("bash", command="git push")])
    guarded = Setup(tmp_path / "a", [same] * 10, guardrails=False)
    result = await guarded.rig.agent.run_turn("go")
    assert result.reason == "loop_guard"

    steps = [response(tool_calls=[call("bash", command=f"echo {n}")]) for n in range(10)]
    capped = Setup(tmp_path / "b", steps, guardrails=False, config=EngineConfig(max_steps=3))
    result = await capped.rig.agent.run_turn("go")
    assert (result.reason, result.steps) == ("step_limit", 3)


class FullDisk(AuditLog):
    """An audit log that cannot be written."""

    def append(self, **fields: Any) -> AuditRecord:
        raise AuditError("disk full")


async def test_an_audit_failure_blocks_only_while_guardrails_are_on(tmp_path: Path) -> None:
    results = {}
    for guardrails in (True, False):
        setup = Setup(
            tmp_path / str(guardrails),
            [response(tool_calls=[call("bash", command="ls")]), response("Done.")],
            guardrails=guardrails,
        )
        setup.gate._audit = FullDisk(tmp_path / "broken", clock=FakeClock())  # type: ignore[misc]
        await setup.rig.agent.run_turn("go")
        results[guardrails] = (
            [e.rule for e in setup.rig.of(ToolCallApproved)],
            [e.rule for e in setup.rig.of(ToolCallDenied)],
            len(setup.rig.sandbox.backend.calls),
        )

    assert results[True] == ([], ["audit.unavailable"], 0)
    assert results[False] == (["guardrails.off"], [], 1)
