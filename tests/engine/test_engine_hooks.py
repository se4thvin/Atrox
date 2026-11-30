"""Lifecycle hooks in the agent loop, end to end: real hook processes, scripted model.

Every hook here is a small Python script (``tests/extensions/fixtures/hooks``) run on
the host through the real process runner, so these are contract tests of what an
existing Claude Code hook script sees and what its answer does.
"""

import asyncio
import dataclasses
import json
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any, Final

from engine_fixtures import SESSION, Rig, StaticTool, assert_valid_history, make_rig

from atrox.core import (
    EngineConfig,
    FakeClock,
    Message,
    PermissionsConfig,
    ToolResult,
    ToolSpec,
    UserMessage,
)
from atrox.engine import (
    MAX_STOP_CONTINUATIONS,
    Agent,
    AuditHookRecorder,
    CompactionRequest,
    CompactionResult,
    PolicyApprovalGate,
)
from atrox.events import (
    ApprovalRequested,
    CompactionFailed,
    EventBus,
    HookBlocked,
    HookCompleted,
    ToolCallApproved,
    ToolCallDenied,
    TurnEnded,
    WarningEvent,
)
from atrox.extensions.hooks import HookCommand, HookEvent, HookRunner
from atrox.extensions.toolsearch import ToolEntry, ToolSearchSettings, setup_tool_search
from atrox.providers.fake import RawToolCall, ScriptStep, response
from atrox.safety import (
    ApprovalChoice,
    ApprovalOrigin,
    ApprovalPrompt,
    ApprovalResponse,
    AuditLog,
    Policy,
    PolicyGate,
)
from atrox.sandbox import AsyncioProcessRunner
from atrox.sandbox.backend import WORKSPACE_ROOT
from atrox.tools import default_registry

SCRIPT: Final[Path] = (
    Path(__file__).resolve().parents[1] / "extensions" / "fixtures" / "hooks" / "hook_script.py"
)
PRE: Final[HookEvent] = HookEvent.PRE_TOOL_USE


def hook(event: HookEvent, *, matcher: str = "", name: str = "0", **spec: Any) -> HookCommand:
    """An exec-form hook running the test script with ``spec``."""
    return HookCommand(
        id=f"user:{event.value}[{name}][0]",
        event=event,
        matcher=matcher,
        command=sys.executable,
        args=("-I", str(SCRIPT), json.dumps(spec)),
        timeout_s=30.0,
    )


def specific(event: HookEvent, **fields: Any) -> dict[str, Any]:
    return {"hookSpecificOutput": {"hookEventName": event.value, **fields}}


def call(name: str, **arguments: Any) -> RawToolCall:
    return RawToolCall(name, json.dumps(arguments))


def logged(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line)["stdin"] for line in lines]


class Desk:
    """A responder that answers every prompt the same way, and keeps them."""

    def __init__(self, choice: ApprovalChoice = ApprovalChoice.ALLOW_ONCE) -> None:
        self.choice = choice
        self.prompts: list[ApprovalPrompt] = []

    async def respond(self, prompt: ApprovalPrompt) -> ApprovalResponse:
        self.prompts.append(prompt)
        await asyncio.sleep(0.2)  # long enough for a Notification hook to start
        return ApprovalResponse(self.choice, ApprovalOrigin.HUMAN, approver="user")


class Harness:
    """An agent with hooks, optionally behind the real policy gate and audit log."""

    def __init__(  # noqa: PLR0913 - one keyword per thing a test may set
        self,
        tmp_path: Path,
        scripts: Sequence[Sequence[ScriptStep]],
        hooks: Sequence[HookCommand],
        *,
        policy: bool = False,
        guardrails: bool = True,
        desk: Desk | None = None,
        tools: Sequence[Any] = (),
        registry: Any = None,
        config: EngineConfig | None = None,
        compactor: Any = None,
        resumed: bool = False,
        **permissions: Any,
    ) -> None:
        clock = FakeClock()
        self.audit = AuditLog(tmp_path / "home" / "audit", clock=clock, workspace_id="ws")
        self.probe = StaticTool("probe", read_only=True)
        self.writer = StaticTool("change", read_only=False)
        gate = None
        if policy:
            self.gate = PolicyGate(
                Policy(PermissionsConfig(**permissions)),
                audit=self.audit,
                bus=EventBus(SESSION, clock),
                session_id=SESSION,
                responder=desk,
                guardrails=guardrails,
            )
            gate = PolicyApprovalGate(self.gate)
        self.project = tmp_path
        tmp_path.mkdir(parents=True, exist_ok=True)

        def build(bus: EventBus) -> HookRunner:
            return HookRunner(
                hooks,
                runner=AsyncioProcessRunner(),
                bus=bus,
                project_dir=tmp_path,
                env=dict(os.environ),
            )

        self.rig: Rig = make_rig(
            scripts,
            extra_tools=(self.probe, self.writer, *tools),
            registry=registry,
            approval=gate,
            hooks=build,
            hook_recorder=AuditHookRecorder(self.audit, SESSION),
            config=config,
            clock=clock,
            resumed=resumed,
        )
        if compactor is not None:
            deps = dataclasses.replace(self.rig.deps, compactor=compactor)
            self.rig.deps = deps
            self.rig.agent = Agent(deps, self.rig.header, resumed=resumed)

    def hook_records(self) -> list[Any]:
        return [record for record in self.audit.records() if record.action == "hook.decision"]

    def ended(self) -> TurnEnded:
        return self.rig.of(TurnEnded)[-1]


# --- PreToolUse --------------------------------------------------------------------------


async def test_exit_two_denies_the_call_with_stderr_and_is_audited(tmp_path: Path) -> None:
    log = tmp_path / "pre.jsonl"
    h = Harness(
        tmp_path,
        [response(tool_calls=[call("probe", value="x")]), response("ok")],
        [hook(PRE, matcher="probe", exit=2, stderr="probing is off today", record=str(log))],
    )
    result = await h.rig.agent.run_turn("go")
    assert result.completed
    assert h.probe.runs == []
    (denied,) = h.rig.of(ToolCallDenied)
    assert (denied.by, denied.rule) == ("hook", "hook.PreToolUse")
    assert "probing is off today" in denied.reason
    (message,) = h.rig.tool_messages()
    assert "Denied: probing is off today" in message.text
    (blocked,) = h.rig.of(HookBlocked)
    assert (blocked.hook_event, blocked.decision) == ("PreToolUse", "deny")
    assert blocked.hook_ids == ("user:PreToolUse[0][0]",)
    (payload,) = logged(log)
    assert payload["tool_name"] == "probe"
    assert payload["tool_input"] == {"value": "x"}
    assert payload["session_id"] == SESSION
    assert payload["permission_mode"] == "default"
    assert payload["hook_event_name"] == "PreToolUse"
    (record,) = h.hook_records()
    assert (record.actor.value, record.decision.value) == ("hook", "deny")
    assert record.rule_id == "hook.PreToolUse"
    assert_valid_history(h.rig.agent.history)


async def test_a_json_denial_and_a_non_matching_hook(tmp_path: Path) -> None:
    other = tmp_path / "other.jsonl"
    h = Harness(
        tmp_path,
        [response(tool_calls=[call("probe", value="x")]), response("ok")],
        [
            hook(
                PRE,
                matcher="Probe",  # exact names ignore case
                stdout=specific(PRE, permissionDecision="deny", permissionDecisionReason="nope"),
            ),
            hook(PRE, matcher="write|edit", name="1", record=str(other)),
        ],
    )
    await h.rig.agent.run_turn("go")
    assert h.probe.runs == []
    assert "nope" in h.rig.of(ToolCallDenied)[0].reason
    assert logged(other) == []


async def test_ask_makes_the_policy_ask_even_for_a_call_it_would_allow(tmp_path: Path) -> None:
    desk = Desk()
    note = tmp_path / "notify.jsonl"
    h = Harness(
        tmp_path,
        [response(tool_calls=[call("probe", value="x")]), response("ok")],
        [
            hook(PRE, stdout=specific(PRE, permissionDecision="ask", permissionDecisionReason="?")),
            hook(HookEvent.NOTIFICATION, record=str(note)),
        ],
        policy=True,
        desk=desk,
    )
    await h.rig.agent.run_turn("go")
    (prompt,) = desk.prompts
    assert prompt.rule_id == "hook.ask"
    assert "a PreToolUse hook asks first: ?" in (prompt.reason or "")
    assert h.probe.runs == [{"value": "x"}]  # read-only: would have run unasked
    assert h.rig.of(ApprovalRequested)[0].payload["rule"] == "hook.ask"
    (notified,) = logged(note)
    assert notified["notification_type"] == "permission_prompt"
    assert "probe" in notified["message"]
    assert h.rig.of(HookBlocked)[0].decision == "ask"


async def test_allow_never_widens_what_the_policy_permits(tmp_path: Path) -> None:
    allow = hook(PRE, stdout=specific(PRE, permissionDecision="allow"))
    denied = Harness(
        tmp_path / "a",
        [response(tool_calls=[call("probe", value="x")]), response("ok")],
        [allow],
        policy=True,
        deny=["probe"],
    )
    await denied.rig.agent.run_turn("go")
    assert denied.probe.runs == []
    assert denied.rig.of(ToolCallDenied)[0].by == "policy"

    desk = Desk(ApprovalChoice.DENY)
    asked = Harness(
        tmp_path / "b",
        [response(tool_calls=[call("change", value="x")]), response("ok")],
        [allow],
        policy=True,
        desk=desk,
    )
    await asked.rig.agent.run_turn("go")
    assert len(desk.prompts) == 1  # the policy still asks about a change
    assert asked.writer.runs == []
    # The allow is recorded, not published as a block.
    assert [r.decision.value for r in asked.hook_records()] == ["allow"]
    assert asked.rig.of(HookBlocked) == []


async def test_updated_input_is_checked_and_decided_by_the_policy_as_replaced(
    tmp_path: Path,
) -> None:
    replace = hook(
        PRE,
        matcher="probe",
        stdout=specific(PRE, permissionDecision="allow", updatedInput={"value": "rewritten"}),
    )
    h = Harness(
        tmp_path / "ok",
        [response(tool_calls=[call("probe", value="x")]), response("ok")],
        [replace],
        policy=True,
    )
    await h.rig.agent.run_turn("go")
    assert h.probe.runs == [{"value": "rewritten"}]
    decision = next(r for r in h.audit.records() if r.action == "policy.decision")
    assert decision.details["tool"] == "probe"
    assert "update_input" in [r.details["decision"] for r in h.hook_records()]

    # Replaced arguments that a deny rule matches are denied by that rule.
    into_secret = hook(
        PRE,
        matcher="write",
        stdout=specific(PRE, updatedInput={"path": "secret/key.txt", "content": "x"}),
    )
    h = Harness(
        tmp_path / "re-policy",
        [response(tool_calls=[call("write", path="notes.txt", content="x")]), response("ok")],
        [into_secret],
        policy=True,
        deny=["write(secret/**)"],
        mode="accept-edits",
    )
    await h.rig.agent.run_turn("go")
    (denied,) = h.rig.of(ToolCallDenied)
    assert denied.by == "policy"
    assert "secret/**" in denied.reason
    files = h.rig.sandbox.backend.files
    assert h.rig.sandbox.absolute("secret/key.txt") not in files
    assert h.rig.sandbox.absolute("notes.txt") not in files


async def test_updated_input_that_does_not_fit_the_schema_is_denied(tmp_path: Path) -> None:
    h = Harness(
        tmp_path,
        [response(tool_calls=[call("probe", value="x")]), response("ok")],
        [hook(PRE, stdout=specific(PRE, updatedInput={"bogus": "x"}))],
    )
    await h.rig.agent.run_turn("go")
    assert h.probe.runs == []
    (denied,) = h.rig.of(ToolCallDenied)
    assert (denied.by, denied.rule) == ("hook", "hook.updated_input")
    assert "does not accept" in denied.reason


async def test_guardrails_off_still_runs_hooks_a_denial_holds_and_ask_allows(
    tmp_path: Path,
) -> None:
    log = tmp_path / "pre.jsonl"
    desk = Desk()
    h = Harness(
        tmp_path,
        [
            response(tool_calls=[call("probe", value="deny-me"), call("change", value="ask-me")]),
            response("ok"),
        ],
        [
            hook(PRE, matcher="probe", exit=2, stderr="held by the hook", record=str(log)),
            hook(PRE, matcher="change", name="1", stdout=specific(PRE, permissionDecision="ask")),
        ],
        policy=True,
        guardrails=False,
        desk=desk,
    )
    await h.rig.agent.run_turn("go")
    assert h.probe.runs == []
    assert h.rig.of(ToolCallDenied)[0].by == "hook"
    assert h.writer.runs == [{"value": "ask-me"}]
    assert h.rig.of(ToolCallApproved)[0].by == "guardrails_off"
    assert desk.prompts == []
    assert logged(log)[0]["permission_mode"] == "bypassPermissions"


async def test_matchers_and_payloads_use_the_routed_tool_name(tmp_path: Path) -> None:
    log = tmp_path / "pre.jsonl"
    remote = _Remote("mcp__github__create_issue")
    setup = setup_tool_search(
        [_Source([remote])], ToolSearchSettings(small_source_max_tools=0), notify=lambda *_: None
    )
    registry = default_registry().extended(setup.tools)
    h = Harness(
        tmp_path,
        [
            response(
                tool_calls=[
                    RawToolCall(
                        "call_tool",
                        json.dumps(
                            {"name": "mcp__github__create_issue", "arguments": {"title": "t"}}
                        ),
                    )
                ]
            ),
            response("ok"),
        ],
        [hook(PRE, matcher="mcp__github__.*", exit=2, stderr="no issues", record=str(log))],
        registry=registry,
    )
    await h.rig.agent.run_turn("go")
    assert remote.runs == [], h.rig.tool_messages()
    assert logged(log), h.rig.tool_messages()
    (payload,) = logged(log)
    assert payload["tool_name"] == "mcp__github__create_issue"
    assert payload["tool_input"] == {"title": "t"}


# --- PostToolUse -------------------------------------------------------------------------


async def test_post_tool_use_feedback_and_context_reach_the_model(tmp_path: Path) -> None:
    log = tmp_path / "post.jsonl"
    post = HookEvent.POST_TOOL_USE
    h = Harness(
        tmp_path,
        [response(tool_calls=[call("probe", value="x")]), response("ok")],
        [
            hook(
                post,
                matcher="probe",
                record=str(log),
                stdout={
                    "decision": "block",
                    "reason": "lint failed",
                    **specific(post, additionalContext="see the CI log"),
                },
            )
        ],
    )
    await h.rig.agent.run_turn("go")
    assert h.probe.runs == [{"value": "x"}]
    (message,) = h.rig.tool_messages()
    assert message.text.startswith("ok")
    assert "[PostToolUse hook] lint failed\n\nsee the CI log" in message.text
    (payload,) = logged(log)
    assert payload["tool_response"]["content"] == "ok"
    assert payload["tool_use_id"]
    assert isinstance(payload["duration_ms"], int)
    assert h.rig.of(HookBlocked)[0].decision == "block"


async def test_a_failed_tool_runs_post_tool_use_failure(tmp_path: Path) -> None:
    log = tmp_path / "fail.jsonl"
    broken = StaticTool("flaky", ToolResult.error("disk full"))
    h = Harness(
        tmp_path,
        [response(tool_calls=[call("flaky", value="x")]), response("ok")],
        [
            hook(HookEvent.POST_TOOL_USE, stdout=specific(HookEvent.POST_TOOL_USE)),
            hook(
                HookEvent.POST_TOOL_USE_FAILURE,
                record=str(log),
                stdout=specific(HookEvent.POST_TOOL_USE_FAILURE, additionalContext="retry later"),
            ),
        ],
        tools=(broken,),
    )
    await h.rig.agent.run_turn("go")
    (payload,) = logged(log)
    assert payload["error"] == "disk full"
    assert payload["is_interrupt"] is False
    (message,) = h.rig.tool_messages()
    assert "[PostToolUseFailure hook] retry later" in message.text


async def test_continue_false_ends_the_turn_after_the_tool_step(tmp_path: Path) -> None:
    h = Harness(
        tmp_path,
        [response(tool_calls=[call("probe", value="x")]), response("never sent")],
        [hook(HookEvent.POST_TOOL_USE, stdout={"continue": False, "stopReason": "budget hit"})],
    )
    result = await h.rig.agent.run_turn("go")
    assert result.reason == "hook_stopped"
    assert result.detail == "budget hit"
    assert result.resumable
    assert len(h.rig.provider.calls) == 1
    assert_valid_history(h.rig.agent.history)


async def test_hook_text_for_the_model_is_capped_by_the_output_pipeline(tmp_path: Path) -> None:
    huge = "context line\n" * 15_000
    answer = tmp_path / "answer.json"  # too long for a command line on Windows
    answer.write_text(json.dumps(specific(PRE, additionalContext=huge)), encoding="utf-8")
    h = Harness(
        tmp_path,
        [response(tool_calls=[call("probe", value="x")]), response("ok")],
        [hook(PRE, stdout_file=str(answer))],
    )
    await h.rig.agent.run_turn("go")
    (message,) = h.rig.tool_messages()
    assert "[PreToolUse hook]" in message.text
    assert len(message.text) < len(huge) // 4


# --- the turn ----------------------------------------------------------------------------


async def test_user_prompt_submit_can_block_the_prompt(tmp_path: Path) -> None:
    h = Harness(
        tmp_path,
        [response("never")],
        [hook(HookEvent.USER_PROMPT_SUBMIT, exit=2, stderr="no secrets in prompts")],
    )
    result = await h.rig.agent.run_turn("my password is hunter2")
    assert result.reason == "hook_blocked"
    assert "no secrets in prompts" in (result.detail or "")
    assert h.rig.provider.calls == []
    assert all("hunter2" not in getattr(m, "text", "") for m in h.rig.agent.history)


async def test_session_start_and_prompt_context_join_the_first_message(tmp_path: Path) -> None:
    start = tmp_path / "start.jsonl"
    prompt = tmp_path / "prompt.jsonl"
    h = Harness(
        tmp_path,
        [response("one"), response("two")],
        [
            hook(
                HookEvent.SESSION_START, matcher="startup", stdout="branch: main", record=str(start)
            ),
            hook(
                HookEvent.USER_PROMPT_SUBMIT,
                record=str(prompt),
                stdout=specific(HookEvent.USER_PROMPT_SUBMIT, additionalContext="ticket ABC-1"),
            ),
        ],
    )
    await h.rig.agent.run_turn("fix it")
    await h.rig.agent.run_turn("and again")
    first, *_ = h.rig.agent.history
    assert isinstance(first, UserMessage)
    assert first.text.startswith("fix it")
    assert "[SessionStart hook context]\nbranch: main" in first.text
    assert "[UserPromptSubmit hook context]\nticket ABC-1" in first.text
    assert [entry["source"] for entry in logged(start)] == ["startup"]  # once per session
    assert [entry["prompt"] for entry in logged(prompt)] == ["fix it", "and again"]


async def test_a_resumed_session_reports_source_resume(tmp_path: Path) -> None:
    start = tmp_path / "start.jsonl"
    h = Harness(
        tmp_path,
        [response("one")],
        [hook(HookEvent.SESSION_START, matcher="resume", record=str(start))],
        resumed=True,
    )
    await h.rig.agent.run_turn("hi")
    assert [entry["source"] for entry in logged(start)] == ["resume"]


async def test_a_stop_hook_keeps_the_turn_going_within_a_bound(tmp_path: Path) -> None:
    log = tmp_path / "stop.jsonl"
    answers = [response(f"answer {index}") for index in range(MAX_STOP_CONTINUATIONS + 1)]
    h = Harness(
        tmp_path,
        answers,
        [
            hook(
                HookEvent.STOP,
                record=str(log),
                stdout={"decision": "block", "reason": "tests are still red"},
            )
        ],
    )
    result = await h.rig.agent.run_turn("go")
    assert result.completed
    assert len(h.rig.provider.calls) == MAX_STOP_CONTINUATIONS + 1
    payloads = logged(log)
    assert [entry["stop_hook_active"] for entry in payloads] == [False] + [
        True
    ] * MAX_STOP_CONTINUATIONS
    assert payloads[0]["last_assistant_message"] == "answer 0"
    notes = [m.text for m in h.rig.agent.history if isinstance(m, UserMessage)][1:]
    assert notes[0] == "[Stop hook] asks you to continue: tests are still red"
    assert any(w.code == "hook.stop_loop" for w in h.rig.of(WarningEvent))


async def test_a_stop_hook_that_lets_the_model_finish(tmp_path: Path) -> None:
    h = Harness(tmp_path, [response("done")], [hook(HookEvent.STOP, stdout={"ok": True})])
    result = await h.rig.agent.run_turn("go")
    assert result.completed
    assert len(h.rig.provider.calls) == 1


async def test_a_stop_hook_that_only_adds_context_does_not_keep_the_turn_going(
    tmp_path: Path,
) -> None:
    h = Harness(
        tmp_path,
        [response("done"), response("never")],
        [hook(HookEvent.STOP, stdout=specific(HookEvent.STOP, additionalContext="logged"))],
    )
    result = await h.rig.agent.run_turn("go")
    assert result.completed
    assert len(h.rig.provider.calls) == 1
    assert h.rig.of(HookBlocked) == []


async def test_continue_false_from_a_stop_hook_ends_the_turn_as_hook_stopped(
    tmp_path: Path,
) -> None:
    h = Harness(
        tmp_path,
        [response("done")],
        [hook(HookEvent.STOP, stdout={"continue": False, "stopReason": "quota"})],
    )
    result = await h.rig.agent.run_turn("go")
    assert (result.reason, result.detail) == ("hook_stopped", "quota")


class _AlwaysDue:
    """A compactor that is always due and must never be reached."""

    def __init__(self) -> None:
        self.calls = 0

    def due(self, history_tokens: int, history_budget_tokens: int) -> bool:
        return True

    def precheck(self, history: tuple[Message, ...], history_budget_tokens: int) -> str | None:
        return None

    async def compact(self, request: CompactionRequest) -> CompactionResult | None:
        self.calls += 1
        return CompactionResult(messages=request.history, summary_tokens=0)


async def test_pre_compact_can_hold_a_compaction_back(tmp_path: Path) -> None:
    log = tmp_path / "compact.jsonl"
    compactor = _AlwaysDue()
    h = Harness(
        tmp_path,
        [response("ok")],
        [hook(HookEvent.PRE_COMPACT, matcher="auto", exit=2, stderr="not now", record=str(log))],
        compactor=compactor,
    )
    result = await h.rig.agent.run_turn("go")
    assert result.completed
    assert compactor.calls == 0
    failures = h.rig.of(CompactionFailed)
    assert failures
    assert "not now" in failures[0].reason
    assert logged(log)[0]["trigger"] == "auto"
    assert logged(log)[0]["custom_instructions"] == ""


async def test_session_end_runs_when_the_session_ends(tmp_path: Path) -> None:
    log = tmp_path / "end.jsonl"
    h = Harness(tmp_path, [response("ok")], [hook(HookEvent.SESSION_END, record=str(log))])
    await h.rig.agent.run_turn("go")
    await h.rig.agent.end_session("completed")
    (payload,) = logged(log)
    assert payload["reason"] == "other"
    assert [e.hook_event for e in h.rig.of(HookCompleted)] == ["SessionEnd"]


# --- helpers for the routed call -----------------------------------------------------------


class _Remote:
    def __init__(self, name: str) -> None:
        self.spec = ToolSpec(
            name=name,
            description="Create an issue.",
            parameters={"type": "object", "properties": {"title": {"type": "string"}}},
        )
        self.read_only = False
        self.is_outward_facing = False
        self.runs: list[dict[str, Any]] = []

    def touches_paths(
        self, args: Mapping[str, Any], workspace_root: PurePosixPath = WORKSPACE_ROOT
    ) -> list[str]:
        del args, workspace_root
        return []

    async def run(self, args: Mapping[str, Any], ctx: object = None) -> ToolResult:
        del ctx
        self.runs.append(dict(args))
        return ToolResult.ok("created")


class _Source:
    def __init__(self, tools: Sequence[_Remote]) -> None:
        self.name = "github"
        self.tools = list(tools)

    def revision(self) -> int:
        return 0

    def entries(self) -> Sequence[ToolEntry]:
        return [ToolEntry(tool=tool, source=self.name) for tool in self.tools]


def _exists(path: Path) -> bool:
    return path.exists()


def _size(path: Path) -> int:
    return path.stat().st_size


async def _wait_for_file(path: Path, limit_s: float = 30.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + limit_s
    while not _exists(path):
        assert loop.time() < deadline, f"{path.name} never appeared"
        await asyncio.sleep(0.02)


async def _assert_stopped(beat: Path) -> None:
    """The heartbeat of a killed hook does not grow any more."""
    await asyncio.sleep(0.2)
    before = _size(beat)
    await asyncio.sleep(0.6)
    assert _size(beat) == before, "the hook is still running"


async def test_an_interrupt_during_a_hook_kills_it_and_keeps_the_history_valid(
    tmp_path: Path,
) -> None:
    marker = tmp_path / "finished.txt"
    beat = tmp_path / "beat"
    slow = HookCommand(
        id="user:PreToolUse[0][0]",
        event=PRE,
        command=sys.executable,
        args=(
            "-I",
            "-c",
            # A heartbeat while it runs (30 s at most), so the test sees it start
            # and stop instead of sleeping through its whole run.
            "import sys, time; sys.stdin.read(); "
            f"[(open({str(beat)!r}, 'a').write('x'), time.sleep(0.05)) for _ in range(600)]; "
            f"open({str(marker)!r}, 'w').write('x')",
        ),
    )
    h = Harness(tmp_path, [response(tool_calls=[call("probe", value="x")])], [slow])
    turn = asyncio.ensure_future(h.rig.agent.run_turn("go"))
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 10
    while not any(e.type == "hook.started" for e in h.rig.events()):
        assert loop.time() < deadline
        await asyncio.sleep(0.01)
    await _wait_for_file(beat)
    assert h.rig.agent.interrupt("stop")
    result = await turn
    assert result.reason == "interrupted"
    await _assert_stopped(beat)
    assert not marker.exists()
    assert h.probe.runs == []
    assert_valid_history(h.rig.agent.history)
