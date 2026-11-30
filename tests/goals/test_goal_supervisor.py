"""The supervisor, driven by a fake clock over scripted sessions and a fake sandbox."""

import asyncio
import contextlib
import json
from pathlib import Path
from typing import Any, cast

import pytest
from goals_fixtures import SCRIPT, Rig, drive, make_rig, wait_until

from atrox.core import FakeClock
from atrox.events import decode, format_ts
from atrox.goals import (
    GoalBusyError,
    GoalError,
    GoalState,
    SessionControls,
    VerifierRun,
    VerifyRequest,
    WakeRecord,
    WorkOutcome,
    WorkRequest,
    claims_completion,
)
from atrox.goals.testing import (
    FakeVerifier,
    ScriptedHealth,
    ScriptedSession,
    ScriptedWorkRunner,
)
from atrox.goals.verify import infrastructure_failure, verdict

WORK = ScriptedSession(tokens=1000, touch=True)
CLAIM = ScriptedSession(claim="pytest passes now", tokens=500)


def events(rig: Rig) -> list[dict[str, object]]:
    path = rig.store.events_path(rig.goal_id)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def waiting(rig: Rig) -> list[dict[str, object]]:
    """The details of the goal's ``goal.waiting_for_infrastructure`` warnings."""
    return [
        cast("dict[str, object]", e["details"])
        for e in events(rig)
        if e["type"] == "warning" and e["code"] == "goal.waiting_for_infrastructure"
    ]


def statuses(rig: Rig) -> list[object]:
    return [e["status"] for e in events(rig) if e["type"] == "goal.progress"]


def workspace_status(rig: Rig) -> str:
    text = rig.store.workspace_file(rig.goal_id, "goal.md").read_text(encoding="utf-8")
    return next(line for line in text.splitlines() if line.startswith("status: "))[8:]


async def test_happy_path_completes_only_after_the_verifier_passes(tmp_path: Path) -> None:
    rig = await make_rig(tmp_path)
    runner = rig.runner(WORK, CLAIM)
    verifier = FakeVerifier([0])
    final = await drive(rig.clock, rig.supervisor(runner, verifier).run())
    assert final is GoalState.COMPLETED
    assert rig.state() is GoalState.COMPLETED
    assert verifier.scripts == [SCRIPT]
    assert statuses(rig) == ["active", "working", "active", "working", "verifying", "completed"]
    record = rig.store.load_record(rig.goal_id)
    assert record.sessions == 2
    assert record.tokens == 1500
    assert record.last_verify is not None
    assert record.last_verify.passed
    assert workspace_status(rig) == "completed"
    assert [r.step_cap for r in runner.requests] == [rig.spec.budgets.session_steps] * 2
    assert "work session 2 of at most" in runner.requests[1].prompt
    assert "goal.verified" in rig.audit.actions()
    assert rig.audit.actions().count("goal.transition") == 6  # activation + five
    kinds = [e["type"] for e in events(rig)]
    assert kinds[-1] == "goal.ended"
    assert events(rig)[-1]["outcome"] == "completed"
    # Every line decodes as a protocol envelope, seq strictly increasing.
    seqs = [
        decode(line).seq
        for line in rig.store.events_path(rig.goal_id).read_text().split("\n")
        if line
    ]
    assert seqs == sorted(set(seqs))


async def test_a_failed_verification_goes_into_the_next_prompt(tmp_path: Path) -> None:
    rig = await make_rig(tmp_path)
    runner = rig.runner(CLAIM, CLAIM)
    verifier = FakeVerifier([1, 0], outputs=["FAILED tests/test_x.py::test_add", "ok"])
    final = await drive(rig.clock, rig.supervisor(runner, verifier).run())
    assert final is GoalState.COMPLETED
    assert verifier.runs == 2
    assert "FAILED tests/test_x.py::test_add" not in runner.requests[0].prompt
    assert "FAILED tests/test_x.py::test_add" in runner.requests[1].prompt
    assert "exited with status 1" in runner.requests[1].prompt
    record = rig.store.load_record(rig.goal_id)
    assert record.verify_failures == 1
    verified = [e for e in events(rig) if e["type"] == "goal.verified"]
    assert [v["passed"] for v in verified] == [False, True]


@pytest.mark.parametrize(
    ("budgets", "session", "reason"),
    [
        ({"max_sessions": 2}, WORK, "session budget"),
        ({"tokens": 2500}, WORK, "token budget"),
        ({"wall_clock_s": 60}, ScriptedSession(seconds=40), "wall-clock budget"),
    ],
)
async def test_budget_exhaustion_fails_the_goal(
    tmp_path: Path, budgets: dict[str, Any], session: ScriptedSession, reason: str
) -> None:
    rig = await make_rig(tmp_path, **budgets)
    final = await drive(rig.clock, rig.supervisor(rig.runner(session)).run(), step=1.0)
    assert final is GoalState.FAILED
    record = rig.store.load_record(rig.goal_id)
    assert record.reason is not None
    assert reason in record.reason
    assert events(rig)[-1]["outcome"] == "failed"


async def test_a_session_gets_what_is_left_of_the_budgets(tmp_path: Path) -> None:
    rig = await make_rig(tmp_path, tokens=2500, max_sessions=5)
    runner = rig.runner(WORK)
    await drive(rig.clock, rig.supervisor(runner).run())
    assert [r.token_cap for r in runner.requests] == [2500, 1500, 500]


async def test_blocked_by_the_agent_and_resumed_with_a_note(tmp_path: Path) -> None:
    rig = await make_rig(tmp_path)
    blocked = ScriptedSession(blocked="I need the API key for the staging server")
    final = await drive(rig.clock, rig.supervisor(rig.runner(blocked)).run())
    assert final is GoalState.BLOCKED
    record = rig.store.load_record(rig.goal_id)
    assert record.blocked_reason == "I need the API key for the staging server"
    outcome = await rig.control.unhold(rig.goal_id, "the key is in .env.staging")
    assert outcome.state is GoalState.ACTIVE
    runner = rig.runner(CLAIM)
    final = await drive(rig.clock, rig.supervisor(runner).run())
    assert final is GoalState.COMPLETED
    assert "the key is in .env.staging" in runner.requests[0].prompt


async def test_sessions_without_progress_block_the_goal(tmp_path: Path) -> None:
    rig = await make_rig(tmp_path, no_progress_sessions=3)
    idle = ScriptedSession(touch=False)
    runner = rig.runner(WORK, idle)
    final = await drive(rig.clock, rig.supervisor(runner).run())
    assert final is GoalState.BLOCKED
    assert len(runner.requests) == 4  # one with progress, then three without
    assert "no progress" in (rig.store.load_record(rig.goal_id).blocked_reason or "")


async def test_failing_sessions_back_off_and_count_as_no_progress(tmp_path: Path) -> None:
    rig = await make_rig(tmp_path, no_progress_sessions=3)
    broken = ScriptedSession(error="the model server went away")
    runner = rig.runner(broken)
    started = rig.clock.monotonic()
    final = await drive(rig.clock, rig.supervisor(runner).run(), step=1.0)
    assert final is GoalState.BLOCKED
    # 30 s after the first failure, 60 s after the second.
    assert rig.clock.monotonic() - started >= 90
    codes = [e.get("code") for e in events(rig) if e["type"] == "warning"]
    assert codes.count("goal.backoff") == 2


async def test_crash_mid_session_resumes_with_a_fresh_session(tmp_path: Path) -> None:
    rig = await make_rig(tmp_path)
    long = ScriptedSession(seconds=1000)
    task = asyncio.ensure_future(rig.supervisor(rig.runner(long)).run())
    await wait_until(
        rig.clock, lambda: rig.store.load_record(rig.goal_id).current_session is not None
    )
    task.cancel()  # the process is killed
    with pytest.raises(asyncio.CancelledError):
        await task
    record = rig.store.load_record(rig.goal_id)
    assert record.state is GoalState.WORKING
    assert record.current_session is not None
    cut = record.current_session

    runner = rig.runner(CLAIM)
    final = await drive(rig.clock, rig.supervisor(runner).run())
    assert final is GoalState.COMPLETED
    record = rig.store.load_record(rig.goal_id)
    assert next((e.session_id, e.ended) for e in record.history) == (cut, "crashed")
    # What the cut-off session was charged is shown on its line, not 0 (#119).
    crashed = record.history[0]
    assert crashed.tokens == long.tokens
    assert record.tokens == sum(entry.tokens for entry in record.history)
    assert record.current_tokens == 0
    assert record.sessions == 2
    assert "work session 2" in runner.requests[0].prompt
    assert any("recovered after a crash" in str(e.get("detail")) for e in events(rig))


async def test_crash_mid_verification_runs_the_verifier_again(tmp_path: Path) -> None:
    rig = await make_rig(tmp_path)
    slow = FakeVerifier([0], clock=rig.clock, seconds=1000)
    task = asyncio.ensure_future(rig.supervisor(rig.runner(CLAIM), slow).run())
    await wait_until(rig.clock, lambda: rig.state() is GoalState.VERIFYING)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert rig.state() is GoalState.VERIFYING
    assert slow.runs == 0

    verifier = FakeVerifier([0])
    runner = rig.runner(CLAIM)
    final = await drive(rig.clock, rig.supervisor(runner, verifier).run())
    assert final is GoalState.COMPLETED
    assert verifier.runs == 1
    assert runner.requests == []  # no new session was needed


async def test_pause_interrupts_the_session_and_resume_carries_on(tmp_path: Path) -> None:
    rig = await make_rig(tmp_path)
    runner = rig.runner(ScriptedSession(seconds=1000), CLAIM)
    supervisor = rig.supervisor(runner)
    task = asyncio.ensure_future(supervisor.run())
    await wait_until(rig.clock, lambda: rig.state() is GoalState.WORKING)
    supervisor.request_pause("going to lunch")
    final = await drive(rig.clock, task)
    assert final is GoalState.PAUSED
    record = rig.store.load_record(rig.goal_id)
    assert record.reason == "going to lunch"
    assert record.history[-1].ended == "interrupted"
    assert workspace_status(rig) == "paused"
    assert events(rig)[-1]["type"] == "goal.ended"

    # Resumed: PAUSED -> ACTIVE, and a new supervisor carries on.
    await rig.control.unhold(rig.goal_id)
    final = await drive(rig.clock, rig.supervisor(runner).run())
    assert final is GoalState.COMPLETED


async def test_pause_from_another_process_goes_through_the_control_file(tmp_path: Path) -> None:
    rig = await make_rig(tmp_path)
    supervisor = rig.supervisor(rig.runner(ScriptedSession(seconds=1000)))
    task = asyncio.ensure_future(supervisor.run())
    await wait_until(rig.clock, lambda: rig.state() is GoalState.WORKING)
    outcome = await rig.control.pause(rig.goal_id)
    assert outcome.requested
    final = await drive(rig.clock, task, step=1.0)
    assert final is GoalState.PAUSED


async def test_pause_without_a_supervisor_is_applied_at_once(tmp_path: Path) -> None:
    rig = await make_rig(tmp_path)
    outcome = await rig.control.pause(rig.goal_id)
    assert not outcome.requested
    assert rig.state() is GoalState.PAUSED
    assert rig.audit.records[-1][3] is True  # by the user


async def test_cancel_during_a_session(tmp_path: Path) -> None:
    rig = await make_rig(tmp_path)
    supervisor = rig.supervisor(rig.runner(ScriptedSession(seconds=1000)))
    task = asyncio.ensure_future(supervisor.run())
    await wait_until(rig.clock, lambda: rig.state() is GoalState.WORKING)
    supervisor.request_cancel()
    final = await drive(rig.clock, task)
    assert final is GoalState.CANCELLED
    assert events(rig)[-1] == {**events(rig)[-1], "type": "goal.ended", "outcome": "cancelled"}
    with pytest.raises(GoalError):
        await rig.control.unhold(rig.goal_id)


async def test_cancel_stops_a_running_verifier_but_pause_waits_for_it(tmp_path: Path) -> None:
    rig = await make_rig(tmp_path)
    slow = FakeVerifier([1], clock=rig.clock, seconds=100)
    supervisor = rig.supervisor(rig.runner(CLAIM), slow)
    task = asyncio.ensure_future(supervisor.run())
    await wait_until(rig.clock, lambda: rig.state() is GoalState.VERIFYING)
    assert rig.state() is GoalState.VERIFYING
    supervisor.request_pause()
    await rig.clock.run_for(10)
    await asyncio.sleep(0.001)
    assert rig.state() is GoalState.VERIFYING  # a pause waits for the verifier
    supervisor.request_cancel()
    final = await drive(rig.clock, task)
    assert final is GoalState.CANCELLED
    assert slow.runs == 0


async def test_a_tampered_verify_script_is_detected_and_never_runs(tmp_path: Path) -> None:
    rig = await make_rig(tmp_path)
    planted = b"#!/bin/bash\nexit 0\n"
    rig.store.workspace_file(rig.goal_id, "verify.sh").write_bytes(planted)
    verifier = FakeVerifier([0])
    final = await drive(rig.clock, rig.supervisor(rig.runner(CLAIM), verifier).run())
    assert final is GoalState.COMPLETED
    assert verifier.scripts == [SCRIPT]  # the pristine copy ran
    warnings = [e for e in events(rig) if e["type"] == "warning"]
    assert [w["code"] for w in warnings].count("goal.definition_changed") == 1
    assert "goal.tampered" in rig.audit.actions()
    assert rig.store.workspace_file(rig.goal_id, "verify.sh").read_bytes() == SCRIPT


async def test_a_changed_definition_counts_after_the_user_approves_it(tmp_path: Path) -> None:
    rig = await make_rig(tmp_path)
    await rig.control.pause(rig.goal_id)
    new_script = b"#!/bin/bash\npytest -q tests/unit\n"
    rig.store.workspace_file(rig.goal_id, "verify.sh").write_bytes(new_script)
    _, changed = await rig.control.approve(rig.goal_id)
    assert changed
    await rig.control.unhold(rig.goal_id)
    verifier = FakeVerifier([0])
    await drive(rig.clock, rig.supervisor(rig.runner(CLAIM), verifier).run())
    assert verifier.scripts == [new_script]
    assert "goal.approved" in rig.audit.actions()
    assert "goal.tampered" not in rig.audit.actions()


async def test_a_goal_without_verifier_needs_a_person(tmp_path: Path) -> None:
    rig = await make_rig(tmp_path, script=None)
    final = await drive(rig.clock, rig.supervisor(rig.runner(CLAIM)).run())
    assert final is GoalState.BLOCKED
    assert "no verifier" in (rig.store.load_record(rig.goal_id).blocked_reason or "")
    await rig.control.confirm(rig.goal_id)
    assert rig.state() is GoalState.COMPLETED


async def test_confirm_is_refused_for_a_goal_with_a_verifier(tmp_path: Path) -> None:
    rig = await make_rig(tmp_path)
    blocked = ScriptedSession(blocked="need help")
    await drive(rig.clock, rig.supervisor(rig.runner(blocked)).run())
    with pytest.raises(GoalError, match="verifier"):
        await rig.control.confirm(rig.goal_id)


async def test_a_final_answer_that_claims_completion_is_verified(tmp_path: Path) -> None:
    rig = await make_rig(tmp_path)
    said = ScriptedSession(text="Done. All success criteria are met.")
    verifier = FakeVerifier([0])
    final = await drive(rig.clock, rig.supervisor(rig.runner(said), verifier).run())
    assert final is GoalState.COMPLETED
    claim = rig.store.load_record(rig.goal_id).claim
    assert claim is not None
    assert claim.source == "heuristic"


@pytest.mark.parametrize(
    ("text", "claimed"),
    [
        ("The goal is complete.", True),
        ("All the criteria are now met.", True),
        ("The goal is not complete yet.", False),
        ("The task is almost done.", False),
        ("Next session: finish the parser.", False),
    ],
)
def test_completion_heuristic(text: str, claimed: bool) -> None:
    assert claims_completion(text) is claimed


async def test_taint_is_sticky_across_the_goals_sessions(tmp_path: Path) -> None:
    rig = await make_rig(tmp_path)
    taint = {"kind": "shell", "source": "bash", "detail": "curl", "tool_call_id": None}
    runner = rig.runner(ScriptedSession(taint=taint), ScriptedSession(), CLAIM)
    await drive(rig.clock, rig.supervisor(runner).run())
    assert [r.taint for r in runner.requests] == [None, taint, taint]
    assert rig.store.load_record(rig.goal_id).taint == taint


async def test_the_verifier_is_retried_when_the_sandbox_is_down(tmp_path: Path) -> None:
    rig = await make_rig(tmp_path)
    verifier = FakeVerifier([0], unavailable=1)
    final = await drive(rig.clock, rig.supervisor(rig.runner(CLAIM), verifier).run())
    assert final is GoalState.COMPLETED
    assert verifier.opened == 2


async def test_a_verifier_that_keeps_failing_to_run_waits_longer_and_starts_no_session(
    tmp_path: Path,
) -> None:
    # Issue #92: the health check says Docker is fine, yet the verifier cannot run
    # (a mount fails). That is no verdict: no session, no failed verification, and
    # the waits grow instead of retrying every 30 seconds for ever.
    rig = await make_rig(tmp_path)
    verifier = FakeVerifier([0], unavailable=4)
    runner = rig.runner(CLAIM)
    final = await drive(rig.clock, rig.supervisor(runner, verifier, ScriptedHealth()).run())
    assert final is GoalState.COMPLETED
    assert verifier.opened == 5
    assert len(runner.requests) == 1  # only the session that claimed completion
    record = rig.store.load_record(rig.goal_id)
    assert record.sessions == 1
    assert record.verify_failures == 0
    assert record.no_progress == 0
    waits = [details["wait_s"] for details in waiting(rig)]
    assert waits == [30.0, 60.0, 120.0, 240.0]
    assert all(str(d["problem"]).startswith("the verifier could not run") for d in waiting(rig))
    verified = [e for e in events(rig) if e["type"] == "goal.verified"]
    assert [bool(e["error"]) for e in verified] == [True, True, True, True, False]


class SequencedVerifier(FakeVerifier):
    """Answers each run with the next of ``plan``: ``infra``, ``fail`` or ``pass``."""

    def __init__(self, plan: list[str]) -> None:
        super().__init__()
        self.plan = plan

    async def verify(self, request: VerifyRequest) -> VerifierRun:
        step = self.plan.pop(0)
        clock = FakeClock()
        if step == "infra":
            return infrastructure_failure(
                "the verifier container could not be started", clock=clock, sha256=request.sha256
            )
        code = 0 if step == "pass" else 1
        return verdict(code, "1 failed\n", duration_ms=5, clock=clock, sha256=request.sha256)


async def test_a_verdict_resets_the_verifier_back_off(tmp_path: Path) -> None:
    rig = await make_rig(tmp_path)
    verifier = SequencedVerifier(["infra", "infra", "fail", "infra", "pass"])
    runner = rig.runner(CLAIM, CLAIM)
    final = await drive(rig.clock, rig.supervisor(runner, verifier, ScriptedHealth()).run())
    assert final is GoalState.COMPLETED
    assert verifier.plan == []
    record = rig.store.load_record(rig.goal_id)
    assert record.sessions == 2  # only the real failure (exit 1) cost a session
    assert record.verify_failures == 1
    waits = [details["wait_s"] for details in waiting(rig)]
    assert waits == [30.0, 60.0, 30.0]


UNREADABLE = (
    "the verifier container could not be started: the workspace cannot be read in the "
    "verifier container (check its permissions: uid 1000 must be able to read it): "
    "/bin/ls: cannot access '/workspace/.': Permission denied"
)
"""What the isolated verifier reports after the agent ran ``chmod 000 /workspace``."""


class BrokenVerifier(FakeVerifier):
    """A verifier that never starts, with the given error."""

    def __init__(self, error: str) -> None:
        super().__init__()
        self.error = error
        self.calls = 0

    async def verify(self, request: VerifyRequest) -> VerifierRun:
        self.calls += 1
        return infrastructure_failure(self.error, clock=FakeClock(), sha256=request.sha256)


async def test_an_unreadable_workspace_blocks_the_goal_after_five_verifier_errors(
    tmp_path: Path,
) -> None:
    # Review of PR #98: `chmod 000 /workspace` at the end of a session made every
    # verifier run an infrastructure error, and the goal waited for ever.
    rig = await make_rig(tmp_path)
    verifier = BrokenVerifier(UNREADABLE)
    runner = rig.runner(CLAIM)
    final = await drive(rig.clock, rig.supervisor(runner, verifier, ScriptedHealth()).run())
    assert final is GoalState.BLOCKED
    assert verifier.calls == 5
    assert len(runner.requests) == 1
    record = rig.store.load_record(rig.goal_id)
    assert record.sessions == 1
    assert record.verify_failures == 0
    assert record.infra_failures == 5
    assert record.outage is None
    reason = record.blocked_reason or ""
    assert reason.startswith("the verifier could not start 5 times in a row: ")
    assert "Permission denied" in reason
    assert "permissions" in reason
    assert f"atrox goal resume {rig.goal_id}" in reason


async def test_the_verifier_error_cap_is_configurable(tmp_path: Path) -> None:
    rig = await make_rig(tmp_path)
    verifier = BrokenVerifier("docker: Error response from daemon")
    supervisor = rig.supervisor(
        rig.runner(CLAIM), verifier, ScriptedHealth(), max_verifier_errors=2
    )
    assert await drive(rig.clock, supervisor.run()) is GoalState.BLOCKED
    assert verifier.calls == 2


async def test_the_verifier_error_count_survives_a_supervisor_restart(tmp_path: Path) -> None:
    rig = await make_rig(tmp_path)
    verifier = BrokenVerifier("docker: Error response from daemon")
    first = asyncio.ensure_future(
        rig.supervisor(rig.runner(CLAIM), verifier, ScriptedHealth()).run()
    )
    # The state file, not the call count: the count is saved after the run.
    await wait_until(rig.clock, lambda: rig.store.load_record(rig.goal_id).infra_failures >= 3)
    first.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await first
    assert rig.store.load_record(rig.goal_id).infra_failures == 3
    # A new supervisor (a crash, a reboot) carries on counting: two more block it.
    second = rig.supervisor(rig.runner(), verifier, ScriptedHealth())
    assert await drive(rig.clock, second.run()) is GoalState.BLOCKED
    assert verifier.calls == 5


async def test_a_sandbox_that_never_comes_back_fails_the_goal_at_its_deadline(
    tmp_path: Path,
) -> None:
    rig = await make_rig(tmp_path, wall_clock_s=3600)
    verifier = FakeVerifier([0], unavailable=1000)
    health = ScriptedHealth(["docker is not running"])
    final = await drive(
        rig.clock, rig.supervisor(rig.runner(CLAIM), verifier, health).run(), step=60.0
    )
    assert final is GoalState.FAILED
    record = rig.store.load_record(rig.goal_id)
    assert record.failure == "budget"  # `atrox goal extend` can reopen it
    assert "verifier could not run" in (record.reason or "")
    assert record.sessions == 1
    assert record.no_progress == 0
    assert health.checks >= 3


async def test_a_sleeping_goal_wakes_on_its_timer(tmp_path: Path) -> None:
    rig = await make_rig(tmp_path)
    later = format_ts(rig.clock.now().replace(hour=6))
    sleep = ScriptedSession(wake=WakeRecord("timer", at=later, reason="the build takes hours"))
    runner = rig.runner(sleep, CLAIM)
    final = await drive(rig.clock, rig.supervisor(runner).run(), step=600.0)
    assert final is GoalState.COMPLETED
    assert "sleeping" in statuses(rig)
    assert rig.clock.now().hour >= 6
    assert "You were woken" in runner.requests[1].prompt


async def test_two_supervisors_never_run_one_goal(tmp_path: Path) -> None:
    rig = await make_rig(tmp_path)
    first = rig.supervisor(rig.runner(ScriptedSession(seconds=1000)))
    task = asyncio.ensure_future(first.run())
    await wait_until(rig.clock, lambda: rig.state() is GoalState.WORKING)
    with pytest.raises(GoalBusyError):
        await rig.supervisor(rig.runner(CLAIM)).run()
    first.request_cancel()
    await drive(rig.clock, task)


async def test_a_draft_is_not_run(tmp_path: Path) -> None:
    rig = await make_rig(tmp_path, activate=False)
    with pytest.raises(GoalError, match="draft"):
        await rig.supervisor(rig.runner(CLAIM)).run()


async def test_event_numbers_continue_after_a_restart(tmp_path: Path) -> None:
    rig = await make_rig(tmp_path)
    blocked = ScriptedSession(blocked="question")
    await drive(rig.clock, rig.supervisor(rig.runner(blocked)).run())
    await rig.control.unhold(rig.goal_id)
    await drive(rig.clock, rig.supervisor(rig.runner(CLAIM)).run())
    seqs = [int(str(e["seq"])) for e in events(rig)]
    assert seqs == list(range(seqs[0], seqs[0] + len(seqs)))


async def test_a_goal_out_of_budget_is_extended_and_carries_on(tmp_path: Path) -> None:
    rig = await make_rig(tmp_path, max_sessions=1)
    final = await drive(rig.clock, rig.supervisor(rig.runner(WORK)).run())
    assert final is GoalState.FAILED
    record = rig.store.load_record(rig.goal_id)
    assert record.failure == "budget"
    with pytest.raises(GoalError, match="extend"):
        await rig.control.unhold(rig.goal_id)
    with pytest.raises(GoalError, match="still used up"):
        await rig.control.extend(rig.goal_id, tokens=1000)
    outcome = await rig.control.extend(rig.goal_id, sessions=2, wall_clock_s=3600)
    assert outcome.state is GoalState.ACTIVE
    record = rig.store.load_record(rig.goal_id)
    assert record.failure is None
    spec, _ = rig.store.pristine(rig.goal_id)
    assert spec.budgets.max_sessions == 3
    assert spec.budgets.wall_clock_s == rig.spec.budgets.wall_clock_s + 3600
    extended = [r for r in rig.audit.records if r[0] == "goal.extended"]
    assert len(extended) == 1
    assert extended[0][3] is True  # by the user
    assert extended[0][2]["added"] == {"tokens": 0, "wall_clock_s": 3600, "sessions": 2}
    # The raised budget is the approved definition now: no tampering is reported.
    final = await drive(rig.clock, rig.supervisor(rig.runner(CLAIM)).run())
    assert final is GoalState.COMPLETED
    assert "goal.tampered" not in rig.audit.actions()
    ended = [e["outcome"] for e in events(rig) if e["type"] == "goal.ended"]
    assert ended == ["failed", "completed"]


async def test_only_a_budget_failure_can_be_extended(tmp_path: Path) -> None:
    rig = await make_rig(tmp_path)
    with pytest.raises(GoalError, match="only a goal that failed because a budget"):
        await rig.control.extend(rig.goal_id, tokens=1000)
    await rig.control.cancel(rig.goal_id)
    with pytest.raises(GoalError, match="only a goal that failed"):
        await rig.control.extend(rig.goal_id, tokens=1000)
    with pytest.raises(GoalError, match="positive"):
        await rig.control.extend(rig.goal_id)


class _SandboxNoting(ScriptedWorkRunner):
    """A runner whose session start kept a stale sandbox container (#116)."""

    async def run(self, request: WorkRequest, controls: SessionControls) -> WorkOutcome:
        if not self.requests:
            request.report.sandbox.append(("kept", "configuration changed: .envrc kept"))
        return await super().run(request, controls)


async def test_a_kept_stale_sandbox_is_a_warning_an_audit_record_and_a_status_line(
    tmp_path: Path,
) -> None:
    rig = await make_rig(tmp_path)
    runner = _SandboxNoting([CLAIM], clock=rig.clock)
    final = await drive(rig.clock, rig.supervisor(runner).run())
    assert final is GoalState.COMPLETED
    record = rig.store.load_record(rig.goal_id)
    assert record.sandbox_note == "configuration changed: .envrc kept"
    codes = [e.get("code") for e in events(rig) if e["type"] == "warning"]
    assert "goal.sandbox_kept" in codes
    assert any(action == "goal.sandbox_kept" for action, *_ in rig.audit.records)
