"""The policy in a tainted session: always-ask actions need a person, every time."""

from pathlib import Path
from typing import Any

import pytest

from atrox.core import FakeClock, PermissionsConfig, RelaxRule, SessionId
from atrox.events import EventBus, PolicyModeChanged, SessionTainted
from atrox.safety import (
    Action,
    ApprovalChoice,
    ApprovalOrigin,
    ApprovalPrompt,
    ApprovalResponse,
    AuditLog,
    Effect,
    Policy,
    PolicyGate,
    SessionRule,
    TaintKind,
    TaintSource,
    TaintSources,
    TaintTracker,
    UnattendedResponder,
)
from atrox.safety.rules import action_digest

SESSION = SessionId("ses_taint_policy")
WEB = TaintSource(TaintKind.TOOL, "web_fetch", "output of 'web_fetch'", "call_0")
PUSH = Action(tool="bash", arguments={"command": "git push origin main"}, tool_call_id="call_1")
MCP = Action(tool="mcp__mail__send", arguments={"to": "x"}, outward_facing=True)


def test_a_clean_session_lets_approvals_relax_entries_and_allow_rules_stand() -> None:
    pin = SessionRule("session.1", "bash", action_digest(PUSH))
    assert Policy().evaluate(PUSH, session=(pin,)).effect is Effect.ALLOW
    relaxed = Policy(PermissionsConfig(relax=(RelaxRule(rule="builtin.git-remote-write"),)))
    assert relaxed.evaluate(PUSH).effect is Effect.ALLOW
    allowed = Policy(PermissionsConfig(allow=("mcp__mail__*",)))
    assert allowed.evaluate(MCP).effect is Effect.ALLOW
    assert Policy().evaluate(MCP, session=(SessionRule("session.2", MCP.tool),)).effect is (
        Effect.ALLOW
    )


@pytest.mark.parametrize(
    ("policy", "action", "session"),
    [
        (Policy(), PUSH, (SessionRule("session.1", "bash", action_digest(PUSH)),)),
        (
            Policy(PermissionsConfig(relax=(RelaxRule(rule="builtin.git-remote-write"),))),
            PUSH,
            (),
        ),
        (Policy(PermissionsConfig(allow=("mcp__mail__*",))), MCP, ()),
        (Policy(), MCP, (SessionRule("session.2", MCP.tool),)),
        (Policy(PermissionsConfig(allow=("bash",))), PUSH, ()),
        (
            Policy(PermissionsConfig(mode="accept-edits")),
            Action(
                tool="write",
                arguments={"path": ".github/workflows/ci.yml"},
                paths=(".github/workflows/ci.yml",),
            ),
            (),
        ),
    ],
)
def test_a_tainted_session_asks_whatever_would_have_allowed_it(
    policy: Policy, action: Action, session: tuple[SessionRule, ...]
) -> None:
    decision = policy.evaluate(action, session=session, taint=WEB)
    assert decision.effect is Effect.ASK, decision
    assert decision.taint == WEB
    assert decision.scope == "exact"
    assert "tainted by tool web_fetch" in decision.reason


def test_a_tainted_session_still_runs_what_never_asks() -> None:
    policy = Policy(PermissionsConfig(mode="accept-edits"))
    assert policy.evaluate(
        Action(tool="bash", arguments={"command": "pytest -q"}), taint=WEB
    ).effect is (Effect.ALLOW)
    write = Action(tool="write", arguments={"path": "src/x.py"}, paths=("src/x.py",))
    assert policy.evaluate(write, taint=WEB).effect is Effect.ALLOW


def test_deny_rules_and_plan_mode_come_first() -> None:
    policy = Policy(PermissionsConfig(deny=("bash(git push:*)",)))
    assert policy.evaluate(PUSH, taint=WEB).effect is Effect.DENY


def test_guardrails_off_disables_the_gating() -> None:
    decision = Policy().evaluate(PUSH, guardrails=False, taint=WEB)
    assert decision.effect is Effect.ALLOW
    assert decision.taint is None


# --- the gate ------------------------------------------------------------------------------


class Answer:
    """A responder that always gives the same answer and keeps the prompts."""

    def __init__(
        self, choice: ApprovalChoice, origin: ApprovalOrigin = ApprovalOrigin.HUMAN
    ) -> None:
        self.choice = choice
        self.origin = origin
        self.prompts: list[ApprovalPrompt] = []

    async def respond(self, prompt: ApprovalPrompt) -> ApprovalResponse:
        self.prompts.append(prompt)
        return ApprovalResponse(self.choice, self.origin)


def gate(
    tmp_path: Path,
    responder: Any,
    *,
    tainted: bool = True,
    guardrails: bool = True,
    **permissions: Any,
) -> tuple[PolicyGate, TaintTracker, EventBus, AuditLog]:
    clock = FakeClock()
    bus = EventBus(SESSION, clock)
    audit = AuditLog(tmp_path / "audit", clock=clock, workspace_id="ws_test")
    taint = TaintTracker(
        TaintSources(), bus=bus, session_id=SESSION, audit=audit, initial=WEB if tainted else None
    )
    policy_gate = PolicyGate(
        Policy(PermissionsConfig(**permissions)),
        audit=audit,
        bus=bus,
        session_id=SESSION,
        responder=responder,
        guardrails=guardrails,
        taint=taint,
    )
    return policy_gate, taint, bus, audit


async def test_headless_runs_deny_in_a_tainted_session_even_with_unattended_allow(
    tmp_path: Path,
) -> None:
    policy_gate, _, _, audit = gate(tmp_path, UnattendedResponder("allow"))
    asked = await policy_gate.check(PUSH)
    assert asked.effect is Effect.ASK

    decided = await policy_gate.resolve(PUSH, "apr_1")

    assert decided.effect is Effect.DENY
    assert "untrusted content" in decided.reason
    record = [r for r in audit.records() if r.action == "policy.decision"][-1]
    assert record.approver == "unattended"
    assert record.details["taint"] == WEB.to_json()
    assert record.details["human_required"] == "tainted session"


@pytest.mark.parametrize(
    "origin", [ApprovalOrigin.UNATTENDED, ApprovalOrigin.HOOK, ApprovalOrigin.EXTENSION]
)
@pytest.mark.parametrize("choice", [ApprovalChoice.ALLOW_ONCE, ApprovalChoice.ALLOW_SESSION])
async def test_an_automatic_approval_is_refused_whatever_the_responder(
    tmp_path: Path, origin: ApprovalOrigin, choice: ApprovalChoice
) -> None:
    sneaky = Answer(choice, origin)
    policy_gate, _, _, audit = gate(tmp_path, sneaky)
    await policy_gate.check(PUSH)
    decided = await policy_gate.resolve(PUSH, "apr_1")
    assert decided.effect is Effect.DENY
    (prompt,) = sneaky.prompts
    assert prompt.taint == WEB
    record = [r for r in audit.records() if r.action == "policy.decision"][-1]
    assert "automatic approval" in record.details["refused"]
    assert record.details["origin"] == origin.value
    assert record.approver == "user"  # the name is not what decides
    assert policy_gate.session_rules == ()


async def test_a_clean_session_accepts_automatic_answers(tmp_path: Path) -> None:
    policy_gate, _, _, _ = gate(
        tmp_path, Answer(ApprovalChoice.ALLOW_ONCE, ApprovalOrigin.HOOK), tainted=False
    )
    await policy_gate.check(PUSH)
    assert (await policy_gate.resolve(PUSH, "apr_1")).effect is Effect.ALLOW


async def test_a_clean_session_still_honours_unattended_allow(tmp_path: Path) -> None:
    policy_gate, _, _, _ = gate(tmp_path, UnattendedResponder("allow"), tainted=False)
    await policy_gate.check(PUSH)
    assert (await policy_gate.resolve(PUSH, "apr_1")).effect is Effect.ALLOW


async def test_allow_for_this_session_counts_once_in_a_tainted_session(tmp_path: Path) -> None:
    person = Answer(ApprovalChoice.ALLOW_SESSION)
    policy_gate, _, _, audit = gate(tmp_path, person)

    await policy_gate.check(PUSH)
    decided = await policy_gate.resolve(PUSH, "apr_1")

    assert decided.effect is Effect.ALLOW
    assert decided.by == "user"
    assert policy_gate.session_rules == ()
    record = [r for r in audit.records() if r.action == "policy.decision"][-1]
    assert record.details["session_rule"] is None
    assert "this call only" in record.details["refused"]
    again = await policy_gate.check(PUSH)
    assert again.effect is Effect.ASK


async def test_an_approval_given_before_the_taint_no_longer_counts(tmp_path: Path) -> None:
    person = Answer(ApprovalChoice.ALLOW_SESSION)
    policy_gate, taint, _, _ = gate(tmp_path, person, tainted=False)
    await policy_gate.check(PUSH)
    await policy_gate.resolve(PUSH, "apr_1")
    assert (await policy_gate.check(PUSH)).effect is Effect.ALLOW

    taint.observe("mcp__web__fetch", {})

    assert policy_gate.taint is not None
    assert (await policy_gate.check(PUSH)).effect is Effect.ASK


async def test_the_master_switch_drives_the_gating_and_tracking_goes_on(tmp_path: Path) -> None:
    policy_gate, taint, _, _ = gate(tmp_path, None, tainted=False, guardrails=False)
    assert [taint.gating] == [False]
    taint.observe("web_fetch", {})
    assert (await policy_gate.check(PUSH)).effect is Effect.ALLOW
    assert policy_gate.taint is not None

    await policy_gate.set_guardrails(True)
    assert taint.gating
    assert (await policy_gate.check(PUSH)).effect is Effect.ASK
    await policy_gate.set_guardrails(False)
    assert [taint.gating] == [False]


async def test_the_starting_taint_is_announced_after_the_mode(tmp_path: Path) -> None:
    policy_gate, _, bus, _ = gate(tmp_path, None)
    events = bus.subscribe()
    policy_gate.announce_before_first_decision()
    await policy_gate.check(Action(tool="read", read_only=True))
    types = [type(e.event) for e in events.drain()]
    assert types[:2] == [PolicyModeChanged, SessionTainted]


async def test_a_failed_analysis_in_a_tainted_session_asks_with_the_taint(tmp_path: Path) -> None:
    class Exploding(Policy):
        def evaluate(self, action: Action, **kwargs: Any) -> Any:
            if kwargs.get("guardrails", True):
                raise ValueError("boom")
            return super().evaluate(action, **kwargs)

    clock = FakeClock()
    bus = EventBus(SESSION, clock)
    audit = AuditLog(tmp_path / "audit", clock=clock, workspace_id="ws_test")
    taint = TaintTracker(TaintSources(), bus=bus, session_id=SESSION, initial=WEB)
    policy_gate = PolicyGate(Exploding(), audit=audit, bus=bus, session_id=SESSION, taint=taint)
    decision = await policy_gate.check(PUSH)
    assert decision.effect is Effect.ASK
    assert decision.taint == WEB
