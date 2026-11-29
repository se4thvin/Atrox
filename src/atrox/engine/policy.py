"""The bridge from the engine's approval seam to the policy engine in ``atrox.safety``.

``atrox.safety`` knows nothing about tools or the engine (they are peers and a
layer above); it decides about plain :class:`~atrox.safety.Action` values.
:class:`PolicyApprovalGate` turns the engine's :class:`ApprovalRequest` into one and
the policy's decision back into an :class:`ApprovalVerdict`, so the dispatcher needs
no knowledge of rules, modes or the audit log.

Integration point for the composition root (``atrox.app``)::

    policy = Policy(config.permissions, loaded.project_permissions,
                    sandboxed=config.sandbox.backend != "host")
    gate = PolicyGate(policy, audit=audit_log, bus=bus, session_id=session_id,
                      responder=tui_responder,          # None: unattended, denies
                      resolver=SandboxPathResolver(backend),
                      guardrails=config.guardrails.enabled)
    gate.announce_before_first_decision()               # status event + audit record
    deps = AgentDeps(..., approval=PolicyApprovalGate(gate))
"""

from typing import Final

from atrox.engine.approval import ApprovalRequest, ApprovalVerdict
from atrox.safety import Action, Effect, PolicyDecision, PolicyGate

__all__ = ["PolicyApprovalGate"]


class PolicyApprovalGate:
    """An :class:`~atrox.engine.approval.ApprovalGate` backed by a ``PolicyGate``."""

    def __init__(self, gate: PolicyGate) -> None:
        """Wrap ``gate``, the session's policy gate."""
        self._gate: Final[PolicyGate] = gate

    @property
    def policy_gate(self) -> PolicyGate:
        """The wrapped gate (mode changes, status, session approvals)."""
        return self._gate

    async def check(self, request: ApprovalRequest) -> ApprovalVerdict:
        """Let the policy decide about ``request``."""
        return _verdict(await self._gate.check(_action(request)))

    async def wait(self, request: ApprovalRequest, approval_id: str) -> ApprovalVerdict:
        """Put ``request`` before a person through the gate's responder."""
        return _verdict(await self._gate.resolve(_action(request), approval_id))


def _action(request: ApprovalRequest) -> Action:
    tool = request.tool
    return Action(
        tool=request.call.name,
        arguments=request.arguments,
        read_only=tool.read_only,
        outward_facing=tool.is_outward_facing,
        paths=request.touched_paths,
        tool_call_id=request.call.id,
        hook_ask=request.hook_ask,
    )


def _verdict(decision: PolicyDecision) -> ApprovalVerdict:
    if decision.effect is Effect.ALLOW:
        return ApprovalVerdict.allow(by=decision.by, rule=decision.rule_id)
    if decision.effect is Effect.DENY:
        return ApprovalVerdict.deny(decision.reason, by=decision.by, rule=decision.rule_id)
    taint = decision.taint.to_json() if decision.taint is not None else None
    return ApprovalVerdict.ask(rule=decision.rule_id, reason=decision.reason, taint=taint)
