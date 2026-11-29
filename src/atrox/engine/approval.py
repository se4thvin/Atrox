"""The approval gate: who decides whether a tool call may run.

The engine asks an :class:`ApprovalGate` before every tool call. The gate answers
with an :class:`ApprovalVerdict`: allow, deny, or "ask a person". Only in the last
case does the engine move to ``AWAITING_APPROVAL``, publish the approval events and
call :meth:`ApprovalGate.wait` for the person's answer.

The engine ships :class:`AllowAll`, which allows everything; the policy engine
(``atrox.safety``, issue #20) provides the real gate through the composition root.
A denial is not an exception: the model receives the reason as an error result
and carries on.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any, Final, Protocol

from atrox.core import ToolCallPart, TurnId
from atrox.tools import Tool

__all__ = [
    "AllowAll",
    "ApprovalGate",
    "ApprovalOutcome",
    "ApprovalRequest",
    "ApprovalVerdict",
]

_SUMMARY_VALUE_CHARS: Final[int] = 80


class ApprovalOutcome(Enum):
    """What a gate decided about a tool call."""

    ALLOW = "allow"
    DENY = "deny"
    ASK = "ask"


@dataclass(frozen=True, slots=True)
class ApprovalRequest:
    """A tool call put before the gate.

    Attributes:
        turn_id: The turn the call belongs to.
        call: The call to decide about. Normally the call as the model made it;
            for a call made through a router (``call_tool``) it is the call that
            one stands for: same id, but the name and arguments of the real tool.
        tool: The tool that would run.
        arguments: The parsed arguments the tool would run with.
        touched_paths: Workspace paths the call reads or writes, as far as the
            tool can tell from the arguments (``Tool.touches_paths``).
        hook_ask: Why a ``PreToolUse`` hook wants a person to decide, if one
            answered ``ask``; a gate backed by the policy then asks.
    """

    turn_id: TurnId
    call: ToolCallPart
    tool: Tool
    arguments: Mapping[str, Any]
    touched_paths: tuple[str, ...] = ()
    hook_ask: str | None = None

    @property
    def summary(self) -> str:
        """One line describing the call, for an approval prompt."""
        args = ", ".join(f"{key}={_short(value)}" for key, value in self.arguments.items())
        return f"{self.call.name}: {args}" if args else self.call.name


@dataclass(frozen=True, slots=True)
class ApprovalVerdict:
    """A gate's answer.

    Attributes:
        outcome: Allow, deny or ask a person.
        by: Who decided: ``"policy"``, ``"user"``, ``"guardrails_off"`` or
            ``"timeout"``.
        rule: Identifier of the rule that decided, if any.
        reason: Human-readable reason; shown to the model when the call is denied.
        taint: For an ask in a tainted session: what tainted it, as JSON data
            (``atrox.safety.TaintSource.to_json``). The approval request shows it.
    """

    outcome: ApprovalOutcome
    by: str = "policy"
    rule: str | None = None
    reason: str | None = None
    taint: Mapping[str, Any] | None = None

    @classmethod
    def allow(cls, *, by: str = "policy", rule: str | None = None) -> "ApprovalVerdict":
        """Build a verdict that lets the call run."""
        return cls(ApprovalOutcome.ALLOW, by=by, rule=rule)

    @classmethod
    def deny(cls, reason: str, *, by: str = "policy", rule: str | None = None) -> "ApprovalVerdict":
        """Build a verdict that refuses the call."""
        return cls(ApprovalOutcome.DENY, by=by, rule=rule, reason=reason)

    @classmethod
    def ask(
        cls,
        *,
        rule: str | None = None,
        reason: str | None = None,
        taint: Mapping[str, Any] | None = None,
    ) -> "ApprovalVerdict":
        """Build a verdict that hands the decision to a person."""
        return cls(ApprovalOutcome.ASK, rule=rule, reason=reason, taint=taint)


class ApprovalGate(Protocol):
    """Decides whether tool calls may run."""

    async def check(self, request: ApprovalRequest) -> ApprovalVerdict:
        """Decide about ``request`` without involving a person.

        Returns:
            ``ALLOW`` or ``DENY`` if policy settles it, ``ASK`` if a person must
            decide.
        """
        ...

    async def wait(self, request: ApprovalRequest, approval_id: str) -> ApprovalVerdict:
        """Wait for a person's answer to a request that :meth:`check` said to ask about.

        The engine has published ``approval.requested`` with ``approval_id``. It
        cancels this call on interrupt and stops waiting after
        ``EngineConfig.approval_timeout_s`` (the call is then denied).

        Returns:
            ``ALLOW`` or ``DENY``. Anything else is treated as a denial.
        """
        ...


class AllowAll:
    """A gate that allows every call. The default until the policy engine exists."""

    async def check(self, request: ApprovalRequest) -> ApprovalVerdict:
        """Allow ``request``."""
        del request
        return ApprovalVerdict.allow(rule="allow_all")

    async def wait(self, request: ApprovalRequest, approval_id: str) -> ApprovalVerdict:
        """Allow ``request``; never reached, because :meth:`check` never asks."""
        del request, approval_id
        return ApprovalVerdict.allow(rule="allow_all")


def _short(value: object) -> str:
    text = value if isinstance(value, str) else repr(value)
    text = " ".join(text.split())
    if len(text) > _SUMMARY_VALUE_CHARS:
        return text[: _SUMMARY_VALUE_CHARS - 1] + "…"
    return text
