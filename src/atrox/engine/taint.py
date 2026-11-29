"""The taint hook: what the loop tells the session's taint tracker, and what it does then.

Taint itself (which tools' output is untrusted, the one-way state, the
``session.tainted`` event) belongs to ``atrox.safety.taint``; the policy gate reads
it there. The loop only knows the :class:`SessionTaint` protocol, which
``atrox.safety.TaintTracker`` satisfies, and does four things with it:

* **When the session starts** (``session.started``), :meth:`SessionTaint.announce`
  publishes a taint the session starts with (a resumed tainted session, an
  untrusted workspace), whatever approval gate is installed.

* **After every tool call that ran**, before its result is appended to the
  history, :meth:`SessionTaint.observe` gets the tool's name (for a ``call_tool``
  call, the routed tool's) and arguments. A call that was denied, refused or
  cancelled before it started brings no content and is not observed. The next
  call's approval check already sees the new state.
* **When the session becomes tainted** (or is tainted from the start), the loop
  appends a ``taint`` record to the session file (``atrox.engine.sessions``) and
  forces it to disk, so a resumed session, and a fork that copies the tainting
  message, is tainted again.
* **When the taint is gated** (guardrails on), the loop marks the session's memory
  tainted (``SessionMemory.mark_tainted``): memory writes then go to the inbox and
  the handoff is written by the harness alone.

:class:`DurableFilesCheck` is the second hook (``atrox.safety.DurableFiles``). The
loop calls :meth:`~DurableFilesCheck.verify` when a turn starts (before the "where
am I" block is read) and before a compaction;
:meth:`~DurableFilesCheck.before_run`, through the dispatcher, right before each
tool runs (it also grants the call's approved host-executed writes, so other
sessions leave them alone while it runs); then exactly one of
:meth:`~DurableFilesCheck.after_call` after each tool call that ran, with the
call's id (the policy gate knows whether a person approved it to write
host-executed files), before the call is observed for taint (a restore taints),
or :meth:`~DurableFilesCheck.end_call` for a call that did not run to completion
(cancelled, abandoned); and
:meth:`~DurableFilesCheck.after_step` after the tool calls of a response, bounded
by ``EngineConfig.approval_timeout_s`` (a person may be asked). What the memory
layer itself writes reaches the manifest through its ``FileWitness``, never by
looking at the disk.
"""

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol

from atrox.safety import TaintSource

__all__ = ["DurableFilesCheck", "SessionTaint"]


class SessionTaint(Protocol):
    """One session's taint state, as the loop uses it. See the module docstring."""

    @property
    def source(self) -> TaintSource | None:
        """The first source of untrusted content; ``None`` while the session is clean."""
        ...

    def observe(
        self,
        tool: str,
        arguments: Mapping[str, Any],
        *,
        tool_call_id: str | None = None,
        paths: Sequence[str] = (),
    ) -> TaintSource | None:
        """Take note of a tool call that ran; return the taint it brings, if any."""
        ...

    def announce(self) -> None:
        """Publish a taint the session started with; does nothing the second time."""
        ...

    def when_tainted(self, listener: Callable[[TaintSource], None]) -> None:
        """Call ``listener`` once when the session is (or becomes) tainted."""
        ...

    def when_gated(self, listener: Callable[[TaintSource], None]) -> None:
        """Call ``listener`` once when the session is tainted and the guardrails gate it."""
        ...


class DurableFilesCheck(Protocol):
    """The durable-file verification, as the loop uses it. See the module docstring."""

    def verify(self, what: str = "before a prompt is built") -> None:
        """Undo foreign memory changes and queue foreign instruction changes now."""
        ...

    def before_run(self, tool: str, *, tool_call_id: str) -> None:
        """Verify right before the call runs, and grant what it was approved to write.

        Raises when either cannot be done; the call must then not run.
        """
        ...

    def end_call(self, tool_call_id: str) -> None:
        """The call ended without running to completion: release what it was granted."""
        ...

    def after_call(
        self, tool: str, paths: Sequence[str] = (), *, tool_call_id: str | None = None
    ) -> None:
        """Check the protected files after ``tool`` ran (``tool_call_id``: the call)."""
        ...

    async def after_step(self) -> None:
        """Ask about the queued instruction changes; undo what is not approved."""
        ...

    def restore_pending(self) -> None:
        """Undo every queued change (the step was cut short)."""
        ...
