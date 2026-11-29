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
"""

from collections.abc import Callable, Mapping
from typing import Any, Protocol

from atrox.safety import TaintSource

__all__ = ["SessionTaint"]


class SessionTaint(Protocol):
    """One session's taint state, as the loop uses it. See the module docstring."""

    @property
    def source(self) -> TaintSource | None:
        """The first source of untrusted content; ``None`` while the session is clean."""
        ...

    def observe(
        self, tool: str, arguments: Mapping[str, Any], *, tool_call_id: str | None = None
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
