"""The memory hook: what the loop asks of the session's memory, and when.

Memory itself (the ``.agent/`` files, the tools, the handoff format) belongs to
``atrox.memory``. The loop only knows the :class:`SessionMemory` protocol, which
``atrox.memory.MemorySession`` satisfies, and calls it at four points:

* **At the start of a turn**, :meth:`SessionMemory.turn_block` gives the "where am
  I" block (goal, next step, last actions). The loop appends it to the user's
  message as a second text part, after a ``[system note]`` line. It is part of the
  turn, so the prompt prefix stays frozen and nothing before it changes.
* **After every tool call**, :meth:`SessionMemory.record_action` gets the call and
  its result for the action log.
* **Before a compaction**, in ``COMPACTING``, :meth:`SessionMemory.handoff` writes
  the session's ``progress.md`` entry (``docs/DESIGN.md`` section 6: the harness
  forces the update). After a successful compaction the loop appends a fresh
  "where am I" block as a note, because that is when the model has just lost
  most of what it knew.
* **At session end**, :meth:`Agent.end_session <atrox.engine.loop.Agent.end_session>`
  calls :meth:`SessionMemory.handoff` again and then closes the session.

For the handoff the loop passes a :data:`ModelAsker`: one model request made of
the unchanged prefix, the history and the question, so the server's prompt cache
is reused. The answer is not appended to the history. The request is reported
like any other, as ``model.request_started`` and ``model.response_complete`` with
``purpose`` ``"handoff"``, and its tokens count towards the turn in progress.
Before a compaction the loop also publishes ``context.compaction_progress`` with
phase ``preparing``. When the request cannot work (the context is already too
long) the loop passes ``None`` and memory writes its own entry.

The session's goal (:attr:`SessionMemory.goal`) is written into the session file
with every turn record, and given back to the memory of a resumed or forked
session (``Agent(..., goal=stored.goal)``).

When the session is announced, the loop publishes what
:meth:`SessionMemory.startup_problems` reports (files in ``notes/`` that do not
parse) as ``warning`` events with code ``memory.invalid_notes``.

Memory never ends a turn: a failure of any of these calls is published as a
``warning`` event (code ``memory.failed``) and the loop goes on. A handoff that
had to be written by the harness because the model's answer was unusable is
reported as ``memory.handoff_fallback``.

The memory *tools* need no hook: they are ordinary tools in the registry
(``default_registry().extended(memory_tools(session))``), and the frozen memory
index is the ``memory_index`` slot of ``build_prefix``.
"""

from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any, Final, Literal, Protocol

from atrox.core import ToolResult
from atrox.engine.guard import NOTE_PREFIX

__all__ = [
    "HANDOFF_MAX_OUTPUT_TOKENS",
    "HANDOFF_TIMEOUT_S",
    "HandoffReason",
    "ModelAsker",
    "SessionMemory",
    "where_note",
]

HandoffReason = Literal["compaction", "session_end"]
"""Why a handoff entry is written."""

ModelAsker = Callable[[str], Awaitable[str]]
"""Sends one question to the model, on top of the current history, and returns the
answer text. Raises ``AtroxError`` subclasses when the model cannot be asked."""

HANDOFF_MAX_OUTPUT_TOKENS: Final[int] = 700
"""Output limit of the handoff request: four short lists."""

HANDOFF_TIMEOUT_S: Final[float] = 180.0
"""Longest the loop waits for the model's handoff answer before memory falls back."""


class SessionMemory(Protocol):
    """One session's memory, as the loop uses it. See the module docstring."""

    @property
    def goal(self) -> str:
        """What the session is working on; empty until it is known."""
        ...

    def restore_goal(self, goal: str) -> None:
        """Take over the goal of a resumed or forked session, unless one is set already."""
        ...

    def startup_problems(self) -> Sequence[str]:
        """Return what was wrong with memory when the session started, one line each."""
        ...

    def mark_tainted(self, reason: str | None = None) -> None:
        """Record that the session has read untrusted content (see ``atrox.engine.taint``)."""
        ...

    def turn_block(self, user_text: str | None = None, *, after_compaction: bool = False) -> str:
        """Return the "where am I" block for the turn, or the empty string for none."""
        ...

    def record_action(
        self,
        tool: str,
        args: Mapping[str, Any],
        result: ToolResult,
        files: Sequence[str] = (),
    ) -> None:
        """Record one finished tool call in the action log."""
        ...

    async def handoff(self, reason: HandoffReason, ask: ModelAsker | None = None) -> str | None:
        """Write the session's handoff entry.

        Returns:
            ``None`` if the model's update was used or nothing had to be written;
            otherwise why the harness wrote the entry itself.
        """
        ...


def where_note(block: str) -> str:
    """Wrap a "where am I" block as a harness note for the model."""
    return (
        f"{NOTE_PREFIX}Where you are, written by the harness from the todo list and the "
        f"action log (not by the user):\n{block}"
    )
