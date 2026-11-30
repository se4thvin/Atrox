"""One goal's machine, record and event stream, moved together.

Every transition of a goal goes through :meth:`GoalKeeper.move`, whoever makes it
(the supervisor, or ``atrox goal pause`` while no supervisor runs). In this order:

1. the state machine checks the move (``IllegalTransition`` otherwise);
2. the record is updated (bookkeeping of the deadline across pauses) and the
   **state file is written atomically and durably**. The write runs in a worker
   thread (``atrox.core.run_blocking``), so the event loop (the terminal UI that
   hosts the supervisor) keeps running while the disk flushes;
3. only then are ``state.changed`` (machine ``goal``) and ``goal.progress`` (and
   ``goal.ended`` for a final state) published: no event ever tells of a state the
   state file does not hold;
4. the workspace ``goal.md`` gets the new status line (a mirror; a failure to write
   it is a warning, never a reason to lose the transition);
5. a ``goal.transition`` record is appended to the audit log.

Steps 2 to 5 are one commit that a cancellation cannot cut short
(``atrox.core.run_to_completion``): a move cancelled at any point after the
machine changed (a hard stop, the terminal UI quitting mid-transition) still
saves, announces, mirrors and audits it, and only then re-raises the
cancellation. A persisted transition is always audited and announced.

**One writer of the state file per goal.** Every save of the keeper, the blocking
:meth:`GoalKeeper.save` on the loop and the threaded :meth:`GoalKeeper.persist`,
goes through one lock, and a snapshot older than the one last written is dropped,
so an older record can never land after a newer one.

A crash between 2 and 5 leaves the state file right and the audit trail one record
short; a crash before 2 leaves the old state, and the supervisor redoes the step.

Events are published on the keeper's :class:`~atrox.events.EventBus` (the goal's
stream; its envelopes carry the goal id as ``session_id``) and appended to
``events.jsonl`` under the goal's host directory, so ``atrox goal watch`` in another
process sees them. ``seq`` continues across restarts.

**Durability.** The state file is the record: every :meth:`GoalKeeper.move` and
:meth:`GoalKeeper.persist` returns only once it is on disk. ``events.jsonl`` is a
view: each line reaches the operating system when it is published (another process
sees it at once, a crash of this one loses none), and the file is flushed to disk
once per transition and when the keeper's owner is done with it
(:meth:`GoalKeeper.flush`), not once per line. A power cut can cost the events
published since the last transition; the state file still says where the goal is.
"""

import contextlib
import json
import threading
from collections.abc import Mapping
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Final

from atrox.core import AtroxError, Clock, GoalId, SessionId, run_blocking, run_to_completion
from atrox.events import (
    Event,
    EventBus,
    GoalEnded,
    GoalProgress,
    StateChanged,
    WarningEvent,
    encode,
    format_ts,
)
from atrox.goals.errors import GoalFileError
from atrox.goals.ports import GoalAudit
from atrox.goals.record import GoalRecord
from atrox.goals.spec import GoalSpec
from atrox.goals.states import ENDED_STATES, GOAL_MACHINE_NAME, GoalState, new_goal_machine
from atrox.goals.store import GoalStore

__all__ = ["GoalKeeper", "parse_ts"]

_HELD: Final[frozenset[GoalState]] = frozenset({GoalState.PAUSED, GoalState.BLOCKED})
_TAIL_BYTES: Final[int] = 64 * 1024


def parse_ts(text: str) -> datetime:
    """Read a timestamp written by ``format_ts`` (or any ISO 8601 one with an offset)."""
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


class GoalKeeper:
    """Holds one goal's machine, record and pristine definition, and moves them together.

    Attributes:
        goal_id: The goal.
        store: Its files.
        record: The supervisor's state (mutable; persisted by :meth:`move` and
            :meth:`save`).
        spec: The pristine definition.
        bus: The goal's event stream.
    """

    def __init__(
        self,
        store: GoalStore,
        record: GoalRecord,
        spec: GoalSpec,
        *,
        clock: Clock,
        audit: GoalAudit | None = None,
    ) -> None:
        """Take over ``record`` (its state becomes the machine's initial state)."""
        self.goal_id: Final[GoalId] = record.goal_id
        self.store: Final[GoalStore] = store
        self.record: Final[GoalRecord] = record
        self.spec = spec
        self._clock: Final[Clock] = clock
        self._audit: Final[GoalAudit | None] = audit
        self.machine = new_goal_machine(record.state)
        # The state file's one writer (see the module docstring): the lock, and the
        # revision of the snapshot last written.
        self._save_lock: Final[threading.Lock] = threading.Lock()
        self._saved_revision = record.revision
        first = max(record.event_seq, _last_seq(store, record.goal_id) + 1)
        self.bus: Final[EventBus] = EventBus(SessionId(record.goal_id), clock, first_seq=first)

    @property
    def state(self) -> GoalState:
        """The goal's current state."""
        return self.machine.state

    def now(self) -> datetime:
        """The current time."""
        return self._clock.now()

    # --- transitions ------------------------------------------------------------------

    async def move(
        self,
        to: GoalState,
        reason: str,
        *,
        by_user: bool = False,
        session_id: str | None = None,
    ) -> None:
        """Make the transition to ``to`` durable, mirror it, publish and audit it.

        Once the machine has changed, the rest is one commit that a cancellation
        waits for (see the module docstring).

        Raises:
            IllegalTransition: If the goal's table does not allow it (nothing changed).
            asyncio.CancelledError: If the caller was cancelled (after the commit).
        """
        old = self.machine.state
        self.machine.transition(to, reason=reason)
        now = self._clock.now()
        record = self.record
        record.state = to
        record.reason = reason
        if old is GoalState.DRAFT and to is GoalState.ACTIVE:
            record.activated_at = format_ts(now)
            record.deadline = format_ts(now + timedelta(seconds=self.spec.budgets.wall_clock_s))
        if to in _HELD:
            record.held_since = format_ts(now)
        elif old in _HELD and record.held_since is not None:
            # Time spent waiting for a person does not count against the budget.
            held = now - parse_ts(record.held_since)
            if record.deadline is not None and held.total_seconds() > 0:
                record.deadline = format_ts(parse_ts(record.deadline) + held)
            record.held_since = None
        if old is GoalState.BLOCKED:
            record.blocked_reason = None
        if old is GoalState.FAILED:
            record.failure = None
        snapshot = self._encoded()
        await run_to_completion(
            self._commit(old, to, reason, snapshot, by_user=by_user, session_id=session_id)
        )

    async def _commit(  # noqa: PLR0913 - one transition's parts
        self,
        old: GoalState,
        to: GoalState,
        reason: str,
        snapshot: tuple[int, bytes],
        *,
        by_user: bool,
        session_id: str | None,
    ) -> None:
        """Steps 2 to 5 of a move: save, announce, mirror, audit (run to completion)."""
        record = self.record
        await run_blocking(self._write, *snapshot)
        # Only now, with the state file written, does anyone hear of the change.
        self._state_changed(old, to, reason)
        try:
            await run_blocking(self.store.write_status, self.spec, to.value)
        except (GoalFileError, OSError) as exc:
            self.warn("goal.mirror_failed", f"could not update goal.md in the workspace: {exc}")
        self.publish(
            GoalProgress(
                goal_id=self.goal_id,
                status=to.value,
                detail=reason,
                previous=old.value,
                work_session_id=session_id,
                sessions=record.sessions,
                tokens=record.tokens,
            )
        )
        if to in ENDED_STATES:
            self.publish(GoalEnded(goal_id=self.goal_id, outcome=to.value, detail=reason))
        await self.flush()
        await self.audit(
            "goal.transition",
            {"from": old.value, "to": to.value, "reason": reason},
            by_user=by_user,
            session_id=session_id,
        )

    def save(self) -> None:
        """Write the record (atomically, durably), with the stream's next ``seq``.

        Blocks on the disk; from async code use :meth:`persist`.
        """
        self._write(*self._encoded())

    async def persist(self) -> None:
        """As :meth:`save`, with the write in a worker thread; returns once it is on disk.

        The record is taken as it is now: a change made while the write runs is
        saved by the next one. A cancellation waits for the write.
        """
        await run_blocking(self._write, *self._encoded())

    def _encoded(self) -> tuple[int, bytes]:
        """Snapshot the record now: its new ``revision`` and the state file's bytes."""
        self.record.updated_at = format_ts(self._clock.now())
        self.record.event_seq = self.bus.next_seq
        data = self.store.encode_record(self.record)
        return self.record.revision, data

    def _write(self, revision: int, data: bytes) -> None:
        """Write a snapshot under the state file's lock, unless a newer one is written."""
        with self._save_lock:
            if revision <= self._saved_revision:
                return
            self.store.write_record(self.goal_id, data)
            self._saved_revision = revision

    async def flush(self) -> None:
        """Flush the event lines published so far to disk (in a worker thread).

        A failure is ignored, as for the lines themselves: the stream is a view.
        """
        with contextlib.suppress(OSError):
            await run_blocking(self.store.sync_events, self.goal_id)

    # --- events and audit -------------------------------------------------------------

    def publish(self, event: Event) -> None:
        """Publish ``event`` on the goal's stream and append it to ``events.jsonl``."""
        envelope = self.bus.publish(event)
        # The stream is a view; the state file is the record. Flushed to disk by
        # the next transition or `flush` (see the module docstring).
        with contextlib.suppress(OSError):
            self.store.append_event(self.goal_id, encode(envelope), sync=False)

    def warn(self, code: str, message: str, **details: Any) -> None:
        """Publish a ``warning`` on the goal's stream."""
        self.publish(WarningEvent(code=code, message=message, details=dict(details)))

    async def audit(
        self,
        action: str,
        details: Mapping[str, Any],
        *,
        by_user: bool = False,
        session_id: str | None = None,
    ) -> None:
        """Append an audit record (in a thread); a failure becomes a warning.

        A cancellation of the caller waits for the record to be written.
        """
        if self._audit is None:
            return
        audit = self._audit
        try:
            await run_blocking(
                audit.record,
                action,
                self.goal_id,
                dict(details),
                by_user=by_user,
                session_id=session_id,
            )
        except AtroxError as exc:
            self.warn("goal.audit_failed", f"could not write the audit record {action}: {exc}")

    def close(self) -> None:
        """Close the event stream (subscribers finish)."""
        with contextlib.suppress(AtroxError):
            self.bus.close()

    def _state_changed(self, old: Enum, new: Enum, reason: str | None) -> None:
        self.publish(
            StateChanged(
                machine=GOAL_MACHINE_NAME, old=str(old.value), new=str(new.value), reason=reason
            )
        )


def _last_seq(store: GoalStore, goal_id: GoalId) -> int:
    """The ``seq`` of the last complete line of the goal's event stream (0 if none)."""
    path = store.events_path(goal_id)
    try:
        with open(path, "rb") as handle:
            handle.seek(0, 2)
            size = handle.tell()
            handle.seek(max(0, size - _TAIL_BYTES))
            tail = handle.read()
    except OSError:
        return 0
    for line in reversed(tail.split(b"\n")):
        try:
            data = json.loads(line)
        except ValueError:
            continue
        if isinstance(data, dict) and isinstance(data.get("seq"), int):
            return int(data["seq"])
    return 0
