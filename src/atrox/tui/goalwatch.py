"""Following one goal from inside the terminal UI: supervising it here, or watching it.

The terminal UI follows at most one goal of its workspace at a time, as a
:class:`GoalWatch`, in one of two ways:

``SUPERVISING``
    The goal's supervisor (``atrox.goals.supervisor``) runs in this process, as a
    task on the UI's event loop. Its work sessions are built like the UI's own
    session (``Goals.for_session``) and their approval requests come to the UI as
    cards. Pause, cancel and wake go to the supervisor directly.
``VIEWING``
    Another process holds the goal's run lock (``atrox goal resume`` in another
    terminal, or another UI): there must never be two supervisors, so this UI
    only follows the goal, from its state file and its event stream
    (``events.jsonl``). Pause, cancel and wake go through the goal's control file,
    which the other supervisor reads within a couple of seconds.

``ENDED`` is reached when the supervisor here returns (or fails), or when nobody
holds the run lock any more. A supervisor that lost the race for the lock (another
process took it first) turns into ``VIEWING``::

    SUPERVISING --lock taken elsewhere--> VIEWING
         |                                   |
         +-------------> ENDED <-------------+

Everything that reads files does so in a thread (:meth:`GoalWatch.poll`): the UI's
event loop never waits for the disk.
"""

import asyncio
import contextlib
import hashlib
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Final

from atrox.app.goalctl import Goals
from atrox.core import AtroxError, GoalId, StateMachine
from atrox.goals import (
    GoalBusyError,
    GoalError,
    GoalRecord,
    GoalSpec,
    GoalState,
    GoalSupervisor,
    OwnedJob,
    WorkspaceBusyError,
    format_duration,
    wait_lines,
)
from atrox.goals.keeper import parse_ts
from atrox.tui.text import format_tokens

__all__ = [
    "GOAL_WATCH_MACHINE_NAME",
    "GOAL_WATCH_TRANSITIONS",
    "STOP_WAIT_S",
    "UNKNOWN_GOAL",
    "GoalLine",
    "GoalView",
    "GoalWatch",
    "WatchState",
    "budget_line",
    "describe_event",
]

GOAL_WATCH_MACHINE_NAME: Final[str] = "tui goal watch"

STOP_WAIT_S: Final[float] = 60.0
"""How long closing the UI waits for the goal it supervises to pause (the running
session is interrupted and writes its handoff); after that the supervisor is
stopped hard, which ``atrox goal resume`` takes up like a crash."""

UNKNOWN_GOAL: Final[str] = "?"
"""What ``GoalStore.active_goal`` says when the running goal cannot be read."""

_VERIFY_TAIL: Final[int] = 4
_EVENT_TAIL: Final[int] = 6
# The first line of the event stream is fingerprinted from at most this many bytes.
_HEAD_BYTES: Final[int] = 64 * 1024
_IDLE: Final[frozenset[GoalState]] = frozenset({GoalState.SLEEPING, GoalState.WAITING_ON_JOB})


class WatchState(Enum):
    """How the UI follows the goal (see the module docstring)."""

    SUPERVISING = "supervising"
    """The supervisor runs in this process."""
    VIEWING = "viewing"
    """Another process supervises the goal; the UI follows its files."""
    ENDED = "ended"
    """Nobody supervises the goal any more (or the supervisor here returned)."""


GOAL_WATCH_TRANSITIONS: Final[Mapping[WatchState, frozenset[WatchState]]] = MappingProxyType(
    {
        WatchState.SUPERVISING: frozenset({WatchState.VIEWING, WatchState.ENDED}),
        WatchState.VIEWING: frozenset({WatchState.ENDED}),
        WatchState.ENDED: frozenset(),
    }
)


@dataclass(frozen=True, slots=True)
class GoalLine:
    """One line about something the goal did (from its event stream).

    Attributes:
        text: What happened, for a person (not yet escaped for the terminal).
        warning: Whether it is a warning or a failure.
    """

    text: str
    warning: bool = False


@dataclass(frozen=True, slots=True)
class GoalView:
    """What the UI shows about the goal it follows, read at one moment.

    Attributes:
        goal_id: The goal.
        title: Its title.
        watch: How the UI follows it.
        state: The goal's state.
        reason: Why the last transition happened.
        running: Whether a supervisor (here or elsewhere) holds the goal.
        sessions: Work sessions started.
        max_sessions: The session budget.
        tokens: Tokens spent.
        max_tokens: The token budget.
        left_s: Seconds of the wall-clock budget left (``None`` before it started).
        current_session: The work session running now, if any.
        waiting: What a sleeping or waiting goal waits for.
        blocked: Why the goal is blocked, if it is.
        tainted: Whether the goal's sessions start tainted.
        verifier: The latest verifier verdict, one line, if it ran.
        verifier_tail: The end of a failed verifier's output.
        lines: What happened since the previous :meth:`GoalWatch.poll`.
        error: Why the supervisor here stopped with an error, if it did.
    """

    goal_id: GoalId
    title: str
    watch: WatchState
    state: GoalState
    reason: str
    running: bool
    sessions: int
    max_sessions: int
    tokens: int
    max_tokens: int
    left_s: int | None = None
    current_session: str | None = None
    waiting: tuple[str, ...] = ()
    blocked: str | None = None
    tainted: bool = False
    verifier: str | None = None
    verifier_tail: tuple[str, ...] = ()
    lines: tuple[GoalLine, ...] = field(default=())
    error: str | None = None


class GoalWatch:
    """The UI's hold on one goal: its supervisor here, or a view of another's.

    One task drives it (the UI's goal follower); the requests (:meth:`pause`,
    :meth:`cancel`, :meth:`wake`) may come from other tasks of the same loop.
    """

    def __init__(self, goals: Goals, goal_id: GoalId, *, supervise: bool) -> None:
        """Prepare to follow ``goal_id``; nothing runs until :meth:`start`.

        Args:
            goals: The workspace's goals (work sessions built like the UI's).
            goal_id: The goal.
            supervise: Run its supervisor here; otherwise only view it.
        """
        self.goals: Final[Goals] = goals
        self.goal_id: Final[GoalId] = goal_id
        initial = WatchState.SUPERVISING if supervise else WatchState.VIEWING
        self.machine: Final[StateMachine[WatchState]] = StateMachine(
            initial, GOAL_WATCH_TRANSITIONS, name=GOAL_WATCH_MACHINE_NAME
        )
        self._supervisor: GoalSupervisor | None = goals.supervisor(goal_id) if supervise else None
        self._task: asyncio.Task[GoalState] | None = None
        # Where the event stream was read up to: its file's identity and first
        # line, the byte offset and the last ``seq`` shown (a stream cut short or
        # replaced is read again from its start, skipping what was shown).
        self._stream: _Stream = _Stream()
        self._error: str | None = None

    # --- life -------------------------------------------------------------------------

    @property
    def state(self) -> WatchState:
        """How the UI follows the goal now."""
        return self.machine.state

    @property
    def active(self) -> bool:
        """Whether the goal is still supervised (here or elsewhere)."""
        return self.machine.state is not WatchState.ENDED

    @property
    def supervising(self) -> bool:
        """Whether the goal's supervisor runs in this process."""
        return self.machine.state is WatchState.SUPERVISING

    async def start(self) -> None:
        """Start following: the supervisor's task, and the event stream from its end now."""
        self._stream = await asyncio.to_thread(self._events_end)
        if self._supervisor is not None:
            self._task = asyncio.create_task(self._supervisor.run())

    async def poll(self) -> GoalView:
        """Read the goal's state and its new events (in a thread); end the watch when due.

        Raises:
            GoalError: If the goal's files cannot be read.
        """
        self._settle_task()
        view = await asyncio.to_thread(self._read)
        if self.state is WatchState.VIEWING and not view.running:
            self.machine.transition(WatchState.ENDED, reason="nobody supervises the goal")
            view = replace(view, watch=WatchState.ENDED)
        return view

    async def stop(self, reason: str, *, wait_s: float = STOP_WAIT_S) -> None:
        """Pause the goal supervised here and wait for its supervisor (the UI closes).

        A viewed goal is left alone: its supervisor is another process's.
        """
        task = self._task
        supervisor = self._supervisor
        if task is None or supervisor is None or task.done():
            return
        supervisor.request_pause(reason)
        try:
            await asyncio.wait_for(asyncio.shield(task), wait_s)
        except TimeoutError:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, AtroxError):
                await task
            # Stopped hard (the run lock is free again): pause the goal as the user's
            # pause would, which also stops its background jobs.
            with contextlib.suppress(AtroxError, OSError):
                await self.goals.control().pause(self.goal_id, reason)
        except (AtroxError, OSError):
            pass
        self._settle_task()

    # --- requests ---------------------------------------------------------------------

    async def pause(self) -> str:
        """Pause the goal; return what was done."""
        supervisor = self._own()
        if supervisor is not None:
            supervisor.request_pause("paused from the terminal UI")
            return "pausing: the running session is interrupted and writes its handoff"
        outcome = await self.goals.control().pause(self.goal_id, "paused from the terminal UI")
        return outcome.message

    async def cancel(self) -> str:
        """Cancel the goal for good; return what was done."""
        supervisor = self._own()
        if supervisor is not None:
            supervisor.request_cancel("cancelled from the terminal UI")
            return "cancelling"
        outcome = await self.goals.control().cancel(self.goal_id, "cancelled from the terminal UI")
        return outcome.message

    async def wake(self) -> str:
        """Wake a sleeping or waiting goal at once; return what was done.

        Raises:
            GoalError: If the goal is neither sleeping nor waiting.
        """
        supervisor = self._own()
        if supervisor is not None:
            if not supervisor.request_wake("woken from the terminal UI"):
                raise GoalError(f"{self.goal_id} is neither sleeping nor waiting for a job")
            return "woken: a fresh session starts now"
        outcome = await self.goals.control().wake(self.goal_id, "woken from the terminal UI")
        return outcome.message

    def _own(self) -> GoalSupervisor | None:
        task = self._task
        if self.supervising and task is not None and not task.done():
            return self._supervisor
        return None

    # --- reading ----------------------------------------------------------------------

    def tainted(self) -> bool:
        """Whether the goal's sessions start tainted, from its state file (blocking)."""
        return self.goals.store.load_record(self.goal_id).taint is not None

    def _settle_task(self) -> None:
        """Take the end of the supervisor's task into the machine."""
        task = self._task
        if task is None or not task.done() or self.state is not WatchState.SUPERVISING:
            return
        if task.cancelled():
            self.machine.transition(WatchState.ENDED, reason="the supervisor was stopped")
            return
        exc = task.exception()
        if isinstance(exc, WorkspaceBusyError):
            # Another goal holds the workspace: nothing to follow for this one.
            self._error = str(exc)
        elif isinstance(exc, GoalBusyError):
            # Another process took the run lock first: follow its supervisor instead.
            self.machine.transition(WatchState.VIEWING, reason="supervised elsewhere")
            return
        if exc is not None:
            self._error = f"{type(exc).__name__}: {exc}"
        self.machine.transition(WatchState.ENDED, reason="the supervisor returned")

    def _events_end(self) -> "_Stream":
        """The event stream as it is now: new events are those after it (blocking)."""
        found = _probe(self.goals.store.events_path(self.goal_id))
        try:
            seq = self.goals.store.load_record(self.goal_id).event_seq - 1
        except (GoalError, OSError):
            seq = 0
        return _Stream(found.identity, found.head, found.size, seq)

    def _new_events(self) -> list[str]:
        """The complete lines of the event stream not shown yet (blocking).

        A stream that was cut short (smaller than the offset read) or replaced is
        read again from its start; lines whose ``seq`` was shown already are
        skipped, unless the stream started over (its numbers are all below the last
        one shown). A replacement is told by the file's identity, which alone is not
        enough (Linux hands a deleted file's inode to the next new file at once),
        and by its first line, which a stream only ever appends after.
        """
        store = self.goals.store
        stream = self._stream
        found = _probe(store.events_path(self.goal_id))
        reset = (
            found.identity != stream.identity
            or found.size < stream.offset
            or (stream.offset > 0 and found.head != stream.head)
        )
        offset = 0 if reset else stream.offset
        lines, offset = store.read_events(self.goal_id, offset)
        numbered = [(_seq_of(line), line) for line in lines]
        last = stream.seq
        if reset and numbered and max(seq for seq, _ in numbered) < last:
            last = 0  # a new stream: everything in it is new
        fresh = [line for seq, line in numbered if seq > last]
        top = max((seq for seq, _ in numbered), default=last)
        self._stream = _Stream(found.identity, found.head, offset, max(last, top))
        return fresh

    def _read(self) -> GoalView:
        """Read the state file, the definition and the new events (blocking)."""
        store = self.goals.store
        record = store.load_record(self.goal_id)
        spec, _ = store.pristine(self.goal_id)
        events = self._new_events()
        lines = [line for line in map(describe_event, events) if line is not None]
        running = (self.supervising and self._own() is not None) or store.running(self.goal_id)
        job: OwnedJob | None = None
        wake = record.wake
        if record.state in _IDLE and wake is not None and wake.job_id is not None:
            with contextlib.suppress(GoalError, OSError):
                job = store.job_registry(self.goal_id).get(wake.job_id)
        return _view(
            record,
            spec,
            watch=self.state,
            running=running,
            now=self.goals.clock.now(),
            waiting=tuple(wait_lines(record, job)) if record.state in _IDLE else (),
            lines=tuple(lines[-_EVENT_TAIL:]),
            error=self._error,
        )


def _view(  # noqa: PLR0913 - one view of the files
    record: GoalRecord,
    spec: GoalSpec,
    *,
    watch: WatchState,
    running: bool,
    now: datetime,
    waiting: tuple[str, ...],
    lines: tuple[GoalLine, ...],
    error: str | None,
) -> GoalView:
    left: int | None = None
    if record.deadline:
        with contextlib.suppress(ValueError):
            left = int((parse_ts(record.deadline) - now).total_seconds())
    verdict: str | None = None
    tail: tuple[str, ...] = ()
    result = record.last_verify
    if result is not None:
        if result.error is not None:
            verdict = f"could not run: {result.error}"
        else:
            word = "passed" if result.passed else "failed"
            verdict = f"{word} (exit {result.exit_code}) at {result.at}"
            if not result.passed and result.output.strip():
                tail = tuple(result.output.strip().splitlines()[-_VERIFY_TAIL:])
    return GoalView(
        goal_id=record.goal_id,
        title=spec.title,
        watch=watch,
        state=record.state,
        reason=record.reason or "",
        running=running,
        sessions=record.sessions,
        max_sessions=spec.budgets.max_sessions,
        tokens=record.tokens,
        max_tokens=spec.budgets.tokens,
        left_s=left,
        current_session=record.current_session,
        waiting=waiting,
        blocked=record.blocked_reason,
        tainted=record.taint is not None,
        verifier=verdict,
        verifier_tail=tail,
        lines=lines,
        error=error,
    )


@dataclass(frozen=True, slots=True)
class _Stream:
    """How far the event stream was read: file identity and head, byte offset, last ``seq``."""

    identity: tuple[int, ...] | None = None
    head: bytes | None = None
    offset: int = 0
    seq: int = 0


@dataclass(frozen=True, slots=True)
class _Probe:
    """The event file as it is now: identity, fingerprint of its first line, size."""

    identity: tuple[int, ...] | None
    head: bytes | None
    size: int


def _probe(path: Path) -> _Probe:
    """Stat ``path`` and fingerprint its first complete line (all ``None``/0 if absent).

    The identity is (device, inode) plus the creation time where the platform
    keeps one (``st_birthtime``: Windows, macOS, BSD); the head is a digest of the
    first complete line (its ``seq`` and session), ``None`` while there is none.
    """
    try:
        with open(path, "rb") as handle:
            info = os.fstat(handle.fileno())
            first = handle.read(_HEAD_BYTES)
    except OSError:
        return _Probe(None, None, 0)
    identity: tuple[int, ...] = (info.st_dev, info.st_ino)
    birth = getattr(info, "st_birthtime_ns", None)
    if birth is None:
        birth_s = getattr(info, "st_birthtime", None)
        birth = round(birth_s * 1_000_000_000) if isinstance(birth_s, float) else None
    if isinstance(birth, int):
        identity = (*identity, birth)
    end = first.find(b"\n")
    if end >= 0:
        head: bytes | None = hashlib.blake2b(first[:end], digest_size=16).digest()
    elif len(first) == _HEAD_BYTES:
        head = hashlib.blake2b(first, digest_size=16).digest()
    else:
        head = None
    return _Probe(identity, head, info.st_size)


def _seq_of(line: str) -> int:
    """The ``seq`` of one event line (0 if it has none)."""
    try:
        event = json.loads(line)
    except ValueError:
        return 0
    seq = event.get("seq") if isinstance(event, dict) else None
    return seq if isinstance(seq, int) else 0


def describe_event(line: str) -> GoalLine | None:  # noqa: PLR0911 - one form per event type
    """One line of the goal's event stream, for a person; ``None`` for the rest."""
    try:
        event = json.loads(line)
    except ValueError:
        return None
    if not isinstance(event, dict):
        return None
    kind = event.get("type")
    if kind == "goal.progress":
        detail = f" ({event['detail']})" if event.get("detail") else ""
        return GoalLine(f"{event.get('status')}{detail}")
    if kind == "goal.verified":
        verdict = "passed" if event.get("passed") else "failed"
        return GoalLine(
            f"verify.sh {verdict} (exit {event.get('exit_code')})", warning=not event.get("passed")
        )
    if kind == "warning":
        return GoalLine(f"warning: {event.get('message')}", warning=True)
    if kind == "goal.started":
        return GoalLine(f"supervising ({event.get('status')})")
    if kind == "goal.ended":
        detail = f": {event['detail']}" if event.get("detail") else ""
        return GoalLine(f"supervisor stopped, goal {event.get('outcome')}{detail}")
    return None


def budget_line(view: GoalView) -> str:
    """Sessions, tokens and time used of the budgets, as one line."""
    parts = [
        f"sessions {view.sessions} of {view.max_sessions}",
        f"tokens {format_tokens(view.tokens)} of {format_tokens(view.max_tokens)}",
    ]
    if view.left_s is not None:
        parts.append(f"{format_duration(max(0, view.left_s))} left")
    return "  ·  ".join(parts)
