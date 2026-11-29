"""The run tracer: an event-bus subscriber that writes a session to disk.

For a session ``S`` the tracer writes two files into its directory:

* ``S.jsonl``: the full event stream, one protocol line per event
  (``docs/PROTOCOL.md``), in ``seq`` order. It can be read back with
  :func:`read_trace` and replayed.
* ``S.metrics.jsonl``: one line of :class:`~atrox.tracing.metrics.TurnMetrics` per
  turn (``"record":"turn"``), written when the turn ends, and one final line of
  :class:`~atrox.tracing.metrics.SessionMetrics` (``"record":"session"``), written
  when the tracer closes.

Usage (the composition root does this)::

    tracer = Tracer(trace_dir, session_id)
    task = asyncio.create_task(tracer.run(bus.subscribe(name="tracer", maxsize=8192)))
    ...
    bus.close()      # the subscription ends once the tracer has consumed everything
    await task

Rotation
--------

There is one pair of files per session and the tracer never renames or deletes
anything, so old sessions can be archived or removed by any external tool. A
resumed session appends to its files. The event file has a size cap
(``max_bytes``): the event that would exceed it is replaced by one
``trace.truncated`` line, after which no more events are written. Metrics are
small and keep being written. ``max_bytes=None`` removes the cap.

Crash safety
------------

Lines are only ever appended, each batch of complete lines in one ``write`` followed
by a flush to the operating system, so after a *process* crash the file holds every
event written before it, plus at most one torn final line. ``read_trace`` ignores a
torn final line and a tracer that reopens the file removes it before appending.

Whether data survives an *operating-system* crash or power loss depends on
:class:`FsyncPolicy`:

* ``TURN`` (default): ``fsync`` after ``turn.ended``, ``session.ended`` and fatal
  ``error`` events, and on close. At most the current turn is at risk.
* ``ALWAYS``: ``fsync`` after every batch. Safest and slowest.
* ``NEVER``: no ``fsync``; the operating system decides.

``fsync`` blocks, so while the tracer runs it is done in a worker thread
(``asyncio.to_thread``) and the event loop stays free. The final ``fsync`` on close
is done inline: it runs when the session is shutting down or the task was cancelled.

One writer
----------

Two tracers appending to the same session's files would interleave their lines
and break ``seq`` order. :meth:`Tracer.open` therefore takes an exclusive lock on
``S.jsonl.lock`` (``atrox.core.FileLock``) and raises ``FileLockedError`` if
another tracer, in this or another process, holds it. The lock is released on
close and by the operating system if the process dies.

The tracer is as lossless as its subscription: give it a queue large enough that
the bus never has to coalesce stream deltas for it (it consumes in batches, so
that takes a burst of thousands of events without a single await). If it does
happen, ``SessionMetrics.missed_events`` says how many events were merged away.
"""

import asyncio
import contextlib
import os
from collections.abc import Callable, Iterable, Iterator, Mapping
from enum import Enum
from pathlib import Path
from typing import BinaryIO, Final

from atrox.core import (
    FileLock,
    ProtocolError,
    SerializationError,
    SessionId,
    StateMachine,
    canonical_json,
    truncate_torn_line,
)
from atrox.events import (
    Envelope,
    ErrorEvent,
    SessionEnded,
    Subscription,
    TraceTruncated,
    TurnEnded,
    decode,
    encode,
)
from atrox.tracing.metrics import MetricsCollector, SessionMetrics, TurnMetrics

__all__ = [
    "DEFAULT_MAX_TRACE_BYTES",
    "TRACER_TRANSITIONS",
    "FsyncPolicy",
    "Tracer",
    "TracerState",
    "read_trace",
]

DEFAULT_MAX_TRACE_BYTES: Final[int] = 256 * 1024 * 1024
"""Default size cap of one session's event file."""

_NEWLINE: Final[bytes] = b"\n"
# The marker line is short; canonical JSON writes its type tag exactly like this.
_MARKER_TAIL: Final[int] = 4096
_MARKER_TAG: Final[bytes] = b'"type":"trace.truncated"'


class FsyncPolicy(Enum):
    """When the tracer forces its files to disk (see the module docstring)."""

    NEVER = "never"
    TURN = "turn"
    ALWAYS = "always"


class TracerState(Enum):
    """Lifecycle of a :class:`Tracer`.

    ``IDLE`` has no files open. ``WRITING`` appends events and metrics.
    ``TRUNCATED`` has hit the size cap: metrics only. ``CLOSED`` is final.
    """

    IDLE = "idle"
    WRITING = "writing"
    TRUNCATED = "truncated"
    CLOSED = "closed"


TRACER_TRANSITIONS: Final[Mapping[TracerState, frozenset[TracerState]]] = {
    TracerState.IDLE: frozenset({TracerState.WRITING, TracerState.CLOSED}),
    TracerState.WRITING: frozenset({TracerState.TRUNCATED, TracerState.CLOSED}),
    TracerState.TRUNCATED: frozenset({TracerState.CLOSED}),
    TracerState.CLOSED: frozenset(),
}


class Tracer:
    """Writes one session's events and metrics to JSONL files.

    The synchronous methods (:meth:`open`, :meth:`record`, :meth:`sync`,
    :meth:`close`) do the work; :meth:`run` drives them from a bus subscription.

    Attributes:
        events_path: The event file, ``<directory>/<session_id>.jsonl``.
        metrics_path: The metrics file, ``<directory>/<session_id>.metrics.jsonl``.
    """

    def __init__(
        self,
        directory: str | os.PathLike[str],
        session_id: SessionId,
        *,
        max_bytes: int | None = DEFAULT_MAX_TRACE_BYTES,
        fsync: FsyncPolicy = FsyncPolicy.TURN,
    ) -> None:
        """Create a tracer; nothing is opened until :meth:`open` or :meth:`run`.

        Args:
            directory: Where the files go; created if missing.
            session_id: The session being traced; names the files.
            max_bytes: Size cap of the event file, or ``None`` for no cap.
            fsync: When to force the files to disk.

        Raises:
            ValueError: If ``max_bytes`` is negative.
        """
        if max_bytes is not None and max_bytes < 0:
            raise ValueError(f"max_bytes must not be negative, got {max_bytes}")
        base = Path(directory)
        self.events_path: Final[Path] = base / f"{session_id}.jsonl"
        self.metrics_path: Final[Path] = base / f"{session_id}.metrics.jsonl"
        self._session_id: Final[SessionId] = session_id
        self._max_bytes: Final[int | None] = max_bytes
        self._fsync: Final[FsyncPolicy] = fsync
        self._collector: Final[MetricsCollector] = MetricsCollector(session_id)
        self._machine: Final[StateMachine[TracerState]] = StateMachine(
            TracerState.IDLE, TRACER_TRANSITIONS, name="tracer"
        )
        self._lock: Final[FileLock] = FileLock(
            self.events_path.with_name(self.events_path.name + ".lock")
        )
        self._events_file: BinaryIO | None = None
        self._metrics_file: BinaryIO | None = None
        self._size = 0

    @property
    def state(self) -> TracerState:
        """The current lifecycle state."""
        return self._machine.state

    @property
    def machine(self) -> StateMachine[TracerState]:
        """The lifecycle state machine (for observers and transition tests)."""
        return self._machine

    @property
    def turns(self) -> tuple[TurnMetrics, ...]:
        """Metrics of every finished turn, in order."""
        return self._collector.turns

    def session_metrics(self) -> SessionMetrics:
        """Return the metrics of the session so far."""
        return self._collector.session(truncated=self._truncated())

    def open(self) -> None:
        """Open both files for appending and start writing.

        A torn final line left by an earlier crash is removed first. If the event
        file already ends with a ``trace.truncated`` line, the tracer starts in
        ``TRUNCATED`` and writes metrics only.

        Raises:
            IllegalTransition: If the tracer was opened or closed before.
            FileLockedError: If another tracer is writing this session's files.
                This tracer stays ``IDLE``.
            OSError: If a file cannot be opened.
        """
        if self._machine.state is TracerState.IDLE:
            self._lock.acquire()
        self._machine.transition(TracerState.WRITING, reason="opened")
        self.events_path.parent.mkdir(parents=True, exist_ok=True)
        self._size = truncate_torn_line(self.events_path)
        if _ends_with_marker(self.events_path, self._size):
            # An earlier run hit the cap: nothing is ever written after the marker.
            self._machine.transition(TracerState.TRUNCATED, reason="already truncated")
        truncate_torn_line(self.metrics_path)
        self._events_file = open(self.events_path, "ab")  # noqa: SIM115 - closed in close()
        self._metrics_file = open(self.metrics_path, "ab")  # noqa: SIM115 - closed in close()

    def record(self, envelopes: Iterable[Envelope]) -> bool:
        """Append ``envelopes`` to the event file and update the metrics.

        All lines of the batch are written with one ``write`` per file and flushed
        to the operating system before this returns.

        Returns:
            Whether the :class:`FsyncPolicy` asks for :meth:`sync` after this batch.

        Raises:
            ValueError: If the tracer is not open.
            OSError: If a file cannot be written.
        """
        events_file, metrics_file = self._events_file, self._metrics_file
        if events_file is None or metrics_file is None:
            raise ValueError(f"tracer is not open (state {self.state.name})")
        event_lines: list[bytes] = []
        metric_lines: list[bytes] = []
        sync_due = self._fsync is FsyncPolicy.ALWAYS
        for envelope in envelopes:
            if self._machine.state is TracerState.WRITING:
                event_lines.append(self._event_line(envelope))
            finished = self._collector.observe(envelope)
            if finished is not None:
                metric_lines.append(_metrics_line("turn", finished, self._session_id))
            event = envelope.event
            if self._fsync is FsyncPolicy.TURN and (
                isinstance(event, TurnEnded | SessionEnded)
                or (isinstance(event, ErrorEvent) and event.fatal)
            ):
                sync_due = True
        if event_lines:
            events_file.write(b"".join(event_lines))
            events_file.flush()
        if metric_lines:
            metrics_file.write(b"".join(metric_lines))
            metrics_file.flush()
        return sync_due

    def sync(self) -> None:
        """Force both files to disk (blocking ``fsync``). No-op unless open."""
        for handle in (self._events_file, self._metrics_file):
            if handle is not None:
                handle.flush()
                os.fsync(handle.fileno())

    def close(self) -> None:
        """Write the final metrics, force the files to disk and close them. Idempotent.

        An open turn is written as an incomplete turn. The files are closed even if
        writing the final lines fails.

        Raises:
            OSError: If the final lines cannot be written.
        """
        if self._machine.state is TracerState.CLOSED:
            return
        truncated = self._truncated()
        self._machine.transition(TracerState.CLOSED, reason="closed")
        events_file, metrics_file = self._events_file, self._metrics_file
        self._events_file = self._metrics_file = None
        if events_file is None or metrics_file is None:
            self._lock.release()
            return
        try:
            lines: list[bytes] = []
            open_turn = self._collector.close_open_turn()
            if open_turn is not None:
                lines.append(_metrics_line("turn", open_turn, self._session_id))
            summary = self._collector.session(truncated=truncated)
            lines.append(_metrics_line("session", summary, self._session_id))
            metrics_file.write(b"".join(lines))
            for handle in (events_file, metrics_file):
                handle.flush()
                if self._fsync is not FsyncPolicy.NEVER:
                    os.fsync(handle.fileno())
        finally:
            with contextlib.suppress(OSError):
                events_file.close()
            with contextlib.suppress(OSError):
                metrics_file.close()
            self._lock.release()

    async def run(self, subscription: Subscription) -> None:
        """Trace every envelope of ``subscription`` until it ends, then close.

        If this coroutine ends with an error (the disk is full, the bus
        disconnected it), nothing announces that on the bus: whoever created the
        task must watch it, e.g. with a done-callback that publishes an ``error``
        event.

        Opens the files, writes envelopes in batches (everything queued is written
        together) and closes the files when the subscription ends, when the task is
        cancelled, or when an error occurs. Cancellation is safe at every await
        point: a running ``fsync`` is allowed to finish before the files are closed.

        Raises:
            SubscriberOverflowError: If the bus disconnected the subscription; what
                was received until then has been written.
            OSError: If a file cannot be opened or written.
        """
        try:
            self.open()
            async for first in subscription:
                if self.record([first, *subscription.drain()]):
                    await _in_thread(self.sync)
        finally:
            # Unsubscribe first, so the bus stops queueing for a tracer that is gone.
            subscription.close()
            self.close()

    def _truncated(self) -> bool:
        return self._machine.state is TracerState.TRUNCATED

    def _event_line(self, envelope: Envelope) -> bytes:
        """Return the line to append for ``envelope``, applying the size cap."""
        try:
            line = encode(envelope)
        except SerializationError as exc:
            # Keep the stream gap-free: record that the event existed and why it
            # could not be written.
            placeholder = ErrorEvent(
                code="trace.unencodable_event",
                message=str(exc),
                error_type=type(exc).__name__,
                details={"type": envelope.type},
            )
            line = encode(envelope.model_copy(update={"event": placeholder}))
        data = line.encode("utf-8") + _NEWLINE
        if self._max_bytes is not None and self._size + len(data) > self._max_bytes:
            marker = envelope.model_copy(
                update={"event": TraceTruncated(limit_bytes=self._max_bytes)}
            )
            data = encode(marker).encode("utf-8") + _NEWLINE
            self._machine.transition(TracerState.TRUNCATED, reason="size cap reached")
        self._size += len(data)
        return data


def read_trace(path: str | os.PathLike[str]) -> Iterator[Envelope]:
    """Yield the envelopes of an event file written by :class:`Tracer`.

    A final line without a newline (torn by a crash in mid-write) is ignored.

    Raises:
        ProtocolError: If any other line cannot be decoded; the message names the
            line number (starting at 1).
        OSError: If the file cannot be read.
    """
    with open(path, "rb") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.endswith(_NEWLINE):
                return
            if not line.strip():
                continue
            try:
                yield decode(line)
            except ProtocolError as exc:
                raise ProtocolError(f"{os.fspath(path)}:{number}: {exc}") from exc


def _metrics_line(
    record: str, metrics: TurnMetrics | SessionMetrics, session_id: SessionId
) -> bytes:
    data = {"record": record, "session_id": session_id, **metrics.model_dump(mode="json")}
    return canonical_json(data).encode("utf-8") + _NEWLINE


def _ends_with_marker(path: Path, size: int) -> bool:
    """Return whether the last line of ``path`` is a ``trace.truncated`` line."""
    if size == 0:
        return False
    with open(path, "rb") as handle:
        handle.seek(max(0, size - _MARKER_TAIL))
        lines = handle.read().splitlines()
    return bool(lines) and _MARKER_TAG in lines[-1]


async def _in_thread(func: Callable[[], None]) -> None:
    """Run blocking ``func`` in a worker thread; on cancellation, wait for it first.

    A thread cannot be interrupted. If the caller is cancelled while ``func`` runs,
    this waits until it has finished and then re-raises the cancellation, so the
    caller's clean-up never races with the thread.
    """
    task = asyncio.ensure_future(asyncio.to_thread(func))
    try:
        await asyncio.shield(task)
    except asyncio.CancelledError:
        while not task.done():
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.wait({task})
        if not task.cancelled():
            task.exception()  # mark as retrieved; the cancellation wins
        raise
