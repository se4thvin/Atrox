r"""The session store: one append-only JSONL file per session.

A session file holds everything needed to continue a conversation in a new
process: the frozen prompt prefix, every message, and a few facts per turn.
``<directory>/<session_id>.jsonl``, one canonical-JSON object per line, each with a
``record`` tag:

* ``session`` (always the first line): format version, ids, model, profile,
  workspace, where it was forked from, and the prompt prefix itself (the system
  message and the tool specs). Storing the prefix, not the inputs it was built
  from, is what lets a resumed session send byte-identical first tokens even if
  ``AGENTS.md`` or the memory index changed on disk in the meantime.
* ``message``: one message of the history with its index (0, 1, 2, ...).
* ``turn``: written when a turn ends: its id, why it ended, the loop state, steps,
  token counts and the event sequence number the next event will get; and, if
  the session has one, its ``goal`` (what the session is working on, as the
  memory layer keeps it), so a resumed session knows it without being told.
  A fork carries the goal in its ``session`` line. Both fields are optional.
* ``compaction``: the history was compacted (``atrox.engine.compaction``): the
  complete new history. It replaces every message before it, and the messages
  after it are numbered on from its length.
* ``taint``: the session read untrusted content (``atrox.safety.taint``): the
  source, and ``message_index``, the length of the history when it happened (the
  tainting tool result is appended at that index or later). Written once, the
  moment it happens, and forced to disk. A session is tainted when its file has
  one: a resumed session stays tainted, and a fork is tainted when it copies more
  than ``message_index`` messages (the fork's file then gets a ``taint`` record of
  its own). A compaction does not remove it: the new history was written from
  the tainted one, so from then on all of it counts (``message_index`` 0).
* ``end``: written when the session is closed: the reason and, again, the next
  event sequence number.

The sequence numbers let a resumed session's event stream continue without a gap
or an overlap (:attr:`StoredSession.next_seq`). They are exact after a clean
close. After a crash they are those of the last finished turn, and events of the
unfinished one may have been published since: a composition root that also has
the session's trace should continue from whichever is higher.

A line with any other ``record`` tag is an error, not something to skip: a record
kind this version does not know may change what the history is (as ``compaction``
does), and loading the wrong conversation silently is worse than refusing. New
kinds therefore come with a new format version.

Crash safety
------------

The first line is written atomically (temp file, ``fsync``, rename). After that,
lines are only appended: each is one ``write`` followed by a flush, so a process
crash loses nothing that was appended and leaves at most one torn last line.
``fsync`` happens when a turn ends and on close (:meth:`SessionLog.sync`), so an
operating-system crash can cost the current turn at most. Loading ignores a torn
last line and opening for append removes it. A session whose process died while
tools were running ends with unanswered tool calls; the engine closes them when it
resumes (``atrox.engine.history.missing_tool_results``).

One writer
----------

A :class:`SessionLog` holds an exclusive lock (``<file>.lock``,
``atrox.core.FileLock``) from open to close, so two processes cannot continue the
same session at once. Reading needs no lock.

Fork
----

:meth:`SessionStore.fork` copies the prefix and the first *N* messages of a session
into a new file with a new id, recording where it came from. The original is not
touched. Because the prefix and the copied messages are byte-identical, a fork
reuses the model server's prompt cache up to the fork point.

These classes block on file I/O for a few lines at a time; that part the engine
calls inline. The ``fsync`` at a turn's end and on close can take a second on a
slow disk, so the engine awaits :meth:`SessionLog.commit` and
:meth:`SessionLog.aclose` instead, which flush the lines to the operating system
on the caller's thread and leave only the ``fsync`` to a worker thread
(``atrox.core.run_blocking``; a cancellation waits for it). The next turn starts
only after its predecessor's record is on disk.

A write that fails (disk full) is undone: the file is cut back to the end of
the last complete line and the error is raised, so the file stays loadable.
"""

import contextlib
import json
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Final

from pydantic import TypeAdapter, ValidationError

from atrox.core import (
    FileLock,
    Message,
    SerializationError,
    SessionError,
    SessionId,
    SystemMessage,
    ToolSpec,
    TurnId,
    atomic_write_bytes,
    canonical_json,
    run_blocking,
    truncate_torn_line,
)
from atrox.engine.prompt import PromptPrefix
from atrox.safety import TaintSource

__all__ = [
    "SESSION_FORMAT_VERSION",
    "SessionHeader",
    "SessionLog",
    "SessionStore",
    "StoredSession",
    "TaintRecord",
    "TurnRecord",
]

SESSION_FORMAT_VERSION: Final[int] = 2
"""Version of the session file format this code writes (2 added the ``taint`` record)."""

_READABLE_FORMATS: Final[frozenset[int]] = frozenset({1, 2})

_NEWLINE: Final[bytes] = b"\n"
_SAFE_ID: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}")
_SUFFIX: Final[str] = ".jsonl"
_MESSAGE: Final[TypeAdapter[Message]] = TypeAdapter(Message)


@dataclass(frozen=True, slots=True)
class SessionHeader:
    """The first line of a session file.

    Attributes:
        session_id: Id of the session; names the file.
        created_at: When the session (or the fork) was created, as text. Not part
            of the prompt.
        model: Name of the model the session talks to.
        prefix: The frozen prompt prefix.
        profile: Name of the model profile, if any.
        workspace: The workspace as the agent sees it, if any.
        parent_session_id: The session this one was forked from, or that started
            it as a subagent.
        parent_relation: ``"fork"`` or ``"subagent"``; ``None`` without a parent.
        forked_at_message: For a fork: how many messages were copied.
        goal: The goal the session starts with (a fork inherits its parent's);
            ``None`` if it has none yet.
    """

    session_id: SessionId
    created_at: str
    model: str
    prefix: PromptPrefix
    profile: str | None = None
    workspace: str | None = None
    parent_session_id: SessionId | None = None
    parent_relation: str | None = None
    forked_at_message: int | None = None
    goal: str | None = None


@dataclass(frozen=True, slots=True)
class TurnRecord:
    """What is kept about a finished turn.

    Attributes:
        turn_id: Id of the turn.
        reason: Why it ended (the ``reason`` of ``turn.ended``).
        state: The loop state it ended in (``done``, ``failed``, ``interrupted``).
        steps: Model requests made.
        message_count: Messages in the history when it ended.
        input_tokens: Prompt tokens used, summed over the requests.
        output_tokens: Output tokens used, summed over the requests.
        next_seq: Sequence number of the next event of the session.
        goal: The session's goal when the turn ended; ``None`` if it has none.
    """

    turn_id: TurnId
    reason: str
    state: str
    steps: int
    message_count: int
    input_tokens: int
    output_tokens: int
    next_seq: int
    goal: str | None = None


@dataclass(frozen=True, slots=True)
class TaintRecord:
    """When and why a session became tainted.

    Attributes:
        source: What tainted it.
        message_index: Length of the history when it happened; the content that
            tainted it is in a message at this index or later.
    """

    source: TaintSource
    message_index: int


@dataclass(frozen=True, slots=True)
class StoredSession:
    """A session as read from disk.

    Attributes:
        header: The first line.
        messages: The history, in order.
        turns: The finished turns, in order.
        torn: Whether a half-written last line was ignored.
        next_seq: Sequence number for the first event of a resumed run: the one
            recorded last (by a turn or by closing); 1 if none was recorded.
        taint: The session's taint, if it is tainted.
    """

    header: SessionHeader
    messages: tuple[Message, ...]
    turns: tuple[TurnRecord, ...] = ()
    torn: bool = False
    next_seq: int = 1
    taint: TaintRecord | None = None

    @property
    def goal(self) -> str | None:
        """The session's goal: the one of its last turn that recorded one, else the header's."""
        for turn in reversed(self.turns):
            if turn.goal is not None:
                return turn.goal
        return self.header.goal


class SessionLog:
    """The single writer of one session file; appends lines until closed.

    Created by :meth:`SessionStore.create` and :meth:`SessionStore.resume`, which
    hand over an open file and the held lock.
    """

    def __init__(
        self,
        path: Path,
        handle: BinaryIO,
        lock: FileLock,
        message_count: int,
        taint: TaintRecord | None = None,
    ) -> None:
        """Wrap an open session file. Use the store's methods instead."""
        self.path: Final[Path] = path
        self._handle: BinaryIO | None = handle
        self._lock: Final[FileLock] = lock
        self._message_count = message_count
        self._taint: TaintRecord | None = taint

    @property
    def taint(self) -> TaintRecord | None:
        """The taint recorded in the file, if any."""
        return self._taint

    @property
    def message_count(self) -> int:
        """Number of messages in the file."""
        return self._message_count

    @property
    def closed(self) -> bool:
        """Whether :meth:`close` was called."""
        return self._handle is None

    def append_message(self, message: Message) -> int:
        """Append ``message`` and return its index.

        Raises:
            SessionError: If the log is closed.
            OSError: If the file cannot be written.
        """
        index = self._message_count
        self._write(
            {"record": "message", "index": index, "message": message.model_dump(mode="json")}
        )
        self._message_count += 1
        return index

    def append_turn(self, turn: TurnRecord) -> None:
        """Append the record of a finished turn.

        Raises:
            SessionError: If the log is closed.
            OSError: If the file cannot be written.
        """
        record: dict[str, Any] = {} if turn.goal is None else {"goal": turn.goal}
        self._write(
            {
                **record,
                "record": "turn",
                "turn_id": turn.turn_id,
                "reason": turn.reason,
                "state": turn.state,
                "steps": turn.steps,
                "message_count": turn.message_count,
                "input_tokens": turn.input_tokens,
                "output_tokens": turn.output_tokens,
                "next_seq": turn.next_seq,
            }
        )

    def append_compaction(self, messages: Sequence[Message]) -> None:
        """Append a record saying that ``messages`` is now the whole history.

        Raises:
            SessionError: If the log is closed.
            OSError: If the file cannot be written.
        """
        self._write(
            {
                "record": "compaction",
                "messages": [message.model_dump(mode="json") for message in messages],
            }
        )
        self._message_count = len(messages)
        if self._taint is not None:
            self._taint = TaintRecord(self._taint.source, 0)

    def append_taint(self, source: TaintSource, message_index: int) -> bool:
        """Record that the session became tainted, and force it to disk.

        Only the first taint is recorded; later calls do nothing.

        Returns:
            Whether a record was written.

        Raises:
            SessionError: If the log is closed.
            OSError: If the file cannot be written.
        """
        if self._taint is not None:
            return False
        self._write({"record": "taint", **_taint_fields(source, message_index)})
        self._taint = TaintRecord(source, message_index)
        self.sync()
        return True

    def append_end(self, reason: str, next_seq: int) -> None:
        """Append the record of the session being closed.

        Args:
            reason: Why the session ended (the ``reason`` of ``session.ended``).
            next_seq: Sequence number of the next event of the session.

        Raises:
            SessionError: If the log is closed.
            OSError: If the file cannot be written.
        """
        self._write({"record": "end", "reason": reason, "next_seq": next_seq})

    def sync(self) -> None:
        """Force what was appended to disk (blocking ``fsync``). No-op when closed."""
        handle = self._handle
        if handle is not None:
            handle.flush()
            os.fsync(handle.fileno())

    async def commit(self) -> None:
        """As :meth:`sync`, with the ``fsync`` in a worker thread (awaited). No-op when closed.

        The appended lines are handed to the operating system here, so nothing
        writes the file object from two threads.
        """
        handle = self._handle
        if handle is not None:
            handle.flush()
            await run_blocking(os.fsync, handle.fileno())

    async def aclose(self) -> None:
        """As :meth:`close`, with the ``fsync`` and the close in a worker thread (awaited)."""
        handle, self._handle = self._handle, None
        if handle is None:
            return
        try:
            handle.flush()
        except BaseException:
            try:
                with contextlib.suppress(OSError):
                    handle.close()
            finally:
                self._lock.release()
            raise
        await run_blocking(self._finish_close, handle)

    def _finish_close(self, handle: BinaryIO) -> None:
        try:
            os.fsync(handle.fileno())
        finally:
            try:
                handle.close()
            finally:
                self._lock.release()

    def close(self) -> None:
        """Force the file to disk, close it and release the lock. Idempotent."""
        handle, self._handle = self._handle, None
        if handle is None:
            return
        try:
            handle.flush()
            os.fsync(handle.fileno())
        finally:
            try:
                handle.close()
            finally:
                self._lock.release()

    def _write(self, record: dict[str, Any]) -> None:
        handle = self._handle
        if handle is None:
            raise SessionError(f"session log {self.path.name} is closed")
        # One write per line, then a flush: a crash leaves whole lines plus at
        # most one torn one, which loading ignores.
        data = canonical_json(record).encode("utf-8") + _NEWLINE
        good = handle.tell()
        try:
            handle.write(data)
            handle.flush()
        except OSError:
            # Part of the line may be on disk. Cut it off again, or the next
            # append would follow it and the file could not be loaded.
            with contextlib.suppress(OSError):
                handle.truncate(good)
            raise


class SessionStore:
    """The directory that holds the session files.

    Attributes:
        directory: Where the files are; created on first write.
    """

    def __init__(self, directory: str | os.PathLike[str]) -> None:
        """Create a store over ``directory``; nothing is touched yet."""
        self.directory: Final[Path] = Path(directory)

    def path(self, session_id: SessionId) -> Path:
        """Return the file of ``session_id``.

        Raises:
            SessionError: If the id cannot be used as a file name.
        """
        if not _SAFE_ID.fullmatch(session_id):
            raise SessionError(f"invalid session id: {session_id!r}")
        return self.directory / f"{session_id}{_SUFFIX}"

    def exists(self, session_id: SessionId) -> bool:
        """Return whether a file for ``session_id`` exists."""
        return self.path(session_id).is_file()

    def list(self) -> tuple[SessionId, ...]:
        """Return the ids of all stored sessions, sorted (ULID ids sort by age)."""
        if not self.directory.is_dir():
            return ()
        return tuple(
            sorted(
                SessionId(entry.name[: -len(_SUFFIX)])
                for entry in self.directory.iterdir()
                if entry.name.endswith(_SUFFIX) and _SAFE_ID.fullmatch(entry.name[: -len(_SUFFIX)])
            )
        )

    def create(self, header: SessionHeader) -> SessionLog:
        """Start the file of a new session and return its writer.

        Raises:
            SessionError: If the session already exists.
            FileLockedError: If another writer holds the session's lock.
            OSError: If the file cannot be written.
        """
        path = self.path(header.session_id)
        lock = self._lock(path)
        try:
            if path.exists():
                raise SessionError(f"session {header.session_id} already exists")
            atomic_write_bytes(path, _header_line(header))
            handle = open(path, "ab")  # noqa: SIM115 - owned by the SessionLog
        except BaseException:
            lock.release()
            raise
        return SessionLog(path, handle, lock, 0)

    def load(self, session_id: SessionId) -> StoredSession:
        """Read a session without opening it for writing.

        Raises:
            SessionError: If the session does not exist or its file is damaged
                anywhere but in a torn last line.
        """
        path = self.path(session_id)
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            raise SessionError(f"session {session_id} does not exist") from None
        return _parse(data, path.name)

    def header(self, session_id: SessionId) -> SessionHeader:
        """Read only the header of a session (its first line).

        Cheap whatever the length of the session; for listings.

        Raises:
            SessionError: If the session does not exist or its header is damaged.
        """
        path = self.path(session_id)
        try:
            with path.open("rb") as handle:
                first = handle.readline()
        except FileNotFoundError:
            raise SessionError(f"session {session_id} does not exist") from None
        return _parse(first, path.name).header

    def resume(self, session_id: SessionId) -> tuple[StoredSession, SessionLog]:
        """Read a session and open it for appending.

        A torn last line is removed from the file first.

        Raises:
            SessionError: If the session does not exist or its file is damaged.
            FileLockedError: If another writer holds the session's lock.
            OSError: If the file cannot be opened.
        """
        path = self.path(session_id)
        if not path.is_file():
            raise SessionError(f"session {session_id} does not exist")
        lock = self._lock(path)
        try:
            truncate_torn_line(path)
            stored = _parse(path.read_bytes(), path.name)
            handle = open(path, "ab")  # noqa: SIM115 - owned by the SessionLog
        except BaseException:
            lock.release()
            raise
        return stored, SessionLog(path, handle, lock, len(stored.messages), stored.taint)

    def fork(
        self,
        source: SessionId,
        new_session_id: SessionId,
        *,
        created_at: str,
        upto: int | None = None,
    ) -> StoredSession:
        """Copy the first ``upto`` messages of ``source`` into a new session.

        The new file is written atomically and not opened; continue it with
        :meth:`resume`. The source is only read.

        Args:
            source: The session to copy from.
            new_session_id: Id of the new session.
            created_at: Creation time to record for the fork.
            upto: How many messages to copy; ``None`` copies all.

        Returns:
            The new session as stored.

        Raises:
            SessionError: If the source does not exist, the new id is taken, or
                ``upto`` is not between 0 and the number of messages.
        """
        original = self.load(source)
        total = len(original.messages)
        count = total if upto is None else upto
        if not 0 <= count <= total:
            raise SessionError(f"cannot fork {source} at message {count}: it has {total} messages")
        path = self.path(new_session_id)
        header = SessionHeader(
            session_id=new_session_id,
            created_at=created_at,
            model=original.header.model,
            prefix=original.header.prefix,
            profile=original.header.profile,
            workspace=original.header.workspace,
            parent_session_id=source,
            parent_relation="fork",
            forked_at_message=count,
            goal=original.goal,
        )
        messages = original.messages[:count]
        lines = [_header_line(header)]
        lines.extend(
            _line({"record": "message", "index": index, "message": message.model_dump(mode="json")})
            for index, message in enumerate(messages)
        )
        # The fork is tainted if it copies what tainted the original.
        taint = original.taint
        if taint is not None and count <= taint.message_index:
            taint = None
        if taint is not None:
            lines.append(
                _line({"record": "taint", **_taint_fields(taint.source, taint.message_index)})
            )
        lock = self._lock(path)
        try:
            if path.exists():
                raise SessionError(f"session {new_session_id} already exists")
            atomic_write_bytes(path, b"".join(lines))
        finally:
            lock.release()
        return StoredSession(header=header, messages=messages, taint=taint)

    @staticmethod
    def _lock(path: Path) -> FileLock:
        lock = FileLock(path.with_name(path.name + ".lock"))
        lock.acquire()
        return lock


# --- encoding -------------------------------------------------------------------------


def _taint_fields(source: TaintSource, message_index: int) -> dict[str, Any]:
    return {"source": source.to_json(), "message_index": message_index}


def _line(record: dict[str, Any]) -> bytes:
    return canonical_json(record).encode("utf-8") + _NEWLINE


def _header_line(header: SessionHeader) -> bytes:
    return _line(
        {
            "record": "session",
            "format": SESSION_FORMAT_VERSION,
            "session_id": header.session_id,
            "created_at": header.created_at,
            "model": header.model,
            "profile": header.profile,
            "workspace": header.workspace,
            "parent_session_id": header.parent_session_id,
            "parent_relation": header.parent_relation,
            "forked_at_message": header.forked_at_message,
            **({} if header.goal is None else {"goal": header.goal}),
            "system": header.prefix.system.model_dump(mode="json"),
            "tools": [spec.model_dump(mode="json") for spec in header.prefix.tools],
        }
    )


def _parse(data: bytes, name: str) -> StoredSession:  # noqa: PLR0912 - one branch per record kind
    """Decode the bytes of a session file."""
    pieces = data.split(_NEWLINE)
    torn = bool(pieces[-1])
    lines = pieces[:-1]
    if not lines:
        raise SessionError(f"{name}: no session header")
    header: SessionHeader | None = None
    messages: list[Message] = []
    turns: list[TurnRecord] = []
    next_seq = 1
    taint: TaintRecord | None = None
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError("not a JSON object")
            kind = record.get("record")
            if number == 1:
                header = _read_header(record)
            elif kind == "message":
                if record.get("index") != len(messages):
                    raise ValueError(
                        f"message index {record.get('index')!r}, expected {len(messages)}"
                    )
                messages.append(_MESSAGE.validate_python(record.get("message")))
            elif kind == "turn":
                turns.append(_read_turn(record))
                next_seq = turns[-1].next_seq
            elif kind == "compaction":
                compacted: Sequence[Any] = record["messages"]
                messages = [_MESSAGE.validate_python(item) for item in compacted]
                if taint is not None:
                    # The new history was written from the tainted one: all of it is.
                    taint = TaintRecord(taint.source, 0)
            elif kind == "taint":
                read = TaintRecord(
                    TaintSource.from_json(record["source"]), _int(record, "message_index")
                )
                taint = taint if taint is not None else read
            elif kind == "end":
                next_seq = _int(record, "next_seq")
            else:
                raise ValueError(f"unknown record kind {kind!r} (written by a newer version?)")
        except (ValueError, KeyError, TypeError, ValidationError, SerializationError) as exc:
            raise SessionError(f"{name}:{number}: {_describe(exc)}") from exc
    if header is None:
        raise SessionError(f"{name}: no session header")
    return StoredSession(
        header=header,
        messages=tuple(messages),
        turns=tuple(turns),
        torn=torn,
        next_seq=next_seq,
        taint=taint,
    )


def _read_header(record: dict[str, Any]) -> SessionHeader:
    if record.get("record") != "session":
        raise ValueError("the first line is not a session header")
    version = record.get("format")
    if version not in _READABLE_FORMATS:
        raise ValueError(f"unsupported session format {version!r}")
    tools: Sequence[Any] = record["tools"]
    return SessionHeader(
        session_id=SessionId(_text(record, "session_id")),
        created_at=_text(record, "created_at"),
        model=_text(record, "model"),
        prefix=PromptPrefix(
            system=SystemMessage.model_validate(record["system"]),
            tools=tuple(ToolSpec.model_validate(spec) for spec in tools),
        ),
        profile=_optional_text(record, "profile"),
        workspace=_optional_text(record, "workspace"),
        parent_session_id=(
            None
            if record.get("parent_session_id") is None
            else SessionId(_text(record, "parent_session_id"))
        ),
        parent_relation=_optional_text(record, "parent_relation"),
        forked_at_message=_optional_int(record, "forked_at_message"),
        goal=_optional_text(record, "goal"),
    )


def _read_turn(record: dict[str, Any]) -> TurnRecord:
    return TurnRecord(
        turn_id=TurnId(_text(record, "turn_id")),
        reason=_text(record, "reason"),
        state=_text(record, "state"),
        steps=_int(record, "steps"),
        message_count=_int(record, "message_count"),
        input_tokens=_int(record, "input_tokens"),
        output_tokens=_int(record, "output_tokens"),
        next_seq=_int(record, "next_seq"),
        goal=_optional_text(record, "goal"),
    )


def _text(record: dict[str, Any], key: str) -> str:
    value = record[key]
    if not isinstance(value, str):
        raise TypeError(f"{key} must be a string")
    return value


def _optional_text(record: dict[str, Any], key: str) -> str | None:
    return None if record.get(key) is None else _text(record, key)


def _int(record: dict[str, Any], key: str) -> int:
    value = record[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{key} must be an integer")
    return value


def _optional_int(record: dict[str, Any], key: str) -> int | None:
    return None if record.get(key) is None else _int(record, key)


def _describe(exc: Exception) -> str:
    if isinstance(exc, KeyError):
        return f"missing field {exc.args[0]!r}"
    if isinstance(exc, ValidationError):
        return "; ".join(
            f"{'.'.join(str(part) for part in error['loc']) or '<root>'}: {error['msg']}"
            for error in exc.errors(include_url=False, include_input=False)
        )
    return str(exc)
