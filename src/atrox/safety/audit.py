"""The audit log: an append-only, hash-chained JSONL record of what was allowed.

Every action the harness lets through (or refuses) is appended here together with
*who* decided: a policy rule, a hook or a person. The log is always on, including
with guardrails off (``docs/DESIGN.md`` section 9).

**Where it lives.** In a directory under the ATROX home on the host. That is outside
the workspace and is never mounted into the sandbox container, so no agent-facing
tool (which all work on ``/workspace``) has a path to it.

**Format.** One JSON object per line, canonical JSON (sorted keys, no spaces)::

    {"action":..., "actor":..., "approver":..., "decision":..., "details":{...},
     "hash":..., "prev_hash":..., "rule_id":..., "seq":..., "session_id":...,
     "target":..., "ts":...}

``hash`` is the SHA-256 of the canonical JSON of the record *without* ``hash``;
``prev_hash`` is the ``hash`` of the record before it (64 zeros for the first), and
``seq`` counts up from 1 without gaps. Changing, removing, inserting or reordering a
record therefore breaks the chain at that point.

**Head file.** ``head.json`` holds the ``seq`` and ``hash`` of the newest record and
is replaced atomically after every append. A chain alone cannot show that records
were cut off its *end*; the head file can. Its limit: someone who can rewrite both
the log and the head file can forge a consistent shorter log. Callers that need more
can copy :meth:`AuditLog.head` somewhere else (the session event stream, a remote
log) as an external anchor.

**Rotation.** When a segment (``audit-000001.jsonl``, ``audit-000002.jsonl``, ...)
would grow past the size limit, the next record starts a new segment. ``seq`` and
``prev_hash`` simply continue, so the chain spans all segments and a missing segment
shows up as a gap.

**Durability (fsync policy).** ``append`` returns only after (1) the record line has
been written and ``fsync``-ed, and (2) the head file has been written to a temporary
file, ``fsync``-ed and renamed into place. A crash between (1) and (2) leaves a log
that is one record ahead of its head; the next append sees a valid, correctly
chained record there and carries on. A crash *during* (1) can leave a torn (partial)
line. It is never repaired silently and never deleted: the next append closes the
torn line, then writes an ``audit.recovery`` record that names the damage (kind,
segment, offset, SHA-256 of the torn bytes), and :meth:`AuditLog.verify` lists it
under ``recovered``. Until that next append, ``verify`` reports the torn tail as an
error.

If the log is found *shorter* than its head says (tampering), appending continues
from the head's ``seq`` and ``hash``, so the gap stays visible in the chain forever,
and an ``audit.recovery`` record of kind ``truncated`` marks the spot.

These calls block (file locking, ``fsync``; about a millisecond on an SSD). From
async code call them through ``asyncio.to_thread``.
"""

import contextlib
import hashlib
import json
import os
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Final, TypeAlias, TypeGuard

from atrox.core.clock import Clock
from atrox.core.errors import SerializationError
from atrox.core.fsutil import atomic_write_bytes
from atrox.core.serialization import canonical_json
from atrox.safety._lock import locked
from atrox.safety.errors import AuditError

__all__ = [
    "GENESIS_HASH",
    "RECOVERY_ACTION",
    "Actor",
    "AuditHead",
    "AuditIssue",
    "AuditLog",
    "AuditOptions",
    "AuditRecord",
    "Decision",
    "IssueKind",
    "Json",
    "VerifyReport",
]

Json: TypeAlias = Mapping[str, "Json"] | Sequence["Json"] | str | int | float | bool | None
"""A JSON-compatible value, as accepted in a record's ``details``."""

GENESIS_HASH: Final[str] = "0" * 64
"""``prev_hash`` of the first record."""

RECOVERY_ACTION: Final[str] = "audit.recovery"
"""``action`` of the records the log writes about its own damage."""

_HEAD_NAME: Final[str] = "head.json"
_LOCK_NAME: Final[str] = "lock"
_SEGMENT_RE: Final[re.Pattern[str]] = re.compile(r"^audit-(\d{6,})\.jsonl$")
_HASH_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{64}$")
_RECORD_KEYS: Final[frozenset[str]] = frozenset(
    {
        "action",
        "actor",
        "approver",
        "decision",
        "details",
        "hash",
        "prev_hash",
        "rule_id",
        "seq",
        "session_id",
        "target",
        "ts",
    }
)
_APPEND_FLAGS: Final[int] = os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_BINARY", 0)


class Actor(StrEnum):
    """Who performed or decided an action."""

    USER = "user"
    AGENT = "agent"
    RULE = "rule"
    HOOK = "hook"
    SYSTEM = "system"
    """The audit log itself (recovery records only)."""


class Decision(StrEnum):
    """The outcome recorded for an action."""

    ALLOW = "allow"
    DENY = "deny"
    ASK = "ask"
    NONE = "none"
    """Nothing was decided: the record only notes that something happened."""


class IssueKind(StrEnum):
    """What :meth:`AuditLog.verify` found."""

    MALFORMED = "malformed"
    """A line is not a record (not JSON, or the wrong shape)."""
    HASH_MISMATCH = "hash_mismatch"
    """A record's content does not match its ``hash``: it was edited."""
    CHAIN_BROKEN = "chain_broken"
    """A record's ``prev_hash`` is not the hash of the record before it."""
    SEQ_GAP = "seq_gap"
    """Sequence numbers jump forward: records were deleted."""
    SEQ_ORDER = "seq_order"
    """A sequence number repeats or goes backwards: records were reordered or copied."""
    MISSING_START = "missing_start"
    """The log does not begin with record 1."""
    TRUNCATED = "truncated"
    """The log ends before the record the head file names: its tail was cut off."""
    HEAD_MISSING = "head_missing"
    """There are records but no readable head file."""
    HEAD_MISMATCH = "head_mismatch"
    """The head file disagrees with the record it names."""
    TORN_TAIL = "torn_tail"
    """The log ends in a partial line: a crash interrupted an append."""
    HEAD_BEHIND = "head_behind"
    """Note, not an error: the log is one valid record ahead of its head (a crash
    between writing the record and replacing the head)."""
    RECOVERED_TORN_WRITE = "recovered_torn_write"
    """Note, not an error: a torn line that a later ``audit.recovery`` record
    accounts for."""
    RECOVERY_RECORD = "recovery_record"
    """Note, not an error by itself: the log contains an ``audit.recovery`` record of
    another kind (it once found its head file missing, or itself truncated)."""


@dataclass(frozen=True, slots=True)
class AuditRecord:
    """One line of the audit log.

    Attributes:
        seq: Position in the chain, from 1.
        ts: UTC time of the append, ISO 8601 with microseconds.
        session_id: The session the action belongs to, if any.
        actor: Who acted or decided.
        action: What was done, as a dotted name (``tool.bash``, ``policy.decision``).
        target: What it was done to (a path, a command, a host).
        decision: The outcome.
        rule_id: The policy rule that decided, if a rule did.
        approver: The person or hook that approved, if one did.
        details: Further JSON data.
        prev_hash: ``hash`` of the previous record (:data:`GENESIS_HASH` for the first).
        hash: SHA-256 over the canonical JSON of all other fields.
    """

    seq: int
    ts: str
    session_id: str | None
    actor: Actor
    action: str
    target: str
    decision: Decision
    rule_id: str | None
    approver: str | None
    details: Mapping[str, Any]
    prev_hash: str
    hash: str


@dataclass(frozen=True, slots=True)
class AuditHead:
    """The newest record according to the head file.

    Attributes:
        seq: Its sequence number.
        hash: Its hash.
        file: Name of the segment that holds it.
        offset: Size of that segment right after the record was written.
    """

    seq: int
    hash: str
    file: str
    offset: int


@dataclass(frozen=True, slots=True)
class AuditIssue:
    """One finding of :meth:`AuditLog.verify`.

    Attributes:
        kind: What is wrong.
        message: A sentence for a person.
        file: The segment concerned, if any.
        line: 1-based line number in that segment, if any.
        seq: The sequence number concerned, if known.
    """

    kind: IssueKind
    message: str
    file: str | None = None
    line: int | None = None
    seq: int | None = None


@dataclass(frozen=True, slots=True)
class VerifyReport:
    """The result of checking the whole log.

    Attributes:
        ok: True if there are no ``issues``.
        records: Number of valid records read.
        last_seq: Sequence number of the last record read (0 for an empty log).
        last_hash: Hash of the last record read.
        issues: Evidence of tampering or unrecovered damage. Empty for an intact log.
        recovered: Crash damage that the log itself has accounted for. Not errors,
            but reported so they are never accepted silently.
    """

    ok: bool
    records: int
    last_seq: int
    last_hash: str
    issues: tuple[AuditIssue, ...] = ()
    recovered: tuple[AuditIssue, ...] = ()


@dataclass(frozen=True, slots=True)
class AuditOptions:
    """Settings of an :class:`AuditLog`.

    Attributes:
        max_file_bytes: A segment that would grow past this size is closed and the
            record starts the next one. A single record larger than the limit still
            gets a segment of its own.
        lock_timeout_s: How long an append waits for another process's append.
    """

    max_file_bytes: int = 8 * 1024 * 1024
    lock_timeout_s: float = 10.0


@dataclass(slots=True)
class _Tail:
    """Where the next record goes, and what recovery has to be written first."""

    seq: int
    hash: str
    segment: Path
    notes: list[dict[str, Any]] = field(default_factory=list)


class AuditLog:
    """Appends to and verifies the hash-chained audit log in one directory.

    The object holds no state besides its settings: every call reads what it needs
    from disk under the directory's file lock, so several processes may share a log.
    """

    def __init__(
        self, directory: Path, *, clock: Clock, options: AuditOptions | None = None
    ) -> None:
        """Open (without touching the disk) the log in ``directory``.

        Args:
            directory: Where the segments and the head file live. Must be outside
                the workspace; the composition root passes ``<home>/audit``.
            clock: Source of record timestamps.
            options: Size and lock settings.
        """
        self._dir: Final[Path] = directory
        self._clock: Final[Clock] = clock
        self._options: Final[AuditOptions] = options if options is not None else AuditOptions()

    @property
    def directory(self) -> Path:
        """The directory that holds the log."""
        return self._dir

    def append(  # noqa: PLR0913 - one argument per record field
        self,
        *,
        actor: Actor,
        action: str,
        target: str = "",
        decision: Decision = Decision.NONE,
        session_id: str | None = None,
        rule_id: str | None = None,
        approver: str | None = None,
        details: Mapping[str, Json] | None = None,
    ) -> AuditRecord:
        """Append one record and make it durable (see the module docstring).

        Args:
            actor: Who acted or decided.
            action: What was done, as a dotted name.
            target: What it was done to.
            decision: The outcome.
            session_id: The session concerned.
            rule_id: The deciding policy rule, if any.
            approver: The approving person or hook, if any.
            details: Further JSON data; must be canonically serialisable.

        Returns:
            The record as written, with its ``seq`` and ``hash``.

        Raises:
            AuditError: If ``details`` is not JSON, or the log cannot be written.
            LockTimeout: If another process held the log for too long.
        """
        fields: dict[str, Any] = {
            "session_id": session_id,
            "actor": actor.value,
            "action": action,
            "target": target,
            "decision": decision.value,
            "rule_id": rule_id,
            "approver": approver,
            "details": dict(details) if details is not None else {},
        }
        try:
            fields = json.loads(canonical_json(fields))
        except SerializationError as exc:
            raise AuditError(f"audit record is not serialisable: {exc}") from exc
        try:
            with locked(self._dir / _LOCK_NAME, self._options.lock_timeout_s):
                tail = self._recover()
                for note in tail.notes:
                    self._write(
                        tail,
                        {
                            "session_id": None,
                            "actor": Actor.SYSTEM.value,
                            "action": RECOVERY_ACTION,
                            "target": str(note.get("file", "")),
                            "decision": Decision.NONE.value,
                            "rule_id": None,
                            "approver": None,
                            "details": note,
                        },
                    )
                return self._write(tail, fields)
        except OSError as exc:
            raise AuditError(f"cannot write the audit log in {self._dir}: {exc}") from exc

    def head(self) -> AuditHead | None:
        """Return the head file's content, or ``None`` if there is no readable head."""
        return self._read_head()

    def records(self) -> Iterator[AuditRecord]:
        """Yield every well-formed record, oldest first, without checking the chain.

        Lines that are not records are skipped; use :meth:`verify` to learn about
        them.
        """
        for segment in self._segments():
            with contextlib.suppress(OSError):
                for line in segment.read_bytes().split(b"\n"):
                    record, _ = _parse(line)
                    if record is not None:
                        yield record

    def verify(self) -> VerifyReport:
        """Check every record, the chain across all segments, and the head file.

        Detects edited records, deleted records, reordered records, a cut-off tail,
        a missing or disagreeing head file and torn lines. Reads the log as it was
        at the moment of the call; appends made meanwhile are not included.

        Raises:
            AuditError: If the log cannot be read.
            LockTimeout: If another process held the log for too long.
        """
        try:
            with locked(self._dir / _LOCK_NAME, self._options.lock_timeout_s):
                head = self._read_head()
                head_present = (self._dir / _HEAD_NAME).exists()
                sized = [(segment, segment.stat().st_size) for segment in self._segments()]
            return _Verifier(head, head_present).run(sized)
        except OSError as exc:
            raise AuditError(f"cannot read the audit log in {self._dir}: {exc}") from exc

    # --- internals -----------------------------------------------------------------

    def _segments(self) -> list[Path]:
        """Return the segment files in chain order."""
        if not self._dir.is_dir():
            return []
        found: list[tuple[int, Path]] = []
        for entry in self._dir.iterdir():
            match = _SEGMENT_RE.match(entry.name)
            if match is not None:
                found.append((int(match.group(1)), entry))
        return [path for _, path in sorted(found)]

    def _segment(self, index: int) -> Path:
        return self._dir / f"audit-{index:06d}.jsonl"

    def _read_head(self) -> AuditHead | None:
        try:
            data = json.loads((self._dir / _HEAD_NAME).read_bytes())
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict):
            return None
        seq, digest, name, offset = (data.get(key) for key in ("seq", "hash", "file", "offset"))
        if (
            not _is_int(seq)
            or not _is_int(offset)
            or not isinstance(digest, str)
            or not isinstance(name, str)
            or _HASH_RE.match(digest) is None
            or _SEGMENT_RE.match(name) is None
        ):
            return None
        return AuditHead(seq=seq, hash=digest, file=name, offset=offset)

    def _recover(self) -> _Tail:
        """Work out where the next record goes; note any damage found on the way."""
        head = self._read_head()
        segments = self._segments()
        if head is None:
            tail = _Tail(seq=0, hash=GENESIS_HASH, segment=self._segment(1))
            if not segments:
                return tail
            tail.segment = segments[-1]
            had_data = self._adopt(tail, [(segment, 0) for segment in segments], strict=False)
            if had_data:
                tail.notes.insert(0, {"kind": "head_missing", "file": tail.segment.name})
            return tail

        tail = _Tail(seq=head.seq, hash=head.hash, segment=self._dir / head.file)
        size = tail.segment.stat().st_size if tail.segment.exists() else -1
        later = [segment for segment in segments if segment.name > head.file]
        if size == head.offset and not later:
            return tail
        if size < head.offset:
            tail.notes.append(
                {
                    "kind": "truncated",
                    "file": head.file,
                    "expected_bytes": head.offset,
                    "found_bytes": max(size, 0),
                    "head_seq": head.seq,
                }
            )
            if later:
                tail.segment = later[-1]
            elif size > 0 and not tail.segment.read_bytes().endswith(b"\n"):
                # Cut in the middle of a line: keep what follows on lines of its own.
                _append_bytes(tail.segment, b"\n")
            return tail
        self._adopt(tail, [(tail.segment, head.offset), *((seg, 0) for seg in later)], strict=True)
        return tail

    def _adopt(self, tail: _Tail, sources: Sequence[tuple[Path, int]], *, strict: bool) -> bool:
        """Advance ``tail`` over data the head does not cover.

        With ``strict`` (a head exists) only records that continue the chain exactly
        are adopted; everything from the first other byte on is torn data. Without a
        head, any well-formed record becomes the new chain end.

        Returns:
            True if the sources held any data at all.
        """
        had_data = False
        for segment, start in sources:
            data = segment.read_bytes()[start:]
            had_data = had_data or bool(data)
            tail.segment = segment
            position = start
            while data:
                line, newline, rest = data.partition(b"\n")
                record, _ = _parse(line)
                chained = record is not None and (
                    not strict or (record.seq == tail.seq + 1 and record.prev_hash == tail.hash)
                )
                if record is not None and chained:
                    if not newline:
                        # A whole, valid record that lost only its line end.
                        _append_bytes(segment, b"\n")
                    tail.seq, tail.hash = record.seq, record.hash
                elif strict or not newline:
                    self._close_torn(tail, segment, position, data)
                    tail.segment = sources[-1][0]
                    return had_data
                position += len(line) + len(newline)
                data = rest
        return had_data

    def _close_torn(self, tail: _Tail, segment: Path, offset: int, torn: bytes) -> None:
        """Terminate a torn tail with a newline and note it for a recovery record."""
        body = torn.removesuffix(b"\n")
        if not torn.endswith(b"\n"):
            _append_bytes(segment, b"\n")
        tail.notes.append(
            {
                "kind": "torn_tail",
                "file": segment.name,
                "offset": offset,
                "bytes": len(body),
                "sha256": hashlib.sha256(body).hexdigest(),
            }
        )

    def _write(self, tail: _Tail, fields: Mapping[str, Any]) -> AuditRecord:
        """Append one record after ``tail`` and move the head to it."""
        body: dict[str, Any] = {
            **fields,
            "seq": tail.seq + 1,
            "ts": self._clock.now().isoformat(timespec="microseconds"),
            "prev_hash": tail.hash,
        }
        body["hash"] = _digest(body)
        line = canonical_json(body).encode("utf-8") + b"\n"

        segment = tail.segment
        size = segment.stat().st_size if segment.exists() else 0
        if size and size + len(line) > self._options.max_file_bytes:
            match = _SEGMENT_RE.match(segment.name)
            segment = self._segment((int(match.group(1)) if match is not None else 0) + 1)
            size = 0
        self._dir.mkdir(parents=True, exist_ok=True)
        _append_bytes(segment, line)
        head = {
            "seq": body["seq"],
            "hash": body["hash"],
            "file": segment.name,
            "offset": size + len(line),
        }
        atomic_write_bytes(self._dir / _HEAD_NAME, canonical_json(head).encode("utf-8") + b"\n")
        tail.seq, tail.hash, tail.segment = body["seq"], body["hash"], segment
        record, problem = _parse(line[:-1])
        if record is None:  # pragma: no cover - would be a bug in this module
            raise AuditError(f"wrote an invalid audit record: {problem}")
        return record


class _Verifier:
    """One pass over the log; collects issues and recovery notes."""

    def __init__(self, head: AuditHead | None, head_present: bool) -> None:
        self._head: Final[AuditHead | None] = head
        self._head_present: Final[bool] = head_present
        self._issues: list[AuditIssue] = []
        self._notes: list[AuditIssue] = []
        self._bad: list[tuple[str, int, bytes, str]] = []
        self._expected = 1
        self._prev = GENESIS_HASH
        self._count = 0
        self._hash_at_head: str | None = None
        self._unterminated = False

    def run(self, sized: Sequence[tuple[Path, int]]) -> VerifyReport:
        for position, (segment, size) in enumerate(sized):
            with segment.open("rb") as handle:
                data = handle.read(size)
            lines = data.split(b"\n")
            terminated = data.endswith(b"\n") or not data
            if terminated:
                lines.pop()
            for number, line in enumerate(lines, start=1):
                last_line = number == len(lines)
                self._unterminated = not terminated and last_line and position == len(sized) - 1
                self._line(segment.name, number, line)
        self._flush_bad(None)
        self._check_head(bool(sized))
        return VerifyReport(
            ok=not self._issues,
            records=self._count,
            last_seq=self._expected - 1,
            last_hash=self._prev,
            issues=tuple(self._issues),
            recovered=tuple(self._notes),
        )

    def _line(self, file: str, number: int, line: bytes) -> None:
        record, problem = _parse(line)
        if record is None:
            self._bad.append((file, number, line, problem))
            return
        self._flush_bad(record)
        if _digest(_as_json(record)) != record.hash or _line_of(record) != line:
            self._issue(
                IssueKind.HASH_MISMATCH,
                "record content does not match its hash",
                file,
                number,
                record.seq,
            )
        if record.seq != self._expected:
            if record.seq > self._expected:
                kind = IssueKind.MISSING_START if self._expected == 1 else IssueKind.SEQ_GAP
                text = f"records {self._expected}..{record.seq - 1} are missing"
            else:
                kind = IssueKind.SEQ_ORDER
                text = f"expected record {self._expected}, found {record.seq} again"
            self._issue(kind, text, file, number, record.seq)
        elif record.prev_hash != self._prev:
            self._issue(
                IssueKind.CHAIN_BROKEN,
                "prev_hash is not the hash of the previous record",
                file,
                number,
                record.seq,
            )
        if self._head is not None and record.seq == self._head.seq:
            self._hash_at_head = record.hash
        if record.action == RECOVERY_ACTION and record.details.get("kind") != "torn_tail":
            self._notes.append(
                AuditIssue(
                    IssueKind.RECOVERY_RECORD,
                    f"the log recorded damage of kind {record.details.get('kind')!r} here",
                    file,
                    number,
                    record.seq,
                )
            )
        self._count += 1
        self._expected = record.seq + 1
        self._prev = record.hash

    def _flush_bad(self, following: AuditRecord | None) -> None:
        """Classify the malformed lines seen since the last record."""
        if not self._bad:
            return
        bad, self._bad = self._bad, []
        torn = b"\n".join(line for _, _, line, _ in bad)
        details = following.details if following is not None else {}
        accounted = (
            following is not None
            and following.action == RECOVERY_ACTION
            and following.actor is Actor.SYSTEM
            and details.get("kind") == "torn_tail"
            and details.get("sha256") == hashlib.sha256(torn).hexdigest()
            and following.seq == self._expected
            and following.prev_hash == self._prev
        )
        for file, number, _, problem in bad:
            if accounted:
                self._notes.append(
                    AuditIssue(
                        IssueKind.RECOVERED_TORN_WRITE,
                        "an interrupted append left a partial line; recorded by the "
                        "audit.recovery record that follows",
                        file,
                        number,
                    )
                )
            elif following is None and self._unterminated and (file, number) == bad[-1][:2]:
                self._issue(
                    IssueKind.TORN_TAIL,
                    "the log ends in a partial line (interrupted append, not yet recovered)",
                    file,
                    number,
                )
            else:
                self._issue(IssueKind.MALFORMED, f"not an audit record: {problem}", file, number)

    def _check_head(self, any_segments: bool) -> None:
        head, last = self._head, self._expected - 1
        if head is None:
            if self._count or any_segments or self._head_present:
                self._issue(IssueKind.HEAD_MISSING, "the head file is missing or unreadable")
            return
        if last < head.seq:
            self._issue(
                IssueKind.TRUNCATED,
                f"the log ends at record {last} but the head file names record {head.seq}",
                head.file,
                seq=head.seq,
            )
        elif self._hash_at_head != head.hash:
            self._issue(
                IssueKind.HEAD_MISMATCH,
                f"the head file's hash is not the hash of record {head.seq}",
                head.file,
                seq=head.seq,
            )
        elif last == head.seq + 1:
            self._notes.append(
                AuditIssue(
                    IssueKind.HEAD_BEHIND,
                    "the log is one record ahead of its head file (interrupted append)",
                    head.file,
                    seq=last,
                )
            )
        elif last > head.seq:
            self._issue(
                IssueKind.HEAD_MISMATCH,
                f"the head file names record {head.seq} but the log continues to {last}",
                head.file,
                seq=head.seq,
            )

    def _issue(
        self,
        kind: IssueKind,
        message: str,
        file: str | None = None,
        line: int | None = None,
        seq: int | None = None,
    ) -> None:
        self._issues.append(AuditIssue(kind, message, file, line, seq))


def _is_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _digest(body: Mapping[str, Any]) -> str:
    """SHA-256 over the canonical JSON of a record without its ``hash``."""
    unsigned = {key: value for key, value in body.items() if key != "hash"}
    return hashlib.sha256(canonical_json(unsigned).encode("utf-8")).hexdigest()


def _as_json(record: AuditRecord) -> dict[str, Any]:
    return {
        "seq": record.seq,
        "ts": record.ts,
        "session_id": record.session_id,
        "actor": record.actor.value,
        "action": record.action,
        "target": record.target,
        "decision": record.decision.value,
        "rule_id": record.rule_id,
        "approver": record.approver,
        "details": record.details,
        "prev_hash": record.prev_hash,
        "hash": record.hash,
    }


def _line_of(record: AuditRecord) -> bytes:
    return canonical_json(_as_json(record)).encode("utf-8")


def _parse(line: bytes) -> tuple[AuditRecord | None, str]:  # noqa: PLR0911 - one per defect
    """Read one line as a record; the chain and the hash are *not* checked here.

    Returns:
        The record, or ``None`` and the reason the line is not one.
    """
    try:
        data = json.loads(line.decode("utf-8"))
    except (ValueError, RecursionError) as exc:
        return None, f"not JSON ({type(exc).__name__})"
    if not isinstance(data, dict) or set(data) != _RECORD_KEYS:
        return None, "not an object with exactly the record fields"
    for key in ("ts", "action", "target", "prev_hash", "hash"):
        if not isinstance(data[key], str):
            return None, f"{key} is not a string"
    for key in ("session_id", "rule_id", "approver"):
        if data[key] is not None and not isinstance(data[key], str):
            return None, f"{key} is not a string or null"
    if not _is_int(data["seq"]) or data["seq"] < 1:
        return None, "seq is not a positive integer"
    if not isinstance(data["details"], dict):
        return None, "details is not an object"
    try:
        actor, decision = Actor(data["actor"]), Decision(data["decision"])
    except (ValueError, TypeError):
        return None, "unknown actor or decision"
    return (
        AuditRecord(
            seq=data["seq"],
            ts=data["ts"],
            session_id=data["session_id"],
            actor=actor,
            action=data["action"],
            target=data["target"],
            decision=decision,
            rule_id=data["rule_id"],
            approver=data["approver"],
            details=data["details"],
            prev_hash=data["prev_hash"],
            hash=data["hash"],
        ),
        "",
    )


def _append_bytes(path: Path, data: bytes) -> None:
    """Append ``data`` to ``path`` and flush it to disk before returning."""
    fd = os.open(path, _APPEND_FLAGS, 0o600)
    try:
        view = memoryview(data)
        while view:
            view = view[os.write(fd, view) :]
        os.fsync(fd)
    finally:
        os.close(fd)
