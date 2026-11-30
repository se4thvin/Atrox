"""Rejected versions of protected files, kept for the user under the ATROX home.

When the integrity check (:mod:`atrox.safety.integrity`) undoes a change to a
host-executed or instruction file, the version it threw away is kept here, so that
nothing the user wrote is lost when the check could not tell their edit from an
agent's (a background job, a session that did not end cleanly). Each version gets an
id (``q0001``, ``q0002`` ...; never reused) and a record: the workspace path, the
SHA-256 and size of the bytes, when it was kept, by which session and why.

Layout, next to the workspace's manifest: ``quarantine/index.json`` (the records,
oldest first, and how many were dropped) and ``quarantine/blobs/<sha256>`` (the
bytes, shared by records with the same content). Both are written atomically under
``quarantine/index.lock``.

**Bounded, oldest dropped first.** At most :data:`MAX_QUARANTINED` versions and
:data:`MAX_QUARANTINE_BYTES` bytes are kept. Keeping one more drops the oldest; the
number dropped so far is part of the listing (:attr:`QuarantineListing.dropped`), and
the integrity warning that caused a drop says so. A version over the byte cap, or over
``integrity.MAX_KEPT_BYTES`` (only its hash is known), is not kept.

**Restoring** is the user's act (``atrox integrity restore <id>`` or
``Session.restore_quarantined``): ``atrox.safety.integrity.restore_quarantined`` puts
the bytes back at their path, takes them into the manifest as approved, and records the act in the
audit log (``integrity.quarantine_restored``) *before* the file is written. The
version stays in the quarantine.
"""

import hashlib
import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from atrox.core import atomic_write_bytes, canonical_json, extended_path
from atrox.core.errors import SafetyError
from atrox.safety._lock import locked

__all__ = [
    "MAX_QUARANTINED",
    "MAX_QUARANTINE_BYTES",
    "Quarantine",
    "QuarantineListing",
    "QuarantinedFile",
]

MAX_QUARANTINED: Final[int] = 256
"""How many rejected versions are kept per workspace; the oldest are dropped first."""

MAX_QUARANTINE_BYTES: Final[int] = 64 * 1024 * 1024
"""How many bytes the kept versions of a workspace may hold together; the oldest are
dropped first, and a single version bigger than this is not kept."""

_FORMAT: Final[int] = 1
_LOCK_TIMEOUT_S: Final[float] = 10.0


@dataclass(frozen=True, slots=True)
class QuarantinedFile:
    """One rejected version of a file.

    Attributes:
        id: Its id (``q0001``), unique in the workspace and never reused.
        path: The workspace path it was found at (``/`` separated).
        sha256: The SHA-256 of the bytes.
        size: Their length.
        kept_at_ms: When it was kept (milliseconds since the epoch).
        session_id: The session whose check undid it, if any.
        tool: What ran when it was found (a tool name, "when the turn started").
        reason: Why it was undone, in words.
    """

    id: str
    path: str
    sha256: str
    size: int
    kept_at_ms: int
    session_id: str | None = None
    tool: str = ""
    reason: str = ""

    def to_json(self) -> dict[str, Any]:
        """The record as JSON data (the index format, and ``--json`` output)."""
        return {
            "id": self.id,
            "path": self.path,
            "sha256": self.sha256,
            "size": self.size,
            "kept_at_ms": self.kept_at_ms,
            "session_id": self.session_id,
            "tool": self.tool,
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class QuarantineListing:
    """What the quarantine of a workspace holds.

    Attributes:
        files: The kept versions, oldest first.
        dropped: How many older versions were dropped to stay within the cap.
        limit: The cap (:data:`MAX_QUARANTINED`).
    """

    files: tuple[QuarantinedFile, ...]
    dropped: int
    limit: int = MAX_QUARANTINED


class Quarantine:
    """The rejected versions of one workspace's protected files (see the module docstring)."""

    def __init__(
        self,
        directory: Path,
        *,
        limit: int | None = None,
        now: Callable[[], float] = time.time,
    ) -> None:
        """Open the quarantine in ``directory`` (created on the first :meth:`keep`).

        Args:
            directory: Where the index and the blobs are.
            limit: How many versions are kept; :data:`MAX_QUARANTINED` by default.
            now: The time source for the records.
        """
        self._dir: Final[Path] = directory
        self._limit: Final[int] = MAX_QUARANTINED if limit is None else limit
        self._now: Final[Callable[[], float]] = now

    @property
    def directory(self) -> Path:
        """Where the index and the blobs are."""
        return self._dir

    def keep(
        self,
        path: str,
        data: bytes,
        *,
        session_id: str | None = None,
        tool: str = "",
        reason: str = "",
    ) -> tuple[QuarantinedFile, int]:
        """Keep ``data`` (found at ``path``); return its record and how many old ones went.

        Raises:
            SafetyError: If the quarantine cannot be written or is damaged.
        """
        digest = hashlib.sha256(data).hexdigest()
        if len(data) > MAX_QUARANTINE_BYTES:
            raise SafetyError(
                f"{path} is {len(data)} bytes, more than the quarantine holds "
                f"({MAX_QUARANTINE_BYTES}); it is not kept"
            )
        try:
            with locked(self._dir / "index.lock", _LOCK_TIMEOUT_S):
                files, dropped, last = self._read()
                record = QuarantinedFile(
                    id=f"q{last + 1:04d}",
                    path=path,
                    sha256=digest,
                    size=len(data),
                    kept_at_ms=int(self._now() * 1000),
                    session_id=session_id,
                    tool=tool,
                    reason=reason,
                )
                blob = extended_path(self._dir / "blobs" / digest)
                if not blob.exists():
                    atomic_write_bytes(blob, data)
                files.append(record)
                gone = max(0, len(files) - self._limit)
                while _bytes(files[gone:]) > MAX_QUARANTINE_BYTES:
                    gone += 1
                kept = files[gone:]
                self._write(kept, dropped + gone, last + 1)
                self._prune({f.sha256 for f in kept})
        except OSError as exc:
            raise SafetyError(f"the quarantine {self._dir} cannot be written: {exc}") from exc
        return record, gone

    def listing(self) -> QuarantineListing:
        """Every kept version, oldest first.

        Raises:
            SafetyError: If the index is damaged.
        """
        files, dropped, _ = self._read()
        return QuarantineListing(tuple(files), dropped, self._limit)

    def get(self, file_id: str) -> QuarantinedFile:
        """The record of ``file_id``.

        Raises:
            SafetyError: If there is no such version (it may have been dropped).
        """
        for record in self._read()[0]:
            if record.id == file_id:
                return record
        raise SafetyError(
            f"no quarantined version {file_id!r} (the {self._limit} newest are kept; "
            "`atrox integrity list` shows them)"
        )

    def data(self, file_id: str) -> tuple[QuarantinedFile, bytes]:
        """The record of ``file_id`` and its bytes (checked against the SHA-256).

        Raises:
            SafetyError: If there is no such version or its bytes are damaged.
        """
        record = self.get(file_id)
        try:
            data = extended_path(self._dir / "blobs" / record.sha256).read_bytes()
        except OSError as exc:
            raise SafetyError(f"the bytes of {file_id} cannot be read: {exc}") from exc
        if hashlib.sha256(data).hexdigest() != record.sha256:
            raise SafetyError(f"the bytes of {file_id} are damaged")
        return record, data

    def expire(self, kept_before_ms: int) -> tuple[QuarantinedFile, ...]:
        """Drop the versions kept before ``kept_before_ms`` (``atrox gc``); return them.

        Counted in :attr:`QuarantineListing.dropped`, like versions the caps drop.

        Raises:
            SafetyError: If the quarantine cannot be written or is damaged.
        """
        if not (self._dir / "index.json").exists():
            return ()
        try:
            with locked(self._dir / "index.lock", _LOCK_TIMEOUT_S):
                files, dropped, last = self._read()
                gone = tuple(f for f in files if f.kept_at_ms < kept_before_ms)
                if not gone:
                    return ()
                kept = [f for f in files if f.kept_at_ms >= kept_before_ms]
                self._write(kept, dropped + len(gone), last)
                self._prune({f.sha256 for f in kept})
        except OSError as exc:
            raise SafetyError(f"the quarantine {self._dir} cannot be written: {exc}") from exc
        return gone

    # --- storage ----------------------------------------------------------------------

    def _read(self) -> tuple[list[QuarantinedFile], int, int]:
        path = self._dir / "index.json"
        try:
            document = json.loads(path.read_bytes())
        except FileNotFoundError:
            return [], 0, 0
        except (OSError, ValueError) as exc:
            raise SafetyError(f"the quarantine index {path} cannot be read: {exc}") from exc
        if not isinstance(document, dict) or document.get("format") != _FORMAT:
            raise SafetyError(f"the quarantine index {path} has an unknown format")
        try:
            files = [_record(item) for item in document.get("files", [])]
            return files, int(document.get("dropped", 0)), int(document.get("last", 0))
        except (TypeError, ValueError, KeyError) as exc:
            raise SafetyError(f"the quarantine index {path} is damaged") from exc

    def _write(self, files: Sequence[QuarantinedFile], dropped: int, last: int) -> None:
        document = {
            "format": _FORMAT,
            "dropped": dropped,
            "last": last,
            "limit": self._limit,
            "files": [record.to_json() for record in files],
        }
        atomic_write_bytes(self._dir / "index.json", canonical_json(document).encode("utf-8"))

    def _prune(self, referenced: set[str]) -> None:
        blobs = extended_path(self._dir / "blobs")
        if blobs.is_dir():
            for blob in blobs.iterdir():
                if blob.name not in referenced:
                    blob.unlink(missing_ok=True)


def _bytes(files: Sequence[QuarantinedFile]) -> int:
    """The bytes the blobs of ``files`` hold (each content once)."""
    return sum({record.sha256: record.size for record in files}.values())


def _record(item: Any) -> QuarantinedFile:
    session = item.get("session_id")
    return QuarantinedFile(
        id=str(item["id"]),
        path=str(item["path"]),
        sha256=str(item["sha256"]),
        size=int(item["size"]),
        kept_at_ms=int(item["kept_at_ms"]),
        session_id=None if session is None else str(session),
        tool=str(item.get("tool", "")),
        reason=str(item.get("reason", "")),
    )
