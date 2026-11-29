"""``MemoryStore``: the notes, the inbox and the index of one workspace.

The store is the only writer of ``notes/``, ``inbox/`` and ``MEMORY.md``. It
enforces what the model is not trusted to keep up (``docs/DESIGN.md`` section 7):

* **One fact per file, schema-checked.** A write is a whole, valid
  :class:`~atrox.memory.notes.NoteDraft` or it is refused.
* **Replace by id.** Writing an id that exists replaces that note's content; the
  harness keeps ``created`` and stamps ``updated``. There is no append. A file
  that stands there but does not parse is never replaced: the write is refused.
* **Superseded, not deleted.** A note written with ``supersedes`` leaves the old
  note on disk with ``status: superseded``; it drops out of the index but can
  still be searched and read.
* **Tainted writes are quarantined.** With ``tainted=True`` the note goes to
  ``inbox/`` and nothing else changes, until a person approves it.
* **The index is generated.** ``MEMORY.md`` is rebuilt from the notes after every
  write.

Every file is written atomically (``atrox.core.fsutil``). Methods block on file
I/O; from async code call them through ``asyncio.to_thread``. A lock makes the
mutating methods safe to call from several threads of one process.
"""

import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

from atrox.core.clock import Clock
from atrox.core.fsutil import FileWitness, atomic_write_text, write_in_place_text
from atrox.memory.errors import (
    MemoryConflictError,
    MemoryNotFoundError,
    MemoryPathError,
    MemoryStoreError,
    NoteValidationError,
    UnreadableNoteError,
)
from atrox.memory.index import render_index, superseded_ids
from atrox.memory.layout import (
    AGENT_DIR,
    INBOX_DIR,
    INDEX_FILE,
    LOG_DIR,
    NOTES_DIR,
    PROGRESS_FILE,
    TASKS_FILE,
    AgentDir,
    MemoryLimits,
)
from atrox.memory.notes import (
    TIMESTAMP_FORMAT,
    Note,
    NoteDraft,
    is_note_id,
    parse_note,
    render_note,
    validate_draft,
)

__all__ = ["InvalidNote", "MemoryStore", "NoteScan", "WriteOutcome", "timestamp"]

_SUFFIX: Final[str] = ".md"
# A note file is small by construction; anything much larger is not a note.
_MAX_NOTE_FILE_BYTES: Final[int] = 64 * 1024
_MAX_READ_BYTES: Final[int] = 8 * 1024 * 1024
_READABLE_DIRS: Final[tuple[str, ...]] = (NOTES_DIR, LOG_DIR)
_READABLE_FILES: Final[tuple[str, ...]] = (INDEX_FILE, PROGRESS_FILE, TASKS_FILE)

WriteAction = Literal["created", "replaced", "quarantined"]


def timestamp(clock: Clock) -> str:
    """Return the clock's time as a note timestamp (UTC, whole seconds)."""
    return clock.now().strftime(TIMESTAMP_FORMAT)


@dataclass(frozen=True, slots=True)
class InvalidNote:
    """A file in ``notes/`` or ``inbox/`` that is not a valid note.

    Attributes:
        path: The file, relative to the workspace root.
        problem: Why it was not accepted.
    """

    path: str
    problem: str


@dataclass(frozen=True, slots=True)
class NoteScan:
    """The content of a notes directory.

    Attributes:
        notes: The valid notes, sorted by id.
        invalid: The files that are not valid notes, sorted by path.
    """

    notes: tuple[Note, ...]
    invalid: tuple[InvalidNote, ...]

    def by_id(self) -> dict[str, Note]:
        """Return the valid notes keyed by id."""
        return {note.id: note for note in self.notes}

    def unreadable(self) -> dict[str, str]:
        """Return ``{id the file name claims: problem}`` for the files that are not valid notes."""
        return {
            item.path.rsplit("/", 1)[-1].removesuffix(_SUFFIX): item.problem
            for item in self.invalid
        }


@dataclass(frozen=True, slots=True)
class WriteOutcome:
    """What a write did.

    Attributes:
        note: The note as stored.
        path: Its file, relative to the workspace root.
        action: ``created``, ``replaced`` or ``quarantined`` (written to the inbox).
        superseded: Id of the note this write marked superseded; empty for none.
        was_known: Whether a note with this id existed before the write.
    """

    note: Note
    path: str
    action: WriteAction
    superseded: str = ""
    was_known: bool = False


class MemoryStore:
    """Reads and writes the memory files of one workspace.

    Attributes:
        agent_dir: The ``.agent/`` directory.
        limits: The size caps.
    """

    def __init__(
        self,
        workspace: str | Path,
        *,
        clock: Clock,
        limits: MemoryLimits | None = None,
        witness: FileWitness | None = None,
    ) -> None:
        """Create a store for ``workspace`` (a host directory); nothing is touched yet.

        ``witness`` is told the exact bytes of every memory file the store, the
        progress file and the action log write (``atrox.safety.integrity``).
        """
        self.agent_dir: Final[AgentDir] = AgentDir(workspace, witness=witness)
        self.limits: Final[MemoryLimits] = limits if limits is not None else MemoryLimits()
        self._clock: Final[Clock] = clock
        self._lock: Final[threading.Lock] = threading.Lock()

    # --- layout -----------------------------------------------------------------------

    def ensure_layout(self) -> None:
        """Create the ``.agent/`` directories and bring ``MEMORY.md`` up to date.

        Raises:
            MemoryStoreError: If the layout cannot be created.
        """
        with self._lock:
            try:
                self.agent_dir.ensure()
            except OSError as exc:
                raise MemoryStoreError(f"cannot create {AGENT_DIR}/: {exc}") from exc
            self._write_index(self._scan(NOTES_DIR).notes)

    # --- reading ----------------------------------------------------------------------

    def scan(self) -> NoteScan:
        """Read every file in ``notes/``."""
        return self._scan(NOTES_DIR)

    def inbox(self) -> NoteScan:
        """Read every file in ``inbox/`` (notes waiting for approval)."""
        return self._scan(INBOX_DIR)

    def get(self, note_id: str) -> Note | None:
        """Return the note with ``note_id``, or ``None`` if there is no such file.

        Raises:
            NoteValidationError: If the file exists and is not a valid note.
            MemoryPathError: If ``note_id`` is not an id or the file is a link.
        """
        if not is_note_id(note_id):
            raise MemoryPathError(f"not a note id: {note_id!r}")
        text = self._read(f"{NOTES_DIR}/{note_id}{_SUFFIX}", _MAX_NOTE_FILE_BYTES)
        if text is None:
            return None
        note = parse_note(text, self.limits)
        if note.id != note_id:
            raise NoteValidationError([f"the file's `id` is `{note.id}`, not `{note_id}`"])
        return note

    def read_text(self, name: str) -> str:
        """Return the text of a readable memory file.

        Readable are the index, ``progress.md``, the todo file, and the files in
        ``notes/`` and ``log/``. The inbox is not: quarantined notes are for the
        user to judge, not for the model to read back.

        Args:
            name: Path relative to ``.agent/`` (see ``AgentDir.relative_name``).

        Raises:
            MemoryPathError: If the path is outside those areas or is a link.
            MemoryNotFoundError: If there is no such file.
            MemoryStoreError: If it cannot be read.
        """
        parts = name.split("/")
        readable = name in _READABLE_FILES or (
            len(parts) == 2 and parts[0] in _READABLE_DIRS and parts[1].endswith(_SUFFIX)  # noqa: PLR2004
        )
        if not readable:
            raise MemoryPathError(
                f"{name!r} is not a readable memory file; readable are {INDEX_FILE}, "
                f"{PROGRESS_FILE}, {TASKS_FILE}, {NOTES_DIR}/<id>.md and {LOG_DIR}/<date>.md"
            )
        text = self._read(name, _MAX_READ_BYTES)
        if text is None:
            raise MemoryNotFoundError(f"no such memory file: {AGENT_DIR}/{name}")
        return text

    def index_text(self) -> str:
        """Return what ``MEMORY.md`` should hold for the notes on disk now."""
        return render_index(self._scan(NOTES_DIR).notes, self.limits)

    # --- writing ----------------------------------------------------------------------

    def write(self, draft: NoteDraft, *, session: str, tainted: bool = False) -> WriteOutcome:
        """Create the note ``draft.id``, or replace it, and rebuild the index.

        With ``tainted`` the checked note is written to ``inbox/`` instead and
        neither ``notes/`` nor the index changes.

        Args:
            draft: The note content.
            session: Id of the writing session (provenance).
            tainted: Whether that session has read untrusted content.

        Raises:
            NoteValidationError: If the draft breaks the schema.
            UnreadableNoteError: If a file that is not a valid note stands where
                this note, or the one it supersedes, would be. It is not replaced.
            MemoryConflictError: If the note to replace was itself superseded, or
                ``supersedes`` names a missing or already superseded note, or
                would close a cycle.
            MemoryStoreError: If a file cannot be written.
        """
        checked = validate_draft(draft, self.limits)
        now = timestamp(self._clock)
        with self._lock:
            if tainted:
                note = _stamp(checked, session=session, created=now, updated=now)
                path = f"{INBOX_DIR}/{note.id}{_SUFFIX}"
                self._write(path, render_note(note))
                return WriteOutcome(note, f"{AGENT_DIR}/{path}", "quarantined")

            scan = self._scan(NOTES_DIR)
            notes = scan.by_id()
            for note_id in (checked.id, checked.supersedes):
                problem = scan.unreadable().get(note_id)
                if problem is not None:
                    raise UnreadableNoteError(
                        f"`{AGENT_DIR}/{NOTES_DIR}/{note_id}{_SUFFIX}` exists but is not a valid "
                        f"note ({problem}). It was left as it is: use a different id for your "
                        "note, and tell the user that the garden command lists such files"
                    )
            replaced = superseded_ids(scan.notes)
            existing = notes.get(checked.id)
            if checked.id in replaced:
                successor = replaced[checked.id]
                raise MemoryConflictError(
                    f"note `{checked.id}` was superseded"
                    + (f" by `{successor}`; change `{successor}` instead" if successor else "")
                )
            supersedes = checked.supersedes or (existing.supersedes if existing else "")
            target: Note | None = None
            if checked.supersedes:
                target = self._supersession_target(checked, notes, replaced)
            note = _stamp(
                checked,
                session=session,
                created=existing.created if existing is not None else now,
                updated=now,
                supersedes=supersedes,
            )
            path = f"{NOTES_DIR}/{note.id}{_SUFFIX}"
            self._write(path, render_note(note))
            if target is not None and target.status != "superseded":
                retired = _retire(target, note.id)
                self._write(f"{NOTES_DIR}/{target.id}{_SUFFIX}", render_note(retired))
                notes[target.id] = retired
            notes[note.id] = note
            self._write_index(tuple(notes[key] for key in sorted(notes)))
            return WriteOutcome(
                note,
                f"{AGENT_DIR}/{path}",
                "replaced" if existing is not None else "created",
                superseded=target.id if target is not None else "",
                was_known=existing is not None,
            )

    def approve(self, note_id: str) -> WriteOutcome:
        """Move a note from the inbox into ``notes/`` (the user approved it).

        The note goes through the same checks as any write; its provenance
        (``source``, ``session``) is kept.

        Raises:
            MemoryStoreError: If there is no such inbox note, or the write fails
                for one of the reasons of :meth:`write`.
        """
        path = self._inbox_path(note_id)
        text = self._read(path, _MAX_NOTE_FILE_BYTES)
        if text is None:
            raise MemoryNotFoundError(f"no note `{note_id}` in the inbox")
        note = parse_note(text, self.limits)
        outcome = self.write(note.draft(), session=note.session)
        self._remove(path)
        return outcome

    def reject(self, note_id: str) -> None:
        """Delete a note from the inbox (the user declined it).

        Raises:
            MemoryStoreError: If there is no such inbox note.
        """
        path = self._inbox_path(note_id)
        if self._read(path, _MAX_NOTE_FILE_BYTES) is None:
            raise MemoryNotFoundError(f"no note `{note_id}` in the inbox")
        self._remove(path)

    def rebuild_index(self) -> str:
        """Regenerate ``MEMORY.md`` from the notes and return its content."""
        with self._lock:
            return self._write_index(self._scan(NOTES_DIR).notes)

    def replace_files(self, edits: Sequence[tuple[str, str, str]]) -> None:
        """Apply approved clean-up edits: ``(name, expected current text, new text)``.

        Used to apply a ``garden`` proposal after the user accepted it. Nothing is
        written unless every file still holds its expected text and every new
        text is a valid note; then the files are replaced and the index rebuilt.

        Args:
            edits: Files in ``notes/``, named relative to ``.agent/``.

        Raises:
            MemoryConflictError: If a file changed since the proposal was made.
            NoteValidationError: If a new text is not a valid note.
            MemoryPathError: If a name is not a note file.
        """
        with self._lock:
            for name, before, after in edits:
                parts = name.split("/")
                if len(parts) != 2 or parts[0] != NOTES_DIR or not name.endswith(_SUFFIX):  # noqa: PLR2004
                    raise MemoryPathError(f"not a note file: {name!r}")
                if self._read(name, _MAX_NOTE_FILE_BYTES) != before:
                    raise MemoryConflictError(
                        f"{AGENT_DIR}/{name} changed since the clean-up was proposed; run it again"
                    )
                parse_note(after, self.limits)
            for name, _, after in edits:
                self._write(name, after)
            self._write_index(self._scan(NOTES_DIR).notes)

    # --- internals --------------------------------------------------------------------

    def _supersession_target(
        self, draft: NoteDraft, notes: dict[str, Note], replaced: dict[str, str]
    ) -> Note:
        target = notes.get(draft.supersedes)
        if target is None:
            raise MemoryConflictError(
                f"`supersedes` names `{draft.supersedes}`, but there is no such note"
            )
        successor = replaced.get(target.id)
        if successor is not None and successor != draft.id:
            raise MemoryConflictError(
                f"note `{target.id}` was already superseded"
                + (
                    f" by `{successor}`; supersede or change `{successor}` instead"
                    if successor
                    else ""
                )
            )
        seen = {draft.id}
        step: Note | None = target
        while step is not None:
            if step.id in seen:
                raise MemoryConflictError(
                    f"`{draft.id}` cannot supersede `{target.id}`: that note (directly or "
                    f"through others) supersedes `{draft.id}`"
                )
            seen.add(step.id)
            step = notes.get(step.supersedes) if step.supersedes else None
        return target

    def _inbox_path(self, note_id: str) -> str:
        if not is_note_id(note_id):
            raise MemoryPathError(f"not a note id: {note_id!r}")
        return f"{INBOX_DIR}/{note_id}{_SUFFIX}"

    def _scan(self, directory: str) -> NoteScan:
        try:
            folder = self.agent_dir.path(directory)
            names = sorted(entry.name for entry in folder.iterdir()) if folder.is_dir() else []
        except OSError as exc:
            raise MemoryStoreError(f"cannot list {AGENT_DIR}/{directory}: {exc}") from exc
        notes: list[Note] = []
        invalid: list[InvalidNote] = []
        for name in names:
            if name.startswith(".") or not name.endswith(_SUFFIX):
                continue  # temp files of atomic writes, and whatever else is not a note
            shown = f"{AGENT_DIR}/{directory}/{name}"
            try:
                text = self._read(f"{directory}/{name}", _MAX_NOTE_FILE_BYTES)
                if text is None:
                    continue
                note = parse_note(text, self.limits)
                if note.id != name[: -len(_SUFFIX)]:
                    raise NoteValidationError(
                        [f"the file's `id` is `{note.id}`, which is not its file name"]
                    )
            except MemoryStoreError as exc:
                invalid.append(InvalidNote(shown, str(exc)))
                continue
            notes.append(note)
        notes.sort(key=lambda note: note.id)
        return NoteScan(tuple(notes), tuple(invalid))

    def _read(self, name: str, max_bytes: int) -> str | None:
        """Return the text of ``.agent/<name>``; ``None`` if it does not exist."""
        target = self.agent_dir.path(name)
        try:
            if not target.is_file():
                return None
            if target.stat().st_size > max_bytes:
                raise MemoryStoreError(f"{AGENT_DIR}/{name} is too large to be a memory file")
            return target.read_bytes().decode("utf-8")
        except UnicodeDecodeError as exc:
            raise MemoryStoreError(f"{AGENT_DIR}/{name} is not UTF-8 text") from exc
        except OSError as exc:
            raise MemoryStoreError(f"cannot read {AGENT_DIR}/{name}: {exc}") from exc

    def _write(self, name: str, text: str) -> None:
        target = self.agent_dir.path(name)

        def act() -> None:
            if name == INDEX_FILE:
                # The sandbox may bind-mount MEMORY.md on its own (read-only); such a
                # mount follows the inode, so the file is rewritten in place.
                write_in_place_text(target, text)
            else:
                atomic_write_text(target, text)

        try:
            self.agent_dir.write(target, text.encode("utf-8"), act)
        except OSError as exc:
            raise MemoryStoreError(f"cannot write {AGENT_DIR}/{name}: {exc}") from exc

    def _remove(self, name: str) -> None:
        target = self.agent_dir.path(name)
        try:
            self.agent_dir.remove(target, lambda: target.unlink(missing_ok=True))
        except OSError as exc:
            raise MemoryStoreError(f"cannot remove {AGENT_DIR}/{name}: {exc}") from exc

    def _write_index(self, notes: Sequence[Note]) -> str:
        text = render_index(notes, self.limits)
        if self._read(INDEX_FILE, _MAX_READ_BYTES) != text:
            self._write(INDEX_FILE, text)
        return text


def _stamp(
    draft: NoteDraft, *, session: str, created: str, updated: str, supersedes: str | None = None
) -> Note:
    return Note(
        id=draft.id,
        type=draft.type,
        title=draft.title,
        tags=draft.tags,
        body=draft.body,
        source=draft.source,
        session=session,
        created=created,
        updated=updated,
        verified=draft.verified,
        supersedes=draft.supersedes if supersedes is None else supersedes,
    )


def _retire(note: Note, successor: str) -> Note:
    return Note(
        id=note.id,
        type=note.type,
        title=note.title,
        tags=note.tags,
        body=note.body,
        source=note.source,
        session=note.session,
        created=note.created,
        updated=note.updated,
        verified=note.verified,
        supersedes=note.supersedes,
        status="superseded",
        superseded_by=successor,
    )
