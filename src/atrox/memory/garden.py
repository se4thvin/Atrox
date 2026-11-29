"""``garden``: propose a clean-up of the notes as a diff. Nothing is applied here.

Memory is never rewritten in bulk by the model (``docs/DESIGN.md`` section 7). What
accumulates anyway (duplicates, old unverified notes, broken ``supersedes`` links)
is found by fixed rules and offered to the user as a unified diff. The user reads
it and, if they agree, the caller applies it with :func:`apply_report`, which
refuses if a file changed in the meantime.

Rules, applied in this order; a note changed by one rule is left alone by the
later ones, so the edits of a report never overlap:

1. **superseded** — an active note that another note supersedes still says
   ``status: active`` (a crash between the two writes, or a hand edit): mark it
   superseded.
2. **dangling** — ``supersedes`` names a note that does not exist: clear the field.
3. **duplicate** — active notes of the same type with the same title, or any
   active notes with the same body (ignoring case and spacing): keep the most
   recently updated one, give it the others' tags (up to the tag limit), mark the
   others superseded by it.
4. **stale** — an active note that is unverified, did not come from the user and
   was not updated for ``stale_after_days``: mark it ``stale`` (out of the index,
   still searchable; writing it again makes it active).

Reported without an edit, because they need a person's judgement:

* **conflict** — two notes claim to supersede the same note.
* **invalid** — a file in ``notes/`` that is not a valid note.

The report depends only on the files and on ``now``: the same input gives the
same diff, byte for byte.
"""

import difflib
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from typing import Final, Literal

from atrox.memory.index import superseded_ids
from atrox.memory.layout import AGENT_DIR, NOTES_DIR, MemoryLimits
from atrox.memory.notes import TIMESTAMP_FORMAT, Note, render_note
from atrox.memory.store import MemoryStore

__all__ = ["FileEdit", "GardenKind", "GardenReport", "Proposal", "apply_report", "garden"]

GardenKind = Literal["superseded", "dangling", "duplicate", "stale", "conflict", "invalid"]

_SUMMARY_TITLE: Final[str] = "Memory clean-up proposal"


@dataclass(frozen=True, slots=True)
class FileEdit:
    """One proposed change of one note file.

    Attributes:
        path: The file, relative to the workspace root (POSIX).
        before: Its content when the proposal was made.
        after: The proposed content.
    """

    path: str
    before: str
    after: str


@dataclass(frozen=True, slots=True)
class Proposal:
    """One finding, with the edits that would resolve it (none if a person must decide).

    Attributes:
        kind: Which rule found it.
        notes: Ids of the notes concerned (or the path, for an invalid file).
        reason: One sentence for the user.
        edits: The proposed file changes.
    """

    kind: GardenKind
    notes: tuple[str, ...]
    reason: str
    edits: tuple[FileEdit, ...] = ()


@dataclass(frozen=True, slots=True)
class GardenReport:
    """The result of :func:`garden`.

    Attributes:
        proposals: The findings, in rule order, then by note id.
    """

    proposals: tuple[Proposal, ...]

    @property
    def edits(self) -> tuple[FileEdit, ...]:
        """Every proposed edit, sorted by path. No two edits touch the same file."""
        found = [edit for proposal in self.proposals for edit in proposal.edits]
        return tuple(sorted(found, key=lambda edit: edit.path))

    def diff(self) -> str:
        """Return the proposed changes as one unified diff (empty if there are none)."""
        chunks: list[str] = []
        for edit in self.edits:
            chunks += difflib.unified_diff(
                edit.before.splitlines(keepends=True),
                edit.after.splitlines(keepends=True),
                fromfile=f"a/{edit.path}",
                tofile=f"b/{edit.path}",
            )
        return "".join(chunks)

    def summary(self) -> str:
        """Return the findings as a short list, one line each."""
        if not self.proposals:
            return f"{_SUMMARY_TITLE}: nothing to clean up."
        lines = [f"{_SUMMARY_TITLE} ({len(self.proposals)} findings, {len(self.edits)} files):"]
        lines += [f"- {proposal.kind}: {proposal.reason}" for proposal in self.proposals]
        return "\n".join(lines)


def _path(note_id: str) -> str:
    return f"{AGENT_DIR}/{NOTES_DIR}/{note_id}.md"


def _key(text: str) -> str:
    return " ".join(text.casefold().split())


def _age_days(note: Note, now: datetime) -> int:
    updated = datetime.strptime(note.updated, TIMESTAMP_FORMAT).replace(tzinfo=UTC)
    return (now.astimezone(UTC) - updated) // timedelta(days=1)


def _duplicate_groups(notes: Sequence[Note]) -> list[list[Note]]:
    """Group active notes that say the same thing; every note is in at most one group."""
    groups: dict[str, list[Note]] = {}
    for note in notes:
        groups.setdefault(f"body:{_key(note.body)}", []).append(note)
    placed = {note.id for members in groups.values() if len(members) > 1 for note in members}
    for note in notes:
        if note.id not in placed:
            groups.setdefault(f"title:{note.type}:{_key(note.title)}", []).append(note)
    found = [members for members in groups.values() if len(members) > 1]
    return sorted(found, key=lambda members: min(note.id for note in members))


def garden(store: MemoryStore, now: datetime) -> GardenReport:  # noqa: PLR0912 - one block per rule
    """Inspect the notes of ``store`` and propose a clean-up. Changes nothing.

    Args:
        store: The memory store to inspect.
        now: The current time (decides which notes are stale).

    Raises:
        MemoryStoreError: If the notes cannot be read.
    """
    limits: MemoryLimits = store.limits
    scan = store.scan()
    notes = {note.id: note for note in scan.notes}
    replaced = superseded_ids(scan.notes)
    proposals: list[Proposal] = []
    changed: set[str] = set()

    def _edit(before: Note, after: Note) -> FileEdit:
        # The file's real text, not a re-rendering: the diff must apply to what is there.
        current = store.read_text(f"{NOTES_DIR}/{before.id}.md")
        return FileEdit(_path(before.id), current, render_note(after))

    # 1. Superseded by another note, but still marked active or stale.
    for note in scan.notes:
        successor = replaced.get(note.id)
        if successor and note.status != "superseded" and successor in notes:
            after = replace(note, status="superseded", superseded_by=successor)
            proposals.append(
                Proposal(
                    "superseded",
                    (note.id, successor),
                    f"[{note.id}] is superseded by [{successor}] but not marked so",
                    (_edit(note, after),),
                )
            )
            changed.add(note.id)

    # 2. `supersedes` points at nothing.
    for note in scan.notes:
        if note.supersedes and note.supersedes not in notes and note.id not in changed:
            proposals.append(
                Proposal(
                    "dangling",
                    (note.id,),
                    f"[{note.id}] supersedes [{note.supersedes}], which does not exist",
                    (_edit(note, replace(note, supersedes="")),),
                )
            )
            changed.add(note.id)

    # Needs a person: two notes supersede the same one.
    claims: dict[str, list[str]] = {}
    for note in scan.notes:
        if note.supersedes and note.status != "superseded":
            claims.setdefault(note.supersedes, []).append(note.id)
    for target in sorted(claims):
        if len(claims[target]) > 1:
            rivals = ", ".join(f"[{note_id}]" for note_id in claims[target])
            proposals.append(
                Proposal(
                    "conflict",
                    (target, *claims[target]),
                    f"{rivals} all supersede [{target}]; decide which one holds and "
                    "supersede the others with it",
                )
            )

    # 3. Duplicates among the notes that are active and untouched so far.
    active = [
        note
        for note in scan.notes
        if note.status == "active" and note.id not in replaced and note.id not in changed
    ]
    for members in _duplicate_groups(active):
        ordered = sorted(members, key=lambda note: note.id)
        ordered.sort(key=lambda note: note.updated, reverse=True)
        keeper, losers = ordered[0], ordered[1:]
        extra = sorted({tag for note in losers for tag in note.tags} - set(keeper.tags))
        tags = tuple(sorted((*keeper.tags, *extra[: max(limits.max_tags - len(keeper.tags), 0)])))
        edits = [
            _edit(note, replace(note, status="superseded", superseded_by=keeper.id))
            for note in losers
        ]
        if tags != keeper.tags:
            edits.append(_edit(keeper, replace(keeper, tags=tags)))
        listed = ", ".join(f"[{note.id}]" for note in losers)
        proposals.append(
            Proposal(
                "duplicate",
                tuple(note.id for note in ordered),
                f"{listed} say the same as [{keeper.id}] (the newest); keep that one",
                tuple(edits),
            )
        )
        changed.update(note.id for note in ordered)

    # 4. Old, unverified, not from the user.
    for note in active:
        if note.id in changed or note.verified or note.source == "user":
            continue
        age = _age_days(note, now)
        if age >= limits.stale_after_days:
            proposals.append(
                Proposal(
                    "stale",
                    (note.id,),
                    f"[{note.id}] is unverified and was not updated for {age} days",
                    (_edit(note, replace(note, status="stale")),),
                )
            )
            changed.add(note.id)

    proposals += [
        Proposal("invalid", (item.path,), f"{item.path} is not a valid note: {item.problem}")
        for item in scan.invalid
    ]
    return GardenReport(tuple(proposals))


def apply_report(store: MemoryStore, report: GardenReport) -> int:
    """Apply the edits of ``report`` after the user approved them, and rebuild the index.

    All or nothing: if any file changed since the report was made, nothing is
    written.

    Returns:
        The number of files changed.

    Raises:
        MemoryConflictError: If a file no longer holds the content the report saw.
        MemoryStoreError: If a file cannot be written.
    """
    prefix = f"{AGENT_DIR}/"
    edits = [(edit.path.removeprefix(prefix), edit.before, edit.after) for edit in report.edits]
    store.replace_files(edits)
    return len(edits)
