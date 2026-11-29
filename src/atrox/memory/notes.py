"""Notes: one fact per file, with a fixed frontmatter schema.

A note file is a frontmatter block followed by a short markdown body::

    ---
    id: dec-db-sqlite
    type: project
    title: The cache uses SQLite, not Postgres
    tags: [cache, db]
    source: agent
    session: ses_01JDK...
    created: 2026-11-28T12:00:00Z
    updated: 2026-11-28T12:00:00Z
    verified: ran the cache tests
    supersedes: dec-db-postgres
    status: active
    superseded_by:
    ---
    The cache layer opens `cache.db` with sqlite3; the Postgres code path was removed.

The frontmatter is not YAML: it is exactly these keys, in this order, one
``key: value`` per line, written and read by this module only. A file with a
missing, unknown or repeated key, or a value that breaks a rule, is not a note;
the store lists it as invalid and never loads it into the index.

The model supplies a :class:`NoteDraft` (id, type, title, tags, body and a few
optional fields). The harness stamps ``session``, ``created``, ``updated`` and
``status``. Size and shape rules are checked in :func:`validate_draft`.
"""

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Final

from atrox.memory.errors import NoteValidationError
from atrox.memory.layout import MemoryLimits

__all__ = [
    "NOTE_SOURCES",
    "NOTE_STATUSES",
    "NOTE_TYPES",
    "TIMESTAMP_FORMAT",
    "Note",
    "NoteDraft",
    "find_secret",
    "is_note_id",
    "one_line",
    "parse_note",
    "render_note",
    "validate_draft",
]

NOTE_TYPES: Final[tuple[str, ...]] = ("user", "feedback", "project", "reference")
"""What a note is about: the user's preferences, a correction the user gave, a fact
about this project, or a pointer to something outside it. Also the order of the index."""
NOTE_SOURCES: Final[tuple[str, ...]] = ("user", "agent", "tool", "web")
"""Where the fact came from (provenance)."""
NOTE_STATUSES: Final[tuple[str, ...]] = ("active", "stale", "superseded")
"""``active`` notes are in the index. ``stale`` and ``superseded`` notes stay on disk
and can be searched, but are not loaded."""
TIMESTAMP_FORMAT: Final[str] = "%Y-%m-%dT%H:%M:%SZ"
"""Format of ``created`` and ``updated`` (UTC, whole seconds)."""

_FENCE: Final[str] = "---"
_KEYS: Final[tuple[str, ...]] = (
    "id",
    "type",
    "title",
    "tags",
    "source",
    "session",
    "created",
    "updated",
    "verified",
    "supersedes",
    "status",
    "superseded_by",
)
_ID: Final[re.Pattern[str]] = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_ID_MAX_CHARS: Final[int] = 48
_TAG: Final[re.Pattern[str]] = re.compile(r"[a-z0-9][a-z0-9_.-]*")
_SESSION: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9_.-]{0,80}")
_RESERVED: Final[frozenset[str]] = frozenset(
    {"con", "prn", "aux", "nul"}
    | {f"com{digit}" for digit in range(1, 10)}
    | {f"lpt{digit}" for digit in range(1, 10)}
)
_HEADING: Final[re.Pattern[str]] = re.compile(r"^#{1,6}\s")
# Characters that have no place in a memory file: C0 controls other than tab and
# newline, DEL, and the Unicode line/paragraph separators and bidi overrides that
# can hide text from a person reviewing a note.
_BAD_CHARS: Final[re.Pattern[str]] = re.compile(
    "[\x00-\x08\x0b-\x1f\x7f\u0085\u2028\u2029\u202a-\u202e\u2066-\u2069]"
)
_SECRETS: Final[tuple[tuple[str, re.Pattern[str]], ...]] = (
    ("a private key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("an AWS access key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("a GitHub token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_\w{30,})")),
    ("an API key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}")),
    ("a Slack token", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}")),
    (
        "a password or token assignment",
        re.compile(
            r"(?i)\b(?:password|passwd|secret|api[_-]?key|token)\b\s*[:=]\s*['\"]?"
            # The value has to look like a secret: long, with letters and digits.
            r"(?=[^\s'\"]*[0-9])(?=[^\s'\"]*[A-Za-z])[^\s'\"]{12,}"
        ),
    ),
)


@dataclass(frozen=True, slots=True)
class NoteDraft:
    """What a writer supplies for one note.

    Attributes:
        id: Slug naming the note (``dec-db-sqlite``); also its file name.
        type: One of :data:`NOTE_TYPES`.
        title: The fact in one line; this is what the index shows.
        tags: One to five lowercase keywords, for search.
        body: The fact itself, a few lines of markdown.
        source: One of :data:`NOTE_SOURCES`.
        verified: How the fact was checked; empty if it was not.
        supersedes: Id of the note this one replaces; empty for none.
    """

    id: str
    type: str
    title: str
    tags: tuple[str, ...]
    body: str
    source: str = "agent"
    verified: str = ""
    supersedes: str = ""


@dataclass(frozen=True, slots=True)
class Note:
    """One note as stored on disk.

    Attributes:
        id: Slug naming the note; the file is ``notes/<id>.md``.
        type: One of :data:`NOTE_TYPES`.
        title: The fact in one line.
        tags: Sorted lowercase keywords.
        body: The markdown body.
        source: One of :data:`NOTE_SOURCES`.
        session: Id of the session that last wrote the note.
        created: When the note was first written (:data:`TIMESTAMP_FORMAT`).
        updated: When it was last written.
        verified: How the fact was checked; empty if it was not.
        supersedes: Id of the note this one replaced; empty for none.
        status: One of :data:`NOTE_STATUSES`.
        superseded_by: Id of the note that replaced this one; empty for none.
    """

    id: str
    type: str
    title: str
    tags: tuple[str, ...]
    body: str
    source: str
    session: str
    created: str
    updated: str
    verified: str = ""
    supersedes: str = ""
    status: str = "active"
    superseded_by: str = ""

    def draft(self) -> NoteDraft:
        """Return the writer-supplied part of the note."""
        return NoteDraft(
            id=self.id,
            type=self.type,
            title=self.title,
            tags=self.tags,
            body=self.body,
            source=self.source,
            verified=self.verified,
            supersedes=self.supersedes,
        )


def is_note_id(value: str) -> bool:
    """Say whether ``value`` is a usable note id (a short lowercase slug)."""
    return (
        len(value) <= _ID_MAX_CHARS and _ID.fullmatch(value) is not None and value not in _RESERVED
    )


def one_line(text: str) -> str:
    """Return ``text`` as one line: whitespace runs collapsed, bad characters removed."""
    return " ".join(_BAD_CHARS.sub(" ", text).split())


def find_secret(text: str) -> str | None:
    """Return what kind of secret ``text`` seems to hold, or ``None``."""
    for name, pattern in _SECRETS:
        if pattern.search(text):
            return name
    return None


def _clean_body(body: str) -> str:
    lines = [line.rstrip() for line in body.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    return "\n".join(lines).strip("\n")


def validate_draft(draft: NoteDraft, limits: MemoryLimits) -> NoteDraft:  # noqa: PLR0912 - one branch per rule
    """Check ``draft`` against the schema and return it normalised.

    Normalising is harmless tidying only: the title becomes one line, tags are
    lowercased, de-duplicated and sorted, line endings and trailing whitespace of
    the body are cleaned. Nothing is cut to fit: an oversize note is refused, so
    the writer decides what to drop.

    Raises:
        NoteValidationError: With every rule the draft breaks.
    """
    problems: list[str] = []
    if not is_note_id(draft.id):
        problems.append(
            "`id` must be a short lowercase slug of letters, digits and single hyphens "
            f"(at most {_ID_MAX_CHARS} characters), e.g. `dec-db-sqlite`"
        )
    if draft.type not in NOTE_TYPES:
        problems.append(f"`type` must be one of {', '.join(NOTE_TYPES)}")
    if draft.source not in NOTE_SOURCES:
        problems.append(f"`source` must be one of {', '.join(NOTE_SOURCES)}")

    title = one_line(draft.title)
    if not title:
        problems.append("`title` must not be empty")
    elif len(title) > limits.title_max_chars:
        problems.append(
            f"`title` is too long ({len(title)} characters, limit {limits.title_max_chars})"
        )

    tags = tuple(sorted({tag.strip().lower() for tag in draft.tags if tag.strip()}))
    if not tags:
        problems.append("`tags` needs at least one keyword")
    elif len(tags) > limits.max_tags:
        problems.append(f"too many tags ({len(tags)}, limit {limits.max_tags})")
    for tag in tags:
        if _TAG.fullmatch(tag) is None or len(tag) > limits.tag_max_chars:
            problems.append(
                f"tag `{one_line(tag)[:40]}` must be one lowercase word of letters, digits, "
                f"`-`, `_` or `.` (at most {limits.tag_max_chars} characters)"
            )

    body = _clean_body(draft.body)
    body_lines = body.split("\n")
    if not body.strip():
        problems.append("`body` must not be empty")
    if len(body) > limits.note_max_chars:
        problems.append(
            f"`body` is too long ({len(body)} characters, limit {limits.note_max_chars}): "
            "a note holds one fact; keep the fact and drop the story"
        )
    if len(body_lines) > limits.note_max_lines:
        problems.append(
            f"`body` has too many lines ({len(body_lines)}, limit {limits.note_max_lines})"
        )
    if _BAD_CHARS.search(body):
        problems.append("`body` contains control characters")
    if any(line.strip() == _FENCE for line in body_lines):
        problems.append("`body` must not contain a `---` line: one call writes one note")
    if sum(1 for line in body_lines if _HEADING.match(line)) > 1:
        problems.append(
            "`body` has several headings: a note holds one fact; write each fact as its own note"
        )

    verified = one_line(draft.verified)
    if len(verified) > limits.field_max_chars:
        problems.append(
            f"`verified` is too long ({len(verified)} characters, limit {limits.field_max_chars})"
        )
    if draft.supersedes and not is_note_id(draft.supersedes):
        problems.append("`supersedes` must be the id of an existing note")
    if draft.supersedes and draft.supersedes == draft.id:
        problems.append("a note cannot supersede itself; to change it, write it again")

    secret = find_secret(f"{title}\n{body}\n{verified}")
    if secret is not None:
        problems.append(f"the note seems to contain {secret}; secrets are never stored in memory")

    if problems:
        raise NoteValidationError(problems)
    return NoteDraft(
        id=draft.id,
        type=draft.type,
        title=title,
        tags=tags,
        body=body,
        source=draft.source,
        verified=verified,
        supersedes=draft.supersedes,
    )


def render_note(note: Note) -> str:
    """Return the file content of ``note``. The same note always gives the same text."""
    values = {
        "id": note.id,
        "type": note.type,
        "title": note.title,
        "tags": "[" + ", ".join(note.tags) + "]",
        "source": note.source,
        "session": note.session,
        "created": note.created,
        "updated": note.updated,
        "verified": note.verified,
        "supersedes": note.supersedes,
        "status": note.status,
        "superseded_by": note.superseded_by,
    }
    head = [f"{key}: {values[key]}" if values[key] else f"{key}:" for key in _KEYS]
    return "\n".join([_FENCE, *head, _FENCE, note.body]) + "\n"


def _is_timestamp(value: str) -> bool:
    try:
        datetime.strptime(value, TIMESTAMP_FORMAT)
    except ValueError:
        return False
    return True


def _frontmatter(text: str) -> tuple[dict[str, str], str]:
    lines = text.replace("\r\n", "\n").split("\n")
    if not lines or lines[0] != _FENCE:
        raise NoteValidationError(["the file does not start with a `---` frontmatter block"])
    try:
        end = lines.index(_FENCE, 1)
    except ValueError:
        raise NoteValidationError(["the frontmatter block is not closed"]) from None
    fields: dict[str, str] = {}
    for line in lines[1:end]:
        key, separator, value = line.partition(":")
        if not separator or key not in _KEYS:
            raise NoteValidationError([f"unknown frontmatter line: {one_line(line)[:60]!r}"])
        if key in fields:
            raise NoteValidationError([f"frontmatter key `{key}` appears twice"])
        fields[key] = value.strip()
    missing = [key for key in _KEYS if key not in fields]
    if missing:
        raise NoteValidationError([f"frontmatter keys missing: {', '.join(missing)}"])
    return fields, "\n".join(lines[end + 1 :])


def parse_note(text: str, limits: MemoryLimits) -> Note:
    """Read a note file. Everything :func:`validate_draft` checks is checked again.

    A file on disk is not trusted more than a draft: it may have been edited by
    hand, by the model through a shell, or by something else in the workspace.

    Raises:
        NoteValidationError: If the text is not a valid note.
    """
    fields, body = _frontmatter(text)
    raw_tags = fields["tags"]
    if not (raw_tags.startswith("[") and raw_tags.endswith("]")):
        raise NoteValidationError(["`tags` must be written as `[a, b]`"])
    draft = validate_draft(
        NoteDraft(
            id=fields["id"],
            type=fields["type"],
            title=fields["title"],
            tags=tuple(tag.strip() for tag in raw_tags[1:-1].split(",") if tag.strip()),
            body=body,
            source=fields["source"],
            verified=fields["verified"],
            supersedes=fields["supersedes"],
        ),
        limits,
    )
    problems: list[str] = []
    if fields["status"] not in NOTE_STATUSES:
        problems.append(f"`status` must be one of {', '.join(NOTE_STATUSES)}")
    for key in ("created", "updated"):
        if not _is_timestamp(fields[key]):
            problems.append(f"`{key}` is not a timestamp like 2026-11-28T12:00:00Z")
    if _SESSION.fullmatch(fields["session"]) is None:
        problems.append("`session` is not a session id")
    if fields["superseded_by"] and not is_note_id(fields["superseded_by"]):
        problems.append("`superseded_by` is not a note id")
    if problems:
        raise NoteValidationError(problems)
    return Note(
        id=draft.id,
        type=draft.type,
        title=draft.title,
        tags=draft.tags,
        body=draft.body,
        source=draft.source,
        session=fields["session"],
        created=fields["created"],
        updated=fields["updated"],
        verified=draft.verified,
        supersedes=draft.supersedes,
        status=fields["status"],
        superseded_by=fields["superseded_by"],
    )
