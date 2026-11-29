"""Exceptions of the memory layer."""

from collections.abc import Sequence

from atrox.core.errors import AtroxError

__all__ = [
    "MemoryConflictError",
    "MemoryNotFoundError",
    "MemoryPathError",
    "MemoryStoreError",
    "NoteValidationError",
    "UnreadableNoteError",
]


class MemoryStoreError(AtroxError):
    """A memory file could not be read, written or used."""


class MemoryPathError(MemoryStoreError):
    """A path is not a plain file inside ``.agent/`` (it escapes, or runs through a link)."""


class MemoryNotFoundError(MemoryStoreError):
    """There is no such note or memory file."""


class MemoryConflictError(MemoryStoreError):
    """A write contradicts the notes on disk (superseded target, cycle, changed file)."""


class UnreadableNoteError(MemoryConflictError):
    """A file stands where a note would be written, and it is not a valid note.

    The file is never overwritten: what cannot be parsed cannot be judged, and a
    schema or limit change must not turn every existing note into something a
    session may silently replace.
    """


class NoteValidationError(MemoryStoreError):
    """A note does not fit the schema.

    Attributes:
        problems: Every rule the note breaks, as short sentences for the model.
    """

    def __init__(self, problems: Sequence[str]) -> None:
        """Build the error from the list of ``problems``."""
        super().__init__("; ".join(problems))
        self.problems: tuple[str, ...] = tuple(problems)
