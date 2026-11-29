"""The prompt's input history: Up and Down walk through what was sent before."""

from collections.abc import Iterable
from typing import Final

__all__ = ["MAX_HISTORY", "InputHistory"]

MAX_HISTORY: Final[int] = 500


class InputHistory:
    """Earlier inputs, oldest first, and a position while the user walks through them.

    The text that was being typed when the walk started is kept as a draft and
    comes back when the user walks past the newest entry.
    """

    def __init__(self, entries: Iterable[str] = (), *, limit: int = MAX_HISTORY) -> None:
        """Create a history holding ``entries`` (oldest first)."""
        self._limit: Final[int] = limit
        self._entries: list[str] = []
        self._position: int | None = None
        self._draft = ""
        for entry in entries:
            self.add(entry)

    @property
    def entries(self) -> tuple[str, ...]:
        """Everything remembered, oldest first."""
        return tuple(self._entries)

    def add(self, text: str) -> None:
        """Remember ``text`` as the newest entry and end any walk.

        Empty text and a repeat of the newest entry are not added.
        """
        self._position = None
        self._draft = ""
        if not text.strip() or (self._entries and self._entries[-1] == text):
            return
        self._entries.append(text)
        del self._entries[: -self._limit]

    def previous(self, current: str) -> str | None:
        """Step to the older entry; ``None`` if there is none.

        Args:
            current: What the prompt holds now; kept as the draft on the first step.
        """
        if not self._entries:
            return None
        if self._position is None:
            self._draft = current
            self._position = len(self._entries) - 1
        elif self._position > 0:
            self._position -= 1
        else:
            return None
        return self._entries[self._position]

    def following(self) -> str | None:
        """Step to the newer entry, or back to the draft; ``None`` outside a walk."""
        if self._position is None:
            return None
        if self._position < len(self._entries) - 1:
            self._position += 1
            return self._entries[self._position]
        self._position = None
        return self._draft
