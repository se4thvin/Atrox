"""A minimal Server-Sent Events decoder.

Fed one line at a time (without the line ending), it returns an event when a blank
line completes one. Only the ``event`` and ``data`` fields are kept; comments
(lines starting with ``:``; servers send them as keep-alives) and other fields are
ignored. One decoder serves one response.
"""

from dataclasses import dataclass

__all__ = ["SseDecoder", "SseEvent"]


@dataclass(frozen=True, slots=True)
class SseEvent:
    """One server-sent event.

    Attributes:
        event: The event name; ``"message"`` when the server gave none.
        data: The data lines joined with newlines.
    """

    event: str
    data: str


class SseDecoder:
    """Incremental decoder for one event stream."""

    def __init__(self) -> None:
        """Create a decoder with no pending event."""
        self._event = ""
        self._data: list[str] = []

    def feed(self, line: str) -> SseEvent | None:
        """Take the next line; return the event it completes, if any."""
        if line == "":
            return self.flush()
        if line.startswith(":"):
            return None
        name, _, value = line.partition(":")
        value = value.removeprefix(" ")
        if name == "data":
            self._data.append(value)
        elif name == "event":
            self._event = value
        return None

    def flush(self) -> SseEvent | None:
        """Return the pending event (at a blank line or at the end of the stream)."""
        if not self._data:
            self._event = ""
            return None
        event = SseEvent(self._event or "message", "\n".join(self._data))
        self._event = ""
        self._data = []
        return event
