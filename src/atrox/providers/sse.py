r"""A minimal Server-Sent Events decoder.

:class:`LineSplitter` cuts the response bytes into lines, on the three line endings
the SSE format defines (``\n``, ``\r\n``, ``\r``) and on nothing else. This
matters: ``str.splitlines`` (and with it ``httpx``'s ``aiter_lines``) also splits
on U+2028, U+2029 and U+0085, which JSON allows unescaped inside strings, so a
chunk whose text holds one of them would be cut in two.

:class:`SseDecoder` is fed one line at a time and returns an event when a blank
line completes one. Only the ``event`` and ``data`` fields are kept; comments
(lines starting with ``:``; servers send them as keep-alives) and other fields are
ignored. One decoder serves one response.
"""

import re
from dataclasses import dataclass
from typing import Final

__all__ = ["LineSplitter", "SseDecoder", "SseEvent"]

_LINE_END: Final[re.Pattern[bytes]] = re.compile(rb"\r\n|\n|\r")
_BOM: Final[str] = "\ufeff"


class LineSplitter:
    """Splits a byte stream into text lines, on SSE line endings only.

    Lines are decoded as UTF-8 (invalid bytes become U+FFFD) after splitting, so a
    character cut across two network chunks is put back together. A byte-order
    mark at the start of the stream is dropped.
    """

    def __init__(self) -> None:
        """Create a splitter with nothing buffered."""
        self._buffer = b""
        self._lines_out = 0

    def feed(self, data: bytes) -> list[str]:
        """Take the next bytes; return the lines they complete, without endings."""
        buffer = self._buffer + data
        lines: list[str] = []
        start = 0
        for match in _LINE_END.finditer(buffer):
            if match.group() == b"\r" and match.end() == len(buffer):
                break  # may be the first half of \r\n: wait for the next bytes
            lines.append(self._decode(buffer[start : match.start()]))
            start = match.end()
        self._buffer = buffer[start:]
        return lines

    def flush(self) -> list[str]:
        """Return the unterminated last line, if any (end of the stream)."""
        rest, self._buffer = self._buffer.removesuffix(b"\r"), b""
        return [self._decode(rest)] if rest else []

    def _decode(self, raw: bytes) -> str:
        line = raw.decode("utf-8", errors="replace")
        if self._lines_out == 0:
            line = line.removeprefix(_BOM)
        self._lines_out += 1
        return line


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
