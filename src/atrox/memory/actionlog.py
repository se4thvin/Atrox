"""The action log: what the agent did, one line per action, written by the harness.

``.agent/log/YYYY-MM-DD.md`` (UTC date) is append-only and is never written by the
model and never loaded whole: it is searched (``memory_search``) or paged
(``memory_read``). The harness adds a line after every tool call, whatever the
model does, so the record does not depend on the model's cooperation::

    # Action log 2026-11-28

    Written by the harness, one line per action. Search it; do not load it whole.

    ## session ses_01JDK4...
    - 12:00:05 bash command="pytest -q" -> error (exit 1)
    - 12:00:41 edit path="src/cache.py" new_text=<240 chars> old_text=<212 chars> -> ok
      [files: src/cache.py]      (on the same line in the file)

Lines are built from the call's arguments by fixed rules (:func:`summarize_args`):
short values are shown, long text is replaced by its length, nothing spans a line,
and anything that looks like a secret is replaced by ``[redacted]``.

Appends are a single ``write`` of one complete line. A crash can at worst leave a
torn last line, which the next writer cuts off (``truncate_torn_line``) before it
appends.
"""

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

from atrox.core.clock import Clock
from atrox.core.fsutil import truncate_torn_line
from atrox.memory.errors import MemoryStoreError
from atrox.memory.layout import AGENT_DIR, LOG_DIR, AgentDir, MemoryLimits
from atrox.memory.notes import find_secret, one_line

__all__ = ["Action", "ActionLog", "summarize_args"]

# Shown first, in this order; the other arguments follow sorted by name.
_LEADING_KEYS: Final[tuple[str, ...]] = ("command", "path", "pattern", "query", "id", "name")
# Arguments that carry file content or other long text: only their length is logged.
_BULK_KEYS: Final[frozenset[str]] = frozenset(
    {"content", "old_text", "new_text", "body", "text", "todos", "stdin", "data"}
)
_VALUE_CHARS: Final[int] = 80
_ELLIPSIS: Final[str] = "…"
_REDACTED: Final[str] = "[redacted]"
# O_BINARY exists only on Windows, where it stops newline translation.
_APPEND_FLAGS: Final[int] = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_BINARY", 0)


def _clip(text: str, max_chars: int) -> str:
    return text if len(text) <= max_chars else text[: max(max_chars - 1, 0)] + _ELLIPSIS


def _value(key: str, value: object) -> str:  # noqa: PLR0911 - one return per value kind
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float) or value is None:
        return json.dumps(value)
    if isinstance(value, str):
        if key in _BULK_KEYS:
            return f"<{len(value)} chars>"
        if find_secret(f"{key}={value}") is not None or find_secret(value) is not None:
            return _REDACTED
        return json.dumps(_clip(one_line(value), _VALUE_CHARS), ensure_ascii=False)
    if isinstance(value, Mapping):
        return f"<{len(value)} keys>"
    if isinstance(value, Sequence):
        return f"<{len(value)} items>"
    return f"<{type(value).__name__}>"


def summarize_args(args: Mapping[str, Any], max_chars: int) -> str:
    """Return the arguments of a call as one short line: ``key=value key=value``.

    The same arguments always give the same text. Strings are shown JSON-quoted and
    cut at 80 characters; content-carrying arguments (``content``, ``new_text`` ...)
    and containers are shown as their size; secrets are redacted.
    """
    keys = [key for key in _LEADING_KEYS if key in args]
    keys += sorted(key for key in args if key not in _LEADING_KEYS)
    text = " ".join(f"{one_line(str(key))}={_value(str(key), args[key])}" for key in keys)
    return _clip(text, max_chars)


@dataclass(frozen=True, slots=True)
class Action:
    """One recorded tool call.

    Attributes:
        day: The UTC date it finished on, ``YYYY-MM-DD`` (names the log file).
        time: When it finished, ``HH:MM:SS`` (UTC).
        tool: The tool's name.
        args: The argument summary.
        is_error: Whether the call failed.
        detail: Short qualifier of the outcome (``exit 1``, an error kind); may be empty.
        files: Workspace paths the call touched.
    """

    day: str
    time: str
    tool: str
    args: str
    is_error: bool
    detail: str = ""
    files: tuple[str, ...] = ()

    @property
    def outcome(self) -> str:
        """``ok`` or ``error``, with the detail in brackets."""
        status = "error" if self.is_error else "ok"
        return f"{status} ({self.detail})" if self.detail else status

    def brief(self) -> str:
        """Return the action without time and files: ``bash command="..." -> ok``."""
        call = f"{self.tool} {self.args}".rstrip()
        return f"{call} -> {self.outcome}"

    def line(self) -> str:
        """Return the log line (without the newline)."""
        files = f" [files: {', '.join(self.files)}]" if self.files else ""
        return f"- {self.time} {self.brief()}{files}"


class ActionLog:
    """Appends the actions of one session to the daily log files."""

    def __init__(
        self, agent_dir: AgentDir, *, clock: Clock, session_id: str, limits: MemoryLimits
    ) -> None:
        """Create the writer; no file is touched until the first action."""
        self._dir: Final[AgentDir] = agent_dir
        self._clock: Final[Clock] = clock
        self._session: Final[str] = one_line(session_id)
        self._limits: Final[MemoryLimits] = limits
        # Days whose file already has this session's heading (written by this object).
        self._announced: Final[set[str]] = set()

    def build(
        self,
        tool: str,
        args: Mapping[str, Any],
        *,
        is_error: bool,
        metadata: Mapping[str, Any] | None = None,
        files: Sequence[str] = (),
    ) -> Action:
        """Describe one finished tool call, stamped with the current time.

        Args:
            tool: Name of the tool that ran.
            args: The call's arguments.
            is_error: Whether the call failed.
            metadata: The result's metadata; ``exit_code`` and ``error_kind`` are
                used for the outcome detail.
            files: Workspace paths the call touched.
        """
        now = self._clock.now()
        limits = self._limits
        shown = [_clip(one_line(path), _VALUE_CHARS) for path in files[: limits.log_files]]
        if len(files) > limits.log_files:
            shown.append(f"+{len(files) - limits.log_files} more")
        return Action(
            day=now.strftime("%Y-%m-%d"),
            time=now.strftime("%H:%M:%S"),
            tool=one_line(tool)[:64],
            args=summarize_args(args, limits.log_args_chars),
            is_error=is_error,
            detail=_detail(metadata or {}, is_error),
            files=tuple(shown),
        )

    def write(self, action: Action) -> None:
        """Append ``action`` to the log of its day.

        Raises:
            MemoryStoreError: If the line cannot be written.
        """
        self._append(action.day, action.line())

    def note(self, text: str) -> None:
        """Append a harness remark (not a tool call) to today's log, as one line.

        Raises:
            MemoryStoreError: If the line cannot be written.
        """
        now = self._clock.now()
        self._append(now.strftime("%Y-%m-%d"), f"- {now.strftime('%H:%M:%S')} {one_line(text)}")

    def _append(self, day: str, line: str) -> None:
        name = f"{LOG_DIR}/{day}.md"
        target = self._dir.path(name)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            chunks: list[str] = []
            if truncate_torn_line(target) == 0:
                chunks.append(
                    f"# Action log {day}\n\nWritten by the harness, one line per action. "
                    "Search it; do not load it whole.\n"
                )
            if day not in self._announced:
                chunks.append(f"\n## session {self._session}\n")
            chunks.append(line + "\n")
            fd = os.open(target, _APPEND_FLAGS, 0o666)
            try:
                os.write(fd, "".join(chunks).encode("utf-8", errors="replace"))
            finally:
                os.close(fd)
        except OSError as exc:
            raise MemoryStoreError(f"cannot write {AGENT_DIR}/{name}: {exc}") from exc
        self._announced.add(day)


def _detail(metadata: Mapping[str, Any], is_error: bool) -> str:
    exit_code = metadata.get("exit_code")
    if isinstance(exit_code, int) and not isinstance(exit_code, bool) and (is_error or exit_code):
        return f"exit {exit_code}"
    kind = metadata.get("error_kind")
    if is_error and isinstance(kind, str) and kind:
        return one_line(kind)[:40]
    return ""
