"""Streaming filters for the text a model produces, safe across chunk boundaries.

Two small incremental parsers, used by ``assembly.ResponseAssembler``:

* :class:`ThinkSplitter` separates a leading ``<think>...</think>`` block from the
  answer, for servers that leave the model's reasoning inside ``content``. It also
  handles content that has only the closing ``</think>`` (chat templates that
  open the block in the prompt).
* :class:`Holdback` keeps back text that may be the start of a tool call written
  into the text (``<tool_call>``, ``<function=``, a bare JSON call), so a front
  end never shows text that later turns out to be a call. Text is released as
  soon as it is known to be plain text; text that may be a call stays held until
  the response ends, where the assembler parses it.

Both take text in arbitrary pieces: a tag split over two chunks is handled by
keeping the undecided tail until the next piece arrives. One instance serves one
channel of one response.

Where each parser is in its input is an explicit state machine
(``docs/ARCHITECTURE.md`` section 3)::

    ThinkSplitter:  START --> THINK --> AFTER --> TEXT
                    START --> UNOPENED --> AFTER
                    START, UNOPENED --> TEXT

    Holdback:       START --> HOLD <--> TEXT
                    START --> TEXT
"""

import re
from collections.abc import Mapping, Sequence
from enum import Enum
from types import MappingProxyType
from typing import Final

from atrox.core import StateMachine
from atrox.providers.toolcalls import CallFormat, inside_code

__all__ = [
    "HOLD_TRANSITIONS",
    "MAX_HELD_CHARS",
    "MAX_UNOPENED_THINK_CHARS",
    "THINK_TRANSITIONS",
    "HoldMode",
    "Holdback",
    "ThinkMode",
    "ThinkSplitter",
    "new_hold_machine",
    "new_think_machine",
]

MAX_HELD_CHARS: Final[int] = 65_536
"""Most text :class:`Holdback` keeps back; beyond it the text is released as text."""

MAX_UNOPENED_THINK_CHARS: Final[int] = 4_096
"""Most content :class:`ThinkSplitter` keeps while waiting for a lone ``</think>``."""

_THINK_OPEN: Final[str] = "<think>"
_THINK_CLOSE: Final[str] = "</think>"
_TAG_OPENERS: Final[tuple[str, ...]] = ("<tool_call>", "<function=")
_CLOSERS: Final[tuple[str, ...]] = ("</tool_call>", "</function>")
_CLOSER: Final[re.Pattern[str]] = re.compile(r"</tool_call>|</function>")
# What may follow <tool_call> when the next character is "<".
_AFTER_TOOL_CALL: Final[tuple[str, ...]] = ("<function=", "</tool_call>")
# A function-call-syntax name: get_weather(
_CALL_NAME: Final[re.Pattern[str]] = re.compile(r"[A-Za-z_][\w.\-]*[ \t]*")
_MAX_NAME_CHARS: Final[int] = 64
_CALL_KEY: Final[re.Pattern[str]] = re.compile(r"""["'](?:name|function|tool)["']""")
# A JSON value that is a call names its tool early; without such a key after this
# many characters, the value is data, not a call.
_PROBE_CHARS: Final[int] = 256


def _partial_suffix(text: str, markers: Sequence[str]) -> int:
    """Length of the longest end of ``text`` that is a proper start of a marker."""
    longest = max((len(marker) for marker in markers), default=1) - 1
    for size in range(min(longest, len(text)), 0, -1):
        tail = text[-size:]
        if any(marker.startswith(tail) for marker in markers):
            return size
    return 0


class ThinkMode(Enum):
    """Where a :class:`ThinkSplitter` is in the content."""

    START = "start"
    """Nothing but whitespace seen yet."""
    THINK = "think"
    """Inside ``<think>``."""
    UNOPENED = "unopened"
    """Maybe inside a block the prompt opened: waiting for ``</think>``."""
    AFTER = "after"
    """Just after ``</think>``: skipping the whitespace that follows."""
    TEXT = "text"
    """The answer; no more splitting."""


THINK_TRANSITIONS: Final[Mapping[ThinkMode, frozenset[ThinkMode]]] = MappingProxyType(
    {
        ThinkMode.START: frozenset({ThinkMode.THINK, ThinkMode.UNOPENED, ThinkMode.TEXT}),
        ThinkMode.THINK: frozenset({ThinkMode.AFTER}),
        ThinkMode.UNOPENED: frozenset({ThinkMode.AFTER, ThinkMode.TEXT}),
        ThinkMode.AFTER: frozenset({ThinkMode.TEXT}),
        ThinkMode.TEXT: frozenset(),
    }
)


def new_think_machine() -> StateMachine[ThinkMode]:
    """Return a think-splitter machine in ``START``."""
    return StateMachine(ThinkMode.START, THINK_TRANSITIONS, name="think_splitter")


class ThinkSplitter:
    """Splits a leading ``<think>...</think>`` block off a stream of content.

    Only a block at the very start of the content is treated as reasoning (leading
    whitespace allowed); ``<think>`` later in an answer is ordinary text. An
    unclosed block is reasoning to the end.

    Some chat templates (Qwen) open the think block in the prompt, so a server
    that does not split reasoning sends ``reasoning...</think>answer`` with no
    opening tag. Whether content is of that kind is only known when ``</think>``
    arrives, and shown text is never taken back, so with ``may_be_unopened`` the
    content is kept until the tag is seen (everything before it is then
    reasoning), the response ends, or the size limit is passed (it is then text).
    """

    def __init__(
        self, *, may_be_unopened: bool = False, max_unopened_chars: int = MAX_UNOPENED_THINK_CHARS
    ) -> None:
        """Create a splitter at the start of a response.

        Args:
            may_be_unopened: Whether the content may start inside a think block
                that the prompt opened (model profile says so and thinking is on).
            max_unopened_chars: How much content to keep while waiting for a lone
                ``</think>`` before giving up and releasing it as text.
        """
        self._machine: Final[StateMachine[ThinkMode]] = new_think_machine()
        self._pending = ""
        self._may_be_unopened = may_be_unopened
        self._max_unopened_chars: Final[int] = max_unopened_chars

    def reasoning_seen(self) -> None:
        """Tell the splitter the server sent reasoning on its own channel.

        A server that splits reasoning does not leave a lone ``</think>`` in the
        content, so content is no longer kept waiting for one.
        """
        self._may_be_unopened = False

    def feed(self, text: str) -> list[tuple[bool, str]]:
        """Take the next piece of content.

        Returns:
            Pieces to emit, in order, as ``(is_reasoning, text)``.
        """
        self._pending += text
        out: list[tuple[bool, str]] = []
        while self._pending and self._step(out):
            pass
        return out

    def flush(self) -> list[tuple[bool, str]]:
        """Return what is still undecided at the end of the response."""
        pending, self._pending = self._pending, ""
        if not pending or self._machine.state is ThinkMode.AFTER:
            return []
        # Content kept waiting for a </think> that never came is the answer.
        return [(self._machine.state is ThinkMode.THINK, pending)]

    def _step(  # noqa: PLR0911 - one branch per state
        self, out: list[tuple[bool, str]]
    ) -> bool:
        """Consume what can be decided; return whether another step may help."""
        pending = self._pending
        if self._machine.state is ThinkMode.TEXT:
            out.append((False, pending))
            self._pending = ""
            return False
        if self._machine.state is ThinkMode.START:
            stripped = pending.lstrip()
            if stripped.startswith(_THINK_OPEN):
                self._pending = stripped[len(_THINK_OPEN) :]
                self._machine.transition(ThinkMode.THINK)
                return True
            if _THINK_OPEN.startswith(stripped):
                return False  # whitespace or an unfinished tag: wait
            self._machine.transition(
                ThinkMode.UNOPENED if self._may_be_unopened else ThinkMode.TEXT
            )
            return True
        if self._machine.state is ThinkMode.AFTER:
            self._pending = pending.lstrip()
            if self._pending:
                self._machine.transition(ThinkMode.TEXT)
            return bool(self._pending)
        end = pending.find(_THINK_CLOSE)
        if end >= 0:
            if end:
                out.append((True, pending[:end]))
            self._pending = pending[end + len(_THINK_CLOSE) :]
            self._machine.transition(ThinkMode.AFTER)
            return True
        if self._machine.state is ThinkMode.UNOPENED:
            if not self._may_be_unopened or len(pending) > self._max_unopened_chars:
                self._machine.transition(ThinkMode.TEXT)
                return True
            return False
        keep = _partial_suffix(pending, (_THINK_CLOSE,))
        if len(pending) > keep:
            out.append((True, pending[: len(pending) - keep]))
            self._pending = pending[len(pending) - keep :]
        return False


class HoldMode(Enum):
    """Where a :class:`Holdback` is in the text."""

    START = "start"
    """Nothing but whitespace seen yet (only when JSON calls are looked for)."""
    TEXT = "text"
    """Passing text through, watching for an opener."""
    HOLD = "hold"
    """The buffer starts with a possible call."""


HOLD_TRANSITIONS: Final[Mapping[HoldMode, frozenset[HoldMode]]] = MappingProxyType(
    {
        HoldMode.START: frozenset({HoldMode.TEXT, HoldMode.HOLD}),
        HoldMode.TEXT: frozenset({HoldMode.HOLD}),
        HoldMode.HOLD: frozenset({HoldMode.TEXT}),
    }
)


def new_hold_machine(initial: HoldMode = HoldMode.START) -> StateMachine[HoldMode]:
    """Return a holdback machine in ``initial``."""
    return StateMachine(initial, HOLD_TRANSITIONS, name="holdback")


class Holdback:
    """Keeps back text that may be a tool call until it is known not to be one.

    Held: text from ``<tool_call>`` or ``<function=`` on (unless the tag sits in a
    Markdown fence or inline code: that is an example), and content that starts
    with ``{`` or ``[``. Released while streaming, so an answer does not freeze:

    * a tag that is not followed by something a call can start with;
    * a finished call followed by prose (only a call at the end of the response
      counts, see ``toolcalls.extract_leaked_calls``);
    * JSON that names no tool in its first characters;
    * anything beyond the size limit.
    """

    def __init__(self, formats: Sequence[CallFormat], *, max_chars: int = MAX_HELD_CHARS) -> None:
        """Create a holdback for one channel.

        Args:
            formats: The leaked-call formats that will be looked for at the end of
                the response. With none, all text passes straight through.
            max_chars: Size limit of the held text. Beyond it the text is released
                as plain text, so a front end is never starved by a false alarm.
        """
        tagged = CallFormat.QWEN_XML in formats or CallFormat.HERMES in formats
        self._json: Final[bool] = CallFormat.JSON in formats
        self._openers: Final[tuple[str, ...]] = _TAG_OPENERS if tagged else ()
        self._active: Final[bool] = tagged or self._json
        self._max_chars: Final[int] = max_chars
        self._machine: Final[StateMachine[HoldMode]] = new_hold_machine(
            HoldMode.START if self._json else HoldMode.TEXT
        )
        self._buffer = ""
        self._shown = ""  # everything released so far, to tell code from prose

    @property
    def held(self) -> str:
        """The text currently kept back."""
        return self._buffer

    def feed(self, text: str) -> str:
        """Take the next piece of text; return the text that can be shown now."""
        if not self._active:
            return text
        self._buffer += text
        out: list[str] = []
        while self._buffer and self._step(out):
            pass
        shown = "".join(out)
        self._shown += shown
        return shown

    def release(self) -> str:
        """Hand over the held text (end of the response)."""
        held, self._buffer = self._buffer, ""
        return held

    def _emit(self, out: list[str], count: int) -> None:
        out.append(self._buffer[:count])
        self._buffer = self._buffer[count:]

    def _step(self, out: list[str]) -> bool:
        """Decide what can be decided; return whether another step may help."""
        if self._machine.state is HoldMode.HOLD:
            return self._step_hold(out)
        buffer = self._buffer
        if self._machine.state is HoldMode.START:
            stripped = buffer.lstrip()
            if not stripped:
                return False
            if stripped[0] in "{[":
                self._machine.transition(HoldMode.HOLD)
                return True
            self._machine.transition(HoldMode.TEXT)
        starts = [pos for pos in (buffer.find(opener) for opener in self._openers) if pos >= 0]
        if not starts:
            self._emit(out, len(buffer) - _partial_suffix(buffer, self._openers))
            return False
        start = min(starts)
        if inside_code(
            self._shown + "".join(out) + buffer, len(self._shown) + _length(out) + start
        ):
            self._emit(out, start + 1)  # an example in code: step past the tag
            return True
        self._emit(out, start)
        self._machine.transition(HoldMode.HOLD)
        return True

    def _step_hold(self, out: list[str]) -> bool:
        buffer = self._buffer
        if len(buffer) > self._max_chars:
            count = len(buffer)
        elif buffer.startswith(_TAG_OPENERS):
            count = _tagged_release(buffer)
        else:
            # Not a call after all: let the first character go and look again.
            count = 0 if _may_be_json_call(buffer) else 1
        if count == 0:
            return False
        self._emit(out, count)
        self._machine.transition(HoldMode.TEXT)
        return True


def _length(parts: Sequence[str]) -> int:
    return sum(len(part) for part in parts)


def _may_be_json_call(held: str) -> bool:
    """Whether held text that starts like JSON can still be a call."""
    text = held.lstrip()
    return len(text) < _PROBE_CHARS or _CALL_KEY.search(text, 0, _PROBE_CHARS) is not None


def _tagged_release(held: str) -> int:
    """How much of held text that starts with a tag is known to be plain text.

    Returns 0 while the text can still become a tool call at the end of the
    response.
    """
    if not _opener_may_start_call(held):
        return 1  # prose after the tag: let the tag go, look at the rest again
    for match in _CLOSER.finditer(held):
        rest = held[match.end() :].lstrip()
        while rest.startswith(_CLOSERS):
            rest = rest[rest.index(">") + 1 :].lstrip()
        if not rest or rest.startswith(_TAG_OPENERS):
            continue  # the end so far, or the next call
        if any(marker.startswith(rest) for marker in (*_TAG_OPENERS, *_CLOSERS)):
            return 0  # an unfinished tag: wait for the rest of it
        # Prose after a finished call: the call was not the end of the response.
        return len(held) - len(rest)
    return 0


def _opener_may_start_call(held: str) -> bool:
    """Whether what follows the opening tag can be the start of a call."""
    if held.startswith(_TAG_OPENERS[1]):  # <function=name>
        close = held.find(">")
        if close < 0:
            return "\n" not in held and len(held) <= _MAX_NAME_CHARS
        body = held[close + 1 :].lstrip()
        return not body or body[0] in "<{"
    body = held[len(_TAG_OPENERS[0]) :].lstrip()
    if not body or body[0] in "{[`":
        return True
    if body[0] == "<":
        probe = body[: len(_TAG_OPENERS[1])]
        return any(tag.startswith(probe) or probe.startswith(tag) for tag in _AFTER_TOOL_CALL)
    name = _CALL_NAME.match(body)
    if name is None:
        return False
    rest = body[name.end() :]
    return rest.startswith("(") if rest else len(body) <= _MAX_NAME_CHARS
