"""Turns a session's events into output: JSONL for programs, text for people.

Both renderers are fed envelopes one at a time (:meth:`handle`) and write through
callables, so they are tested without a terminal and can replay a stored trace.

``JsonlRenderer`` writes every envelope as one protocol line (``docs/PROTOCOL.md``).

``TextRenderer`` writes a transcript::

    I'll create the file and run it.            <- assistant text, as it streams
    > write hello.py                            <- one line per tool call
      ok (0.1 s)
    > bash python hello.py
      ok (0.4 s, exit 0)
      | hello                                   <- capped preview of the result
    > explore Where is hello printed?
        . grep hello                            <- the explore helper's own calls
      ok (21.0 s)
    The script prints "hello".
    -- done: 3 steps, 6,594 in / 212 out tokens, 14.2 s

A turn that ends because the model server went away (``provider_unavailable``)
is not reported as stopped while the run may still carry it on (``[watchdog]
interactive_wait_s``): its line is held back. When the run starts waiting
(``model.waiting``) a ``-- waiting for the model server`` line says so; when the
turn is carried on (a ``turn.started`` with ``continues``) the held line is dropped
and the continuation is counted with it, so the task ends with one ``-- done:``
line (steps, tokens and time of the whole task, waits included). Only if nothing
carries it on (the session ends) is it printed as ``-- stopped``. The ``error``
event that came with the outage (``provider.unavailable``, not fatal) is held back
the same way: printed as a ``warning:`` when the run waits, and as an ``error:``
only when nothing does, so a run that recovers has no ``error:`` line (#131).

The transcript goes to standard output. What is about the run rather than part of
it (which session and model, warnings, errors, loop-guard and compaction notes)
goes to the second callable, standard error.

Text that came from the model or from a tool is stripped of control characters
before it reaches the terminal: output that could move the cursor, recolour or
retitle the terminal is not something a model (or a file it printed) gets to do.
"""

import json
import re
from collections.abc import Callable, Mapping
from datetime import datetime
from enum import Enum
from typing import Any, Final

from atrox.cli.console import Style
from atrox.core import ProtocolError, StateMachine
from atrox.events import (
    ApprovalRequested,
    CompactionCompleted,
    CompactionStarted,
    Envelope,
    ErrorEvent,
    InterruptRequested,
    LoopGuardTriggered,
    ModelReasoningDelta,
    ModelResponseComplete,
    ModelTextDelta,
    ModelToolCallComplete,
    SessionEnded,
    SessionStarted,
    SubagentEvent,
    ToolCallCompleted,
    ToolCallDenied,
    ToolCallRequested,
    ToolCallStarted,
    TurnEnded,
    TurnStarted,
    WarningEvent,
    decode,
    encode,
)

__all__ = [
    "DEFAULT_PREVIEW_LINES",
    "DEFAULT_WIDTH",
    "OUTAGE_LINE_TRANSITIONS",
    "STREAM_BLOCK_TRANSITIONS",
    "JsonlRenderer",
    "OutageLine",
    "StreamBlock",
    "TextRenderer",
    "clean_text",
    "new_outage_line",
    "new_stream_block",
    "summarize_arguments",
]

DEFAULT_PREVIEW_LINES: Final[int] = 8
DEFAULT_WIDTH: Final[int] = 100
"""Longest line of a tool-call summary or a result preview, in characters."""

Write = Callable[[str], None]

# C0 and C1 control characters except tab and newline, and DEL.
_CONTROL: Final[re.Pattern[str]] = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
_VISIBLE: Final[re.Pattern[str]] = re.compile(
    r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u00ad\u061c\u180e\u200b-\u200f\u2028-\u202e"
    r"\u2060-\u2064\u2066-\u2069\ufeff]"
)
# The argument that says most about a call, by preference.
_KEY_ARGUMENTS: Final[tuple[str, ...]] = (
    "command",
    "path",
    "file_path",
    "pattern",
    "query",
    "url",
    "task",
)
_MS_PER_S: Final[float] = 1000.0
# The turn-end reason after which a run may wait for the server and carry the turn on.
_UNAVAILABLE: Final[str] = "provider_unavailable"
# The warning that says a run is waiting for the model server.
_WAITING: Final[str] = "model.waiting"
# The error that comes with a `provider_unavailable` end (the engine's, not fatal).
_UNAVAILABLE_ERROR: Final[str] = "provider.unavailable"


def clean_text(text: str) -> str:
    """Return ``text`` without terminal control characters (tab and newline stay).

    Carriage returns go too: a lone one would let later text overwrite a line.
    """
    return _CONTROL.sub("", text)


def visible_text(text: str) -> str:
    r"""Return ``text`` with control and invisible characters written out.

    For text an agent or a file may have shaped (a goal's blocked reason): C0/C1
    controls (tab and new line stay) become escapes such as ``\x1b``, bidirectional
    overrides and isolates, zero-width and line-breaking characters ``<U+202E>``,
    so nothing on the terminal reads differently from what is stored.
    """
    return _VISIBLE.sub(_visible_escape, text)


def _visible_escape(match: "re.Match[str]") -> str:
    char = match.group()
    if _CONTROL.fullmatch(char):
        return f"\\x{ord(char):02x}"
    return f"<U+{ord(char):04X}>"


def summarize_arguments(arguments: dict[str, Any] | None, width: int = DEFAULT_WIDTH) -> str:
    """Return a one-line summary of a tool call's arguments.

    The command of ``bash``, the path of the file tools, the pattern of the search
    tools; for anything else the arguments as compact JSON. Cut to ``width``.
    """
    if not arguments:
        return ""
    for key in _KEY_ARGUMENTS:
        value = arguments.get(key)
        if isinstance(value, str) and value.strip():
            return _one_line(value, width)
    return _one_line(json.dumps(arguments, ensure_ascii=False, sort_keys=True), width)


def _one_line(text: str, width: int) -> str:
    lines = clean_text(text).strip().splitlines() or [""]
    line = lines[0].replace("\t", " ")
    more = len(lines) > 1
    if len(line) > width:
        return line[: max(1, width - 3)] + "..."
    return line + (" ..." if more else "")


class JsonlRenderer:
    """Writes each envelope as one JSONL protocol line."""

    def __init__(self, out: Write) -> None:
        """Create a renderer that writes lines through ``out``."""
        self._out: Final[Write] = out

    def handle(self, envelope: Envelope) -> None:
        """Write ``envelope`` as one line."""
        self._out(encode(envelope) + "\n")

    def finish(self) -> None:
        """Nothing to complete: every line is whole when it is written."""


class StreamBlock(Enum):
    """Which block of streamed model output the transcript is in the middle of."""

    IDLE = "idle"
    """No block is open: the next output starts on a fresh line."""
    TEXT = "text"
    """The assistant's answer is streaming."""
    REASONING = "reasoning"
    """The model's reasoning is streaming (after a dim ``thinking:``)."""


STREAM_BLOCK_TRANSITIONS: Final[Mapping[StreamBlock, frozenset[StreamBlock]]] = {
    StreamBlock.IDLE: frozenset({StreamBlock.TEXT, StreamBlock.REASONING}),
    StreamBlock.TEXT: frozenset({StreamBlock.IDLE}),
    StreamBlock.REASONING: frozenset({StreamBlock.IDLE}),
}
"""Legal moves of :class:`StreamBlock`: a block is closed before the next one opens."""


def new_stream_block() -> StateMachine[StreamBlock]:
    """A fresh machine for the streamed blocks of one transcript, in ``IDLE``."""
    return StateMachine(StreamBlock.IDLE, STREAM_BLOCK_TRANSITIONS, name="text_stream")


class OutageLine(Enum):
    """The end line of a turn the model server's outage ended (``provider_unavailable``)."""

    NONE = "none"
    """No such line is pending."""
    HELD = "held"
    """Not printed yet: the run may wait for the server and carry the turn on."""
    WAITING = "waiting"
    """Still held; the run said it waits for the server (``-- waiting ...``)."""


OUTAGE_LINE_TRANSITIONS: Final[Mapping[OutageLine, frozenset[OutageLine]]] = {
    OutageLine.NONE: frozenset({OutageLine.HELD}),
    OutageLine.HELD: frozenset({OutageLine.WAITING, OutageLine.NONE}),
    OutageLine.WAITING: frozenset({OutageLine.NONE}),
}
"""Legal moves of :class:`OutageLine`: held, perhaps announced as a wait, then either
dropped (the turn is carried on) or printed as a stop (back to ``NONE`` both ways)."""


def new_outage_line() -> StateMachine[OutageLine]:
    """A fresh machine for a transcript's held outage line, in ``NONE``."""
    return StateMachine(OutageLine.NONE, OUTAGE_LINE_TRANSITIONS, name="text_outage")


class TextRenderer:
    """Writes a human-readable transcript of a session; see the module docstring."""

    def __init__(  # noqa: PLR0913 - independent display options
        self,
        out: Write,
        err: Write,
        *,
        style: Style | None = None,
        preview_lines: int = DEFAULT_PREVIEW_LINES,
        show_reasoning: bool = False,
        width: int = DEFAULT_WIDTH,
    ) -> None:
        """Create a renderer.

        Args:
            out: Writes transcript text (no newline is added).
            err: Writes one line about the run (a newline is added by the callee).
            style: Colouring; default none.
            preview_lines: Lines of each tool result to show; 0 shows none.
            show_reasoning: Whether the model's reasoning is shown.
            width: Longest summary or preview line.
        """
        self._out: Final[Write] = out
        self._err: Final[Write] = err
        self._style: Final[Style] = style if style is not None else Style()
        self._preview_lines: Final[int] = preview_lines
        self._show_reasoning: Final[bool] = show_reasoning
        self._width: Final[int] = width
        # What the stream is in the middle of (the phase), and whether its output
        # ended a line (the cursor; True whenever the stream is IDLE).
        self._stream: Final[StateMachine[StreamBlock]] = new_stream_block()
        self._at_line_start = True
        self._summaries: dict[str, str] = {}
        self._last_started: str | None = None
        self._turn_started: datetime | None = None
        self._input_tokens = 0
        self._output_tokens = 0
        # Steps of the turns a continuation carries on (counted into its end line).
        self._earlier_steps = 0
        # A `provider_unavailable` end not printed yet (the run may carry the turn on):
        # the phase, and the end itself while it is held.
        self._outage: Final[StateMachine[OutageLine]] = new_outage_line()
        self._outage_end: tuple[TurnEnded, datetime] | None = None
        # The `provider.unavailable` error of that outage, until it is known whether the
        # run waits (a warning then) or not (an error).
        self._outage_error: ErrorEvent | None = None

    # --- events -----------------------------------------------------------------------

    def handle(self, envelope: Envelope) -> None:  # noqa: PLR0912 - one branch per event type
        """Render one envelope."""
        event = envelope.event
        if self._outage_error is not None and not (
            isinstance(event, TurnEnded) and event.reason == _UNAVAILABLE
        ):
            waits = isinstance(event, WarningEvent) and event.code == _WAITING
            self._release_outage_error(as_warning=waits)
        if isinstance(event, ModelTextDelta):
            self._write_stream(StreamBlock.TEXT, event.text)
        elif isinstance(event, ModelReasoningDelta):
            if self._show_reasoning:
                self._write_stream(StreamBlock.REASONING, event.text)
        elif isinstance(event, ToolCallRequested):
            self._summaries[event.tool_call_id] = summarize_arguments(event.arguments, self._width)
        elif isinstance(event, ToolCallStarted):
            self._tool_started(event)
        elif isinstance(event, ToolCallCompleted):
            self._tool_completed(event)
        elif isinstance(event, ToolCallDenied):
            self._line(f"  {self._style.red('denied')} by {event.by}: {clean_text(event.reason)}")
        elif isinstance(event, ModelToolCallComplete):
            if event.parse_status == "failed":
                self._line(
                    self._style.yellow(
                        f"  (unusable {clean_text(event.call.name)} call; the model was told)"
                    )
                )
        elif isinstance(event, ModelResponseComplete):
            self._input_tokens += event.usage.input_tokens or 0
            self._output_tokens += event.usage.output_tokens or 0
        elif isinstance(event, TurnStarted):
            self._turn_begun(event, envelope.ts)
        elif isinstance(event, TurnEnded):
            if event.reason == _UNAVAILABLE:
                self._flush_outage()
                self._outage.transition(OutageLine.HELD, reason="provider_unavailable")
                self._outage_end = (event, envelope.ts)
            else:
                self._turn_ended(event, envelope.ts)
        elif isinstance(event, SessionEnded):
            self._flush_outage()
        elif isinstance(event, SessionStarted):
            self._session_started(envelope, event)
        elif isinstance(event, SubagentEvent):
            self._subagent_event(event)
        else:
            self._handle_note(event)

    def finish(self) -> None:
        """Write a turn end still held back, and end a line the stream left open."""
        self._release_outage_error(as_warning=False)
        self._flush_outage()
        self._end_stream()

    def _handle_note(self, event: object) -> None:
        """Render the events that are about the run: one line on standard error."""
        style = self._style
        if isinstance(event, WarningEvent):
            if event.code == _WAITING:
                self._announce_wait()
            self._note(f"{style.yellow('warning:')} {clean_text(event.message)}")
        elif isinstance(event, ErrorEvent):
            if event.code == _UNAVAILABLE_ERROR and not event.fatal:
                self._outage_error = event  # the run may still wait and carry on
            else:
                self._note(f"{style.red('error:')} {clean_text(event.message)}")
        elif isinstance(event, LoopGuardTriggered):
            self._note(
                f"{style.yellow('loop guard:')} {event.kind} x{event.count} -> {event.action}"
            )
        elif isinstance(event, InterruptRequested):
            self._note(style.yellow("interrupting (press Ctrl+C again to quit now)"))
        elif isinstance(event, CompactionStarted):
            self._note(style.dim(f"compacting the context ({event.tokens_before:,} tokens)"))
        elif isinstance(event, CompactionCompleted):
            self._note(
                style.dim(f"compacted: {event.tokens_before:,} -> {event.tokens_after:,} tokens")
            )
        elif isinstance(event, ApprovalRequested):
            self._note(
                f"{style.yellow('approval needed:')} {clean_text(event.summary)} "
                "(nobody can answer in headless mode)"
            )

    def _session_started(self, envelope: Envelope, event: SessionStarted) -> None:
        facts = [envelope.session_id, event.model]
        if event.profile:
            facts.append(f"profile {event.profile}")
        if event.resumed:
            facts.append("resumed")
        elif event.parent_relation:
            facts.append(f"{event.parent_relation} of {event.parent_session_id}")
        self._note(self._style.dim("session " + " | ".join(facts)))

    def _subagent_event(self, event: SubagentEvent) -> None:
        """Show a subagent's tool calls (``explore``) as dim lines under its own call."""
        try:
            inner = decode(json.dumps(event.envelope)).event
        except ProtocolError:
            return
        if isinstance(inner, ToolCallRequested):
            summary = summarize_arguments(inner.arguments, self._width)
            self._line(self._style.dim(f"    . {clean_text(inner.name)} {summary}".rstrip()))
        elif isinstance(inner, ToolCallDenied):
            self._line(self._style.dim(f"      denied: {clean_text(inner.reason)}"))

    def _tool_started(self, event: ToolCallStarted) -> None:
        summary = self._summaries.get(event.tool_call_id, "")
        name = self._style.bold(clean_text(event.name))
        self._line(f"{self._style.cyan('>')} {name} {summary}".rstrip())
        self._last_started = event.tool_call_id

    def _tool_completed(self, event: ToolCallCompleted) -> None:
        style = self._style
        facts = [f"{event.duration_ms / _MS_PER_S:.1f} s"]
        if event.exit_code is not None:
            facts.append(f"exit {event.exit_code}")
        status = style.red("error") if event.is_error else style.green("ok")
        # After parallel calls the result may not belong to the line just above it.
        label = ""
        if event.tool_call_id != self._last_started:
            summary = self._summaries.get(event.tool_call_id, "")
            label = f"{clean_text(event.name)} {summary}".rstrip() + ": "
        self._line(f"  {label}{status} ({', '.join(facts)})")
        self._summaries.pop(event.tool_call_id, None)
        self._preview(event)

    def _preview(self, event: ToolCallCompleted) -> None:
        lines = clean_text(event.content).rstrip("\n").split("\n") if event.content.strip() else []
        shown = lines[: self._preview_lines]
        for line in shown:
            text = line.replace("\t", "    ")
            if len(text) > self._width:
                text = text[: self._width - 3] + "..."
            self._line(self._style.dim(f"  | {text}"))
        hidden = len(lines) - len(shown)
        notes = []
        if hidden > 0:
            notes.append(f"+{hidden} more line{'s' if hidden != 1 else ''}")
        if event.raw_output_path:
            notes.append(f"full output: {event.raw_output_path}")
        if notes and (hidden > 0 or event.capped):
            self._line(self._style.dim(f"  | ... {'; '.join(notes)}"))

    def _turn_begun(self, event: TurnStarted, started: datetime) -> None:
        outage = self._outage_end
        if event.continues is not None and outage is not None:
            # The turn the outage ended is carried on: one task, one end line.
            self._earlier_steps += outage[0].steps
            self._outage.transition(OutageLine.NONE, reason="carried on")
            self._outage_end = None
            return
        self._flush_outage()
        self._turn_started = started
        self._input_tokens = self._output_tokens = 0
        self._earlier_steps = 0

    def _release_outage_error(self, *, as_warning: bool) -> None:
        """Print a held ``provider.unavailable`` error: a warning if the run waits."""
        event, self._outage_error = self._outage_error, None
        if event is None:
            return
        label = self._style.yellow("warning:") if as_warning else self._style.red("error:")
        self._note(f"{label} {clean_text(event.message)}")

    def _announce_wait(self) -> None:
        """Say once per outage that the run waits for the server instead of stopping."""
        if self._outage.state is not OutageLine.HELD or self._outage_end is None:
            return
        self._outage.transition(OutageLine.WAITING, reason="model.waiting")
        event, ended = self._outage_end
        head = self._style.yellow("waiting for the model server")
        if event.detail:
            head += f" ({clean_text(event.detail)})"
        facts = ", ".join(self._facts(event, ended))
        self._line(self._style.dim("-- ") + head + self._style.dim(f": {facts} so far"))

    def _flush_outage(self) -> None:
        """Print a held ``provider_unavailable`` end: nothing carried the turn on."""
        outage, self._outage_end = self._outage_end, None
        if self._outage.state is not OutageLine.NONE:
            self._outage.transition(OutageLine.NONE, reason="not carried on")
        if outage is not None:
            self._turn_ended(*outage)

    def _facts(self, event: TurnEnded, ended: datetime) -> list[str]:
        steps = self._earlier_steps + event.steps
        facts = [f"{steps} step{'s' if steps != 1 else ''}"]
        facts.append(f"{self._input_tokens:,} in / {self._output_tokens:,} out tokens")
        if self._turn_started is not None:
            facts.append(f"{(ended - self._turn_started).total_seconds():.1f} s")
        return facts

    def _turn_ended(self, event: TurnEnded, ended: datetime) -> None:
        facts = self._facts(event, ended)
        if event.reason == "completed":
            head = self._style.green("done")
        else:
            head = self._style.red(f"stopped ({event.reason})")
            if event.detail:
                head += f": {clean_text(event.detail)}"
        self._line(self._style.dim("-- ") + head + self._style.dim(": " + ", ".join(facts)))

    # --- writing ----------------------------------------------------------------------

    def _write_stream(self, kind: StreamBlock, text: str) -> None:
        """Write streamed model output, opening a new block when the kind changes."""
        text = clean_text(text)
        if not text:
            return
        if self._stream.state is not kind:
            self._end_stream()
            if not text.strip():
                # Models open with blank lines; do not start a block with them.
                return
            text = text.lstrip("\n")
            self._stream.transition(kind)
            if kind is StreamBlock.REASONING:
                self._out(self._style.dim("thinking: "))
        self._out(self._style.dim(text) if kind is StreamBlock.REASONING else text)
        self._at_line_start = text.endswith("\n")

    def _end_stream(self) -> None:
        """Close the open block (ending its line); harmless when none is open."""
        if self._stream.state is StreamBlock.IDLE:
            return
        if not self._at_line_start:
            self._out("\n")
        self._stream.transition(StreamBlock.IDLE)
        self._at_line_start = True

    def _line(self, text: str) -> None:
        """Write one whole line to the transcript."""
        self._end_stream()
        self._out(text + "\n")

    def _note(self, text: str) -> None:
        """Write one line about the run, on its own line whatever was streaming."""
        self._end_stream()
        self._err(text)
