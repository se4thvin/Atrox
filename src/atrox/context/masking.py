"""Tier 1: replace old tool results by one-line stubs, in one batch.

``docs/DESIGN.md`` section 6: when the history has reached the mask threshold, and
only if it frees enough tokens to be worth a cache break, every tool result older
than the last few is replaced by a stub such as::

    [output of bash pytest -q: 312 lines, exit 1; key lines: FAILED tests/test_a.py::test_x
    | 1 failed, 40 passed → .agent/logs/out/out_123.log]
    [output of read src/app.py: 212 lines; lines 1-212 of 212; outline: class App l.14,
    def main l.190 → .agent/logs/out/out_124.log]

(each on one line).

**The stub keeps what was learnt.** A stub that only names a file makes the model
read everything again after a masking (seen in the long-horizon evaluations: 30
re-reads and no edit in 47 steps). So a stub also carries a short *note* the
harness takes from the output itself (:func:`output_note`): for a file read, the
lines shown and an outline (the classes, functions and headings with their line
numbers), so that the model can page to the part it needs; for a command, its key
lines (failed tests, the test summary, the last error). The note is deterministic,
one line, and bounded (:data:`MAX_NOTE_CHARS`); the compaction handoff lists the
same notes under the files already inspected (:mod:`atrox.context.facts`).

What is never touched: tool *calls*, assistant text and reasoning, user messages
(so the last user message is always intact), the most recent results (the last
``keep_recent``, and of those only as many as fit ``keep_recent_tokens``, the
newest two always), the most recent *error* results (errors are signal), results
that are already stubs, and
*pinned* results: those a tool marked as lasting guidance (the instructions of a
skill; ``atrox.context.pipeline.PINNED_METADATA_KEY``). Which results are pinned
is known from the ledger only, so in a resumed session results pinned before the
resume can be masked; their stub names the file with the full text.

Why one batch: a local server caches the prompt by token prefix, and a hybrid
model cannot roll its state back to an arbitrary token (``docs/ARCHITECTURE.md``
section 6). Changing an old message makes the server read everything after it
again, 30 to 40 seconds for a 40K prompt. Masking a little on every step would pay
that every step; masking everything that is old enough at once pays it once, and
the stubs then stay as they are (a stub is never masked again), so the next
batch only changes messages after them.

:func:`mask_tool_results` is a pure function of its arguments: the same history
and ledger give the same stubs.

The stub names the spilled file of the full output (tier 0 saves every output).
The history itself does not record that path for outputs that were short enough
to be kept whole, nor exit codes, so :class:`ToolOutputLedger` remembers them as
tool calls complete. Without a ledger entry (a resumed session) the stub is
built from what the result text says: the tier-0 footer names the file, and a
shell result starts with ``[exit N]`` when the command failed.
"""

import hashlib
import re
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any, Final

from atrox.core import AssistantMessage, Message, ToolCallPart, ToolMessage

__all__ = [
    "MAX_NOTE_CHARS",
    "MaskOutcome",
    "MaskPolicy",
    "OutputFacts",
    "TokenCounter",
    "ToolOutputLedger",
    "call_label",
    "is_stub",
    "mask_tool_results",
    "output_facts",
    "output_note",
    "render_stub",
    "stub_spill_path",
]

TokenCounter = Callable[[Sequence[Message]], int]
"""Returns the (estimated) number of tokens of a run of history messages."""

_STUB: Final[re.Pattern[str]] = re.compile(
    r"\[output of (?P<label>[^\n\]]*): (?P<lines>\d+) lines?(?:, exit (?P<exit>-?\d+))?"
    r"(?:; (?P<note>[^\n\]→]*?))?"
    r"(?: → (?P<path>[^\n\]]+)|, not saved[^\n\]]*)\]"
)
# The tier-0 footer (atrox.context.pipeline._footer).
_FOOTER: Final[re.Pattern[str]] = re.compile(
    r"\[output truncated: (?P<lines>\d+) lines?, [^\n]*?"
    r"(?:Full output: (?P<path>\S+?)(?: - page it| \(long lines|\.\]))"
)
# How the bash tool reports a failed command (atrox.tools.bash).
_EXIT: Final[re.Pattern[str]] = re.compile(r"\A\[exit (?P<code>-?\d+)\]")
_SPACE: Final[re.Pattern[str]] = re.compile(r"\s+")
# Arguments that say what a call was about, in the order they are looked for.
_LABEL_KEYS: Final[tuple[str, ...]] = ("command", "cmd", "pattern", "query", "path", "file_path")
_LEDGER_SIZE: Final[int] = 4096

MAX_NOTE_CHARS: Final[int] = 240
"""Longest note a stub carries (:func:`output_note`)."""
# The newest results masking always keeps, whatever ``keep_recent_tokens`` says.
_KEEP_ALWAYS: Final[int] = 2
# A numbered line of the read tool (atrox.tools.read): `12<TAB>text`.
_NUMBERED: Final[re.Pattern[str]] = re.compile(r"^(?P<number>\d+)\t(?P<text>.*)$")
# The read tool's closing line of a page.
_PAGE: Final[re.Pattern[str]] = re.compile(
    r"^\[lines (?P<start>\d+)-(?P<end>\d+) of (?P<total>\d+)"
)
# Definitions worth an outline entry, in several languages; group `name` is shown
# after the keyword in group `kind`.
_DEFINITION: Final[re.Pattern[str]] = re.compile(
    r"^(?P<indent>[ \t]*)(?:export[ \t]+)?(?:pub(?:\([^)]*\))?[ \t]+)?(?:async[ \t]+)?"
    r"(?P<kind>def|class|function|func|fn|struct|enum|trait|interface|impl|type)"
    r"[ \t]+(?:\([^)]*\)[ \t]*)?(?P<name>[A-Za-z_$][\w$]*)"
)
_HEADING_LINE: Final[re.Pattern[str]] = re.compile(
    r"^(?P<marks>#{1,3})[ \t]+(?P<name>\S.*?)[ \t#]*$"
)
# Lines of a command's output that say how it went.
_KEY_LINE: Final[re.Pattern[str]] = re.compile(
    r"^(?:FAILED |ERROR )"
    r"|^=+ .*\b(?:passed|failed|errors?|skipped|no tests ran)\b.* =+$"
    r"|^(?:Ran \d+ tests?|FAILED \(|OK(?: \(|$))"
    r"|^(?:E\s+)?\s*(?:[A-Za-z_][\w.]*(?:Error|Exception)|Traceback \(most recent call last\)):?"
    r"|^(?:error|fatal|E\d{3,4})(?:\[[^\]]*\])?:",
    re.MULTILINE,
)
_MAX_OUTLINE_ENTRIES: Final[int] = 12
_MAX_KEY_LINES: Final[int] = 4
_KEY_LINE_CHARS: Final[int] = 90


@dataclass(frozen=True, slots=True)
class OutputFacts:
    """What the harness knows about one tool output beyond its text.

    Attributes:
        lines: Lines of the full output; ``None`` if not known.
        exit_code: Exit status of the command; ``None`` for tools that run none.
        spill_path: Where the full output was saved, as the model's tools see
            it; ``None`` if it was not saved.
        pinned: Whether the tool marked the result as lasting guidance
            (``atrox.context.pipeline.PINNED_METADATA_KEY``); masking leaves it.
        note: What a stub keeps of the output (:func:`output_note`); ``None``
            if there is nothing worth keeping.
    """

    lines: int | None = None
    exit_code: int | None = None
    spill_path: str | None = None
    pinned: bool = False
    note: str | None = None


class ToolOutputLedger:
    """Remembers exit code and spill path of tool outputs, by tool call id.

    Fed from ``tool.completed`` events. A model's own call ids can repeat, so an
    entry also holds a digest of the result text and is only used for a result
    with that text. Bounded: the oldest entries go first.
    """

    def __init__(self, max_entries: int = _LEDGER_SIZE) -> None:
        """Create an empty ledger holding at most ``max_entries`` outputs."""
        self._max: Final[int] = max(1, max_entries)
        self._entries: Final[OrderedDict[str, tuple[str, int | None, str | None, bool]]] = (
            OrderedDict()
        )

    def __len__(self) -> int:
        """Return the number of outputs remembered."""
        return len(self._entries)

    def record(
        self,
        tool_call_id: str,
        content: str,
        *,
        exit_code: int | None,
        spill_path: str | None,
        pinned: bool = False,
    ) -> None:
        """Remember the facts of one completed tool call.

        Args:
            tool_call_id: Id of the call.
            content: The result text as it entered the history.
            exit_code: Exit status, for tools that run a process.
            spill_path: Where the full output was saved, if it was.
            pinned: Whether the result is pinned (never masked).
        """
        self._entries.pop(tool_call_id, None)
        self._entries[tool_call_id] = (_digest(content), exit_code, spill_path, pinned)
        while len(self._entries) > self._max:
            self._entries.popitem(last=False)

    def lookup(self, tool_call_id: str, content: str) -> OutputFacts | None:
        """Return the facts recorded for this call and result text, if any."""
        entry = self._entries.get(tool_call_id)
        if entry is None or entry[0] != _digest(content):
            return None
        return OutputFacts(exit_code=entry[1], spill_path=entry[2], pinned=entry[3])


@dataclass(frozen=True, slots=True)
class MaskPolicy:
    """What masking leaves alone.

    Attributes:
        keep_recent: The most recent tool results that are never masked.
        keep_recent_tokens: Most tokens of those most recent results that are
            kept; older ones beyond it are masked although they are among the
            last ``keep_recent`` (the newest two are always kept). ``None`` for
            no token bound. A window of 32K cannot keep six results of 2K each
            and still mask anything worth a cache break.
        keep_recent_errors: The most recent *error* results that are never
            masked, wherever they are.
        max_label_chars: Longest "tool and arguments" label in a stub.
        shell_tools: Tools whose result is a command's output; without a ledger
            entry their exit code is read from the result text.
        read_tools: Tools whose result is a numbered page of a file; their stub
            keeps an outline of it.
    """

    keep_recent: int = 6
    keep_recent_tokens: int | None = None
    keep_recent_errors: int = 3
    max_label_chars: int = 80
    shell_tools: frozenset[str] = frozenset({"bash"})
    read_tools: frozenset[str] = frozenset({"read"})


@dataclass(frozen=True, slots=True)
class MaskOutcome:
    """A history with its old tool results masked.

    Attributes:
        messages: The whole history, masked results replaced by stubs.
        masked_results: Number of results replaced.
        tokens_before: Tokens of the history before.
        tokens_after: Tokens of ``messages``.
    """

    messages: tuple[Message, ...]
    masked_results: int
    tokens_before: int
    tokens_after: int

    @property
    def freed_tokens(self) -> int:
        """Tokens the masking frees (never negative)."""
        return max(0, self.tokens_before - self.tokens_after)


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def is_stub(text: str) -> bool:
    """Whether ``text`` is a stub written by :func:`render_stub`."""
    return _STUB.fullmatch(text) is not None


def stub_spill_path(text: str) -> str | None:
    """Return the spill path a stub points to, if ``text`` is a stub with one."""
    match = _STUB.fullmatch(text)
    return match.group("path") if match is not None else None


def _one_line(text: str, limit: int) -> str:
    flat = _SPACE.sub(" ", text).strip().replace("]", ")")
    return flat if len(flat) <= limit else flat[: max(1, limit - 3)].rstrip() + "..."


def call_label(call: ToolCallPart | None, max_chars: int = 80) -> str:
    """Describe a tool call in a few words: the tool and its telling argument.

    ``bash pytest -q``, ``read src/app.py``, ``grep TODO``. Falls back to the
    start of the raw arguments, and to ``tool`` when the call is not known.
    """
    if call is None:
        return "tool"
    name = _one_line(call.name, max_chars) or "tool"
    room = max_chars - len(name) - 1
    if room <= 0:
        return name
    args: dict[str, Any] = call.parsed if call.parsed is not None else {}
    for key in _LABEL_KEYS:
        value = args.get(key)
        if isinstance(value, str) and value.strip():
            return f"{name} {_one_line(value, room)}"
    raw = _one_line(call.arguments, room)
    return name if raw in ("", "{}") else f"{name} {raw}"


def output_facts(
    message: ToolMessage,
    call: ToolCallPart | None,
    *,
    ledger: ToolOutputLedger | None = None,
    shell_tools: frozenset[str] = frozenset({"bash"}),
) -> OutputFacts:
    """Collect what is known about a tool result: lines, exit code, spill path.

    The ledger wins where it has an entry; the rest is read from the text. A
    result that is already a stub gives back what the stub says.
    """
    text = message.text
    stub = _STUB.fullmatch(text)
    if stub is not None:
        code = stub.group("exit")
        return OutputFacts(
            lines=int(stub.group("lines")),
            exit_code=int(code) if code is not None else None,
            spill_path=stub.group("path"),
            note=stub.group("note") or None,
        )
    footer = _FOOTER.search(text)
    lines = int(footer.group("lines")) if footer is not None else len(text.splitlines())
    path = footer.group("path") if footer is not None else None
    exit_code: int | None = None
    if call is not None and call.name in shell_tools:
        failed = _EXIT.match(text)
        if failed is not None:
            exit_code = int(failed.group("code"))
        elif not message.is_error:
            exit_code = 0
    known = ledger.lookup(message.tool_call_id, text) if ledger is not None else None
    if known is not None:
        exit_code = known.exit_code if known.exit_code is not None else exit_code
        path = known.spill_path if known.spill_path is not None else path
    pinned = known is not None and known.pinned
    return OutputFacts(lines=lines, exit_code=exit_code, spill_path=path, pinned=pinned)


def _clip_note(text: str, limit: int) -> str:
    """One line, no characters the stub syntax uses, at most ``limit`` characters."""
    flat = _SPACE.sub(" ", text).strip()
    flat = flat.replace("]", ")").replace("[", "(").replace("→", "->")
    return flat if len(flat) <= limit else flat[: max(1, limit - 3)].rstrip() + "..."


def _outline(text: str) -> str | None:
    """The lines a read page shows and its definitions: ``lines 1-120 of 300; outline: ...``.

    The length of the file is always given: from the page's closing line, or,
    on a page without one, its last line (the page reached the end of the
    file), so that merged reads can tell when a file was seen whole.
    """
    entries: list[str] = []
    first: int | None = None
    last: int | None = None
    page: str | None = None
    for line in text.splitlines():
        numbered = _NUMBERED.match(line)
        if numbered is None:
            closing = _PAGE.match(line)
            if closing is not None:
                page = (
                    f"lines {closing.group('start')}-{closing.group('end')} "
                    f"of {closing.group('total')}"
                )
            continue
        number = int(numbered.group("number"))
        first = number if first is None else first
        last = number
        body = numbered.group("text")
        if len(entries) >= _MAX_OUTLINE_ENTRIES:
            continue  # the outline is full; the page's range is still read to its end
        definition = _DEFINITION.match(body)
        if definition is not None:
            # Nested definitions (methods) only while there is room for them.
            if definition.group("indent") and len(entries) >= _MAX_OUTLINE_ENTRIES // 2:
                continue
            entries.append(f"{definition.group('kind')} {definition.group('name')} l.{number}")
        else:
            heading = _HEADING_LINE.match(body)
            if heading is not None:
                entries.append(f"{heading.group('marks')} {heading.group('name')} l.{number}")
    if first is None:
        return None
    if page is None and _FOOTER.search(text) is None:
        # The read tool closes every page that stops before the end of the file,
        # so a page without the closing line ends with the file's last line.
        page = f"lines {first}-{last} of {last}"
    parts = [page if page is not None else f"lines {first}-{last}"]
    if entries:
        parts.append("outline: " + ", ".join(entries))
    return "; ".join(parts)


def _key_lines(text: str) -> str | None:
    """The lines of a command's output that say how it went, the last few."""
    found = [match.group(0) for match in re.finditer(r"^.*$", text, re.MULTILINE)]
    keys = [line.strip() for line in found if _KEY_LINE.search(line)]
    if not keys:
        return None
    chosen = list(dict.fromkeys(keys))[-_MAX_KEY_LINES:]
    return "key lines: " + " | ".join(_clip_note(line, _KEY_LINE_CHARS) for line in chosen)


def output_note(
    call: ToolCallPart | None,
    text: str,
    *,
    shell_tools: frozenset[str] = frozenset({"bash"}),
    read_tools: frozenset[str] = frozenset({"read"}),
) -> str | None:
    """What a stub keeps of a tool output, as one bounded line; ``None`` for nothing.

    For a file read (``read_tools``): the lines it showed and an outline of the
    classes, functions and Markdown headings in them, with line numbers. For a
    command (``shell_tools``): its key lines, such as failed tests, the test
    summary and error lines. The same output always gives the same note.

    Args:
        call: The call the output answers.
        text: The output as it is in the history (not a stub).
        shell_tools: Tools whose output is a command's.
        read_tools: Tools whose output is a numbered page of a file.
    """
    if call is None or is_stub(text):
        return None
    if call.name in read_tools:
        note = _outline(text)
    elif call.name in shell_tools:
        note = _key_lines(text)
    else:
        note = None
    return _clip_note(note, MAX_NOTE_CHARS) if note else None


def render_stub(label: str, facts: OutputFacts) -> str:
    """Render the one-line stub that stands for a masked tool result.

    Args:
        label: Tool and arguments, from :func:`call_label`.
        facts: Lines, exit code, note and spill path of the output.
    """
    lines = facts.lines if facts.lines is not None else 0
    text = f"[output of {label}: {lines} line{'' if lines == 1 else 's'}"
    if facts.exit_code is not None:
        text += f", exit {facts.exit_code}"
    if facts.note:
        text += f"; {_clip_note(facts.note, MAX_NOTE_CHARS)}"
    if facts.spill_path is None:
        return text + ", not saved; run the call again if you need it]"
    return f"{text} → {facts.spill_path}]"


def _calls_by_result(messages: Sequence[Message]) -> dict[int, ToolCallPart]:
    """Map the index of each tool message to the call it answers."""
    found: dict[int, ToolCallPart] = {}
    open_calls: dict[str, ToolCallPart] = {}
    for index, message in enumerate(messages):
        if isinstance(message, AssistantMessage):
            open_calls = {call.id: call for call in message.tool_calls}
        elif isinstance(message, ToolMessage):
            call = open_calls.get(message.tool_call_id)
            if call is not None:
                found[index] = call
    return found


def _recent(
    history: Sequence[Message], results: list[int], policy: MaskPolicy, count: TokenCounter
) -> set[int]:
    """The indices of the most recent results masking keeps."""
    if policy.keep_recent <= 0:
        return set()
    recent = results[-policy.keep_recent :]
    if policy.keep_recent_tokens is None:
        return set(recent)
    kept: set[int] = set()
    used = 0
    for position, index in enumerate(reversed(recent)):
        used += count((history[index],))
        if position >= _KEEP_ALWAYS and used > policy.keep_recent_tokens:
            break
        kept.add(index)
    return kept


def mask_tool_results(
    messages: Sequence[Message],
    *,
    count: TokenCounter,
    policy: MaskPolicy | None = None,
    ledger: ToolOutputLedger | None = None,
) -> MaskOutcome:
    """Replace every tool result that is old enough by a stub.

    Whether the result is worth applying (the threshold and the minimum gain) is
    the caller's decision; see :attr:`MaskOutcome.freed_tokens`.

    Args:
        messages: The history, oldest first.
        count: Token counter for the before and after sizes.
        policy: What to leave alone; the defaults if ``None``.
        ledger: Exit codes and spill paths recorded while the tools ran.

    Returns:
        The masked history. ``messages`` unchanged (and ``masked_results`` 0) if
        nothing qualifies.
    """
    policy = policy if policy is not None else MaskPolicy()
    history = tuple(messages)
    results = [index for index, message in enumerate(history) if isinstance(message, ToolMessage)]
    errors = [
        index
        for index in results
        if isinstance(message := history[index], ToolMessage) and message.is_error
    ]
    protected = _recent(history, results, policy, count)
    if policy.keep_recent_errors > 0:
        protected.update(errors[-policy.keep_recent_errors :])
    calls = _calls_by_result(history)
    masked = list(history)
    changed = 0
    for index in results:
        message = history[index]
        if index in protected or not isinstance(message, ToolMessage):
            continue
        text = message.text
        if is_stub(text):
            continue
        call = calls.get(index)
        facts = output_facts(message, call, ledger=ledger, shell_tools=policy.shell_tools)
        if facts.pinned:
            continue
        note = output_note(call, text, shell_tools=policy.shell_tools, read_tools=policy.read_tools)
        stub = render_stub(call_label(call, policy.max_label_chars), replace(facts, note=note))
        if len(stub.encode("utf-8")) >= len(text.encode("utf-8")):
            continue
        masked[index] = ToolMessage.from_text(message.tool_call_id, stub, is_error=message.is_error)
        changed += 1
    before = count(history)
    if changed == 0:
        return MaskOutcome(history, 0, before, before)
    after = tuple(masked)
    return MaskOutcome(after, changed, before, count(after))
