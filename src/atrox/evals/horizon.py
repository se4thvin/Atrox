"""Long-horizon figures of one run: what context management did and what it cost.

The ``long-horizon`` suite makes sessions long, so the pass rate alone says little:
a run can pass after five compactions and twenty re-reads, or fail because a fact
did not survive a compaction. :class:`HorizonTally` reads these figures from the
run's trace, next to the general counters of ``atrox.tracing.MetricsCollector``
(which counts compactions, failed compactions and maskings):

* ``cache_breaks``: ``warning`` events with the codes ``context.cache_break`` or
  ``context.prompt_shrank``, i.e. prompt-cache breaks that masking or compaction
  did not explain. A server that reports no cached tokens (LM Studio) can only
  show the second.
* ``capped_outputs``: tool results cut by the tier-0 cap (their full output went
  to the spill directory).
* ``spill_reads``: calls that read a file in the spill directory
  (``.agent/logs/out``): ``read`` or ``grep`` of such a path, or a bash ``cat``,
  ``head``, ``tail``, ``nl``, ``less``, ``more``, ``sed``, ``grep``, ``rg`` or
  ``awk`` with such a path as an argument. Listing or writing there does not count.
* ``rereads`` and ``reread_tokens``: calls that read a file again *because the
  context was rewritten*, and the estimated tokens of their results. A read (the
  ``read`` tool, or a bash printer as above, ``sed -n`` included) counts if most
  of the lines it shows were shown before a masking or compaction that has
  happened since, and the agent has not changed the file since. Lines are
  tracked per file: the ``read`` tool's page is the range of its numbered lines,
  a bash printer shows the whole file. So paging on to lines not yet seen is
  not a re-read (#109), and neither are: reading twice before any masking, and
  checking a file after changing it, with ``write``/``edit``, ``sed -i``, a
  ``>``/``>>`` redirection, ``tee``, or an inline Python ``open(..., 'w')`` /
  ``write_text`` with a literal path (:func:`bash_written_paths`), also in the
  same command line.
* ``peak_prompt_tokens``: the largest prompt of one model request the server
  counted.

``verify.sh`` reports the *retention facts* of a task, facts the agent saw early
and that are gone from the workspace by the end (a briefing that deleted itself,
a key a tool consumed): one line per fact, ``FACT kept <name>``, ``FACT lost
<name>`` or ``FACT n/a <name>`` (the agent never got to the step that needs it).
See :func:`parse_facts`.
"""

import posixpath
import re
import shlex
from dataclasses import dataclass, field
from typing import Any, Final, Literal

from atrox.context import CACHE_BREAK, DEFAULT_SPILL_DIR, PROMPT_SHRANK
from atrox.events import (
    CompactionCompleted,
    ContextMaskApplied,
    Envelope,
    ModelResponseComplete,
    ToolCallCompleted,
    ToolCallRequested,
    WarningEvent,
)
from atrox.providers import estimate_output_tokens

__all__ = [
    "CACHE_WARNING_CODES",
    "FactReport",
    "HorizonTally",
    "bash_read_paths",
    "bash_spill_reads",
    "bash_written_paths",
    "parse_facts",
]

CACHE_WARNING_CODES: Final[frozenset[str]] = frozenset({CACHE_BREAK, PROMPT_SHRANK})
"""Warning codes counted as cache breaks."""

_READ_TOOL: Final[str] = "read"
_GREP_TOOL: Final[str] = "grep"
_BASH_TOOL: Final[str] = "bash"
_WRITERS: Final[frozenset[str]] = frozenset({"write", "edit"})
_PRINTERS: Final[frozenset[str]] = frozenset({"cat", "head", "tail", "nl", "less", "more"})
_SEARCHERS: Final[frozenset[str]] = frozenset({"sed", "grep", "rg", "awk"})
_SEGMENT_SPLIT: Final[re.Pattern[str]] = re.compile(r"&&|\|\||[;|&\n]")
_WORKSPACE_PREFIX: Final[str] = "/workspace/"
# A numbered line of the read tool (atrox.tools.read): `12<TAB>text`.
_NUMBERED_LINE: Final[re.Pattern[str]] = re.compile(r"^(\d+)\t", re.MULTILINE)
# An open end: a bash printer shows the whole file, a page of unknown length runs on.
_OPEN_END: Final[int] = 10**9
# A read is a re-read when at least this share of its lines was seen before.
_REREAD_SHARE: Final[tuple[int, int]] = (1, 2)
# Bash forms that write a file: `> f`, `>> f`, `>f` (not `2>&1`, not /dev/...).
_REDIRECT_TARGET: Final[re.Pattern[str]] = re.compile(r"^(?:\d?>>?|&>>?)(?P<target>[^&>].*)?$")
# Inline Python that writes a file named by a literal.
_PY_WRITES: Final[re.Pattern[str]] = re.compile(
    r"""\bopen\(\s*(?:r|f)?['"](?P<open>[^'"\n]+)['"]\s*,\s*['"][wax]"""
    r"""|\bPath\(\s*['"](?P<path>[^'"\n]+)['"]\s*\)\s*\.\s*write_(?:text|bytes)\("""
)
_FACT_LINE: Final[re.Pattern[str]] = re.compile(r"^FACT (kept|lost|n/a) (\S.*?)\s*$", re.MULTILINE)

FactVerdict = Literal["kept", "lost", "n/a"]


@dataclass(frozen=True, slots=True)
class FactReport:
    """The retention facts ``verify.sh`` reported.

    Attributes:
        kept: Names of the facts that survived, in the order reported.
        lost: Names of the facts the agent needed and no longer had.
        unattempted: Names of the facts whose step the agent never reached
            (``n/a``): neither kept nor lost.
    """

    kept: tuple[str, ...] = ()
    lost: tuple[str, ...] = ()
    unattempted: tuple[str, ...] = ()


def parse_facts(verify_output: str) -> FactReport:
    """Return the ``FACT kept|lost|n/a <name>`` lines of ``verify_output``.

    A fact reported more than once counts once, by its last report.
    """
    verdicts: dict[str, str] = {}
    for verdict, name in _FACT_LINE.findall(verify_output):
        verdicts.pop(name, None)
        verdicts[name] = verdict

    def names(wanted: str) -> tuple[str, ...]:
        return tuple(name for name, verdict in verdicts.items() if verdict == wanted)

    return FactReport(kept=names("kept"), lost=names("lost"), unattempted=names("n/a"))


def _workspace_path(path: str) -> str:
    """The path relative to the workspace, normalised (``/workspace/./a`` is ``a``)."""
    relative = path.strip().removeprefix(_WORKSPACE_PREFIX)
    return posixpath.normpath(relative) if relative else relative


def _redirection(word: str) -> bool:
    return word[:1] in "<>" or word[:2] in ("1>", "2>", "&>")


def _simple_commands(command: str) -> list[list[str]]:
    """Split a shell command into simple commands (words, redirections cut off)."""
    found: list[list[str]] = []
    for segment in _SEGMENT_SPLIT.split(command):
        try:
            words = shlex.split(segment, comments=True)
        except ValueError:
            continue
        cut = next((i for i, word in enumerate(words) if _redirection(word)), None)
        if words[:cut]:
            found.append(words[:cut])
    return found


def _printed_paths(words: list[str]) -> list[str]:
    """Return the files one simple command prints, if it is a known file printer."""
    command, args = words[0].rsplit("/", 1)[-1], words[1:]
    if command == "sed":
        if "-n" not in args:
            return []
        operands = [arg for arg in args if not arg.startswith("-")]
        return operands[1:]  # the first operand is the script
    if command in _PRINTERS:
        return [arg for arg in args if not arg.startswith("-") and not arg.isdigit()]
    return []


def bash_read_paths(command: str) -> frozenset[str]:
    """Return the files a shell command prints with a plain file printer.

    Recognises ``cat``, ``head``, ``tail``, ``nl``, ``less``, ``more`` and
    ``sed -n`` in each simple command of ``command``; paths are made relative to
    the workspace. Redirections and anything unparsable are skipped.
    """
    return frozenset(
        _workspace_path(path)
        for words in _simple_commands(command)
        for path in _printed_paths(words)
    )


def _sed_in_place_files(args: list[str]) -> list[str]:
    """The files ``sed -i`` changes: its operands after the script."""
    if not any(arg.startswith(("-i", "--in-place")) for arg in args):
        return []
    operands: list[str] = []
    scripted = False
    index = 0
    while index < len(args):
        arg = args[index]
        index += 1
        if arg in ("-e", "--expression", "-f", "--file"):
            scripted = True
            index += 1  # the script, or the file it is in
        elif not arg.startswith("-"):
            operands.append(arg)
    return operands if scripted else operands[1:]


def bash_written_paths(command: str) -> frozenset[str]:
    """Return the files a shell command line visibly writes.

    ``sed -i`` operands, ``tee`` arguments, the targets of ``>`` and ``>>``
    (devices left out), and files an inline Python program opens for writing or
    writes with ``Path(...).write_text`` when the path is a literal. Paths are
    made relative to the workspace. What a script or a program writes otherwise
    is not seen.
    """
    found: list[str] = []
    for segment in _SEGMENT_SPLIT.split(command):
        try:
            words = shlex.split(segment, comments=True)
        except ValueError:
            continue
        if not words:
            continue
        name = words[0].rsplit("/", 1)[-1]
        if name == "sed":
            found.extend(_sed_in_place_files(words[1:]))
        elif name == "tee":
            found.extend(arg for arg in words[1:] if not arg.startswith("-"))
        for index, word in enumerate(words):
            redirect = _REDIRECT_TARGET.match(word)
            if redirect is None:
                continue
            target = redirect.group("target")
            if target is None and index + 1 < len(words):
                target = words[index + 1]
            if target:
                found.append(target)
    for match in _PY_WRITES.finditer(command):
        found.append(match.group("open") or match.group("path"))
    return frozenset(
        _workspace_path(path) for path in found if path and not path.startswith("/dev/")
    )


def _page_range(content: str, arguments: dict[str, Any] | None) -> tuple[int, int]:
    """The lines a ``read`` result shows: its numbered lines, else what was asked for."""
    numbers = [int(number) for number in _NUMBERED_LINE.findall(content)]
    if numbers:
        return min(numbers), max(numbers)
    args = arguments if isinstance(arguments, dict) else {}
    offset, limit = args.get("offset"), args.get("limit")
    start = max(1, offset) if isinstance(offset, int) else 1
    end = start + limit - 1 if isinstance(limit, int) and limit > 0 else _OPEN_END
    return start, end


def _within(lines: tuple[int, int], ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """The parts of ``lines`` that ``ranges`` cover, sorted and joined."""
    start, end = lines
    parts: list[tuple[int, int]] = []
    for first, last in sorted(ranges):
        low, high = max(start, first), min(end, last)
        if low > high:
            continue
        if parts and low <= parts[-1][1] + 1:
            parts[-1] = (parts[-1][0], max(parts[-1][1], high))
        else:
            parts.append((low, high))
    return parts


def _count(ranges: list[tuple[int, int]]) -> int:
    return sum(high - low + 1 for low, high in ranges)


def _forgotten(
    lines: tuple[int, int], before: list[tuple[int, int]], since: list[tuple[int, int]]
) -> int:
    """How many of ``lines`` were shown before the latest rewrite and not since."""
    old = _within(lines, before)
    return _count(old) - sum(_count(_within(part, since)) for part in old)


def bash_spill_reads(command: str) -> bool:
    """Whether a shell command reads a file in the spill directory.

    True if a simple command is a file printer (as in :func:`bash_read_paths`) or
    ``sed``, ``grep``, ``rg`` or ``awk``, and one of its arguments is in the spill
    directory. ``ls``, ``wc``, writing there and the like do not count.
    """
    for words in _simple_commands(command):
        name = words[0].rsplit("/", 1)[-1]
        reader = name in _PRINTERS or name in _SEARCHERS
        if reader and any(DEFAULT_SPILL_DIR in arg for arg in words[1:]):
            return True
    return False


def _tool_path(arguments: dict[str, Any] | None) -> str | None:
    if not isinstance(arguments, dict):
        return None
    path = arguments.get("path")
    return _workspace_path(path) if isinstance(path, str) and path else None


@dataclass(slots=True)
class HorizonTally:
    """Counts the long-horizon figures of one session from its trace, event by event."""

    cache_breaks: int = 0
    capped_outputs: int = 0
    spill_reads: int = 0
    rereads: int = 0
    reread_tokens: int = 0
    peak_prompt_tokens: int | None = None
    _rewrites: int = 0
    # Per file: the line ranges shown, each with the number of rewrites before it.
    _seen: dict[str, list[tuple[int, int, int]]] = field(default_factory=dict)
    _pending_rereads: set[str] = field(default_factory=set)
    # `read` calls waiting for their result (the page's range is in it).
    _pending_pages: dict[str, tuple[str, dict[str, Any] | None]] = field(default_factory=dict)

    def observe(self, envelope: Envelope) -> None:
        """Count one trace event."""
        event = envelope.event
        if isinstance(event, ToolCallRequested):
            self._count_request(event)
        elif isinstance(event, ToolCallCompleted):
            if event.capped:
                self.capped_outputs += 1
            call_id = str(event.tool_call_id)
            page = self._pending_pages.pop(call_id, None)
            if page is not None and not event.is_error:
                path, arguments = page
                if self._shown(path, _page_range(event.content, arguments)):
                    self._pending_rereads.add(call_id)
            if call_id in self._pending_rereads:
                self._pending_rereads.discard(call_id)
                self.rereads += 1
                self.reread_tokens += estimate_output_tokens(event.content)
        elif isinstance(event, (ContextMaskApplied, CompactionCompleted)):
            self._rewrites += 1
        elif isinstance(event, ModelResponseComplete):
            prompt = event.usage.input_tokens
            peak = self.peak_prompt_tokens
            if prompt is not None and (peak is None or prompt > peak):
                self.peak_prompt_tokens = prompt
        elif isinstance(event, WarningEvent) and event.code in CACHE_WARNING_CODES:
            self.cache_breaks += 1

    def _shown(self, path: str, lines: tuple[int, int] | None) -> bool:
        """Record that ``lines`` of ``path`` were shown; say whether that is a re-read.

        A line counts as forgotten if it was shown before the latest masking or
        compaction and not since (what was shown since is still in the
        context). ``None`` is the whole file (a bash printer): a re-read if any
        of it was forgotten. A page is a re-read if at least half of its lines
        were. A file changed since is no longer tracked
        (:meth:`_count_request`), so reading it is a check.
        """
        seen = self._seen.setdefault(path, [])
        before = [(start, end) for start, end, at in seen if at < self._rewrites]
        since = [(start, end) for start, end, at in seen if at == self._rewrites]
        whole = lines is None
        page = lines if lines is not None else (1, _OPEN_END)
        seen.append((*page, self._rewrites))
        if not before:
            return False
        if page[1] == _OPEN_END:  # unknown length: as far as anything was seen
            page = (page[0], max(page[0], *(end for _, end in before)))
        forgotten = _forgotten(page, before, since)
        if whole:
            return forgotten > 0
        numerator, denominator = _REREAD_SHARE
        return forgotten * denominator >= (page[1] - page[0] + 1) * numerator

    def _count_request(self, event: ToolCallRequested) -> None:
        arguments = event.arguments
        if event.name in _WRITERS:
            path = _tool_path(arguments)
            if path is not None:
                # Changed: the agent knows what is in it; a later read is a check.
                self._seen.pop(path, None)
            return
        if event.name in (_READ_TOOL, _GREP_TOOL):
            path = _tool_path(arguments)
            if path is None:
                return
            if path.startswith(DEFAULT_SPILL_DIR):
                self.spill_reads += 1
            if event.name == _READ_TOOL:
                # Counted when the result shows which lines the page holds.
                self._pending_pages[str(event.tool_call_id)] = (path, arguments)
            return
        if event.name != _BASH_TOOL or not isinstance(arguments, dict):
            return
        command = arguments.get("command")
        if not isinstance(command, str):
            return
        if bash_spill_reads(command):
            self.spill_reads += 1
        written = bash_written_paths(command)
        for path in written:
            self._seen.pop(path, None)
        again = False
        for path in sorted(bash_read_paths(command)):
            again = self._shown(path, None) or again
        if again:
            self._pending_rereads.add(str(event.tool_call_id))

    def fields(self) -> dict[str, Any]:
        """Return the :class:`~atrox.evals.results.RunRecord` fields counted here."""
        return {
            "cache_breaks": self.cache_breaks,
            "capped_outputs": self.capped_outputs,
            "spill_reads": self.spill_reads,
            "rereads": self.rereads,
            "reread_tokens": self.reread_tokens,
            "peak_prompt_tokens": self.peak_prompt_tokens,
        }
