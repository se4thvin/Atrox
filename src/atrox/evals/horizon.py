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
  ``read`` tool, or a bash printer as above, ``sed -n`` included) of a path counts
  if the path was read before, a masking or compaction happened since that read,
  and the agent has not written or edited the path since. Checking a file after
  editing it, or reading it twice before any masking, is not a re-read.
* ``peak_prompt_tokens``: the largest prompt of one model request the server
  counted.

``verify.sh`` reports the *retention facts* of a task, facts the agent saw early
and that are gone from the workspace by the end (a briefing that deleted itself,
a key a tool consumed): one line per fact, ``FACT kept <name>``, ``FACT lost
<name>`` or ``FACT n/a <name>`` (the agent never got to the step that needs it).
See :func:`parse_facts`.
"""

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
    return path.removeprefix(_WORKSPACE_PREFIX).removeprefix("./")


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
    _read_at: dict[str, int] = field(default_factory=dict)
    _pending_rereads: set[str] = field(default_factory=set)

    def observe(self, envelope: Envelope) -> None:
        """Count one trace event."""
        event = envelope.event
        if isinstance(event, ToolCallRequested):
            self._count_request(event)
        elif isinstance(event, ToolCallCompleted):
            if event.capped:
                self.capped_outputs += 1
            call_id = str(event.tool_call_id)
            if call_id in self._pending_rereads:
                self._pending_rereads.discard(call_id)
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

    def _count_request(self, event: ToolCallRequested) -> None:
        arguments = event.arguments
        paths: frozenset[str] = frozenset()
        spill = False
        if event.name in _WRITERS:
            path = _tool_path(arguments)
            if path is not None:
                # Written: the agent knows what is in it; a later read is a check.
                self._read_at.pop(path, None)
            return
        if event.name in (_READ_TOOL, _GREP_TOOL):
            path = _tool_path(arguments)
            if path is None:
                return
            spill = path.startswith(DEFAULT_SPILL_DIR)
            if event.name == _READ_TOOL:
                paths = frozenset({path})
        elif event.name == _BASH_TOOL and isinstance(arguments, dict):
            command = arguments.get("command")
            if not isinstance(command, str):
                return
            spill = bash_spill_reads(command)
            paths = bash_read_paths(command)
        if spill:
            self.spill_reads += 1
        again = any(
            path in self._read_at and self._read_at[path] < self._rewrites for path in paths
        )
        for path in paths:
            self._read_at[path] = self._rewrites
        if again:
            self.rereads += 1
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
