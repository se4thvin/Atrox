"""Long-horizon figures of one run: what context management did and what it cost.

The ``long-horizon`` suite exists to push sessions past one context window, so the
pass rate alone says little: a run can pass after five compactions and twenty
re-reads, or fail because a fact did not survive a compaction. :class:`HorizonTally`
reads them from the run's trace, alongside the general counters of
``atrox.tracing.MetricsCollector`` (which counts compactions, failed compactions and
maskings):

* ``cache_breaks``: ``warning`` events with the codes ``context.cache_break`` or
  ``context.prompt_shrank``, i.e. prompt-cache breaks that masking or compaction
  did not explain. A server that reports no cached tokens (LM Studio) can only
  show the second.
* ``capped_outputs``: tool results cut by the tier-0 cap (their full output went
  to the spill directory).
* ``spill_reads``: tool calls whose arguments name the spill directory
  (``.agent/logs/out``): the agent paging a spilled output.
* ``rereads`` and ``reread_tokens``: calls that read a file again that the run had
  read before, and the estimated tokens of their results. A ``read`` call counts if
  an earlier ``read`` had the same path, offset and limit; a ``bash`` call counts
  if it prints a file read before (``cat``, ``head``, ``tail``, ``nl``, ``less``,
  ``more`` or ``sed -n`` with a file argument; other commands are not looked at).
  After masking and compaction an agent has to read again what it no longer has;
  this is the price of that, in tokens that were already paid for once.
* ``peak_prompt_tokens``: the largest prompt of one model request the server
  counted.

``verify.sh`` can report whether the facts a task planted early survived until
the end: one line per fact, ``FACT kept <name>`` or ``FACT lost <name>``
(:func:`parse_facts`).
"""

import json
import re
import shlex
from dataclasses import dataclass, field
from typing import Any, Final

from atrox.context import CACHE_BREAK, DEFAULT_SPILL_DIR, PROMPT_SHRANK
from atrox.events import (
    Envelope,
    ModelResponseComplete,
    ToolCallCompleted,
    ToolCallRequested,
    WarningEvent,
)
from atrox.providers import estimate_output_tokens

__all__ = ["CACHE_WARNING_CODES", "FactReport", "HorizonTally", "bash_read_paths", "parse_facts"]

CACHE_WARNING_CODES: Final[frozenset[str]] = frozenset({CACHE_BREAK, PROMPT_SHRANK})
"""Warning codes counted as cache breaks."""

_READ_TOOL: Final[str] = "read"
_BASH_TOOL: Final[str] = "bash"
_PRINTERS: Final[frozenset[str]] = frozenset({"cat", "head", "tail", "nl", "less", "more"})
_SEGMENT_SPLIT: Final[re.Pattern[str]] = re.compile(r"&&|\|\||[;|&\n]")
_WORKSPACE_PREFIX: Final[str] = "/workspace/"
_FACT_LINE: Final[re.Pattern[str]] = re.compile(r"^FACT (kept|lost) (\S.*?)\s*$", re.MULTILINE)


@dataclass(frozen=True, slots=True)
class FactReport:
    """The facts ``verify.sh`` reported.

    Attributes:
        kept: Names of the facts that survived, in the order reported.
        lost: Names of the facts that did not.
    """

    kept: tuple[str, ...] = ()
    lost: tuple[str, ...] = ()


def parse_facts(verify_output: str) -> FactReport:
    """Return the ``FACT kept|lost <name>`` lines of ``verify_output``.

    A fact reported more than once counts once, by its last report.
    """
    verdicts: dict[str, bool] = {}
    for verdict, name in _FACT_LINE.findall(verify_output):
        verdicts.pop(name, None)
        verdicts[name] = verdict == "kept"
    return FactReport(
        kept=tuple(name for name, ok in verdicts.items() if ok),
        lost=tuple(name for name, ok in verdicts.items() if not ok),
    )


def _read_key(arguments: dict[str, Any] | None) -> tuple[str, str, str] | None:
    """Return what a ``read`` call read: path (relative to the workspace), offset, limit."""
    if not isinstance(arguments, dict):
        return None
    path = arguments.get("path")
    if not isinstance(path, str) or not path:
        return None
    return _workspace_path(path), str(arguments.get("offset", "")), str(arguments.get("limit", ""))


def _workspace_path(path: str) -> str:
    return path.removeprefix(_WORKSPACE_PREFIX).removeprefix("./")


def _redirection(word: str) -> bool:
    return word[:1] in "<>" or word[:2] in ("1>", "2>", "&>")


def _segment_paths(words: list[str]) -> list[str]:
    """Return the files one simple command prints, if it is a known file printer."""
    if not words:
        return []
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
    paths: set[str] = set()
    for segment in _SEGMENT_SPLIT.split(command):
        try:
            words = shlex.split(segment, comments=True)
        except ValueError:
            continue
        cut = next((i for i, word in enumerate(words) if _redirection(word)), None)
        for path in _segment_paths(words[:cut]):
            paths.add(_workspace_path(path))
    return frozenset(paths)


def _names_spill(arguments: dict[str, Any] | None) -> bool:
    if arguments is None:
        return False
    return DEFAULT_SPILL_DIR in json.dumps(arguments, ensure_ascii=False)


@dataclass(slots=True)
class HorizonTally:
    """Counts the long-horizon figures of one session from its trace, event by event."""

    cache_breaks: int = 0
    capped_outputs: int = 0
    spill_reads: int = 0
    rereads: int = 0
    reread_tokens: int = 0
    peak_prompt_tokens: int | None = None
    _seen_ranges: set[tuple[str, str, str]] = field(default_factory=set)
    _seen_paths: set[str] = field(default_factory=set)
    _pending_rereads: set[str] = field(default_factory=set)

    def observe(self, envelope: Envelope) -> None:
        """Count one trace event."""
        event = envelope.event
        if isinstance(event, ToolCallRequested):
            if _names_spill(event.arguments):
                self.spill_reads += 1
            self._count_read(event)
        elif isinstance(event, ToolCallCompleted):
            if event.capped:
                self.capped_outputs += 1
            call_id = str(event.tool_call_id)
            if call_id in self._pending_rereads:
                self._pending_rereads.discard(call_id)
                self.reread_tokens += estimate_output_tokens(event.content)
        elif isinstance(event, ModelResponseComplete):
            prompt = event.usage.input_tokens
            peak = self.peak_prompt_tokens
            if prompt is not None and (peak is None or prompt > peak):
                self.peak_prompt_tokens = prompt
        elif isinstance(event, WarningEvent) and event.code in CACHE_WARNING_CODES:
            self.cache_breaks += 1

    def _count_read(self, event: ToolCallRequested) -> None:
        again = False
        if event.name == _READ_TOOL:
            key = _read_key(event.arguments)
            if key is None:
                return
            again = key in self._seen_ranges
            self._seen_ranges.add(key)
            self._seen_paths.add(key[0])
        elif event.name == _BASH_TOOL and isinstance(event.arguments, dict):
            command = event.arguments.get("command")
            if not isinstance(command, str):
                return
            paths = bash_read_paths(command)
            again = bool(paths & self._seen_paths)
            self._seen_paths.update(paths)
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
