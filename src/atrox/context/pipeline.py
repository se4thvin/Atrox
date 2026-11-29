"""The tier-0 output pipeline: clean, spill, cap.

Every tool result goes through :meth:`OutputPipeline.process` before it is
appended to history (``docs/ARCHITECTURE.md`` section 6.4, ``docs/DESIGN.md``
section 6):

1. The raw bytes are stored through an :class:`~atrox.context.spill.OutputSink`.
   Every output that is not empty is stored, also a short one, so that masking
   (tier 1) can later replace any result by a pointer to its file.
2. The output is decoded and cleaned (:mod:`atrox.context.cleaning`): escape
   sequences and redraws go, identical lines are counted. What a terminal
   would show at the end is all still there.
3. If it is larger than ``ContextConfig.tool_output_cap_tokens``, runs of
   near-identical lines (progress printed line by line) are collapsed.
4. If it is still larger, the head and the tail are kept, cut at line ends, and
   a footer says where the full output is and how to page it. After a failed
   command, lines of the omitted middle that look like errors are quoted with
   their line numbers.

The result is a pure function of the arguments and the path the sink returns: the
same input gives the same bytes, so a replayed session produces the same prompt.
Line numbers in markers and in the footer are those of the raw, spilled output.

Token counts are estimates (:mod:`atrox.context.estimate`). For the default
estimator the kept text never exceeds the cap, except when the cap is smaller
than the footer and the omission marker alone (about 150 tokens).
"""

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any, Final

from atrox.context.cleaning import (
    IDENTICAL_RUN_MIN,
    SIMILAR_RUN_MIN,
    CleanedOutput,
    CleanLine,
    clean_lines,
    decode_output,
    line_shape,
    looks_binary,
    plain_lines,
)
from atrox.context.estimate import TokenEstimator, estimate_output_tokens
from atrox.context.spill import OutputSink
from atrox.core import ContextConfig, ToolResult

__all__ = ["OutputLimits", "OutputPipeline", "ProcessedOutput"]

# Lines that usually say what went wrong. Matched on cleaned lines of the omitted
# middle, and only after a non-zero exit, so a few false positives cost little.
_ERROR_LINE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:error|exception|fatal|panic(?:ked)?|failed|failure|abort(?:ed|ing)?|denied"
    r"|segmentation fault|core dumped|killed|undefined reference|unresolved"
    r"|cannot|could not|unable to|no such file|not found)\b"
    r"|\w(?:Error|Exception)\b"
    r"|\bTraceback\b"
    r"|^E(?::|\s{2,})"
    r"|\bERR!"
    r"|^\s*(?:FAIL|not ok)\b",
    re.IGNORECASE,
)
# The lines among them that name a cause, quoted first: assertion and exception
# lines, compiler and tool errors. `FAILED`, `not found` and the like only say
# that something went wrong, and there can be hundreds of them.
_CAUSE_LINE: Final[re.Pattern[str]] = re.compile(
    r"^E(?::|\s)|\bTraceback\b|\w(?:Error|Exception)\b|\b(?:error|fatal|panic(?:ked)?)\b"
    r"|\bERR!",
    re.IGNORECASE,
)
# A line longer than 1/8 of the budget is shortened in the middle; never to fewer
# tokens than this.
_LINE_FRACTION: Final[int] = 8
_MIN_LINE_TOKENS: Final[int] = 16
_MIN_CLIP_CHARS: Final[int] = 16

PINNED_METADATA_KEY: Final[str] = "pinned"
"""``ToolResult.metadata`` key a tool sets to ``True`` on a result that is lasting
guidance for the rest of the session (the instructions of a skill). The context
layer honours it twice: tier 0 caps the result at
``ContextConfig.pinned_output_cap_tokens`` instead of ``tool_output_cap_tokens``,
and tier 1 never replaces it by a stub. Compaction (tier 2) may still summarise
it."""


@dataclass(frozen=True, slots=True)
class OutputLimits:
    """Tuning of the output pipeline; the token cap itself is in ``ContextConfig``.

    Attributes:
        head_percent: Share of the cap given to the first lines. The last lines
            get what is left after the head, the footer and the error lines:
            about 60 to 65 percent.
        error_percent: Share of the cap that quoted error lines may use after a
            non-zero exit. What they do not use goes to the tail.
        max_error_lines: Most error lines quoted from the omitted middle.
        max_error_line_chars: Longest quoted error line; longer ones are cut.
        identical_run_min: Shortest run of identical lines that is collapsed.
        similar_run_min: Shortest run of near-identical lines that is collapsed.
        max_clean_bytes: Outputs larger than this are not cleaned in full: only
            the first third and the last two thirds of this many bytes are looked
            at, and the bytes between them count as omitted. The spill still holds
            everything. Bounds the time spent on a runaway command.
    """

    head_percent: int = 30
    error_percent: int = 15
    max_error_lines: int = 10
    max_error_line_chars: int = 240
    identical_run_min: int = IDENTICAL_RUN_MIN
    similar_run_min: int = SIMILAR_RUN_MIN
    max_clean_bytes: int = 4 * 1024 * 1024

    def __post_init__(self) -> None:
        """Reject limits that cannot work."""
        if not 0 <= self.head_percent <= 100 - self.error_percent or self.error_percent < 0:
            raise ValueError("head_percent and error_percent must be shares of 100")
        # A collapsed run of similar lines is three lines long, of identical lines one.
        if self.identical_run_min < 2 or self.similar_run_min < 4:  # noqa: PLR2004
            raise ValueError("identical_run_min must be >= 2 and similar_run_min >= 4")
        if self.max_clean_bytes < 1 or self.max_error_lines < 0 or self.max_error_line_chars < 1:
            raise ValueError("limits must be positive")


@dataclass(frozen=True, slots=True)
class ProcessedOutput:
    """A tool output as the model will see it, with what was done to it.

    Attributes:
        text: The text for the model. Empty when the tool wrote nothing.
        original_lines: Lines in the raw output.
        original_bytes: Bytes in the raw output.
        original_tokens: Estimated tokens of the raw output (extrapolated from
            the part that was looked at when the output exceeded
            ``OutputLimits.max_clean_bytes``).
        kept_tokens: Estimated tokens of ``text``.
        spill_path: Where the raw output was saved, as the model's tools see it;
            ``None`` if there was no sink, nothing to save, or saving failed.
        spill_error: Why saving failed, if it did. Not shown to the model.
        truncated: Whether ``text`` leaves out part of the output because of the
            cap (or because the output is binary).
        binary: Whether the output was binary data, replaced by a notice.
        omitted_lines: Raw lines cut by the cap.
        identical_collapsed: Raw lines folded into ``(repeated Nx)``.
        similar_collapsed: Raw lines dropped from runs of near-identical lines.
        error_lines: Raw line numbers of the error lines quoted from the cut.
    """

    text: str
    original_lines: int
    original_bytes: int
    original_tokens: int
    kept_tokens: int
    spill_path: str | None = None
    spill_error: str | None = None
    truncated: bool = False
    binary: bool = False
    omitted_lines: int = 0
    identical_collapsed: int = 0
    similar_collapsed: int = 0
    error_lines: tuple[int, ...] = ()

    def metadata(self) -> dict[str, Any]:
        """Return the facts as JSON-compatible ``ToolResult.metadata`` entries.

        ``raw_output_path`` and ``capped`` carry the names the ``tool.completed``
        event uses. Keys are always the same; absent values are ``None``.
        """
        return {
            "raw_output_path": self.spill_path,
            "capped": self.truncated,
            "binary": self.binary,
            "original_lines": self.original_lines,
            "original_bytes": self.original_bytes,
            "original_tokens": self.original_tokens,
            "kept_tokens": self.kept_tokens,
            "omitted_lines": self.omitted_lines,
            "identical_collapsed": self.identical_collapsed,
            "similar_collapsed": self.similar_collapsed,
            "error_lines": list(self.error_lines),
            "spill_error": self.spill_error,
        }

    def to_tool_result(self, *, is_error: bool = False, **metadata: Any) -> ToolResult:
        """Build the ``ToolResult`` for this output.

        Args:
            is_error: Whether the tool failed.
            **metadata: More metadata, e.g. ``exit_code``; wins over the
                pipeline's own entries.
        """
        return ToolResult(
            content=self.text, is_error=is_error, metadata={**self.metadata(), **metadata}
        )


@dataclass(frozen=True, slots=True)
class _Totals:
    """Facts about the raw output that the footer reports."""

    lines: int
    size: int
    tokens: int


@dataclass(frozen=True, slots=True)
class _Cut:
    """Which cleaned lines are shown: ``[0, head)`` and ``[tail, len)``.

    ``quoted`` are the indexes of the error lines quoted from between them, out
    of ``found`` that look like errors. ``unscanned`` says that the command
    failed and part of the cut was never read (output over ``max_clean_bytes``).
    """

    head: int
    tail: int
    quoted: tuple[int, ...] = ()
    found: int = 0
    unscanned: bool = False


class OutputPipeline:
    """Turns raw tool output into what enters history.

    Stateless apart from its configuration; one instance serves a whole session.
    :meth:`process` blocks while the sink writes, so async code calls it through
    ``asyncio.to_thread``.

    Args:
        config: The context configuration; ``tool_output_cap_tokens`` is the cap.
        sink: Where raw output is spilled. ``None`` keeps nothing (the footer
            then says so).
        estimator: Token estimator; pass a tokenizer-backed one if the active
            model profile has it.
        limits: Tuning; the defaults follow ``docs/DESIGN.md``.
    """

    def __init__(
        self,
        config: ContextConfig,
        sink: OutputSink | None = None,
        *,
        estimator: TokenEstimator = estimate_output_tokens,
        limits: OutputLimits | None = None,
    ) -> None:
        """Create a pipeline; see the class docstring for the arguments."""
        self._config: Final[ContextConfig] = config
        self._cap: Final[int] = config.tool_output_cap_tokens
        self._pinned_cap: Final[int] = max(self._cap, config.pinned_output_cap_tokens)
        self._sink: Final[OutputSink | None] = sink
        self._estimate: Final[TokenEstimator] = estimator
        self._limits: Final[OutputLimits] = limits if limits is not None else OutputLimits()

    def process(
        self,
        output_id: str,
        raw: bytes | str,
        *,
        exit_code: int | None = None,
        clean: bool = True,
        pinned: bool = False,
    ) -> ProcessedOutput:
        """Clean, spill and cap one tool output.

        Args:
            output_id: Id of the output; names the spill. Must be unique in the
                session and generated by the harness: a model's own tool call
                ids repeat, and the sink refuses to replace an earlier output
                (the result then carries ``spill_error``).
            raw: Everything the tool wrote. Text is spilled as UTF-8.
            exit_code: Exit status of the command, if the tool ran one. Anything
                but ``None`` and 0 turns on error-line extraction, so a tool
                that runs commands must always pass it.
            clean: ``False`` skips terminal cleaning and line collapsing, for
                output that must stay verbatim (file content). Decoding, the
                binary check and the cap still apply.
            pinned: ``True`` for a result marked with ``PINNED_METADATA_KEY``:
                the cap is ``ContextConfig.pinned_output_cap_tokens``.

        Returns:
            The text for the model and the facts about it.

        Raises:
            ValueError: If the sink rejects ``output_id``.
        """
        if pinned and self._pinned_cap != self._cap:
            # The same pipeline with the larger cap; nothing else differs.
            roomy = OutputPipeline(
                self._config.model_copy(update={"tool_output_cap_tokens": self._pinned_cap}),
                self._sink,
                estimator=self._estimate,
                limits=self._limits,
            )
            return roomy.process(output_id, raw, exit_code=exit_code, clean=clean)
        data = raw.encode("utf-8", errors="replace") if isinstance(raw, str) else raw
        if not data:
            return ProcessedOutput("", 0, 0, 0, 0)
        path, spill_error = self._spill(output_id, data)
        head_bytes, tail_bytes, tail_line = _window(data, self._limits.max_clean_bytes)
        windowed = len(head_bytes) < len(data)
        head_text = decode_output(head_bytes)
        tail_text = decode_output(tail_bytes)
        seen_tokens = self._estimate(head_text) + self._estimate(tail_text)
        totals = _Totals(
            lines=_count_lines(data) if windowed else _count_lines(head_text),
            size=len(data),
            tokens=seen_tokens * len(data) // (len(head_bytes) + len(tail_bytes)),
        )
        if looks_binary(head_text + tail_text):
            saved = f"Full output: {path}" if path else "The full output was not saved."
            notice = f"[binary output: {len(data)} bytes, not shown. {saved}]"
            return self._result(notice, totals, path, spill_error, truncated=True, binary=True)

        # Lossless cleaning first. Near-identical lines are dropped only from an
        # output that does not fit without that: what fits is shown whole, so
        # paging a spilled file in small pieces shows every line of it.
        head = self._clean(head_text, 1, clean, lossy=windowed)
        tail = self._clean(tail_text, tail_line, clean, lossy=windowed)
        if not windowed:
            fitting = self._fitting(head, path)
            if fitting is None and clean:
                head = self._clean(head_text, 1, clean, lossy=True)
                fitting = self._fitting(head, path)
            if fitting is not None:
                return self._result(
                    fitting,
                    totals,
                    path,
                    spill_error,
                    identical=head.identical_collapsed,
                    similar=head.similar_collapsed,
                )

        lines = head.lines + tail.lines
        identical = head.identical_collapsed + tail.identical_collapsed
        similar = head.similar_collapsed + tail.similar_collapsed
        gap = len(head.lines) if windowed else None
        failing = exit_code is not None and exit_code != 0
        text, cut = self._capped(lines, gap, totals, path, failing=failing)
        first, last = _omitted_range(lines, cut, totals.lines)
        return self._result(
            text,
            totals,
            path,
            spill_error,
            truncated=True,
            omitted=max(0, last - first + 1),
            identical=identical,
            similar=similar,
            error_lines=tuple(lines[index].first for index in cut.quoted),
        )

    # --- steps ----------------------------------------------------------------------

    def _spill(self, output_id: str, data: bytes) -> tuple[str | None, str | None]:
        """Store the raw output; a failure to store is reported, not raised."""
        if self._sink is None:
            return None, None
        try:
            return self._sink.write(output_id, data), None
        except OSError as exc:
            return None, f"{type(exc).__name__}: {exc.strerror or exc}"

    def _clean(self, text: str, first_line: int, clean: bool, *, lossy: bool) -> CleanedOutput:
        """Clean ``text``; ``lossy`` also collapses runs of near-identical lines."""
        if not clean:
            return plain_lines(text, first_line=first_line)
        return clean_lines(
            text,
            first_line=first_line,
            identical_run_min=self._limits.identical_run_min,
            similar_run_min=self._limits.similar_run_min if lossy else None,
        )

    def _fitting(self, cleaned: CleanedOutput, path: str | None) -> str | None:
        """Return the whole cleaned output as text if it is within the cap."""
        text = "\n".join(line.text for line in cleaned.lines)
        if cleaned.similar_collapsed and path:
            text += f"\n[similar lines were collapsed; full output: {path}]"
        return text if self._estimate(text) <= self._cap else None

    def _result(  # noqa: PLR0913 - one keyword per reported fact
        self,
        text: str,
        totals: _Totals,
        path: str | None,
        spill_error: str | None,
        *,
        truncated: bool = False,
        binary: bool = False,
        omitted: int = 0,
        identical: int = 0,
        similar: int = 0,
        error_lines: tuple[int, ...] = (),
    ) -> ProcessedOutput:
        return ProcessedOutput(
            text=text,
            original_lines=totals.lines,
            original_bytes=totals.size,
            original_tokens=totals.tokens,
            kept_tokens=self._estimate(text),
            spill_path=path,
            spill_error=spill_error,
            truncated=truncated,
            binary=binary,
            omitted_lines=omitted,
            identical_collapsed=identical,
            similar_collapsed=similar,
            error_lines=error_lines,
        )

    # --- the cap --------------------------------------------------------------------

    def _capped(
        self,
        lines: Sequence[CleanLine],
        gap: int | None,
        totals: _Totals,
        path: str | None,
        *,
        failing: bool,
    ) -> tuple[str, _Cut]:
        """Choose the head and tail that fit the cap and render the result.

        ``gap`` is the index of the first line after a part of the raw output
        that was not looked at; the head ends before it and the tail starts
        after it.
        """
        limits = self._limits
        count = len(lines)
        # Reserve room for the marker and the footer with the widest numbers they
        # can contain, so the real ones are never larger.
        widest = max(totals.lines, 1)
        quoted_most = (limits.max_error_lines, widest) if failing else None
        unscanned = failing and gap is not None
        overhead = (
            self._estimate(_marker(widest, widest, quoted_most, unscanned=unscanned))
            + self._estimate(_footer(totals, widest, widest, path))
            + 2
        )
        budget = max(0, self._cap - overhead)
        line_limit = max(_MIN_LINE_TOKENS, budget // _LINE_FRACTION)
        fitted: dict[int, tuple[str, int]] = {}

        def fit(index: int) -> tuple[str, int]:
            if index not in fitted:
                text = self._shorten(lines[index].text, line_limit)
                fitted[index] = (text, self._estimate(text) + 1)
            return fitted[index]

        head_budget = min(budget, self._cap * limits.head_percent // 100)
        head_stop = count if gap is None else gap
        head = 0
        used = 0
        while head < head_stop and used + fit(head)[1] <= head_budget:
            used += fit(head)[1]
            head += 1

        error_budget = budget * limits.error_percent // 100 if failing else 0
        tail_stop = head if gap is None else gap
        tail = count
        left = budget - used - error_budget
        while tail > tail_stop and fit(tail - 1)[1] <= left:
            left -= fit(tail - 1)[1]
            tail -= 1

        found: list[int] = []
        quoted: list[int] = []
        if failing:
            found = [i for i in range(head, tail) if _ERROR_LINE.search(lines[i].text)]
            quoted, left = self._quotable(lines, found, error_budget)
            # What the error lines did not use goes back to the tail.
            while tail > tail_stop and fit(tail - 1)[1] <= left:
                left -= fit(tail - 1)[1]
                tail -= 1
            found = [index for index in found if index < tail]
            quoted = [index for index in quoted if index < tail]

        cut = _Cut(head, tail, tuple(quoted), len(found), unscanned)
        text = self._render(lines, cut, gap=gap, totals=totals, path=path, fit=fit)
        # With the default estimator the text fits already. An estimator that is
        # not additive over lines may disagree: give up lines until it does.
        while self._estimate(text) > self._cap and (cut.head > 0 or cut.tail < count):
            if cut.tail < count and count - cut.tail >= cut.head:
                cut = replace(cut, tail=cut.tail + 1)
            else:
                cut = replace(cut, head=cut.head - 1)
            text = self._render(lines, cut, gap=gap, totals=totals, path=path, fit=fit)
        return text, cut

    def _render(  # noqa: PLR0913 - everything the footer and the marker report
        self,
        lines: Sequence[CleanLine],
        cut: _Cut,
        *,
        gap: int | None,
        totals: _Totals,
        path: str | None,
        fit: Callable[[int], tuple[str, int]],
    ) -> str:
        first, last = _omitted_range(lines, cut, totals.lines)
        parts = [fit(index)[0] for index in range(cut.head)]
        if cut.tail > cut.head or gap is not None:
            quoted = (len(cut.quoted), cut.found) if cut.found else None
            parts.append(_marker(first, last, quoted, unscanned=cut.unscanned))
            parts.extend(self._quote(lines[index]) for index in cut.quoted)
        parts.extend(fit(index)[0] for index in range(cut.tail, len(lines)))
        parts.append(_footer(totals, first, last, path))
        return "\n".join(parts)

    def _quotable(
        self, lines: Sequence[CleanLine], found: Sequence[int], budget: int
    ) -> tuple[list[int], int]:
        """Return the error lines to quote, in output order, and the budget left."""
        quoted: list[int] = []
        for index in _choose_errors(lines, found, self._limits.max_error_lines):
            cost = self._estimate(self._quote(lines[index])) + 1
            if cost > budget:
                break
            budget -= cost
            quoted.append(index)
        return sorted(quoted), budget

    def _quote(self, line: CleanLine) -> str:
        """Render an error line of the omitted middle with its raw line number."""
        text = line.text.strip()
        limit = self._limits.max_error_line_chars
        if len(text) > limit:
            text = f"{text[:limit]} [...]"
        return f"{line.first}: {text}"

    def _shorten(self, text: str, limit: int) -> str:
        """Cut the middle out of a line that is more than ``limit`` tokens."""
        if self._estimate(text) <= limit:
            return text
        keep = min(limit * 3, len(text) - 1)
        while True:
            front = keep * 2 // 3
            back = keep - front
            end = text[len(text) - back :] if back else ""
            short = f"{text[:front]} [... {len(text) - keep} chars omitted ...] {end}"
            if keep <= _MIN_CLIP_CHARS or self._estimate(short) <= limit:
                return short
            keep = keep * 3 // 4


def _count_lines(output: bytes | str) -> int:
    """Count lines as ``wc -l`` does, plus a last line without a newline."""
    if isinstance(output, str):
        return output.count("\n") + (not output.endswith("\n"))
    return output.count(b"\n") + (not output.endswith(b"\n"))


def _window(data: bytes, limit: int) -> tuple[bytes, bytes, int]:
    """Return the parts of ``data`` to look at and the line number of the second.

    Data within ``limit`` is returned whole, with an empty second part. Larger
    data is reduced to its first ``limit / 3`` and last ``2 * limit / 3`` bytes,
    cut at line ends where there are any.
    """
    if len(data) <= limit:
        return data, b"", 1
    head_size = max(1, limit // 3)
    head_end = data.rfind(b"\n", 0, head_size) + 1 or head_size
    tail_start = max(head_end, len(data) - (limit - head_size))
    if data[tail_start - 1 : tail_start] != b"\n":
        # In the middle of a line: start at the next one, if there is one.
        newline = data.find(b"\n", tail_start)
        if 0 <= newline < len(data) - 1:
            tail_start = newline + 1
    return data[:head_end], data[tail_start:], data.count(b"\n", 0, tail_start) + 1


def _omitted_range(lines: Sequence[CleanLine], cut: _Cut, total_lines: int) -> tuple[int, int]:
    """Return the first and last raw line number that ``cut`` leaves out."""
    first = lines[cut.head - 1].last + 1 if cut.head > 0 else 1
    last = lines[cut.tail].first - 1 if cut.tail < len(lines) else total_lines
    return first, last


def _choose_errors(lines: Sequence[CleanLine], found: Sequence[int], most: int) -> list[int]:
    """Choose which error-looking lines to quote, best first.

    Of lines that differ only in numbers (the same error for every file or test)
    only the first counts. Lines that name a cause come before lines that only
    say that something failed.
    """
    seen: set[str] = set()
    causes: list[int] = []
    others: list[int] = []
    for index in found:
        text = lines[index].text.strip()
        shape = line_shape(text)
        if shape in seen:
            continue
        seen.add(shape)
        (causes if _CAUSE_LINE.search(text) else others).append(index)
    return [*causes, *others][:most]


def _marker(
    first: int, last: int, quoted: tuple[int, int] | None, *, unscanned: bool = False
) -> str:
    """Render the line that stands for the omitted middle."""
    count = last - first + 1
    if count > 0:
        text = f"[... {count} lines omitted ({first}-{last})"
    else:
        text = "[... part of the output omitted"
    if quoted is not None:
        text += f"; {quoted[0]} of {quoted[1]} error-looking lines from there follow (line: text)"
    if unscanned:
        text += "; too large to check all of it for errors, search the full output"
    return text + " ...]"


def _footer(totals: _Totals, first: int, last: int, path: str | None) -> str:
    """Render the last line: what was cut, where the rest is, how to page it."""
    plural = "" if totals.lines == 1 else "s"
    text = (
        f"[output truncated: {totals.lines} line{plural}, {totals.size} bytes, "
        f"~{totals.tokens} tokens in full."
    )
    if path is None:
        return text + " The full output was not saved.]"
    text += f" Full output: {path}"
    if last >= first:
        text += (
            f" - page it with read (offset/limit) or `sed -n '{first},{last}p' {path}`,"
            " search it with grep"
        )
    else:
        text += " (long lines were shortened)"
    return text + ".]"
