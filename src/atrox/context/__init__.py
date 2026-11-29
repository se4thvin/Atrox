"""Layer L3: ``atrox.context``.

Context budget, the output pipeline (tier 0), masking (tier 1) and
compaction (tier 2). Independent of the other L3 packages.

* ``pipeline``: :class:`OutputPipeline`, the tier-0 pipeline every tool result
  passes through (clean, spill, cap), and its result :class:`ProcessedOutput`.
* ``cleaning``: decoding, terminal rendering and collapsing of repeated lines.
* ``spill``: the :class:`OutputSink` protocol and the file and memory sinks.
* ``estimate``: conservative token estimates for tool output.

The names below are the public API of the layer; import them from
``atrox.context``.
"""

from atrox.context.cleaning import (
    CleanedOutput,
    CleanLine,
    clean_lines,
    decode_output,
    looks_binary,
    plain_lines,
    render_line,
)
from atrox.context.estimate import TokenEstimator, estimate_output_tokens, lexical_token_count
from atrox.context.pipeline import OutputLimits, OutputPipeline, ProcessedOutput
from atrox.context.spill import DEFAULT_SPILL_DIR, FileOutputSink, MemoryOutputSink, OutputSink

__all__ = [
    "DEFAULT_SPILL_DIR",
    "CleanLine",
    "CleanedOutput",
    "FileOutputSink",
    "MemoryOutputSink",
    "OutputLimits",
    "OutputPipeline",
    "OutputSink",
    "ProcessedOutput",
    "TokenEstimator",
    "clean_lines",
    "decode_output",
    "estimate_output_tokens",
    "lexical_token_count",
    "looks_binary",
    "plain_lines",
    "render_line",
]
