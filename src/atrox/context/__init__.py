"""Layer L3: ``atrox.context``.

Context budget, the output pipeline (tier 0), masking (tier 1) and
compaction (tier 2). Independent of the other L3 packages.

* ``pipeline``: :class:`OutputPipeline`, the tier-0 pipeline every tool result
  passes through (clean, spill, cap), and its result :class:`ProcessedOutput`.
* ``cleaning``: decoding, terminal rendering and collapsing of repeated lines.
* ``spill``: the :class:`OutputSink` protocol and the file and memory sinks.
* ``estimate``: conservative token estimates for tool output.
* ``budget``: :class:`ContextBudget`, the split of the window, and
  :class:`UsageCalibration`, estimates scaled by server-reported usage.
* ``masking``: tier 1, old tool results replaced by one-line stubs in one batch.
* ``summary``, ``facts``, ``rebuild``: the parts of a compaction: the handoff
  summary, the facts the harness tracks itself, the rebuilt history.
* ``compaction``: tier 2 as a state machine, and :class:`ContextManager`, the
  object a session uses for all of the above.
* ``cache``: :class:`CacheMonitor`, cached against processed prompt tokens.

The names below are the public API of the layer; import them from
``atrox.context``.
"""

from atrox.context.budget import (
    REFERENCE_HISTORY_TOKENS,
    ContextBudget,
    UsageCalibration,
    default_summary_tokens,
)
from atrox.context.cache import (
    CACHE_BREAK,
    PROMPT_SHRANK,
    CacheFinding,
    CacheMonitor,
    CacheSample,
    CacheStats,
)
from atrox.context.cleaning import (
    CleanedOutput,
    CleanLine,
    clean_lines,
    decode_output,
    looks_binary,
    plain_lines,
    render_line,
)
from atrox.context.compaction import (
    COMPACTION_GATE_MACHINE_NAME,
    COMPACTION_GATE_TRANSITIONS,
    COMPACTION_MACHINE_NAME,
    COMPACTION_STOPPED,
    COMPACTION_TRANSITIONS,
    SUMMARY_REPAIRED,
    CompactionGate,
    CompactionJob,
    CompactionOutcome,
    CompactionSettings,
    CompactionState,
    ContextManager,
    PreCompactionHook,
    PreCompactionInfo,
    new_compaction_gate,
    new_compaction_machine,
)
from atrox.context.estimate import TokenEstimator, estimate_output_tokens, lexical_token_count
from atrox.context.facts import FactRules, HarnessFacts, extract_facts, installed_packages
from atrox.context.masking import (
    MaskOutcome,
    MaskPolicy,
    OutputFacts,
    TokenCounter,
    ToolOutputLedger,
    call_label,
    is_stub,
    mask_tool_results,
    output_facts,
    render_stub,
    stub_spill_path,
)
from atrox.context.pipeline import (
    PINNED_METADATA_KEY,
    OutputLimits,
    OutputPipeline,
    ProcessedOutput,
)
from atrox.context.rebuild import (
    Handoff,
    Rebuilt,
    opening,
    rebuild_history,
    render_opening,
    split_handoff,
    strip_reasoning,
    tail_start,
)
from atrox.context.spill import DEFAULT_SPILL_DIR, FileOutputSink, MemoryOutputSink, OutputSink
from atrox.context.summary import (
    REQUIRED_SECTIONS,
    SUMMARY_SECTIONS,
    Summary,
    parse_summary,
    summary_instruction,
)

__all__ = [
    "CACHE_BREAK",
    "COMPACTION_GATE_MACHINE_NAME",
    "COMPACTION_GATE_TRANSITIONS",
    "COMPACTION_MACHINE_NAME",
    "COMPACTION_STOPPED",
    "COMPACTION_TRANSITIONS",
    "DEFAULT_SPILL_DIR",
    "PINNED_METADATA_KEY",
    "PROMPT_SHRANK",
    "REFERENCE_HISTORY_TOKENS",
    "REQUIRED_SECTIONS",
    "SUMMARY_REPAIRED",
    "SUMMARY_SECTIONS",
    "CacheFinding",
    "CacheMonitor",
    "CacheSample",
    "CacheStats",
    "CleanLine",
    "CleanedOutput",
    "CompactionGate",
    "CompactionJob",
    "CompactionOutcome",
    "CompactionSettings",
    "CompactionState",
    "ContextBudget",
    "ContextManager",
    "FactRules",
    "FileOutputSink",
    "Handoff",
    "HarnessFacts",
    "MaskOutcome",
    "MaskPolicy",
    "MemoryOutputSink",
    "OutputFacts",
    "OutputLimits",
    "OutputPipeline",
    "OutputSink",
    "PreCompactionHook",
    "PreCompactionInfo",
    "ProcessedOutput",
    "Rebuilt",
    "Summary",
    "TokenCounter",
    "TokenEstimator",
    "ToolOutputLedger",
    "UsageCalibration",
    "call_label",
    "clean_lines",
    "decode_output",
    "default_summary_tokens",
    "estimate_output_tokens",
    "extract_facts",
    "installed_packages",
    "is_stub",
    "lexical_token_count",
    "looks_binary",
    "mask_tool_results",
    "new_compaction_gate",
    "new_compaction_machine",
    "opening",
    "output_facts",
    "parse_summary",
    "plain_lines",
    "rebuild_history",
    "render_line",
    "render_opening",
    "render_stub",
    "split_handoff",
    "strip_reasoning",
    "stub_spill_path",
    "summary_instruction",
    "tail_start",
]
