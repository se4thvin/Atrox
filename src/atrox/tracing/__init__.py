"""Layer L1b: ``atrox.tracing``.

The run tracer: an event subscriber that writes events and metrics to JSONL.
Sits one step above ``atrox.events`` (L1) and may import it and ``atrox.core``.

The names below are the public API of the layer; import them from ``atrox.tracing``.
"""

from atrox.tracing.metrics import MetricsCollector, SessionMetrics, Totals, TurnMetrics
from atrox.tracing.tracer import (
    DEFAULT_MAX_TRACE_BYTES,
    TRACER_TRANSITIONS,
    FsyncPolicy,
    Tracer,
    TracerState,
    read_trace,
)

__all__ = [
    "DEFAULT_MAX_TRACE_BYTES",
    "TRACER_TRANSITIONS",
    "FsyncPolicy",
    "MetricsCollector",
    "SessionMetrics",
    "Totals",
    "Tracer",
    "TracerState",
    "TurnMetrics",
    "read_trace",
]
