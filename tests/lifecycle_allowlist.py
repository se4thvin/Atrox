"""The reviewed findings of ``tests/lifecycle_scan.py`` that are allowed to stay.

Each key is ``(module, owner, attribute, kind)`` as the scanner reports it; each
value is the one-line justification, starting with the decision:

* ``not a lifecycle:`` the attribute is data, a memo, a counter, a cursor, a
  resource handle or a one-way latch, not a phase of a multi-step lifecycle;
* ``converted:`` the lifecycle is a ``StateMachine`` now and the attribute is
  data carried alongside it;
* ``deferred:`` the package is under active change in another branch; the
  second pass of issue #91 reviews (and converts, where needed) these after it
  lands. The text after the colon is the provisional verdict.

Adding an entry is a review decision: say why the pattern is not a lifecycle, or
convert it to ``atrox.core.StateMachine`` instead (``docs/ARCHITECTURE.md`` section 3).
"""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

__all__ = ["ALLOWLIST", "DECISIONS"]

DECISIONS: Final[tuple[str, ...]] = ("not a lifecycle:", "converted:", "deferred:")
"""The prefixes a justification may start with."""

_NOT: Final[str] = "not a lifecycle:"
_DEFERRED: Final[str] = "deferred:"

ALLOWLIST: Final[Mapping[tuple[str, str, str, str], str]] = MappingProxyType(
    {
        # --- app (under change in the reliability branch) --------------------------------
        ("atrox.app.checks", "<module>", "status", "status-string"): (
            f"{_DEFERRED} filters overview rows by their configured enabled/disabled label"
        ),
        ("atrox.app.hooksctl", "<module>", "status", "status-string"): (
            f"{_DEFERRED} filters overview rows by their trust label (pending/changed)"
        ),
        ("atrox.app.mcpctl", "<module>", "status", "status-string"): (
            f"{_DEFERRED} filters overview rows by their trust label (pending/changed)"
        ),
        ("atrox.app.memoryctl", "<module>", "status", "status-string"): (
            f"{_DEFERRED} counts notes by the status in their front matter"
        ),
        ("atrox.app.sessions", "<module>", "state", "status-string"): (
            f"{_DEFERRED} reads the recorded state of a stored turn from the session file"
        ),
        # --- cli (under change in the reliability branch) --------------------------------
        ("atrox.cli.commands", "<module>", "state", "status-string"): (
            f"{_DEFERRED} reads the recorded state of a stored turn from the session file"
        ),
        ("atrox.cli.evalcmd", "<module>", "status", "status-string"): (
            f"{_DEFERRED} counts eval records by their result label"
        ),
        ("atrox.cli.ops", "<module>", "status", "status-string"): (
            f"{_DEFERRED} filters overview rows by their trust label (pending/changed)"
        ),
        ("atrox.cli.tbenchcmd", "<module>", "status", "status-string"): (
            f"{_DEFERRED} counts Terminal-Bench trial rows by their result label"
        ),
        ("atrox.cli.render", "TextRenderer", "_at_line_start", "bool-flag"): (
            f"{_DEFERRED} output cursor (is the column 0); candidate for a small stream machine"
        ),
        ("atrox.cli.render", "TextRenderer", "_stream", "none-sentinel"): (
            f"{_DEFERRED} which stream (text/reasoning) is being printed; candidate for a "
            "small stream machine together with _at_line_start"
        ),
        ("atrox.cli.render", "TextRenderer", "_last_started", "lifecycle-name"): (
            f"{_DEFERRED} id of the last tool call printed, compared to group output"
        ),
        ("atrox.cli.render", "TextRenderer", "_turn_started", "lifecycle-name"): (
            f"{_DEFERRED} timestamp of the turn start, used for the duration"
        ),
        # --- engine.loop (under change in the context and reliability branches) ---------
        ("atrox.engine.loop", "Agent", "_active", "lifecycle-name"): (
            f"{_DEFERRED} handle of the running turn task; the loop's phase is the "
            "agent_loop StateMachine"
        ),
        ("atrox.engine.loop", "Agent", "_active", "none-sentinel"): (
            f"{_DEFERRED} handle of the running turn task; the loop's phase is the "
            "agent_loop StateMachine"
        ),
        ("atrox.engine.loop", "Agent", "_constrained_retry", "literal-state"): (
            f"{_DEFERRED} constrained-decoding retry mode, downgraded once to off when the "
            "server rejects response_format (a one-way setting)"
        ),
        ("atrox.engine.loop", "_Parts", "_open_reasoning", "none-sentinel"): (
            f"{_DEFERRED} buffer of the reasoning part being accumulated"
        ),
        # --- goals (under change in the reliability branch) ------------------------------
        ("atrox.goals.supervisor", "GoalSupervisor", "_request", "none-sentinel"): (
            f"{_DEFERRED} pending pause/cancel request with cancel-wins precedence: a "
            "candidate for an explicit control-request machine"
        ),
        ("atrox.goals.supervisor", "GoalSupervisor", "_keep_jobs", "bool-flag"): (
            f"{_DEFERRED} option of the pending pause request; goes with _request"
        ),
        ("atrox.goals.supervisor", "GoalSupervisor", "_woken", "event-gate"): (
            f"{_DEFERRED} wake-up signal that ends a sleep early; cleared after each wait"
        ),
        ("atrox.goals.supervisor", "GoalSupervisor", "_signal", "event-gate"): (
            f"{_DEFERRED} wake-up signal for a new control request; goes with _request"
        ),
        ("atrox.goals.ports", "SessionControls", "_asked", "event-gate"): (
            f"{_DEFERRED} one-way latch: an interrupt was asked for (the reason is _pending)"
        ),
        ("atrox.goals.testing", "FakeVerifier", "opened", "lifecycle-name"): (
            f"{_DEFERRED} test fake: a counter of opened sandboxes"
        ),
        # --- safety.integrity (under change in the integrity-race fix) -------------------
        ("atrox.safety.integrity", "IntegrityManifest", "_lease", "none-sentinel"): (
            f"{_DEFERRED} the held file lock, together with _unsettled/_tainted: a candidate "
            "for an explicit lease machine"
        ),
        # --- tracing (under change in the reliability branch) ----------------------------
        ("atrox.tracing.metrics", "MetricsCollector", "_turns_started", "lifecycle-name"): (
            f"{_DEFERRED} a counter of turns, not a flag"
        ),
        # --- events --------------------------------------------------------------------
        ("atrox.events.bus", "Subscription", "_wakeup", "event-gate"): (
            f"{_NOT} consumer wake-up, cleared before each wait; the phase is the "
            "SubscriptionState machine"
        ),
        # --- safety (outside the files under change) -------------------------------------
        ("atrox.safety.policy", "PolicyGate", "_guardrails", "literal-state"): (
            f"{_NOT} a user setting toggled on/off at any time (no order); changes are "
            "published as policy events"
        ),
        # --- engine (outside the files under change) -------------------------------------
        ("atrox.engine.reasoning", "ReasoningWatch", "_started", "lifecycle-name"): (
            f"{_NOT} stopwatch start time (data); None only means the clock is not running"
        ),
        ("atrox.engine.reasoning", "ReasoningWatch", "_started", "none-sentinel"): (
            f"{_NOT} stopwatch start time (data); None only means the clock is not running"
        ),
        # --- evals -----------------------------------------------------------------------
        ("atrox.evals.results", "RunRecord", "status", "status-string"): (
            f"{_NOT} the recorded result label of a finished run (a Literal field)"
        ),
        ("atrox.evals.tbench.results", "<module>", "status", "status-string"): (
            f"{_NOT} the result label of a finished trial row (a Literal field)"
        ),
        # --- extensions ------------------------------------------------------------------
        ("atrox.extensions.hooks.output", "<module>", "status", "status-string"): (
            f"{_NOT} the outcome label of a finished hook run (a Literal field)"
        ),
        ("atrox.extensions.mcp.connection", "McpConnection", "_live", "none-sentinel"): (
            f"{_NOT} handle of the live session; the phase is the mcp ConnectionState machine"
        ),
        ("atrox.extensions.mcp.connection", "McpConnection", "_changed", "event-gate"): (
            f"{_NOT} set by an observer on every ConnectionState transition, to wake waiters"
        ),
        ("atrox.extensions.mcp.connection", "McpConnection", "_last_error", "none-sentinel"): (
            f"{_NOT} diagnostic text of the last failure, shown to the user"
        ),
        # --- memory ----------------------------------------------------------------------
        ("atrox.memory.garden", "<module>", "status", "status-string"): (
            f"{_NOT} the status field of a note on disk (active/stale/superseded)"
        ),
        ("atrox.memory.index", "<module>", "status", "status-string"): (
            f"{_NOT} the status field of a note on disk (active/stale/superseded)"
        ),
        ("atrox.memory.store", "MemoryStore", "status", "status-string"): (
            f"{_NOT} the status field of a note on disk (active/stale/superseded)"
        ),
        ("atrox.memory.tools", "MemorySearchTool", "status", "status-string"): (
            f"{_NOT} the status field of a note on disk (active/stale/superseded)"
        ),
        ("atrox.memory.progress", "<module>", "status", "status-string"): (
            f"{_NOT} the status of a todo item as the model wrote it (data, any order)"
        ),
        ("atrox.memory.session", "MemorySession", "status", "status-string"): (
            f"{_NOT} the status of a todo item as the model wrote it (data, any order)"
        ),
        ("atrox.memory.session", "MemorySession", "_quarantined_todos", "none-sentinel"): (
            f"{_NOT} memo of the quarantined todo bytes, compared to detect a rewrite"
        ),
        # --- providers -------------------------------------------------------------------
        ("atrox.providers.anthropic_stream", "MessageAssembler", "_stopped", "bool-flag"): (
            f"{_NOT} one-way latch: the message_stop event was seen (no further phases)"
        ),
        ("atrox.providers.anthropic_stream", "MessageAssembler", "_stopped", "lifecycle-name"): (
            f"{_NOT} one-way latch: the message_stop event was seen (no further phases)"
        ),
        ("atrox.providers.chat_completions", "_EventReader", "done", "bool-flag"): (
            f"{_NOT} one-way latch: the [DONE] marker was read (no further phases)"
        ),
        ("atrox.providers.chat_completions", "_EventReader", "done", "lifecycle-name"): (
            f"{_NOT} one-way latch: the [DONE] marker was read (no further phases)"
        ),
        # --- tui -------------------------------------------------------------------------
        ("atrox.tui.approval", "ApprovalCard", "pending", "none-sentinel"): (
            "converted: the answer held while CONFIRMING or FEEDBACK; the phase is the "
            "approval_card StateMachine"
        ),
        ("atrox.tui.app", "AtroxApp", "_turn", "none-sentinel"): (
            f"{_NOT} handle of the running turn task; the phase is the tui StateMachine"
        ),
        ("atrox.tui.app", "AtroxApp", "_wait", "none-sentinel"): (
            "converted: the wait for the model server held while WAITING; the phase is "
            "the tui StateMachine (and the wait's own server_wait StateMachine)"
        ),
        ("atrox.tui.app", "AtroxApp", "_turn_started", "lifecycle-name"): (
            f"{_NOT} timestamp of the turn start, used for the elapsed time"
        ),
        ("atrox.tui.blocks", "AssistantBlock", "_markdown", "none-sentinel"): (
            f"{_NOT} the streaming widget; dropped once when the answer is frozen (one-way)"
        ),
        ("atrox.tui.blocks", "ReasoningBlock", "finished_ms", "lifecycle-name"): (
            f"{_NOT} the reasoning duration (data); set once when the block finishes"
        ),
        ("atrox.tui.blocks", "ToolCard", "status", "enum-state"): (
            f"{_NOT} display of the engine's tool_call machine, folded from its events; "
            "a view must not refuse an event order the engine produced"
        ),
        ("atrox.tui.controls", "Controls", "state", "status-string"): (
            f"{_NOT} the mcp connection state as a snapshot string, for colouring"
        ),
        ("atrox.tui.conversation", "EventView", "_assistant", "none-sentinel"): (
            f"{_NOT} cursor to the answer block of the current step, reset with _reasoning "
            "in _end_step; a step streams reasoning, answer, both or neither, in any order, "
            "so there is no phase order to enforce"
        ),
        ("atrox.tui.conversation", "EventView", "_reasoning", "none-sentinel"): (
            f"{_NOT} cursor to the reasoning block of the current step (see _assistant); "
            "whether it finished is ReasoningBlock.finished_ms, set once"
        ),
        ("atrox.tui.conversation", "EventView", "_compaction", "none-sentinel"): (
            f"{_NOT} cursor to the notice of a running compaction, between its events; "
            "the phase is the context compaction machine that emits them"
        ),
        ("atrox.tui.conversation", "EventView", "_reasoning_started", "lifecycle-name"): (
            f"{_NOT} timestamp of the first reasoning delta, used for the duration"
        ),
        ("atrox.tui.conversation", "EventView", "_turn_started", "lifecycle-name"): (
            f"{_NOT} timestamp of the turn start, used for the duration"
        ),
        ("atrox.tui.history", "InputHistory", "_position", "none-sentinel"): (
            f"{_NOT} cursor into the input history (None: not browsing)"
        ),
        ("atrox.tui.model", "StatusModel", "_stream_started", "lifecycle-name"): (
            f"{_NOT} timestamp of the first streamed delta, used for the speed"
        ),
        ("atrox.tui.model", "StatusModel", "_stream_started", "none-sentinel"): (
            f"{_NOT} timestamp of the first streamed delta, used for the speed"
        ),
        ("atrox.tui.statusbar", "StatusBar", "busy", "lifecycle-name"): (
            f"{_NOT} display property (spinner on/off) set from the turn the tui machine runs"
        ),
        ("atrox.tui.waiting", "ServerWait", "_wake", "event-gate"): (
            "converted: wakes the countdown at a key; what happened (retry now, stop) is "
            "the server_wait StateMachine's state"
        ),
    }
)
"""Every reviewed finding, with the decision and its one-line justification."""
