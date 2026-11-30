"""The reviewed findings of ``tests/lifecycle_scan.py`` that are allowed to stay.

Each key is ``(module, owner, attribute, kind)`` as the scanner reports it; each
value is the one-line justification, starting with the decision:

* ``not a lifecycle:`` the attribute is data, a memo, a counter, a cursor, a
  resource handle or a one-way latch, not a phase of a multi-step lifecycle;
* ``converted:`` the lifecycle is a ``StateMachine`` now and the attribute is
  data carried alongside it.

Nothing is deferred any more: the last pass of issue #91 reviewed ``atrox.context``
and the engine's prompt-size guard by hand as well (the compaction gate and a
turn's compaction retries became machines there).

Adding an entry is a review decision: say why the pattern is not a lifecycle, or
convert it to ``atrox.core.StateMachine`` instead (``docs/ARCHITECTURE.md`` section 3).
"""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

__all__ = ["ALLOWLIST", "DECISIONS"]

DECISIONS: Final[tuple[str, ...]] = ("not a lifecycle:", "converted:")
"""The prefixes a justification may start with."""

_NOT: Final[str] = "not a lifecycle:"

ALLOWLIST: Final[Mapping[tuple[str, str, str, str], str]] = MappingProxyType(
    {
        # --- app -----------------------------------------------------------------------
        ("atrox.app.checks", "<module>", "status", "status-string"): (
            f"{_NOT} filters overview rows by their configured enabled/disabled label (data)"
        ),
        ("atrox.app.hooksctl", "<module>", "status", "status-string"): (
            f"{_NOT} filters overview rows by their trust label pending/changed (data)"
        ),
        ("atrox.app.mcpctl", "<module>", "status", "status-string"): (
            f"{_NOT} filters overview rows by their trust label pending/changed (data)"
        ),
        ("atrox.app.memoryctl", "<module>", "status", "status-string"): (
            f"{_NOT} counts notes by the status in their front matter (data)"
        ),
        ("atrox.app.sessions", "<module>", "state", "status-string"): (
            f"{_NOT} reads the recorded state of a stored turn from the session file"
        ),
        # --- cli -----------------------------------------------------------------------
        ("atrox.cli.commands", "<module>", "state", "status-string"): (
            f"{_NOT} reads the recorded state of a stored turn from the session file"
        ),
        ("atrox.cli.evalcmd", "<module>", "status", "status-string"): (
            f"{_NOT} counts eval records by their result label (data)"
        ),
        ("atrox.cli.ops", "<module>", "status", "status-string"): (
            f"{_NOT} filters overview rows by their trust label pending/changed (data)"
        ),
        ("atrox.cli.tbenchcmd", "<module>", "status", "status-string"): (
            f"{_NOT} counts Terminal-Bench trial rows by their result label (data)"
        ),
        ("atrox.cli.render", "TextRenderer", "_at_line_start", "bool-flag"): (
            "converted: the output cursor (did the block's text end a line) carried "
            "alongside the text_stream StateMachine; always True while IDLE"
        ),
        ("atrox.cli.render", "TextRenderer", "_outage_end", "none-sentinel"): (
            "converted: the held provider_unavailable turn end, data carried alongside "
            "the text_outage StateMachine; set exactly while HELD or WAITING"
        ),
        ("atrox.cli.render", "TextRenderer", "_outage_error", "none-sentinel"): (
            f"{_NOT} one provider.unavailable error event held back until the next event "
            "says how to label it (warning if the run waits, else error); data, released "
            "at the first event other than the outage's turn end"
        ),
        ("atrox.cli.render", "TextRenderer", "_last_started", "lifecycle-name"): (
            f"{_NOT} id of the last tool call printed, compared to group a result with it"
        ),
        ("atrox.cli.render", "TextRenderer", "_turn_started", "lifecycle-name"): (
            f"{_NOT} timestamp of the turn start, used for the duration"
        ),
        # --- engine.loop -----------------------------------------------------------------
        ("atrox.engine.loop", "Agent", "_active", "lifecycle-name"): (
            f"{_NOT} handle of the running turn task; the loop's phase is the "
            "agent_loop StateMachine"
        ),
        ("atrox.engine.loop", "Agent", "_active", "none-sentinel"): (
            f"{_NOT} handle of the running turn task; the loop's phase is the "
            "agent_loop StateMachine"
        ),
        ("atrox.engine.loop", "Agent", "_compaction_asked", "bool-flag"): (
            f"{_NOT} a pending request (like the injected messages), set by "
            "request_compaction and taken at the next safe point; asking twice asks once, "
            "and the compaction itself is the agent_loop COMPACTING state"
        ),
        ("atrox.engine.loop", "Agent", "_interrupted", "bool-flag"): (
            f"{_NOT} a pending note (like the injected messages), set when a turn ends "
            "interrupted and taken by the next user message or resume_turn; the turn's own "
            "phase is the agent_loop INTERRUPTED state"
        ),
        ("atrox.engine.loop", "Agent", "_constrained_retry", "literal-state"): (
            f"{_NOT} constrained-decoding retry mode, downgraded once to off when the "
            "server rejects response_format (a one-way setting)"
        ),
        ("atrox.engine.loop", "_Parts", "_open_reasoning", "none-sentinel"): (
            f"{_NOT} buffer of the reasoning part being accumulated (None: no part open)"
        ),
        # --- goals -----------------------------------------------------------------------
        ("atrox.goals.supervisor", "GoalSupervisor", "_keep_jobs", "bool-flag"): (
            f"{_NOT} the option of a pause (keep the jobs), read and reset at the next "
            "job-stopping goal state; the request is the goal_control StateMachine"
        ),
        ("atrox.goals.supervisor", "GoalSupervisor", "_woken", "event-gate"): (
            f"{_NOT} wake-up that ends a sleep early, cleared after each wait; the "
            "phase is the goal StateMachine (SLEEPING, WAITING_ON_JOB)"
        ),
        ("atrox.goals.supervisor", "GoalSupervisor", "_signal", "event-gate"): (
            "converted: wakes _until_request when a request arrives; what is asked for "
            "is the goal_control StateMachine's state"
        ),
        ("atrox.goals.ports", "SessionControls", "_asked", "event-gate"): (
            f"{_NOT} one-way latch: an interrupt was asked for (the reason is _pending)"
        ),
        ("atrox.goals.testing", "FakeVerifier", "opened", "lifecycle-name"): (
            f"{_NOT} test fake: a counter of opened sandboxes"
        ),
        # --- tracing ---------------------------------------------------------------------
        ("atrox.tracing.metrics", "MetricsCollector", "_turns_started", "lifecycle-name"): (
            f"{_NOT} a counter of turns, not a flag"
        ),
        # --- events --------------------------------------------------------------------
        ("atrox.events.bus", "Subscription", "_wakeup", "event-gate"): (
            f"{_NOT} consumer wake-up, cleared before each wait; the phase is the "
            "SubscriptionState machine"
        ),
        # --- core ------------------------------------------------------------------------
        ("atrox.core.fsutil", "FileLock", "_handle", "none-sentinel"): (
            f"{_NOT} the handle of the held OS lock: held is the resource itself, and "
            "acquire/release behave like a lock's (release is idempotent)"
        ),
        ("atrox.core.testing", "FsyncProbe", "_real", "none-sentinel"): (
            f"{_NOT} test helper: the real os.fsync, saved while the probe is installed "
            "(a context manager that is not re-entrant)"
        ),
        # --- safety ----------------------------------------------------------------------
        ("atrox.safety.integrity", "IntegrityManifest", "_scanned", "bool-flag"): (
            f"{_NOT} a one-way latch persisted with the manifest: set once a session start "
            "took the whole workspace in, never cleared (#119)"
        ),
        ("atrox.safety.policy", "PolicyGate", "_guardrails", "literal-state"): (
            f"{_NOT} a user setting toggled on/off at any time (no order); changes are "
            "published as policy events"
        ),
        # --- engine ----------------------------------------------------------------------
        ("atrox.engine.sessions", "SessionLog", "_handle", "none-sentinel"): (
            f"{_NOT} the open session file; dropped once by close/aclose (closed is final, "
            "a one-way latch)"
        ),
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
        ("atrox.memory.session", "MemorySession", "_inherited", "none-sentinel"): (
            f"{_NOT} the previous session's handoff entry, shown once in the first "
            "per-turn block and then dropped (a one-shot value)"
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
        ("atrox.tui.app", "AtroxApp", "_goal_panel", "none-sentinel"): (
            f"{_NOT} handle of the mounted goal panel widget, dropped once when the "
            "followed goal ends; whether a goal is followed is the GoalWatch"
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
        ("atrox.tui.conversation", "EventView", "_compaction_started", "lifecycle-name"): (
            f"{_NOT} timestamp of the running compaction's start, for the seconds its "
            "notice shows; the phase is the context compaction machine"
        ),
        ("atrox.tui.conversation", "EventView", "_compaction_started", "none-sentinel"): (
            f"{_NOT} timestamp of the running compaction's start (see lifecycle-name); "
            "None between compactions, like the _compaction cursor it goes with"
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
