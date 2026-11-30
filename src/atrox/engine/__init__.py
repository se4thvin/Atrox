"""Layer L4: ``atrox.engine``.

The agent loop, tool dispatch, loop guards and the session store.

* ``states``: the two state machines (agent loop, tool call) and their tables.
* ``prompt``: the frozen prompt prefix and the default system prompt.
* ``history``: the append-only history.
* ``approval``: the ``ApprovalGate`` protocol and the allow-everything default.
* ``policy``: ``PolicyApprovalGate``, the bridge to the policy engine in ``atrox.safety``.
* ``dispatch``: tool calls through approval, execution and the output pipeline.
* ``guard``: loop guard, repeated-text detection, verify tracking, model notes.
* ``sessions``: the append-only JSONL session store (create, resume, fork).
* ``compaction``: the ``Compactor`` and ``Masker`` hooks the context layer plugs into.
* ``context_hooks``: :class:`ContextHooks`, which plugs ``atrox.context`` into them.
* ``memory``: the ``SessionMemory`` hook the memory layer plugs into.
* ``taint``: the ``SessionTaint`` hook the taint tracker of ``atrox.safety`` plugs into.
* ``hooks``: lifecycle hooks (``atrox.extensions.hooks``) at the engine's event points.
* ``loop``: :class:`Agent`, which ties them together.
* ``explore``: the read-only ``explore`` subagent, a tool that runs a child :class:`Agent`.

The names below are the public API of the layer; import them from ``atrox.engine``.
"""

from atrox.engine.agents import (
    RUNNABLE_AGENT_TOOLS,
    AgentDefinition,
    AgentRunner,
    agent_system_prompt,
)
from atrox.engine.approval import (
    AllowAll,
    ApprovalGate,
    ApprovalOutcome,
    ApprovalRequest,
    ApprovalVerdict,
)
from atrox.engine.compaction import (
    CompactionRequest,
    CompactionResult,
    CompactionTrigger,
    Compactor,
    HistorySizer,
    Masker,
    MaskResult,
)
from atrox.engine.context_hooks import ContextHooks
from atrox.engine.dispatch import (
    CANCELLED_TEXT,
    DEFAULT_VERBATIM_TOOLS,
    TIME_LIMIT_TEXT,
    CallOutcome,
    CallRouter,
    RoutedCall,
    SlottedTool,
    ToolDispatcher,
)
from atrox.engine.explore import (
    EXPLORE_MACHINE_NAME,
    EXPLORE_SYSTEM_PROMPT,
    EXPLORE_TOOL_NAME,
    EXPLORE_TRANSITIONS,
    ExploreDeps,
    ExploreGate,
    ExploreState,
    ExploreTool,
    ReadOnlyBash,
    Subagent,
    SubagentProfile,
    TaintRelay,
    cap_report,
    new_explore_machine,
)
from atrox.engine.guard import (
    DEFAULT_CHECK_TOOLS,
    DEFAULT_EDIT_TOOLS,
    DEFAULT_INSPECT_TOOLS,
    NOTE_PREFIX,
    GuardAction,
    GuardFinding,
    LoopGuard,
    RepetitionDetector,
    VerifyTracker,
    call_signature,
)
from atrox.engine.history import (
    LOST_RESULT_TEXT,
    History,
    missing_tool_results,
    open_tool_calls,
)
from atrox.engine.hooks import (
    MAX_STOP_CONTINUATIONS,
    AuditHookRecorder,
    HookPoints,
    HookRecorder,
    Hooks,
    PreToolDecision,
    PromptDecision,
    StopDecision,
    permission_mode_name,
)
from atrox.engine.loop import (
    Agent,
    AgentDeps,
    QueuedMessage,
    TurnEndReason,
    TurnLimits,
    TurnResult,
)
from atrox.engine.memory import HandoffReason, ModelAsker, SessionMemory, where_note
from atrox.engine.policy import PolicyApprovalGate
from atrox.engine.prompt import (
    DEFAULT_SYSTEM_PROMPT,
    EmptySlot,
    PromptPrefix,
    PromptSlot,
    StaticSlot,
    build_prefix,
)
from atrox.engine.sessions import (
    SESSION_FORMAT_VERSION,
    SessionHeader,
    SessionLog,
    SessionStore,
    StoredSession,
    TaintRecord,
    TurnRecord,
)
from atrox.engine.states import (
    LOOP_MACHINE_NAME,
    LOOP_TRANSITIONS,
    TOOL_CALL_TRANSITIONS,
    TURN_COMPACTION_TRANSITIONS,
    LoopState,
    ToolCallState,
    TurnCompaction,
    new_loop_machine,
    new_tool_call_machine,
    new_turn_compaction_machine,
)
from atrox.engine.taint import SessionTaint

__all__ = [
    "CANCELLED_TEXT",
    "DEFAULT_CHECK_TOOLS",
    "DEFAULT_EDIT_TOOLS",
    "DEFAULT_INSPECT_TOOLS",
    "DEFAULT_SYSTEM_PROMPT",
    "DEFAULT_VERBATIM_TOOLS",
    "EXPLORE_MACHINE_NAME",
    "EXPLORE_SYSTEM_PROMPT",
    "EXPLORE_TOOL_NAME",
    "EXPLORE_TRANSITIONS",
    "LOOP_MACHINE_NAME",
    "LOOP_TRANSITIONS",
    "LOST_RESULT_TEXT",
    "MAX_STOP_CONTINUATIONS",
    "NOTE_PREFIX",
    "RUNNABLE_AGENT_TOOLS",
    "SESSION_FORMAT_VERSION",
    "TIME_LIMIT_TEXT",
    "TOOL_CALL_TRANSITIONS",
    "TURN_COMPACTION_TRANSITIONS",
    "Agent",
    "AgentDefinition",
    "AgentDeps",
    "AgentRunner",
    "AllowAll",
    "ApprovalGate",
    "ApprovalOutcome",
    "ApprovalRequest",
    "ApprovalVerdict",
    "AuditHookRecorder",
    "CallOutcome",
    "CallRouter",
    "CompactionRequest",
    "CompactionResult",
    "CompactionTrigger",
    "Compactor",
    "ContextHooks",
    "EmptySlot",
    "ExploreDeps",
    "ExploreGate",
    "ExploreState",
    "ExploreTool",
    "GuardAction",
    "GuardFinding",
    "HandoffReason",
    "History",
    "HistorySizer",
    "HookPoints",
    "HookRecorder",
    "Hooks",
    "LoopGuard",
    "LoopState",
    "MaskResult",
    "Masker",
    "ModelAsker",
    "PolicyApprovalGate",
    "PreToolDecision",
    "PromptDecision",
    "PromptPrefix",
    "PromptSlot",
    "QueuedMessage",
    "ReadOnlyBash",
    "RepetitionDetector",
    "RoutedCall",
    "SessionHeader",
    "SessionLog",
    "SessionMemory",
    "SessionStore",
    "SessionTaint",
    "SlottedTool",
    "StaticSlot",
    "StopDecision",
    "StoredSession",
    "Subagent",
    "SubagentProfile",
    "TaintRecord",
    "TaintRelay",
    "ToolCallState",
    "ToolDispatcher",
    "TurnCompaction",
    "TurnEndReason",
    "TurnLimits",
    "TurnRecord",
    "TurnResult",
    "VerifyTracker",
    "agent_system_prompt",
    "build_prefix",
    "call_signature",
    "cap_report",
    "missing_tool_results",
    "new_explore_machine",
    "new_loop_machine",
    "new_tool_call_machine",
    "new_turn_compaction_machine",
    "open_tool_calls",
    "permission_mode_name",
    "where_note",
]
