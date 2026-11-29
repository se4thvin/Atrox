"""The ``explore`` subagent: a read-only helper with a fresh context.

On a small context window (49K tokens on a local 27B model) a few exploratory
reads and greps fill the main agent's history. :class:`ExploreTool` gives the
main agent a way out (``docs/DESIGN.md`` section 4): it hands a question to a
child :class:`~atrox.engine.loop.Agent` that starts from an empty history, works
with read-only tools only, and returns a short report (``explore.report_max_tokens``,
1K by default). Only the report enters the main agent's history; everything the
helper read stays in its own session.

What the child gets
-------------------

* **Its own frozen prefix:** :data:`EXPLORE_SYSTEM_PROMPT`, the project's
  AGENTS.md only if ``explore.agents_md`` is on, no skills, no memory index. It is
  built once per session, so every exploration of a session sends the same bytes.
* **Read-only tools:** the session's ``read``, ``grep`` and ``glob``, and ``bash``
  wrapped in :class:`ReadOnlyBash`, which runs only command lines on the
  allow-list of ``atrox.safety.read_only_refusal`` (a fixed set of reading
  programs called by bare name, ``git`` with read-only subcommands, pipes between
  them) and switches off git's repository settings that run programs. On the host
  backend (``ExploreDeps.shell`` off) there is no ``bash`` at all. Tools that are
  not read-only are left out. There is no ``explore`` tool in the child:
  **no nesting**.
* **The same model client and sandbox** as the parent. On a single-slot server the
  parent waits while the child works (the parent's request is over before its
  tools run), and explorations run one at a time (``explore.concurrency``; a
  hosted provider can allow more).
* **The same approval gate,** behind :class:`ExploreGate`: a call that is not
  read-only is denied before the session's gate is asked, and a call the gate
  would put before a person is denied as well (the helper cannot ask; the main
  agent can). Denials, rules and audit records are the parent's. The user's
  ``PreToolUse`` hooks run for every call of the helper, with deny-only effect.
* **Its own caps:** steps (``explore.max_steps``, and the tool's ``max_steps``
  argument can only lower it), tokens and wall-clock time, for the whole
  exploration (report turn included). Waiting for a free slot
  (``explore.concurrency``) does not count against the call's
  ``engine.tool_timeout_s``: the dispatcher acquires the slot first
  (``atrox.engine.dispatch.SlottedTool``). With a context factory
  (``ExploreDeps.context_hooks``) its history is masked and compacted like any
  session's.
* **No memory, no other lifecycle hooks, no verify nudge.**

A child session is stored like any session (``parent_session_id`` = the parent,
``parent_relation`` = ``"subagent"``), so it can be read afterwards; it cannot be
resumed or forked.

The report
----------

The prompt asks for an answer with ``path:line`` evidence, well under the cap. If
the child stops for a cap (steps, tokens, time, repeated denials, loop guard,
no progress, context overflow) before it answered, it gets one more turn in which
every tool call is denied and it is told to write the report from what it has.
That turn has no budget of its own: the exploring turn leaves it one step, a
tenth of the tokens and up to two minutes, and it gets what is left of the
exploration's budget, at most two steps. If there is still no report, the
harness writes one: why it stopped and which calls it made. Whatever the text, the
harness enforces the cap (:func:`cap_report`) and marks the result *pinned*, so
tier-1 masking never replaces it by a stub.

Events
------

The child publishes on a bus of its own (its own ``session_id`` and ``seq``). Its
events reach the parent's bus wrapped in ``subagent.event``, between
``subagent.started`` and ``subagent.ended`` (``docs/PROTOCOL.md``); stream deltas
and ``state.changed`` are not passed on.

Taint
-----

The helper reads the workspace, which may hold untrusted content. When the report
is handed back, every call the child ran is passed to ``ExploreDeps.taint``
(:class:`TaintRelay`, the parent's taint tracker) as if the parent had made it, so
the parent is tainted exactly when the child read something that taints. The
parent's own ``explore`` call counts as trusted in the taint classification
(``atrox.safety.taint.DEFAULT_TRUSTED_TOOLS``); the relay accounts for what the
child saw. The parent's taint also gates the child: its calls go through the
parent's gate, which knows the session's taint.

Prompt cache
------------

The helper's requests have their own prefix. On a single-slot llama.cpp server
(LM Studio) they push the parent's prompt out of the slot, so the parent's next
request may have to read its whole context again: about 0.9 s per 1K tokens on a
27B model on one consumer GPU, against about 0.2 s when the cache holds. LM Studio
often restores the parent's prompt from its own prompt cache instead (measured in
issue #27: 4 of 6 times), but not reliably. So an exploration pays when it keeps
more out of the parent's history than a few reads would; the tool description
tells the model to use it for questions that need three or more searches and
reads, not for one file or one grep.

Other helpers
-------------

The machinery is not tied to ``explore``. :class:`Subagent` runs one task for one
:class:`SubagentProfile` (a name, a system prompt and the subset of the read-only
tools it may use); :class:`ExploreTool` is the ``explore`` profile behind a tool,
and ``atrox.engine.agents`` runs the read-only agents that plugins ship with the
same isolation, gate, caps, report handling and taint relay.

Cancellation
------------

Interrupting the parent cancels the running call: the child's turn ends as
``interrupted`` (its history stays valid), its session is closed, its bus too, and
``subagent.ended`` says ``interrupted``. Nothing of the child outlives the call.
"""

import asyncio
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field
from enum import Enum
from pathlib import PurePosixPath
from typing import Any, Final, Protocol

from atrox.context import PINNED_METADATA_KEY, OutputPipeline
from atrox.core import (
    BusClosedError,
    Clock,
    ContextConfig,
    EngineConfig,
    ExploreConfig,
    IdGenerator,
    SessionId,
    StateMachine,
    ToolResult,
    ToolSpec,
)
from atrox.engine.approval import (
    ApprovalGate,
    ApprovalOutcome,
    ApprovalRequest,
    ApprovalVerdict,
)
from atrox.engine.context_hooks import ContextHooks
from atrox.engine.hooks import HookPoints, HookRecorder, Hooks
from atrox.engine.loop import Agent, AgentDeps, TurnLimits, TurnResult
from atrox.engine.prompt import PromptSlot, build_prefix
from atrox.engine.sessions import SessionHeader, SessionStore
from atrox.engine.states import LoopState
from atrox.events import (
    Envelope,
    Event,
    EventBus,
    StateChanged,
    SubagentEnded,
    SubagentEvent,
    SubagentStarted,
    ToolCallStarted,
    format_ts,
    to_wire,
)
from atrox.providers import ModelProfile, Provider, estimate_text_tokens
from atrox.safety import EXPLORE_COMMANDS_HINT, read_only_refusal
from atrox.sandbox import WORKSPACE_ROOT
from atrox.tools import (
    ERROR_INVALID_ARGUMENTS,
    BaseTool,
    Tool,
    ToolContext,
    ToolFailure,
    ToolRegistry,
)

__all__ = [
    "EXPLORE_MACHINE_NAME",
    "EXPLORE_PROFILE",
    "EXPLORE_SYSTEM_PROMPT",
    "EXPLORE_TOOL_NAME",
    "EXPLORE_TRANSITIONS",
    "SHELL_TOOL",
    "ExploreDeps",
    "ExploreGate",
    "ExploreState",
    "ExploreTool",
    "ReadOnlyBash",
    "Subagent",
    "SubagentProfile",
    "TaintRelay",
    "cap_report",
    "check_paths",
    "check_task",
    "child_tools",
    "new_explore_machine",
]

EXPLORE_TOOL_NAME: Final[str] = "explore"
"""Name of the tool the main agent calls."""

EXPLORE_MACHINE_NAME: Final[str] = "explore"
"""Name of the exploration state machine in ``state.changed`` events (child bus)."""

EXPLORE_SYSTEM_PROMPT: Final[str] = """\
You are the explore helper of ATROX, a coding agent. The main agent sent you one \
question about the project in /workspace. Find the answer in the files and report \
back. You can only look: `read`, `grep` and `glob` work on files, and `bash` runs \
read-only commands (ls, find, wc, head, tail, cat, tree, du). Nothing can be \
changed, installed, run or fetched, so do not try.

# How to work
- Search broadly first: `glob` for file names, `grep` for names, error messages and \
config keys. Then `read` only the parts that matter, with `offset` and `limit`; do \
not read large files whole.
- Follow the trail: definition, callers, tests, configuration.
- You have few steps and a small context. Make several calls in one step when they \
do not depend on each other. Never repeat a call. Stop as soon as you can answer.
- If something does not exist or cannot be found, say so: that is an answer too.

# Report
When you know enough, reply without a tool call. That reply is all the main agent \
sees of your work: it cannot see your searches, so the reply must stand on its own. \
Keep it under 500 words, in this form:

## Answer
The direct answer, in one to five sentences.

## Evidence
- `path/to/file.py:42` - what is there and why it matters (one line each, most \
important first, at most 10)

## Notes
What is uncertain, what you could not find, what to look at next. Leave it out if \
there is nothing.

Cite path:line for every claim. Quote code only where the exact text matters, a \
few lines at most. Never paste whole files.
"""
"""The helper's system prompt: role, read-only tools, search strategy, report format."""

SHELL_TOOL: Final[str] = "bash"
"""The name of the helper's (restricted) shell tool."""


@dataclass(frozen=True, slots=True)
class SubagentProfile:
    """What makes one kind of read-only helper: its name, prompt and tools.

    Attributes:
        name: Names the helper in ``subagent.*`` events and the result's footer.
        system_prompt: The helper's system prompt (frozen in its prefix).
        tools: The names of the read-only tools it may use (``bash`` stands for
            the restricted :class:`ReadOnlyBash`); ``None`` allows every
            read-only tool it is given.
        label: How denials and the harness's own report name the helper.
        retry: The advice that ends the harness's report when there is none.
    """

    name: str
    system_prompt: str
    tools: frozenset[str] | None = None
    label: str = "explore helper"
    retry: str = "call explore again with a narrower task"


EXPLORE_PROFILE: Final[SubagentProfile] = SubagentProfile(
    name="explore", system_prompt=EXPLORE_SYSTEM_PROMPT
)
"""The ``explore`` helper."""

_NOTE: Final[str] = "[system note]"
_MAX_TASK_CHARS: Final[int] = 4_000
_MAX_PATHS: Final[int] = 20
_MAX_EVENT_TASK_CHARS: Final[int] = 300
_MAX_LISTED_CALLS: Final[int] = 12
_MAX_SUMMARY_CHARS: Final[int] = 160
_MS_PER_S: Final[int] = 1000
# Longest the final "write your report now" turn may take.
_REPORT_TURN_S: Final[float] = 120.0
_CUT_NOTE: Final[str] = "[report cut by the harness to its size limit]"
# The turn ends after which the helper is asked once more for its report.
_REPORT_AFTER: Final[frozenset[str]] = frozenset(
    {
        "step_limit",
        "token_limit",
        "time_limit",
        "denial_limit",
        "loop_guard",
        "no_progress",
        "context_overflow",
        "completed",  # completed with an empty answer
    }
)
_SHELL_PARAMETERS: Final[tuple[str, ...]] = ("command", "timeout_s")
# Put in front of every command of the helper's bash. git's repository settings can
# run programs (fsmonitor, pager, external diff, textconv, hooks); this switches
# them off for the allowed read-only subcommands and keeps `git status` from
# rewriting the index.
_GIT_GUARD: Final[str] = (
    "export GIT_OPTIONAL_LOCKS=0 GIT_PAGER=cat PAGER=cat GIT_CONFIG_COUNT=3 "
    "GIT_CONFIG_KEY_0=core.fsmonitor GIT_CONFIG_VALUE_0=false "
    "GIT_CONFIG_KEY_1=core.pager GIT_CONFIG_VALUE_1=cat "
    "GIT_CONFIG_KEY_2=core.hooksPath GIT_CONFIG_VALUE_2=/dev/null; "
    'git() { case "$1" in diff|show|log|blame) _s="$1"; shift; '
    'command git "$_s" --no-ext-diff --no-textconv "$@";; *) command git "$@";; esac; }; '
)


# --- the exploration's state machine ------------------------------------------------


class ExploreState(Enum):
    """Where one exploration is.

    * ``EXPLORING``: the helper works; read-only calls may run.
    * ``REPORTING``: a cap stopped it before it answered; it is asked for the
      report and every tool call is denied.
    * ``FINISHED``: over (report handed back, or the call was cancelled).
    """

    EXPLORING = "exploring"
    REPORTING = "reporting"
    FINISHED = "finished"


EXPLORE_TRANSITIONS: Final[Mapping[ExploreState, frozenset[ExploreState]]] = {
    ExploreState.EXPLORING: frozenset({ExploreState.REPORTING, ExploreState.FINISHED}),
    ExploreState.REPORTING: frozenset({ExploreState.FINISHED}),
    ExploreState.FINISHED: frozenset(),
}


def new_explore_machine() -> StateMachine[ExploreState]:
    """Return a new exploration machine in ``EXPLORING``."""
    return StateMachine(ExploreState.EXPLORING, EXPLORE_TRANSITIONS, name=EXPLORE_MACHINE_NAME)


# --- collaborators ------------------------------------------------------------------


class TaintRelay(Protocol):
    """Where the calls the helper ran are reported, so the parent is tainted by them.

    ``atrox.safety.TaintTracker.observe`` (and the engine's ``SessionTaint``) has
    this shape; the parent session's tracker is passed in.
    """

    def observe(
        self,
        tool: str,
        arguments: Mapping[str, Any],
        *,
        tool_call_id: str | None = None,
        paths: Sequence[str] = (),
    ) -> object:
        """Take note of one call that ran in the helper."""
        ...


@dataclass(frozen=True, slots=True)
class ExploreDeps:
    """What :class:`ExploreTool` needs; built by the composition root.

    Attributes:
        provider: The model client (the parent's).
        bus: The parent session's event bus.
        clock: Time source for caps and durations.
        ids: Generator of the child sessions' and turns' ids.
        pipeline: The tier-0 output pipeline for the helper's tool results.
        tools: The tools the helper may use. Only read-only ones are kept;
            ``bash`` is wrapped in :class:`ReadOnlyBash`.
        parent_session_id: The parent session (named in the child's header).
        model: Name of the model, for the child's header.
        settings: Caps, report size and concurrency.
        engine: The parent's loop settings; the child's caps replace its limits.
        context: The context budget of the child.
        profile: The model profile.
        approval: The parent's approval gate; ``None`` allows every read-only call.
        store: Where child sessions are stored; ``None`` keeps them in memory.
        workspace: The workspace as the agent sees it, for the child's header.
        agents_md: The project instructions, used if ``settings.agents_md``.
        context_hooks: Builds the masking and compaction hooks of one child,
            given its bus (the hooks' manager is closed with the child); ``None``
            runs the child without.
        taint: The parent's taint tracker (see :class:`TaintRelay`); ``None``
            when the session tracks no taint.
        shell: Whether the helper gets its restricted ``bash``. The composition
            root turns it off for the host backend: without a container the
            helper has ``read``, ``grep`` and ``glob`` only.
        hooks: The session's lifecycle hooks; their ``PreToolUse`` hooks run for
            the helper's calls too, and can only deny (see :class:`ExploreGate`).
        hook_recorder: Where those hook decisions are recorded.
    """

    provider: Provider
    bus: EventBus
    clock: Clock
    ids: IdGenerator
    pipeline: OutputPipeline
    tools: Sequence[Tool]
    parent_session_id: SessionId
    model: str
    settings: ExploreConfig = field(default_factory=ExploreConfig)
    engine: EngineConfig = field(default_factory=EngineConfig)
    context: ContextConfig = field(default_factory=ContextConfig)
    profile: ModelProfile | None = None
    approval: ApprovalGate | None = None
    store: SessionStore | None = None
    workspace: str | None = None
    agents_md: PromptSlot | None = None
    context_hooks: Callable[[EventBus], ContextHooks] | None = None
    taint: TaintRelay | None = None
    shell: bool = True
    hooks: Hooks | None = None
    hook_recorder: HookRecorder | None = None


# --- the helper's bash --------------------------------------------------------------


class ReadOnlyBash(BaseTool):
    """``bash`` restricted to read-only command lines (``atrox.safety.read_only_refusal``).

    Advertised under the same name, without ``run_in_background``. It is marked
    read-only because it refuses every line the allow-list does not accept; the
    policy still sees the call as a ``bash`` call and applies its rules to the
    command, and the sandbox is still the boundary.
    """

    def __init__(self, inner: Tool, *, label: str = "explore helper") -> None:
        """Wrap ``inner``, the session's ``bash`` tool; ``label`` names the helper."""
        properties = inner.spec.parameters.get("properties", {})
        spec = ToolSpec(
            name=inner.spec.name,
            description=(
                "Run a read-only command in the workspace and return its output. Only "
                f"these work: {EXPLORE_COMMANDS_HINT}. Everything else is refused. "
                "Every call starts in the workspace root."
            ),
            parameters={
                "type": "object",
                "properties": {
                    name: properties[name] for name in _SHELL_PARAMETERS if name in properties
                },
                "required": ["command"],
                "additionalProperties": False,
            },
        )
        super().__init__(spec, read_only=True, is_outward_facing=False)
        self._inner: Final[Tool] = inner
        self._label: Final[str] = label

    def refusal(self, args: Mapping[str, Any]) -> str | None:
        """Return why a call with ``args`` may not run, or ``None`` if it may."""
        command = args.get("command")
        if not isinstance(command, str):
            return None  # the schema check reports it
        why = read_only_refusal(command)
        if why is None:
            return None
        return (
            f"Refused: {why}. The {self._label}'s bash runs only {EXPLORE_COMMANDS_HINT}. "
            "Prefer the `read`, `grep` and `glob` tools."
        )

    def touches_paths(
        self, args: Mapping[str, Any], workspace_root: PurePosixPath = WORKSPACE_ROOT
    ) -> list[str]:
        """Return what the wrapped tool says (unknown for a shell)."""
        return self._inner.touches_paths(args, workspace_root)

    async def _run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        refusal = self.refusal(args)
        if refusal is not None:
            raise ToolFailure(refusal, ERROR_INVALID_ARGUMENTS)
        command = f"{_GIT_GUARD}{args['command']}"
        return await self._inner.run({**args, "command": command}, ctx)


# --- the helper's gate --------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Allowed:
    """A call the gate let through: what the taint relay and the fallback report need."""

    tool: str
    arguments: Mapping[str, Any]
    paths: tuple[str, ...]
    summary: str


class ExploreGate:
    """The helper's approval gate: read-only calls only, and nobody is asked.

    Every call that is not read-only (or a ``bash`` line off the allow-list) is
    denied here. Then the session's ``PreToolUse`` hooks run (with ``hooks``), with
    deny-only effect: a hook's denial, its ``ask``, a replacement of the arguments
    and ``continue: false`` all deny the call. The rest goes to the parent's gate,
    whose deny rules, audit log and always-ask rules apply as for the parent's own
    calls; a call that gate would put before a person is denied: the helper cannot
    ask, the main agent can. While the exploration is ``REPORTING`` every call is
    denied.
    """

    def __init__(
        self,
        inner: ApprovalGate | None,
        machine: StateMachine[ExploreState],
        hooks: HookPoints | None = None,
        *,
        label: str = "explore helper",
    ) -> None:
        """Wrap ``inner`` (the parent's gate; ``None`` allows) for one exploration.

        ``label`` names the helper in the denials.
        """
        self._inner: Final[ApprovalGate | None] = inner
        self._machine: Final[StateMachine[ExploreState]] = machine
        self._hooks: Final[HookPoints | None] = hooks
        self._label: Final[str] = label
        self._allowed: Final[dict[str, _Allowed]] = {}

    def allowed(self, tool_call_id: str) -> "_Allowed | None":
        """Return the call with this id if the gate allowed it."""
        return self._allowed.get(tool_call_id)

    async def check(self, request: ApprovalRequest) -> ApprovalVerdict:
        """Decide about one of the helper's calls; never asks."""
        if self._machine.state is not ExploreState.EXPLORING:
            return ApprovalVerdict.deny(
                "Exploring is over: do not call tools. Write your report now.",
                rule="explore.reporting",
            )
        tool = request.tool
        if not tool.read_only:
            return ApprovalVerdict.deny(
                f"The {self._label} may only use read-only tools; `{request.call.name}` "
                "is not one.",
                rule="explore.read_only",
            )
        if isinstance(tool, ReadOnlyBash):
            refusal = tool.refusal(request.arguments)
            if refusal is not None:
                return ApprovalVerdict.deny(refusal, rule="explore.read_only_command")
        refusal = await self._hook_refusal(request)
        if refusal is not None:
            return ApprovalVerdict.deny(refusal, by="hook", rule="hook.pre_tool_use")
        verdict = (
            ApprovalVerdict.allow(rule="explore.read_only")
            if self._inner is None
            else await self._inner.check(request)
        )
        if verdict.outcome is ApprovalOutcome.ASK:
            return ApprovalVerdict.deny(
                f"This call needs a person's approval, and the {self._label} cannot ask "
                f"for it ({verdict.reason or verdict.rule}). Leave it out; mention it in "
                "your report if it matters.",
                rule=verdict.rule,
            )
        if verdict.outcome is ApprovalOutcome.ALLOW:
            self._allowed[request.call.id] = _Allowed(
                tool=request.call.name,
                arguments=dict(request.arguments),
                paths=request.touched_paths,
                summary=request.summary,
            )
        return verdict

    async def _hook_refusal(self, request: ApprovalRequest) -> str | None:
        """Run the ``PreToolUse`` hooks; return why they stop the call, if they do."""
        if self._hooks is None:
            return None
        call = request.call
        decision = await self._hooks.pre_tool_use(call.name, request.arguments, call.id)
        if decision.deny is not None:
            return decision.deny
        if decision.ask is not None:
            return (
                f"A PreToolUse hook wants a person to decide ({decision.ask}), and the "
                f"{self._label} cannot ask. Leave this call out."
            )
        if decision.updated_input is not None:
            return (
                "A PreToolUse hook wanted to change this call's arguments; the "
                f"{self._label} does not run changed calls. Leave it out."
            )
        if decision.stop is not None:
            return f"A PreToolUse hook stopped this call: {decision.stop}"
        return None

    async def wait(self, request: ApprovalRequest, approval_id: str) -> ApprovalVerdict:
        """Deny: :meth:`check` never asks, so nothing waits for a person."""
        del request, approval_id
        return ApprovalVerdict.deny(f"the {self._label} does not ask for approval")


# --- events -------------------------------------------------------------------------


class _ChildBus(EventBus):
    """The helper's bus: every envelope is also handed to ``forward``, in ``seq`` order.

    The bus's own subscribers never publish while an event is delivered, so each
    ``publish`` returns before the next one starts and forwarding follows ``seq``.
    """

    def __init__(
        self, session_id: SessionId, clock: Clock, forward: Callable[[Envelope], None]
    ) -> None:
        super().__init__(session_id, clock)
        self._forward: Final[Callable[[Envelope], None]] = forward

    def publish(self, event: Event) -> Envelope:
        """Publish ``event`` on this bus, then forward its envelope."""
        envelope = super().publish(event)
        self._forward(envelope)
        return envelope


@dataclass(slots=True)
class _Tally:
    """What one exploration used, over its turns."""

    steps: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    started_calls: list[str] = field(default_factory=list)

    def add(self, result: TurnResult) -> None:
        self.steps += result.steps
        self.input_tokens += result.input_tokens
        self.output_tokens += result.output_tokens


# --- the tool -----------------------------------------------------------------------


class Subagent:
    """One kind of read-only helper: its frozen prefix, its tools, the run of one task.

    Built once per session and profile; every :meth:`run` builds a fresh child
    agent, session and bus (see the module docstring). Slots are the caller's.
    """

    def __init__(self, deps: ExploreDeps, profile: SubagentProfile = EXPLORE_PROFILE) -> None:
        """Create the helper of ``profile`` for one session."""
        self._deps: Final[ExploreDeps] = deps
        self._profile: Final[SubagentProfile] = profile
        self._registry: Final[ToolRegistry] = ToolRegistry(
            child_tools(deps.tools, shell=deps.shell, allowed=profile.tools, label=profile.label)
        )
        self._prefix = build_prefix(
            self._registry.specs(),
            system_prompt=profile.system_prompt,
            agents_md=deps.agents_md if deps.settings.agents_md else None,
        )

    @property
    def profile(self) -> SubagentProfile:
        """What kind of helper this is."""
        return self._profile

    @property
    def child_tools(self) -> tuple[str, ...]:
        """Names of the tools the helper gets, in the order it sees them."""
        return self._registry.names

    @property
    def child_system_prompt(self) -> str:
        """The helper's whole system message (prompt and slots)."""
        return self._prefix.system.text

    async def run(  # noqa: PLR0915 - one exploration, start to clean-up
        self, task: str, paths: tuple[str, ...], steps: int, ctx: ToolContext
    ) -> ToolResult:
        """Run the helper on ``task`` and return its (capped, pinned) report."""
        deps, profile = self._deps, self._profile
        clock, parent_bus = deps.clock, deps.bus
        child_id = deps.ids.session_id()
        call_id = ctx.tool_call_id
        tally = _Tally()

        def forward(envelope: Envelope) -> None:
            event = envelope.event
            if isinstance(event, ToolCallStarted):
                tally.started_calls.append(event.tool_call_id)
            if event.STREAM_DELTA or isinstance(event, StateChanged):
                return
            _publish(
                parent_bus,
                SubagentEvent(
                    tool_call_id=call_id, child_session_id=child_id, envelope=to_wire(envelope)
                ),
            )

        machine = new_explore_machine()
        bus = _ChildBus(child_id, clock, forward)
        machine.subscribe(bus.state_observer(EXPLORE_MACHINE_NAME))
        gate = ExploreGate(
            deps.approval,
            machine,
            None
            if deps.hooks is None
            else HookPoints(
                deps.hooks,
                bus=bus,
                pipeline=deps.pipeline,
                ids=deps.ids,
                session_id=child_id,
                recorder=deps.hook_recorder,
            ),
            label=profile.label,
        )
        hooks = deps.context_hooks(bus) if deps.context_hooks is not None else None
        header = SessionHeader(
            session_id=child_id,
            created_at=format_ts(clock.now()),
            model=deps.model,
            prefix=self._prefix,
            profile=deps.profile.name if deps.profile is not None else None,
            workspace=deps.workspace,
            parent_session_id=deps.parent_session_id,
            parent_relation="subagent",
        )
        agent: Agent | None = None
        reason = "error"
        report = ""
        report_tokens = 0
        truncated = False
        started = clock.monotonic()
        _publish(
            parent_bus,
            SubagentStarted(
                tool_call_id=call_id,
                child_session_id=child_id,
                agent=profile.name,
                task=_shorten(task, _MAX_EVENT_TASK_CHARS),
            ),
        )
        try:
            log = deps.store.create(header) if deps.store is not None else None
            agent = Agent(self._child_deps(bus, gate, hooks, steps, ctx), header, log=log)
            first = await agent.run_turn(
                _first_message(task, paths, steps), limits=_exploring_limits(deps.settings, steps)
            )
            tally.add(first)
            reason = first.reason
            text = first.text.strip() if first.completed else ""
            if not text and first.reason in _REPORT_AFTER:
                machine.transition(ExploreState.REPORTING, reason=first.reason)
                second = await agent.run_turn(
                    _report_now(first),
                    limits=_reporting_limits(
                        deps.settings, steps, tally, clock.monotonic() - started
                    ),
                )
                tally.add(second)
                text = second.text.strip() if second.completed else ""
            machine.transition(ExploreState.FINISHED, reason=reason)
            if text:
                report, truncated = cap_report(text, deps.settings.report_max_tokens)
                report_tokens = estimate_text_tokens(report)
            self._relay_taint(gate, tally)
            return _result(
                report or _fallback_report(first, gate, tally, profile),
                reported=bool(report),
                reason=reason,
                tally=tally,
                child_id=child_id,
                report_tokens=report_tokens,
                truncated=truncated,
                name=profile.name,
            )
        except asyncio.CancelledError:
            reason = "interrupted"
            raise
        finally:
            if machine.can(ExploreState.FINISHED):
                machine.transition(ExploreState.FINISHED, reason=reason)
            try:
                if agent is not None and agent.state is not LoopState.CLOSED:
                    agent.close(reason)
            finally:
                if hooks is not None:
                    hooks.manager.close()
                bus.close()
                _publish(
                    parent_bus,
                    SubagentEnded(
                        tool_call_id=call_id,
                        child_session_id=child_id,
                        agent=profile.name,
                        reason=reason,
                        steps=tally.steps,
                        tool_calls=len(tally.started_calls),
                        input_tokens=tally.input_tokens,
                        output_tokens=tally.output_tokens,
                        report_tokens=report_tokens,
                        truncated=truncated,
                        duration_ms=round(max(0.0, clock.monotonic() - started) * _MS_PER_S),
                    ),
                )

    def _child_deps(
        self,
        bus: EventBus,
        gate: ExploreGate,
        hooks: ContextHooks | None,
        steps: int,
        ctx: ToolContext,
    ) -> AgentDeps:
        deps, settings = self._deps, self._deps.settings
        config = deps.engine.model_copy(
            update={
                "max_steps": steps,
                "max_turn_tokens": settings.max_tokens,
                "max_turn_seconds": settings.max_seconds,
                "tool_timeout_s": min(deps.engine.tool_timeout_s, settings.max_seconds),
                "verify_nudge": False,
            }
        )
        return AgentDeps(
            provider=deps.provider,
            registry=self._registry,
            # A context of its own, without the parent's subagents: no nesting.
            tool_context=ToolContext(
                backend=ctx.backend,
                clock=ctx.clock,
                limits=ctx.limits,
                workspace_root=ctx.workspace_root,
            ),
            pipeline=deps.pipeline,
            bus=bus,
            clock=deps.clock,
            ids=deps.ids,
            config=config,
            context=deps.context,
            profile=deps.profile,
            approval=gate,
            compactor=hooks,
            masker=hooks,
            sizer=hooks,
        )

    def _relay_taint(self, gate: ExploreGate, tally: _Tally) -> None:
        """Report the calls the helper ran to the parent's taint tracker."""
        relay = self._deps.taint
        if relay is None:
            return
        for call_id in tally.started_calls:
            allowed = gate.allowed(call_id)
            if allowed is not None:
                relay.observe(
                    allowed.tool, allowed.arguments, tool_call_id=call_id, paths=allowed.paths
                )


class ExploreTool(BaseTool):
    """The ``explore`` tool: runs the read-only helper and returns its report.

    One instance per session. It holds the helper (a :class:`Subagent` of the
    ``explore`` profile) and a semaphore of ``explore.concurrency`` slots, which
    other helpers of the session may share (``slots``). See the module docstring.
    """

    def __init__(self, deps: ExploreDeps, *, slots: asyncio.Semaphore | None = None) -> None:
        """Create the tool for one session; ``slots`` defaults to a semaphore of its own."""
        settings = deps.settings
        super().__init__(_spec(settings), read_only=True)
        self._deps: Final[ExploreDeps] = deps
        self._helper: Final[Subagent] = Subagent(deps, EXPLORE_PROFILE)
        self._slots: Final[asyncio.Semaphore] = (
            slots if slots is not None else asyncio.Semaphore(settings.concurrency)
        )

    def slot(self) -> AbstractAsyncContextManager[object]:
        """One of the ``explore.concurrency`` slots (``atrox.engine.dispatch.SlottedTool``).

        The dispatcher holds it while a call runs, and waits for it before the
        call's time limit starts.
        """
        return self._slots

    @property
    def child_tools(self) -> tuple[str, ...]:
        """Names of the tools the helper gets, in the order it sees them."""
        return self._helper.child_tools

    @property
    def child_system_prompt(self) -> str:
        """The helper's whole system message (prompt and slots)."""
        return self._helper.child_system_prompt

    async def _run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        task = check_task(args.get("task"))
        paths = check_paths(args.get("paths"))
        limit = self._deps.settings.max_steps
        asked = args.get("max_steps")
        steps = limit if asked is None else max(2, min(int(asked), limit))
        return await self._helper.run(task, paths, steps, ctx)


def check_task(value: object) -> str:
    """Return the stripped ``task`` argument of a helper call.

    Raises:
        ToolFailure: It is empty or too long.
    """
    task = str(value if value is not None else "").strip()
    if not task:
        raise ToolFailure("`task` is empty: say what the helper should find out.")
    if len(task) > _MAX_TASK_CHARS:
        raise ToolFailure(
            f"`task` is {len(task)} characters long; keep it under {_MAX_TASK_CHARS}."
        )
    return task


def check_paths(value: object) -> tuple[str, ...]:
    """Return the non-empty ``paths`` of a helper call.

    Raises:
        ToolFailure: There are too many.
    """
    raw = value if isinstance(value, list) else []
    paths = tuple(str(path).strip() for path in raw if str(path).strip())
    if len(paths) > _MAX_PATHS:
        raise ToolFailure(f"give at most {_MAX_PATHS} `paths`.")
    return paths


# --- helpers ------------------------------------------------------------------------


def _spec(settings: ExploreConfig) -> ToolSpec:
    """The ``explore`` tool definition (part of the parent's frozen prefix)."""
    return ToolSpec(
        name=EXPLORE_TOOL_NAME,
        description=(
            "Hand a question about this project to a read-only helper agent and get "
            f"back a short report (answer plus path:line evidence, under ~"
            f"{settings.report_max_tokens} tokens). The helper starts with a fresh "
            "context and its own read, grep, glob and read-only bash, so the files it "
            "reads do not fill yours. Use it for open questions that need three or "
            "more searches and reads across files (where is X defined and used, how "
            "does Y work, which files handle Z). Do not use it for one known file or a "
            "single grep: do that yourself, it is much faster. A call takes a while "
            "(often minutes) and the helper cannot see this conversation, edit files "
            "or run code, so put everything it needs into `task`. Ask one focused "
            "question per call."
        ),
        parameters={
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": (
                        "The question, self-contained: what to find out, the names, "
                        "error messages or behaviour to look for, and what the answer "
                        "should contain."
                    ),
                },
                "paths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional: files or directories to start from.",
                },
                "max_steps": {
                    "type": "integer",
                    "minimum": 2,
                    "maximum": settings.max_steps,
                    "description": (
                        f"Optional: most steps the helper may take (default and "
                        f"maximum {settings.max_steps}). Fewer for a narrow question."
                    ),
                },
            },
            "required": ["task"],
            "additionalProperties": False,
        },
    )


def child_tools(
    tools: Sequence[Tool],
    *,
    shell: bool,
    allowed: frozenset[str] | None = None,
    label: str = "explore helper",
) -> tuple[Tool, ...]:
    """The helper's tools: read-only ones, ``bash`` restricted (or left out), no ``explore``.

    Args:
        tools: The tools on offer.
        shell: Whether ``bash`` is kept (wrapped in :class:`ReadOnlyBash`).
        allowed: Only tools of these names are kept; ``None`` keeps every one.
        label: Names the helper in the refusals of its ``bash``.
    """
    chosen: list[Tool] = []
    for tool in tools:
        name = tool.spec.name
        if isinstance(tool, ExploreTool) or name == EXPLORE_TOOL_NAME:
            continue  # no nesting
        if allowed is not None and name not in allowed:
            continue
        if name == SHELL_TOOL:
            if shell:
                chosen.append(
                    tool if isinstance(tool, ReadOnlyBash) else ReadOnlyBash(tool, label=label)
                )
        elif tool.read_only:
            chosen.append(tool)
    return tuple(chosen)


def _exploring_limits(settings: ExploreConfig, steps: int) -> TurnLimits:
    """The caps of the exploring turn: the budget less what the report turn keeps.

    The report turn keeps one step, a tenth of the tokens and up to two minutes (a
    quarter of a shorter time budget), so the two turns together stay within
    ``steps``, ``max_tokens`` and ``max_seconds`` (plus the request in flight when
    a cap is reached).
    """
    reserve_s = min(_REPORT_TURN_S, settings.max_seconds / 4)
    return TurnLimits(
        max_steps=max(1, steps - 1),
        max_tokens=settings.max_tokens - settings.max_tokens // 10,
        max_seconds=settings.max_seconds - reserve_s,
    )


def _reporting_limits(
    settings: ExploreConfig, steps: int, tally: _Tally, elapsed: float
) -> TurnLimits:
    """The caps of the report turn: what is left of the budget, at most two steps."""
    used = tally.input_tokens + tally.output_tokens
    return TurnLimits(
        max_steps=min(2, max(1, steps - tally.steps)),
        max_tokens=max(1, settings.max_tokens - used),
        max_seconds=max(1.0, settings.max_seconds - elapsed),
    )


def _first_message(task: str, paths: tuple[str, ...], steps: int) -> str:
    """The helper's task, as its first user message."""
    parts = [f"Question from the main agent:\n\n{task}"]
    if paths:
        parts.append("Start from: " + ", ".join(f"`{path}`" for path in paths))
    parts.append(
        f"You have {steps} steps; a step is one reply of yours. Use at most {steps - 1} "
        "for tool calls, then reply with the report. Report earlier if you can."
    )
    return "\n\n".join(parts)


def _report_now(first: TurnResult) -> str:
    """The message of the extra turn that asks for the report."""
    why = {
        "step_limit": "you used all your steps",
        "token_limit": "you used your token budget",
        "time_limit": "your time is up",
        "context_overflow": "your context is full",
        "completed": "your last reply was empty",
    }.get(first.reason, "you were stopped")
    return (
        f"{_NOTE} Exploring is over ({why}). Do not call any tools: every call is "
        "refused now. Write your report from what you have found so far, in the report "
        "format, and say what you could not check."
    )


def cap_report(
    text: str, max_tokens: int, *, estimate: Callable[[str], int] = estimate_text_tokens
) -> tuple[str, bool]:
    """Cut ``text`` to at most about ``max_tokens`` tokens.

    A report within the limit comes back unchanged. A longer one is cut at the last
    line break that fits (or mid-line if a line break would lose more than half)
    and ends with a note that the harness cut it.

    Returns:
        The report and whether it was cut.
    """
    if estimate(text) <= max_tokens:
        return text, False
    budget = max(0, max_tokens - estimate(_CUT_NOTE) - 1)
    low, high = 0, len(text)
    while low < high:  # the longest prefix within the budget
        middle = (low + high + 1) // 2
        if estimate(text[:middle]) <= budget:
            low = middle
        else:
            high = middle - 1
    kept = text[:low]
    line_end = kept.rfind("\n")
    if line_end > len(kept) // 2:
        kept = kept[:line_end]
    return f"{kept.rstrip()}\n{_CUT_NOTE}", True


def _fallback_report(
    first: TurnResult, gate: ExploreGate, tally: _Tally, profile: SubagentProfile
) -> str:
    """The report the harness writes when the helper wrote none."""
    detail = f": {first.detail}" if first.detail else ""
    lines = [f"The {profile.label} stopped without a report ({first.reason}{detail})."]
    made = [gate.allowed(call_id) for call_id in tally.started_calls]
    summaries = [_shorten(call.summary, _MAX_SUMMARY_CHARS) for call in made if call is not None]
    if summaries:
        lines.append(f"It ran {len(summaries)} tool calls:")
        lines.extend(f"- {summary}" for summary in summaries[:_MAX_LISTED_CALLS])
        if len(summaries) > _MAX_LISTED_CALLS:
            lines.append(f"- ... and {len(summaries) - _MAX_LISTED_CALLS} more")
    lines.append(f"Look yourself, or {profile.retry}.")
    return "\n".join(lines)


def _result(  # noqa: PLR0913 - the facts of one finished exploration
    text: str,
    *,
    reported: bool,
    reason: str,
    tally: _Tally,
    child_id: SessionId,
    report_tokens: int,
    truncated: bool,
    name: str,
) -> ToolResult:
    """The tool result: the report, a one-line footer, pinned metadata."""
    footer = f"[{name}: {reason}, {tally.steps} steps, {len(tally.started_calls)} tool calls]"
    metadata: dict[str, Any] = {
        PINNED_METADATA_KEY: True,
        "explore_session_id": str(child_id),
        "explore_reason": reason,
        "subagent": name,
        "report_tokens": report_tokens,
        "report_truncated": truncated,
    }
    content = f"{text}\n\n{footer}"
    if reported:
        return ToolResult.ok(content, **metadata)
    return ToolResult.error(content, error_kind="no_report", **metadata)


def _publish(bus: EventBus, event: Event) -> None:
    """Publish on the parent's bus; a closed bus (session over) is no reason to fail."""
    try:
        bus.publish(event)
    except BusClosedError:
        return


def _shorten(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"
