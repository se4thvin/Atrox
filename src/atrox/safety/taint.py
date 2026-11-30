"""Taint tracking: has this session read content that someone else wrote?

Principle (``docs/DESIGN.md`` section 9): assume the model can be hijacked, and
assume that whatever it reads from the outside may be what hijacks it. Detecting
injected instructions does not work against an adaptive attacker, so the harness
does not try. It records *that* untrusted content entered the session, and from
then on lets nothing the model asks for in the always-ask classes run without a
person (:mod:`atrox.safety.policy`), and routes memory writes to the inbox
(``atrox.memory``).

Sources (:class:`TaintSources`, declarative, decided from the tool's name and
arguments alone):

====================================== ===========================================
output of                              taints?
====================================== ===========================================
``read``, ``write``, ``edit``, ``grep``, no: the workspace, which the user trusts
``glob``, ``todo``, the memory tools,  (see "workspace" below), and the
``tool_search``, ``skill``, the goal   harness's own bookkeeping
tools (``goal_complete``,
``goal_blocked``, ``sleep``,
``wait_for_job``)
``bash``                               only when the command fetches network
                                       content (``curl``, ``wget``, ``git clone``,
                                       ``gh``, ``ssh`` ...) or cannot be read with
                                       confidence (:func:`~atrox.safety.commands.
                                       network_fetch`)
``explore``                            not by itself: each call the helper ran
                                       is observed as if the session had made
                                       it (``atrox.engine.explore``)
an MCP tool (``mcp__<server>__<tool>``) yes, unless the user marks it trusted
web and fetch tools, and any tool the  yes, unless the user marks it trusted
harness does not know
====================================== ===========================================

The user marks sources trusted with ``permissions.trusted_sources`` in their own
config: tool-name patterns such as ``mcp__docs__*`` (one server) or ``web_fetch``.
No project file can, trusted or not. A workspace the user has not trusted
(``atrox trust``, ``--trust-project``) taints every session in it from the start:
its files, ``AGENTS.md`` and skills are someone else's words.
``permissions.workspace = "trusted"`` or ``"untrusted"`` overrides that.

**One-way.** :class:`TaintTracker` holds a :class:`~atrox.core.StateMachine` with
the states ``clean`` and ``tainted``, and ``tainted`` has no way out. Nothing
within a session clears it: not a compaction (the summary was written by a model
that had read the untrusted content, so it is untrusted content itself), not
masking, not turning the guardrails off and on again. The engine persists the
first taint in the session file (a ``taint`` record), so a resumed session is
tainted again; a fork is tainted when it copies the message the taint came with.
Only a new session (or a fork from before that message) starts clean, and then
only if its workspace is trusted.

**Tracked with guardrails off.** The master switch stops the *gating* (the
policy allows everything, memory writes go to ``notes/``), not the tracking:
``session.tainted`` is still published and audited, and a front end can show it.
Turning the guardrails on again in a tainted session gates from then on, and
memory is quarantined from then on.

What this is not: a guarantee that every untrusted byte is seen. Code in another
language, a script file or a package manager can fetch content the shell reader
does not see; that is why the sandbox, its network profile and the absence of
credentials in it remain the boundary.
"""

import fnmatch
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum, StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final

from atrox.core import StateMachine
from atrox.core.errors import SafetyError
from atrox.events import ErrorEvent, EventBus, SessionTainted
from atrox.safety.audit import Actor, AuditLog
from atrox.safety.commands import broad_read, memory_access, network_fetch
from atrox.safety.paths import memory_inbox
from atrox.safety.rules import DEFAULT_SHELL_TOOLS
from atrox.safety.shell import analyse

__all__ = [
    "DEFAULT_TRUSTED_TOOLS",
    "TAINT_TRANSITIONS",
    "TaintKind",
    "TaintListener",
    "TaintSource",
    "TaintSources",
    "TaintState",
    "TaintTracker",
    "inbox_occupied",
]

DEFAULT_TRUSTED_TOOLS: Final[frozenset[str]] = frozenset(
    {
        "read",
        "write",
        "edit",
        "grep",
        "glob",
        "todo",
        "memory_write",
        "memory_read",
        "memory_search",
        "tool_search",
        "skill",
        # The explore helper's report: the calls the helper ran are observed one by
        # one through `atrox.engine.explore.TaintRelay`, so its own result is not.
        "explore",
        # The goal tools answer with a fixed harness text (atrox.goals.tools); the
        # only other words in it are the agent's own (the job's command line). A job's
        # output reaches a later session through the wake prompt, never through
        # `wait_for_job`, and a job that fetches network content tainted the session
        # when bash started it, as any bash command does.
        "goal_complete",
        "goal_blocked",
        "sleep",
        "wait_for_job",
    }
)
"""Built-in tools whose output is the workspace or the harness's own state.

``call_tool`` is not listed: it never runs itself (the engine observes the tool a
call is routed to), and if it ever did, unlisted fails closed. ``tool_search``
returns the definitions of tools the user approved to load; their descriptions
are still the servers' words (see ``docs/PERMISSIONS.md``)."""

_MCP_PREFIX: Final[str] = "mcp__"
_DETAIL_CHARS: Final[int] = 300


class TaintKind(StrEnum):
    """Where untrusted content came from."""

    TOOL = "tool"
    """A tool whose output is not trusted (web and fetch tools, unknown tools)."""
    MCP = "mcp"
    """A tool of an MCP server the user has not marked trusted."""
    SHELL = "shell_network"
    """A shell command that fetched content from the network."""
    WORKSPACE = "workspace"
    """The workspace itself is not trusted."""
    MEMORY_INBOX = "memory_inbox"
    """A read of ``.agent/inbox``: notes of tainted sessions nobody approved yet."""
    TAMPERING = "tampering"
    """A protected file was changed outside the tools allowed to change it."""


@dataclass(frozen=True, slots=True)
class TaintSource:
    """What made a session tainted.

    Attributes:
        kind: The kind of source.
        name: The tool (``web_fetch``, ``mcp__github__get_issue``, ``bash``) or,
            for :attr:`TaintKind.WORKSPACE`, the workspace.
        detail: Why, in words (``curl fetches content from another machine``).
        tool_call_id: The tool call whose result brought the content, if any.
    """

    kind: TaintKind
    name: str
    detail: str
    tool_call_id: str | None = None

    def describe(self) -> str:
        """One line for a person: what tainted the session."""
        return f"{self.kind.value} {self.name}: {self.detail}"

    def to_json(self) -> dict[str, str | None]:
        """The source as JSON data (session file, events, approval payloads)."""
        return {
            "kind": self.kind.value,
            "name": self.name,
            "detail": self.detail,
            "tool_call_id": self.tool_call_id,
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> "TaintSource":
        """Read a source written by :meth:`to_json`.

        Raises:
            ValueError: If ``data`` is not such a source.
        """
        kind, name, detail = data.get("kind"), data.get("name"), data.get("detail")
        call = data.get("tool_call_id")
        if not (isinstance(kind, str) and isinstance(name, str) and isinstance(detail, str)):
            raise ValueError("a taint source needs the strings kind, name and detail")
        if call is not None and not isinstance(call, str):
            raise ValueError("tool_call_id must be a string")
        return cls(TaintKind(kind), name, detail, call)


class TaintSources:
    """Which tools' output is trusted: the declarative classification.

    Immutable. See the module docstring for the table.
    """

    def __init__(
        self,
        trusted: Sequence[str] = (),
        *,
        builtin: frozenset[str] = DEFAULT_TRUSTED_TOOLS,
        shell_tools: frozenset[str] = DEFAULT_SHELL_TOOLS,
    ) -> None:
        """Create the classification.

        Args:
            trusted: The user's ``permissions.trusted_sources``: tool-name
                patterns (``*`` and ``?`` are wildcards) whose output is trusted.
            builtin: Built-in tools whose output is trusted.
            shell_tools: Tools whose ``command`` argument is a shell command line;
                trusted unless the command fetches network content.
        """
        self._trusted: Final[tuple[str, ...]] = tuple(trusted)
        self._builtin: Final[frozenset[str]] = builtin
        self._shell_tools: Final[frozenset[str]] = shell_tools

    def user_trusted(self, tool: str) -> bool:
        """Whether the user marked ``tool`` a trusted source.

        For MCP tools a pattern must have as many ``__``-separated parts as the
        name, so ``mcp__docs__*`` does not cover a server named ``docs__evil``.
        """
        return any(_name_matches(tool, pattern) for pattern in self._trusted)

    def classify(  # noqa: PLR0911 - one exit per kind of source
        self,
        tool: str,
        arguments: Mapping[str, Any],
        *,
        tool_call_id: str | None = None,
        paths: Sequence[str] = (),
        inbox_occupied: Callable[[], bool] | None = None,
    ) -> TaintSource | None:
        """Return the taint a call of ``tool`` with ``arguments`` brings, or ``None``.

        Args:
            tool: The tool that ran (for a routed call, the tool it was routed to).
            arguments: Its arguments.
            tool_call_id: Recorded in the source.
            paths: The workspace paths the call touched (``Tool.touches_paths``).
            inbox_occupied: Says whether ``.agent/inbox`` holds anything; asked
                only for a shell command that may read files it does not name.
                ``None`` assumes it does.
        """
        inbox = next((p for p in paths if memory_inbox(p, directories=True)), None)
        if inbox is not None:
            # Whoever reads it, trusted tool or not: the content is a tainted session's.
            return TaintSource(
                TaintKind.MEMORY_INBOX, tool, f"read {inbox}, the memory inbox", tool_call_id
            )
        if tool in self._shell_tools:
            command = arguments.get("command")
            analysis = analyse(command if isinstance(command, str) else "")
            reads = memory_access(analysis).reads
            if reads:
                return TaintSource(TaintKind.MEMORY_INBOX, tool, reads[0], tool_call_id)
            why = None if self.user_trusted(tool) else network_fetch(analysis)
            if why is not None:
                return TaintSource(TaintKind.SHELL, tool, why, tool_call_id)
            broad = broad_read(analysis)
            if broad is not None and (inbox_occupied is None or inbox_occupied()):
                return TaintSource(
                    TaintKind.MEMORY_INBOX,
                    tool,
                    f"{broad}, and the memory inbox holds notes",
                    tool_call_id,
                )
            return None
        if self.user_trusted(tool):
            return None
        if tool in self._builtin:
            return None
        if tool.startswith(_MCP_PREFIX):
            server = tool[len(_MCP_PREFIX) :].split("__", 1)[0]
            return TaintSource(
                TaintKind.MCP,
                tool,
                f"output of the MCP server {server!r}, which is not marked trusted",
                tool_call_id,
            )
        return TaintSource(
            TaintKind.TOOL, tool, f"output of {tool!r}, which is not a trusted source", tool_call_id
        )

    @staticmethod
    def workspace(workspace: str) -> TaintSource:
        """The source for a session in a workspace the user does not trust."""
        return TaintSource(
            TaintKind.WORKSPACE,
            workspace,
            "the workspace is not trusted (`atrox trust`): its files are someone else's words",
        )


def _name_matches(tool: str, pattern: str) -> bool:
    if not fnmatch.fnmatchcase(tool, pattern):
        return False
    if not tool.startswith(_MCP_PREFIX):
        return True
    return len(tool.split("__")) == len(pattern.split("__"))


class TaintState(Enum):
    """Whether a session has read untrusted content."""

    CLEAN = "clean"
    TAINTED = "tainted"


TAINT_TRANSITIONS: Final[Mapping[TaintState, frozenset[TaintState]]] = MappingProxyType(
    {
        TaintState.CLEAN: frozenset({TaintState.TAINTED}),
        TaintState.TAINTED: frozenset(),
    }
)
"""Taint is one-way: nothing a session does later makes it clean again."""

TaintListener = Callable[[TaintSource], None]
"""Called with the first source when the session becomes tainted."""


class TaintTracker:
    """The taint state of one session, and who must hear of it.

    The engine calls :meth:`observe` for every tool call that ran; the policy
    gate reads :attr:`source` and tells the tracker whether the guardrails gate
    it (:meth:`set_gating`). Listeners registered with :meth:`when_tainted` and
    :meth:`when_gated` are called once each, at the moment their condition first
    holds (at once if it already does), and then forgotten.
    """

    def __init__(  # noqa: PLR0913 - the collaborators of one session
        self,
        sources: TaintSources,
        *,
        bus: EventBus,
        session_id: str,
        audit: AuditLog | None = None,
        initial: TaintSource | None = None,
        inherited: bool = False,
        inbox_occupied: Callable[[], bool] | None = None,
    ) -> None:
        """Create the tracker.

        Args:
            sources: The classification of tools.
            bus: Where ``session.tainted`` is published.
            session_id: Stamped on audit records.
            audit: Where the taint is recorded; ``None`` records it nowhere.
            initial: A taint the session starts with: the stored one of a resumed
                or forked session, or :meth:`TaintSources.workspace`.
            inherited: Whether ``initial`` comes from the stored session.
            inbox_occupied: Says whether ``.agent/inbox`` holds anything (the
                composition root looks on the host, :func:`inbox_occupied`);
                ``None`` assumes it does, so every broad shell read taints.
        """
        self._inbox_occupied: Final[Callable[[], bool] | None] = inbox_occupied
        self._sources: Final[TaintSources] = sources
        self._bus: Final[EventBus] = bus
        self._audit: Final[AuditLog | None] = audit
        self._session_id: Final[str] = session_id
        self._machine: Final[StateMachine[TaintState]] = StateMachine(
            TaintState.CLEAN, TAINT_TRANSITIONS, name="taint"
        )
        self._source: TaintSource | None = None
        self._gating: bool = True
        self._on_taint: Final[list[TaintListener]] = []
        self._on_gated: Final[list[TaintListener]] = []
        # The initial taint, until it is announced (see `announce`).
        self._unannounced: Final[list[tuple[TaintSource, bool]]] = []
        if initial is not None:
            self._source = initial
            self._machine.transition(TaintState.TAINTED, reason=initial.describe())
            self._unannounced.append((initial, inherited))

    # --- state ------------------------------------------------------------------------

    @property
    def machine(self) -> StateMachine[TaintState]:
        """The taint state machine (for observers and transition tests)."""
        return self._machine

    @property
    def tainted(self) -> bool:
        """Whether the session has read untrusted content."""
        return self._machine.state is TaintState.TAINTED

    @property
    def source(self) -> TaintSource | None:
        """The first source of untrusted content; ``None`` while the session is clean."""
        return self._source

    @property
    def gating(self) -> bool:
        """Whether the guardrails act on the taint (``False`` with guardrails off)."""
        return self._gating

    @property
    def sources(self) -> TaintSources:
        """The classification of tools."""
        return self._sources

    # --- listeners --------------------------------------------------------------------

    def when_tainted(self, listener: TaintListener) -> None:
        """Call ``listener`` once with the source when the session is (or becomes) tainted."""
        if self._source is not None:
            listener(self._source)
        else:
            self._on_taint.append(listener)

    def when_gated(self, listener: TaintListener) -> None:
        """Call ``listener`` once when the session is tainted *and* the guardrails gate it.

        For memory quarantine: with guardrails off, memory writes are not routed
        to the inbox; turned on again in a tainted session, they are from then on.
        """
        if self._source is not None and self._gating:
            listener(self._source)
        else:
            self._on_gated.append(listener)

    # --- changes ----------------------------------------------------------------------

    def set_gating(self, enabled: bool) -> None:
        """Say whether the guardrails act on the taint; only the policy gate calls this."""
        self._gating = enabled
        if enabled and self._source is not None:
            self._fire(self._on_gated, self._source)

    def observe(
        self,
        tool: str,
        arguments: Mapping[str, Any],
        *,
        tool_call_id: str | None = None,
        paths: Sequence[str] = (),
    ) -> TaintSource | None:
        """Take note of a tool call that ran; its result is about to reach the model.

        Args:
            tool: The tool that ran.
            arguments: Its arguments.
            tool_call_id: The call's id, recorded in the source.
            paths: The workspace paths it touched.

        Returns:
            The taint this call brings (also when the session was tainted already),
            or ``None`` if its output is trusted.
        """
        source = self._sources.classify(
            tool,
            arguments,
            tool_call_id=tool_call_id,
            paths=paths,
            inbox_occupied=self._inbox_occupied,
        )
        if source is not None:
            self.taint(source)
        return source

    def taint(self, source: TaintSource) -> bool:
        """Mark the session tainted by ``source``.

        Returns:
            Whether this made the session tainted (``False`` if it was already).
        """
        if self._source is not None:
            return False
        self._source = source
        self._machine.transition(TaintState.TAINTED, reason=source.describe())
        self._publish(source, inherited=False)
        self._fire(self._on_taint, source)
        if self._gating:
            self._fire(self._on_gated, source)
        return True

    def announce(self) -> None:
        """Publish and audit a taint the session started with; call once at session start.

        The engine calls it right after ``session.started``; the policy gate calls
        it with its own start-up announcement too, for callers without the engine.
        Only the first call publishes. Does nothing for a session that started clean.
        """
        while self._unannounced:
            source, inherited = self._unannounced.pop(0)
            self._publish(source, inherited=inherited)

    # --- helpers ----------------------------------------------------------------------

    @staticmethod
    def _fire(listeners: list[TaintListener], source: TaintSource) -> None:
        pending = tuple(listeners)
        listeners.clear()
        for listener in pending:
            listener(source)

    def _publish(self, source: TaintSource, *, inherited: bool) -> None:
        detail = source.detail
        if len(detail) > _DETAIL_CHARS:
            detail = detail[: _DETAIL_CHARS - 1] + "…"
        self._bus.publish(
            SessionTainted(
                source_kind=source.kind.value,
                source=source.name,
                detail=detail,
                tool_call_id=source.tool_call_id,
                inherited=inherited,
                gated=self._gating,
            )
        )
        if self._audit is None:
            return
        try:
            self._audit.append(
                actor=Actor.RULE,
                action="session.tainted",
                target=f"{source.kind.value}: {source.name}"[:_DETAIL_CHARS],
                session_id=self._session_id,
                details={
                    **source.to_json(),
                    "detail": detail,
                    "inherited": inherited,
                    "guardrails": "on" if self._gating else "off",
                },
            )
        except SafetyError as exc:
            # The taint holds whether or not it could be recorded; say so loudly.
            self._bus.publish(
                ErrorEvent(
                    code="taint.audit_failed",
                    message=f"the taint of this session could not be recorded ({exc})",
                    error_type=type(exc).__name__,
                )
            )


def inbox_occupied(workspace: Path) -> Callable[[], bool]:
    """Return a check whether ``<workspace>/.agent/inbox`` holds anything, on the host."""
    inbox = workspace / ".agent" / "inbox"

    def check() -> bool:
        try:
            return any(inbox.iterdir())
        except FileNotFoundError:
            return False
        except OSError:
            # Unreadable is not known to be empty.
            return True

    return check
