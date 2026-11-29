"""The data of the hooks package: events, hook definitions and what a run decided."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import Any, Final, Literal

__all__ = [
    "DEFAULT_TIMEOUT_S",
    "MATCHER_EVENTS",
    "MAX_TIMEOUT_S",
    "HookCommand",
    "HookConfigProblem",
    "HookEvent",
    "HookOutcome",
    "HookRunResult",
    "HookStatus",
    "LoadedHooks",
    "PendingHook",
    "PermissionDecision",
]

DEFAULT_TIMEOUT_S: Final[float] = 60.0
"""Time limit of one hook command when its definition sets none."""
MAX_TIMEOUT_S: Final[float] = 600.0
"""The longest time limit a definition can set; larger values are lowered to it."""


class HookEvent(StrEnum):
    """The hook events ATROX fires, named as in Claude Code's ``hooks`` settings."""

    PRE_TOOL_USE = "PreToolUse"
    POST_TOOL_USE = "PostToolUse"
    POST_TOOL_USE_FAILURE = "PostToolUseFailure"
    USER_PROMPT_SUBMIT = "UserPromptSubmit"
    SESSION_START = "SessionStart"
    SESSION_END = "SessionEnd"
    STOP = "Stop"
    PRE_COMPACT = "PreCompact"
    NOTIFICATION = "Notification"


MATCHER_EVENTS: Final[Mapping[HookEvent, str]] = MappingProxyType(
    {
        HookEvent.PRE_TOOL_USE: "tool_name",
        HookEvent.POST_TOOL_USE: "tool_name",
        HookEvent.POST_TOOL_USE_FAILURE: "tool_name",
        HookEvent.SESSION_START: "source",
        HookEvent.SESSION_END: "reason",
        HookEvent.PRE_COMPACT: "trigger",
        HookEvent.NOTIFICATION: "notification_type",
    }
)
"""The events whose ``matcher`` is honoured, and the payload field it is matched against.

For the other events a matcher is ignored, as in Claude Code.
"""

HookStatus = Literal["success", "blocking", "error", "timeout"]
"""How one command run ended: exit 0, exit 2, anything else, or killed at its limit."""

PermissionDecision = Literal["allow", "deny", "ask"]
"""A ``PreToolUse`` hook's ``permissionDecision`` (``defer`` means none)."""


@dataclass(frozen=True, slots=True, kw_only=True)
class HookCommand:
    """One configured hook command.

    Attributes:
        id: Where it is defined, ``<origin>:<event>[group][index]``; ``origin`` is
            ``user`` or the project file's path relative to the project root.
            Stable while the file is unchanged; approvals are recorded under it.
        event: The event it runs on.
        matcher: The matcher of its group; empty matches everything.
        command: The command line (shell form) or the program (exec form).
        args: The program's arguments for the exec form (no shell involved);
            ``None`` for the shell form.
        shell: Which shell runs the shell form: ``"default"`` (bash, or PowerShell
            on Windows without bash), ``"bash"`` or ``"powershell"``.
        timeout_s: Time limit of one run, at most :data:`MAX_TIMEOUT_S`.
        source: The file it was read from.
        project: Whether a project file defined it (it then needs approval).
        written: The command line as written in the file (``${VAR}`` unexpanded),
            shown in events instead of the expanded one, which may hold a secret.
        files: The project files the command runs or reads (scripts named in the
            command or the arguments), as ``(path relative to the project root,
            SHA-256)`` when the hooks were loaded. They are part of the approval
            fingerprint, and a hook whose file has changed since does not run.
        env: Extra environment variables of this hook's process (a plugin's
            options, ``CLAUDE_PLUGIN_OPTION_<KEY>``), as sorted pairs.
    """

    id: str
    event: HookEvent
    matcher: str = ""
    command: str
    args: tuple[str, ...] | None = None
    shell: Literal["default", "bash", "powershell"] = "default"
    timeout_s: float = DEFAULT_TIMEOUT_S
    source: str = ""
    project: bool = False
    written: str | None = None
    files: tuple[tuple[str, str], ...] = ()
    env: tuple[tuple[str, str], ...] = ()

    @property
    def display(self) -> str:
        """The command as one line, as written, for events and prompts."""
        if self.written is not None:
            return self.written
        if self.args is None:
            return self.command
        return " ".join((self.command, *self.args))


@dataclass(frozen=True, slots=True)
class HookConfigProblem:
    """A hook definition (or a whole file) that could not be used.

    Attributes:
        hook_id: The definition's id; empty when the file itself is the problem.
        source: The file.
        reason: What is wrong, in words fit to show the user.
    """

    hook_id: str
    source: str
    reason: str


@dataclass(frozen=True, slots=True)
class PendingHook:
    """A project-defined hook that waits for the user's approval.

    Attributes:
        hook: The definition, with ``${VAR}`` references unexpanded.
        fingerprint: What to record when the user approves it.
        changed: Whether a different definition under the same id was approved.
        reason: Why it does not run, in words fit to show the user.
    """

    hook: HookCommand
    fingerprint: str
    changed: bool = False
    reason: str = "defined by the project; it does not run until you approve it"


@dataclass(frozen=True, slots=True)
class LoadedHooks:
    """The hooks of a session: the ones that run, the ones waiting, the problems.

    Attributes:
        hooks: The hooks that may run.
        pending_trust: Project hooks waiting for approval.
        problems: What could not be used.
        script_paths: Project-relative paths (POSIX form) of every project file a
            configured hook runs, pending ones included. A write to one of them is
            a way to run code on the host: pass them to the policy
            (``Policy(host_executed_paths=...)``) so such a write always asks.
    """

    hooks: tuple[HookCommand, ...] = ()
    pending_trust: tuple[PendingHook, ...] = ()
    problems: tuple[HookConfigProblem, ...] = ()
    script_paths: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True, kw_only=True)
class HookRunResult:
    """One command run, read according to the hook contract.

    Attributes:
        hook: The definition that ran.
        status: How the run ended.
        exit_code: The exit status, ``None`` if the process did not exit itself.
        duration_ms: Wall-clock time of the run.
        output: The JSON object it printed (exit 0), if it printed one.
        text: Its standard output as plain text (exit 0, no JSON), stripped.
        stderr: Its standard error, stripped (the reason, after exit 2).
        message: What went wrong (error, timeout) or ``stderr`` after exit 2.
        system_message: ``systemMessage`` of the JSON output, for the user.
    """

    hook: HookCommand
    status: HookStatus
    exit_code: int | None = None
    duration_ms: int = 0
    output: Mapping[str, Any] | None = None
    text: str = ""
    stderr: str = ""
    message: str | None = None
    system_message: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class HookOutcome:
    """What the hooks of one event decided together.

    Attributes:
        event: The event.
        results: Every run, in configuration order.
        permission: For ``PreToolUse``: the strongest decision (deny over ask over
            allow); exit 2 counts as deny. ``None`` when no hook decided.
        permission_reason: Why, for ``deny`` and ``ask``.
        updated_input: For ``PreToolUse``: the replacement arguments of the first
            hook (in configuration order) that gave ``updatedInput``.
        blocked: For the other events that can block: a hook held the action
            back (exit 2 or ``decision: "block"``).
        reasons: The block reasons, in configuration order.
        context: ``additionalContext`` (and plain standard output, where the
            contract makes it context), in configuration order.
        stop: Whether a hook answered ``continue: false``.
        stop_reason: Its ``stopReason``.
        deciders: Ids of the hooks behind a decision (permission, block, stop).
    """

    event: HookEvent
    results: tuple[HookRunResult, ...] = ()
    permission: PermissionDecision | None = None
    permission_reason: str | None = None
    updated_input: Mapping[str, Any] | None = None
    blocked: bool = False
    reasons: tuple[str, ...] = ()
    context: tuple[str, ...] = ()
    stop: bool = False
    stop_reason: str | None = None
    deciders: tuple[str, ...] = field(default=())

    @property
    def reason(self) -> str:
        """The block reasons as one text."""
        return "\n".join(self.reasons)
