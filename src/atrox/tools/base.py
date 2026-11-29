"""The ``Tool`` protocol, the context a tool runs in, and the shared base class.

A tool is a small object: a :class:`~atrox.core.messages.ToolSpec` advertised to the
model, three facts the engine and the safety layer need before running it
(``read_only``, ``is_outward_facing``, ``touches_paths``) and an async ``run``.
Everything a tool needs at run time arrives in a :class:`ToolContext`; nothing is
looked up globally.

Failures the model should see are values: ``run`` returns
``ToolResult(is_error=True)`` and never raises for a bad argument, a missing file or
a failing sandbox. Each error result carries ``metadata["error_kind"]`` (one of the
``ERROR_*`` constants) so the engine can tell them apart without parsing text.
"""

import asyncio
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any, Final, Protocol, runtime_checkable

from atrox.core.clock import Clock
from atrox.core.errors import AtroxError, SandboxError
from atrox.core.ids import ToolCallId
from atrox.core.messages import ToolResult, ToolSpec
from atrox.providers.schema import validate_arguments
from atrox.sandbox.backend import WORKSPACE_ROOT, ExecBackend, JobId

__all__ = [
    "ERROR_COMMAND_FAILED",
    "ERROR_INVALID_ARGUMENTS",
    "ERROR_IO",
    "ERROR_MULTIPLE_MATCHES",
    "ERROR_NOT_FOUND",
    "ERROR_NO_MATCH",
    "ERROR_OUTSIDE_WORKSPACE",
    "ERROR_SANDBOX",
    "ERROR_UNSUPPORTED",
    "BaseTool",
    "EditFailures",
    "JobObserver",
    "PathLocks",
    "SubagentLauncher",
    "Tool",
    "ToolContext",
    "ToolFailure",
    "ToolLimits",
]

ERROR_INVALID_ARGUMENTS: Final[str] = "invalid_arguments"
"""The arguments do not fit the tool's schema or its value rules."""
ERROR_OUTSIDE_WORKSPACE: Final[str] = "outside_workspace"
"""A path leaves the workspace, lexically or through a symbolic link."""
ERROR_NOT_FOUND: Final[str] = "not_found"
"""The file or directory does not exist (or is of the wrong kind)."""
ERROR_UNSUPPORTED: Final[str] = "unsupported"
"""The file cannot be handled by this tool (binary, image, too large)."""
ERROR_NO_MATCH: Final[str] = "no_match"
"""``edit``: ``old_text`` was not found."""
ERROR_MULTIPLE_MATCHES: Final[str] = "multiple_matches"
"""``edit``: ``old_text`` was found more than once and ``replace_all`` is off."""
ERROR_COMMAND_FAILED: Final[str] = "command_failed"
"""A command ran and failed: non-zero exit or timeout (``bash``), bad regex (``grep``)."""
ERROR_IO: Final[str] = "io_error"
"""The sandbox works but the file could not be read or written (a parent is a
file, permission denied, read-only directory)."""
ERROR_SANDBOX: Final[str] = "sandbox"
"""The sandbox backend itself failed; the tool did not run to completion."""


@dataclass(frozen=True, slots=True)
class ToolLimits:
    """Bounds the built-in tools apply. All are plain numbers, set once per session.

    Attributes:
        bash_default_timeout_s: Timeout of a ``bash`` call that gives none.
        bash_max_timeout_s: Largest timeout a ``bash`` call may ask for; larger
            values are lowered to it.
        helper_timeout_s: Timeout of the short helper commands the file and search
            tools run in the sandbox.
        read_default_lines: Lines ``read`` returns when no ``limit`` is given.
        read_max_line_chars: Longest line ``read`` shows before cutting it.
        read_page_tokens: Largest ``read`` result, in estimated tokens. ``read``
            ends a page early to stay within it. Keep it below the tier-0 output
            cap (``context.tool_output_cap_tokens``), or the output pipeline cuts
            pages in the middle.
        max_text_file_bytes: Largest file ``read`` and ``edit`` load.
        grep_default_limit: Result lines ``grep`` returns when no ``limit`` is given.
        grep_max_limit: Largest ``limit`` ``grep`` accepts; larger values are lowered.
        grep_max_columns: Longest matching line ``grep`` shows before cutting it.
        glob_limit: Most paths ``glob`` returns.
        todo_max_items: Most items a todo list may hold.
        todo_max_chars: Longest text of one todo item.
        edit_failures_before_hint: Consecutive failed edits of one file after which
            ``edit`` suggests ``write``.
        diff_max_lines: Longest diff snippet ``edit`` returns.
    """

    bash_default_timeout_s: float = 120.0
    bash_max_timeout_s: float = 600.0
    helper_timeout_s: float = 30.0
    read_default_lines: int = 2000
    read_max_line_chars: int = 2000
    read_page_tokens: int = 1800
    max_text_file_bytes: int = 16 * 1024 * 1024
    grep_default_limit: int = 100
    grep_max_limit: int = 1000
    grep_max_columns: int = 300
    glob_limit: int = 200
    todo_max_items: int = 50
    todo_max_chars: int = 500
    edit_failures_before_hint: int = 2
    diff_max_lines: int = 40


class EditFailures:
    """Counts consecutive failed ``edit`` calls per file, for one session.

    Owned by a :class:`ToolContext`. A successful ``edit`` or ``write`` of a file
    resets its count.
    """

    def __init__(self) -> None:
        """Create an empty counter."""
        self._counts: Final[dict[str, int]] = {}

    def record(self, path: str) -> int:
        """Count one more failure for ``path`` and return the new count."""
        self._counts[path] = self._counts.get(path, 0) + 1
        return self._counts[path]

    def reset(self, path: str) -> None:
        """Forget the failures of ``path``."""
        self._counts.pop(path, None)

    def count(self, path: str) -> int:
        """Return the current number of consecutive failures for ``path``."""
        return self._counts.get(path, 0)


class PathLocks:
    """One ``asyncio.Lock`` per file, so overlapping writes to a file take turns.

    ``edit`` is read-modify-write; two calls on the same file running at once
    (parallel tool calls) would otherwise both succeed and one change would be
    lost. Owned by a :class:`ToolContext`; keyed by the resolved path.
    """

    def __init__(self) -> None:
        """Create an empty set of locks."""
        self._locks: Final[dict[str, asyncio.Lock]] = {}

    def lock(self, path: str) -> asyncio.Lock:
        """Return the lock for ``path``, creating it on first use."""
        return self._locks.setdefault(path, asyncio.Lock())


class SubagentLauncher(Protocol):
    """Runs a named read-only helper agent for a tool (``atrox.engine.agents``).

    The engine's implementation is handed to the session's tools through
    :attr:`ToolContext.subagents`, so a tool that stands for helper agents (a
    plugin's agents, offered through the tool catalogue) needs no reference to
    the engine.
    """

    def names(self) -> tuple[str, ...]:
        """Return the names of the agents that can run."""
        ...

    async def launch(
        self, name: str, task: str, paths: tuple[str, ...], ctx: "ToolContext"
    ) -> ToolResult:
        """Run the agent ``name`` on ``task`` and return its report as the result."""
        ...


class JobObserver(Protocol):
    """Told about every background job a tool starts (a goal records them as its own).

    The record is the harness's, kept outside the workspace: the job ids come
    from the backend's ``start_job``, never from anything the agent can write.
    """

    async def started(self, job_id: JobId, command: str) -> str | None:
        """Record that ``command`` was started as ``job_id``.

        Returns:
            A line for the model about what this means (appended to the tool's
            result), or ``None``. Must not raise for a failure to record; say so
            in the line instead.
        """
        ...


@dataclass(frozen=True, slots=True)
class ToolContext:
    """Everything a tool may use while it runs. Built once per session by the engine.

    Attributes:
        backend: The sandbox every tool executes through.
        clock: Time source (timestamps written by ``todo``).
        limits: Bounds on timeouts and result sizes.
        workspace_root: The workspace root inside the sandbox. Paths given to tools
            are relative to it, or absolute under it.
        edit_failures: Per-file count of consecutive failed edits.
        path_locks: Per-file locks that serialise ``edit``/``write``/``todo``.
        tool_call_id: Id of the call being run. The session's context has
            ``None``; the engine hands each call a copy with its id, so a tool
            that reports about its own work (``explore``) can name the call.
        subagents: Runs the session's named helper agents; ``None`` when it has
            none (and always inside a helper: helpers do not nest).
        jobs: Told about every background job ``bash`` starts; ``None`` tells
            nobody (an interactive session: its jobs end with it).
    """

    backend: ExecBackend
    clock: Clock
    limits: ToolLimits = field(default_factory=ToolLimits)
    workspace_root: PurePosixPath = WORKSPACE_ROOT
    edit_failures: EditFailures = field(default_factory=EditFailures)
    path_locks: PathLocks = field(default_factory=PathLocks)
    tool_call_id: ToolCallId | None = None
    subagents: SubagentLauncher | None = None
    jobs: JobObserver | None = None


@runtime_checkable
class Tool(Protocol):
    """What the engine, the registry and the safety layer see of a tool."""

    @property
    def spec(self) -> ToolSpec:
        """Name, description and argument schema, as advertised to the model."""
        ...

    @property
    def read_only(self) -> bool:
        """True if the tool never changes the workspace or anything else."""
        ...

    @property
    def is_outward_facing(self) -> bool:
        """True if the tool can act outside the sandbox (network, other systems)."""
        ...

    def touches_paths(
        self, args: Mapping[str, Any], workspace_root: PurePosixPath = WORKSPACE_ROOT
    ) -> list[str]:
        """Return the workspace paths a call with ``args`` reads or writes.

        Paths are relative to the workspace root, normalised lexically (``.`` is the
        root itself). The answer is computed from the arguments alone: nothing is
        run and symbolic links are not followed. A path that leaves the workspace is
        left out (``run`` refuses it). An empty list from a tool that is not
        ``read_only`` means "unknown", not "none" (``bash``).
        """
        ...

    async def run(self, args: Mapping[str, Any], ctx: ToolContext) -> ToolResult:
        """Run the tool. Failures the model should see come back as error results."""
        ...


class ToolFailure(AtroxError):  # noqa: N818 - reads as a condition
    """Raised inside a tool to end the call with an error result.

    Internal control flow of this package: :meth:`BaseTool.run` turns it into
    ``ToolResult.error(message, error_kind=kind)``. It never reaches a caller.

    Attributes:
        message: The text for the model.
        kind: One of the ``ERROR_*`` constants.
    """

    def __init__(self, message: str, kind: str = ERROR_INVALID_ARGUMENTS) -> None:
        """Build the failure with its model-facing ``message`` and error ``kind``."""
        super().__init__(message)
        self.message = message
        self.kind = kind


class BaseTool(ABC):
    """Shared behaviour of the built-in tools.

    ``run`` checks the arguments against the spec's schema (coercing the harmless
    slips local models make, e.g. ``"5"`` for an integer), calls :meth:`_run`, and
    turns :class:`ToolFailure` and ``SandboxError`` into error results. Strings
    that cannot be encoded as UTF-8 (a lone surrogate: half of an emoji escape
    pair) are refused here, once, for every tool.
    """

    def __init__(
        self, spec: ToolSpec, *, read_only: bool = False, is_outward_facing: bool = False
    ) -> None:
        """Create the tool.

        Args:
            spec: The definition advertised to the model.
            read_only: Whether the tool never changes anything.
            is_outward_facing: Whether the tool can act outside the sandbox.
        """
        self.spec: Final[ToolSpec] = spec
        self.read_only: Final[bool] = read_only
        self.is_outward_facing: Final[bool] = is_outward_facing

    def touches_paths(
        self, args: Mapping[str, Any], workspace_root: PurePosixPath = WORKSPACE_ROOT
    ) -> list[str]:
        """Return the workspace paths a call would touch; see :meth:`Tool.touches_paths`."""
        del args, workspace_root
        return []

    async def run(self, args: Mapping[str, Any], ctx: ToolContext) -> ToolResult:
        """Validate ``args`` and run the tool; every expected failure is a result."""
        checked = validate_arguments(args, self.spec.parameters)
        if not checked.ok:
            problems = "; ".join(checked.errors)
            return ToolResult.error(
                f"Invalid arguments for {self.spec.name}: {problems}",
                error_kind=ERROR_INVALID_ARGUMENTS,
            )
        broken = _unencodable(checked.value, "")
        if broken is not None:
            return ToolResult.error(
                f"Invalid arguments for {self.spec.name}: `{broken}` contains a broken "
                "character (half of a \\u escape pair, not valid Unicode text). Send "
                "the call again with that character written out or removed.",
                error_kind=ERROR_INVALID_ARGUMENTS,
            )
        try:
            return await self._run(checked.value, ctx)
        except ToolFailure as failure:
            return ToolResult.error(failure.message, error_kind=failure.kind)
        except SandboxError as exc:
            return ToolResult.error(f"Sandbox error: {exc}", error_kind=ERROR_SANDBOX)

    @abstractmethod
    async def _run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        """Run with schema-checked ``args``. May raise ``ToolFailure``/``SandboxError``."""


def _unencodable(value: Any, where: str) -> str | None:
    """Return the name of the first string in ``value`` that is not valid UTF-8 text."""
    if isinstance(value, str):
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            return where
        return None
    if isinstance(value, Mapping):
        for key, item in value.items():
            found = _unencodable(item, f"{where}.{key}" if where else str(key))
            if found is not None:
                return found
    elif isinstance(value, list | tuple):
        for index, item in enumerate(value):
            found = _unencodable(item, f"{where}[{index}]")
            if found is not None:
                return found
    return None
