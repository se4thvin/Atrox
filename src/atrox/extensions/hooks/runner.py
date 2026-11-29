"""Running hook commands on the host, by the Claude Code hook contract.

Hooks are programs the user configured (or approved, for a project), so they run
on the host, not in the sandbox, through the injected
:class:`~atrox.sandbox.ProcessRunner`: no shell string is ever assembled from data.
The event's JSON payload goes to standard input; the command line is the
configured one, unchanged.

Every run gets:

* the harness's environment (as given to the runner) plus ``ATROX_PROJECT_DIR``
  and, for existing Claude Code scripts, ``CLAUDE_PROJECT_DIR``, both the project
  root;
* the project root as working directory;
* its own time limit, and a cap on the output kept per stream.

All hooks that match one event run at the same time; identical commands (same
command, arguments and shell, from several files) run once. Cancelling
:meth:`HookRunner.run` kills every hook process it started (the runner's
contract). Each run is a ``hook.started`` and a ``hook.completed`` event.

The composition root builds one runner per session::

    loaded = load_hooks_config(home=home, project_dir=project, env=os.environ)
    hooks = HookRunner(loaded.hooks, runner=AsyncioProcessRunner(clock), bus=bus,
                       project_dir=project, env=os.environ)
    deps = AgentDeps(..., hooks=hooks, hook_recorder=AuditHookRecorder(audit, sid))
"""

import asyncio
import json
import shutil
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path, PureWindowsPath
from typing import Any, Final

from atrox.core import ToolCallId
from atrox.core.errors import SandboxError
from atrox.events import EventBus, HookCompleted, HookStarted
from atrox.extensions.hooks.matcher import matches
from atrox.extensions.hooks.model import (
    MATCHER_EVENTS,
    HookCommand,
    HookEvent,
    HookOutcome,
    HookRunResult,
)
from atrox.extensions.hooks.output import combine, read_run
from atrox.sandbox import ProcessRunner

__all__ = ["DEFAULT_HOOK_OUTPUT_BYTES", "HookRunner", "default_argv"]

DEFAULT_HOOK_OUTPUT_BYTES: Final[int] = 256 * 1024
"""Bytes kept of each output stream of one run; the rest is dropped."""

ArgvBuilder = Callable[[HookCommand], Sequence[str]]
"""Turns a hook definition into the argument vector to run."""


def default_argv(hook: HookCommand) -> list[str]:
    """Return the argument vector for ``hook`` on this machine.

    The exec form runs the program itself. The shell form runs the command line
    with ``bash -c`` (on Windows: Git Bash, never the WSL launcher in System32;
    PowerShell when there is no bash), or with PowerShell when the hook says
    ``"shell": "powershell"``.
    """
    if hook.args is not None:
        return [hook.command, *hook.args]
    if hook.shell == "powershell":
        return _powershell(hook.command)
    bash = _bash()
    if bash is not None:
        return [bash, "-c", hook.command]
    if hook.shell == "bash" or not _on_windows():
        # Asked for bash, or a POSIX system without it: the POSIX shell.
        return ["/bin/sh", "-c", hook.command]
    return _powershell(hook.command)


class HookRunner:
    """Runs a session's hooks; satisfies the engine's ``Hooks`` protocol."""

    def __init__(  # noqa: PLR0913 - the collaborators of the runner
        self,
        hooks: Sequence[HookCommand],
        *,
        runner: ProcessRunner,
        bus: EventBus,
        project_dir: Path,
        env: Mapping[str, str],
        max_output_bytes: int = DEFAULT_HOOK_OUTPUT_BYTES,
        argv: ArgvBuilder = default_argv,
    ) -> None:
        """Create the runner.

        Args:
            hooks: The hooks that may run (user hooks and approved project hooks,
                as :func:`~atrox.extensions.hooks.load_hooks_config` returns them).
            runner: Starts the processes on the host.
            bus: Where ``hook.started`` and ``hook.completed`` go.
            project_dir: The project root: working directory and the value of
                ``ATROX_PROJECT_DIR`` / ``CLAUDE_PROJECT_DIR``.
            env: The environment the hooks inherit.
            max_output_bytes: Bytes kept per output stream of one run.
            argv: Builds the argument vector of a hook (tests replace it).
        """
        self._hooks: Final[tuple[HookCommand, ...]] = tuple(hooks)
        self._runner: Final[ProcessRunner] = runner
        self._bus: Final[EventBus] = bus
        self._project: Final[str] = str(project_dir)
        self._env: Final[dict[str, str]] = {
            **env,
            "ATROX_PROJECT_DIR": str(project_dir),
            "CLAUDE_PROJECT_DIR": str(project_dir),
        }
        self._max_output: Final[int] = max_output_bytes
        self._argv: Final[ArgvBuilder] = argv

    @property
    def hooks(self) -> tuple[HookCommand, ...]:
        """Every hook this runner may run, in configuration order."""
        return self._hooks

    def handles(self, event: HookEvent) -> bool:
        """Return whether any hook is configured for ``event``."""
        return any(hook.event is event for hook in self._hooks)

    def matching(self, event: HookEvent, match: str | None = None) -> tuple[HookCommand, ...]:
        """Return the hooks that would run for ``event`` and ``match``, deduplicated.

        Args:
            event: The event.
            match: What the matcher is compared with (see ``MATCHER_EVENTS``);
                ignored for events without matcher support.
        """
        honours_matcher = event in MATCHER_EVENTS
        chosen: dict[tuple[str, tuple[str, ...] | None, str], HookCommand] = {}
        for hook in self._hooks:
            if hook.event is not event:
                continue
            if honours_matcher and not matches(hook.matcher, match):
                continue
            chosen.setdefault((hook.command, hook.args, hook.shell), hook)
        return tuple(chosen.values())

    async def run(
        self,
        event: HookEvent,
        payload: Mapping[str, Any],
        *,
        match: str | None = None,
        tool_call_id: str | None = None,
    ) -> HookOutcome:
        """Run every matching hook of ``event`` at once and combine their answers.

        Args:
            event: The event.
            payload: The event's input fields. ``hook_event_name`` and, unless
                given, ``cwd`` are added.
            match: What matchers are compared with (a tool name, a source ...).
            tool_call_id: The tool call concerned, for the events.

        Returns:
            What the hooks decided; an empty outcome if none matched. A hook that
            fails is a non-blocking error in the outcome, never an exception.

        Raises:
            asyncio.CancelledError: When cancelled; every hook process is killed.
        """
        selected = self.matching(event, match)
        if not selected:
            return HookOutcome(event=event)
        document = {"cwd": self._project, **payload, "hook_event_name": event.value}
        data = json.dumps(document, ensure_ascii=False, sort_keys=True, default=str).encode()
        call_id = ToolCallId(tool_call_id) if tool_call_id is not None else None
        results = await asyncio.gather(*(self._one(hook, data, call_id) for hook in selected))
        return combine(event, results)

    async def _one(
        self, hook: HookCommand, data: bytes, call_id: ToolCallId | None
    ) -> HookRunResult:
        """Run one hook and report it; failures become results."""
        self._bus.publish(
            HookStarted(
                hook_event=hook.event.value,
                hook_id=hook.id,
                command=hook.display,
                tool_call_id=call_id,
            )
        )
        try:
            process = await self._runner.run(
                self._argv(hook),
                timeout_s=hook.timeout_s,
                stdin=data,
                env=self._env,
                cwd=self._project,
                max_output_bytes=self._max_output,
            )
        except SandboxError as exc:
            result = HookRunResult(hook=hook, status="error", message=f"could not start: {exc}")
        except asyncio.CancelledError:
            self._bus.publish(
                HookCompleted(
                    hook_event=hook.event.value,
                    hook_id=hook.id,
                    status="error",
                    duration_ms=0,
                    message="cancelled; the hook process was stopped",
                    tool_call_id=call_id,
                )
            )
            raise
        else:
            result = read_run(
                hook,
                exit_code=process.exit_code,
                stdout=process.stdout,
                stderr=process.stderr,
                duration_s=process.duration_s,
                timed_out=process.timed_out,
                truncated=process.truncated,
            )
        self._bus.publish(
            HookCompleted(
                hook_event=hook.event.value,
                hook_id=hook.id,
                status=result.status,
                exit_code=result.exit_code,
                duration_ms=result.duration_ms,
                message=result.message,
                system_message=result.system_message,
                tool_call_id=call_id,
            )
        )
        return result


def _bash() -> str | None:
    """Return bash on this machine, if there is one that is not the WSL launcher."""
    found = shutil.which("bash")
    if found is not None and _on_windows():
        parts = [part.casefold() for part in PureWindowsPath(found).parts]
        if "system32" in parts or "windowsapps" in parts:
            return None
    return found


def _powershell(command: str) -> list[str]:
    program = shutil.which("pwsh") or shutil.which("powershell") or "powershell"
    return [program, "-NoProfile", "-NonInteractive", "-Command", command]


def _on_windows() -> bool:
    # A function, so that type checkers on every platform check both branches.
    return sys.platform == "win32"
