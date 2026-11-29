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
* the project root as working directory, set explicitly;
* its program as an absolute path found on ``PATH`` alone, never in the current
  directory or the project (``programs.ProgramFinder``): a ``bash.bat`` or
  ``python3.cmd`` planted in a repository never runs;
* its own time limit, and a cap on the output kept per stream (both streams are
  read at the same time; only standard output over the cap spoils a JSON answer).

A hook whose project files (``HookCommand.files``: the scripts it runs) changed
since the hooks were loaded, or that the ``verify`` check refuses (a plugin hook
whose plugin changed since it was approved), is not run: the run counts as exit 2 ("blocking")
with a message saying so, so a guard script that was tampered with fails closed.
Secrets are kept out of the events (``redact.Redactor``).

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
import hashlib
import json
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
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
from atrox.extensions.hooks.programs import ProgramFinder
from atrox.extensions.hooks.redact import Redactor
from atrox.sandbox import OutputChunk, ProcessRunner

__all__ = ["DEFAULT_HOOK_OUTPUT_BYTES", "HookRunner", "default_argv"]

DEFAULT_HOOK_OUTPUT_BYTES: Final[int] = 256 * 1024
"""Bytes kept of each output stream of one run; the rest is dropped."""

Find = Callable[[str], str | None]
"""Looks a program name up on ``PATH``; ``None`` if it is not there."""

ArgvBuilder = Callable[[HookCommand, Find], Sequence[str]]
"""Turns a hook definition into the argument vector to run."""


def default_argv(hook: HookCommand, find: Find) -> list[str]:
    """Return the argument vector for ``hook`` on this machine.

    The exec form runs the program itself (its name is resolved by the runner).
    The shell form runs the command line with ``bash -c`` (on Windows: Git Bash,
    never the WSL launcher in System32; PowerShell when there is no bash), or with
    PowerShell when the hook says ``"shell": "powershell"``. Shells are looked up
    with ``find``.
    """
    if hook.args is not None:
        return [hook.command, *hook.args]
    if hook.shell == "powershell":
        return _powershell(hook.command, find)
    bash = _bash(find)
    if bash is not None:
        return [bash, "-c", hook.command]
    if hook.shell == "bash" or not _on_windows():
        # Asked for bash, or a POSIX system without it: the POSIX shell.
        return [find("sh") or "/bin/sh", "-c", hook.command]
    return _powershell(hook.command, find)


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
        verify: Callable[[HookCommand], str | None] | None = None,
        secrets: Iterable[str] = (),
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
            verify: Asked right before each run (in a worker thread); a reason
                it returns stops that run as if its script had changed. The
                plugins' guard (``atrox.extensions.plugins.PluginGuard``).
            secrets: Values to keep out of the events besides those the
                environment names (a plugin's sensitive options).
        """
        # Replaced by `replace_hooks` when the user approves a hook mid-session.
        self._hooks: tuple[HookCommand, ...] = tuple(hooks)
        self._runner: Final[ProcessRunner] = runner
        self._bus: Final[EventBus] = bus
        self._root: Final[Path] = project_dir
        self._project: Final[str] = str(project_dir)
        self._env: Final[dict[str, str]] = {
            **env,
            "ATROX_PROJECT_DIR": str(project_dir),
            "CLAUDE_PROJECT_DIR": str(project_dir),
        }
        self._max_output: Final[int] = max_output_bytes
        self._argv: Final[ArgvBuilder] = argv
        self._programs: Final[ProgramFinder] = ProgramFinder(env, excluded=(project_dir,))
        self._redact: Final[Redactor] = Redactor(env, extra=secrets)
        # Replaced with the hooks by `replace_hooks`.
        self._verify: Callable[[HookCommand], str | None] | None = verify

    @property
    def hooks(self) -> tuple[HookCommand, ...]:
        """Every hook this runner may run, in configuration order."""
        return self._hooks

    def replace_hooks(
        self,
        hooks: Sequence[HookCommand],
        verify: Callable[[HookCommand], str | None] | None = None,
    ) -> None:
        """Run ``hooks`` from the next event on (after an approval, say).

        ``verify`` replaces the check made before each run, if given.
        """
        self._hooks = tuple(hooks)
        if verify is not None:
            self._verify = verify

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
        chosen: dict[
            tuple[str, tuple[str, ...] | None, str, tuple[tuple[str, str], ...]], HookCommand
        ] = {}
        for hook in self._hooks:
            if hook.event is not event:
                continue
            if honours_matcher and not matches(hook.matcher, match):
                continue
            chosen.setdefault((hook.command, hook.args, hook.shell, hook.env), hook)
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
                command=self._redact(hook.display) or hook.display,
                tool_call_id=call_id,
            )
        )
        stdout_bytes = 0

        async def count(chunk: OutputChunk) -> None:
            nonlocal stdout_bytes
            if chunk.stream == "stdout":
                stdout_bytes += len(chunk.data)

        try:
            changed = await asyncio.to_thread(self._changed_file, hook)
            if changed is not None:
                result = HookRunResult(
                    hook=hook,
                    status="blocking",
                    exit_code=None,
                    stderr=f"not run: {changed} changed since the hook was approved or loaded",
                    message=f"not run: {changed} changed since the hook was approved or loaded",
                )
            else:
                argv = list(self._argv(hook, self._programs.find))
                argv[0] = self._programs.program(argv[0], self._root)
                process = await self._runner.run(
                    argv,
                    timeout_s=hook.timeout_s,
                    stdin=data,
                    env={**self._env, **dict(hook.env)} if hook.env else self._env,
                    cwd=self._project,
                    max_output_bytes=self._max_output,
                    on_chunk=count,
                )
                result = read_run(
                    hook,
                    exit_code=process.exit_code,
                    stdout=process.stdout,
                    stderr=process.stderr,
                    duration_s=process.duration_s,
                    timed_out=process.timed_out,
                    truncated=stdout_bytes > self._max_output,
                )
        except (SandboxError, FileNotFoundError) as exc:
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
        result = replace(
            result,
            stderr=self._redact(result.stderr) or "",
            message=self._redact(result.message),
            system_message=self._redact(result.system_message),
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

    def _changed_file(self, hook: HookCommand) -> str | None:
        """Return the first of the hook's project files that is not as it was loaded."""
        for path, digest in hook.files:
            try:
                current = hashlib.sha256((self._root / path).read_bytes()).hexdigest()
            except OSError:
                return path
            if current != digest:
                return path
        if self._verify is not None:
            return self._verify(hook)
        return None


def _bash(find: Find) -> str | None:
    """Return bash on this machine, if there is one that is not the WSL launcher."""
    found = find("bash")
    if found is not None and _on_windows():
        parts = [part.casefold() for part in PureWindowsPath(found).parts]
        if "system32" in parts or "windowsapps" in parts:
            return None
    return found


def _powershell(command: str, find: Find) -> list[str]:
    program = find("pwsh") or find("powershell") or "powershell"
    return [program, "-NoProfile", "-NonInteractive", "-Command", command]


def _on_windows() -> bool:
    # A function, so that type checkers on every platform check both branches.
    return sys.platform == "win32"
