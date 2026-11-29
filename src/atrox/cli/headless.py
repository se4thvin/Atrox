"""Headless mode: ``atrox -p TASK`` runs one turn to completion and exits.

The session's events are written to standard output as they happen, as JSONL
(``--format jsonl``, the default when the output is piped) or as a text transcript
(``--format text``, the default on a terminal).

Exit codes
----------

===== ==========================================================================
``0``  the turn completed
``1``  the turn failed (loop guard, no progress, context overflow, error)
``2``  usage, configuration or startup error (nothing ran)
``3``  the turn stopped at a step, token or time limit, or the model server went
       away; the session can be resumed
``130`` interrupted with Ctrl+C; the session can be resumed
===== ==========================================================================

Startup failures in JSONL mode
------------------------------

When nothing could run (exit code 2: bad configuration, model server not there,
Docker missing, unknown session), a program reading standard output still gets
something to parse: exactly one ``error`` line, ``fatal`` and with a ``startup.*``
code (:func:`startup_error_code`). No session exists at that point, so the line
carries a fresh ``session_id`` of its own and ``seq`` 1; it is not part of any
session's stream or trace. The human-readable message goes to standard error as in
text mode. Usage errors of the command line itself (unknown option) are argparse's
and print no line.

Ctrl+C
------

The first press interrupts the running turn through the engine: the model request
or tool in progress is cancelled, every tool call gets a result, the turn ends as
``interrupted`` and the session is closed properly. A second press cancels the
whole command at once; the engine's clean-up for cancellation still runs, so the
session file stays valid either way and ``atrox --resume`` continues it. A press
while nothing is running yet (the session is still starting) quits.
"""

import asyncio
import contextlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

from atrox.app import (
    Session,
    build_session,
    find_session,
    latest_session,
    load_session,
    why_not_resumable,
)
from atrox.app.outages import UNAVAILABLE, TurnOutages
from atrox.app.paths import AppPaths
from atrox.app.safetyctl import audit_log
from atrox.app.watchdogctl import model_watchdog
from atrox.cli.args import Invocation
from atrox.cli.console import Console
from atrox.cli.render import JsonlRenderer, TextRenderer
from atrox.cli.runtime import Runtime, Settings, load_settings
from atrox.core import (
    AtroxConfig,
    AtroxError,
    ConfigError,
    FileLockedError,
    IdGenerator,
    LoadedConfig,
    ProviderError,
    SandboxError,
    SessionError,
    SessionId,
    SubscriberOverflowError,
    SystemClock,
)
from atrox.core.config import SOURCE_DEFAULT
from atrox.engine import TurnResult
from atrox.events import Envelope, ErrorEvent, Subscription, encode
from atrox.goals.watchdog import WatchdogNotice

__all__ = [
    "CLI_QUEUE_SIZE",
    "EXIT_FAILED",
    "EXIT_INTERRUPTED",
    "EXIT_OK",
    "EXIT_STOPPED",
    "EXIT_USAGE",
    "exit_code_for",
    "resolve_format",
    "run_headless",
    "session_to_resume",
    "startup_error_code",
]

EXIT_OK: Final[int] = 0
EXIT_FAILED: Final[int] = 1
EXIT_USAGE: Final[int] = 2
EXIT_STOPPED: Final[int] = 3
EXIT_INTERRUPTED: Final[int] = 130

CLI_QUEUE_SIZE: Final[int] = 8192
"""Queue of the renderer's subscription: large, so a slow terminal loses no delta."""

_INTERRUPT_REASON: Final[str] = "interrupted by the user (Ctrl+C)"

Renderer = JsonlRenderer | TextRenderer


def resolve_format(flag: str | None, configured: str, stdout_is_terminal: bool) -> str:
    """Return ``jsonl`` or ``text``: the flag, else ``cli.format``, else by output kind."""
    choice = flag if flag is not None else configured
    if choice in ("jsonl", "text"):
        return choice
    return "text" if stdout_is_terminal else "jsonl"


def exit_code_for(result: TurnResult | None, *, interrupted_by_user: bool) -> int:
    """Return the process exit code for how the turn ended (see the module docstring)."""
    if result is not None and result.completed:
        return EXIT_OK
    if interrupted_by_user or result is None:
        return EXIT_INTERRUPTED
    return EXIT_STOPPED if result.resumable else EXIT_FAILED


class _Interrupts:
    """Counts Ctrl+C presses and turns them into an interrupt, then a cancellation."""

    def __init__(self, loop: asyncio.AbstractEventLoop, task: "asyncio.Task[object]") -> None:
        self._loop: Final[asyncio.AbstractEventLoop] = loop
        self._task: Final[asyncio.Task[object]] = task
        self.session: Session | None = None
        self.presses = 0

    def signal(self) -> None:
        """Called from the signal handler: hand over to the event loop."""
        with contextlib.suppress(RuntimeError):  # the loop is already closed
            self._loop.call_soon_threadsafe(self.press)

    def press(self) -> None:
        """Handle one press, on the event loop."""
        self.presses += 1
        session = self.session
        first = self.presses == 1
        if first and session is not None and session.interrupt(_INTERRUPT_REASON):
            return
        # Nothing to interrupt, or the user insists: stop now.
        self._task.cancel()


@dataclass(frozen=True, slots=True)
class _Job:
    """What one headless run was asked to do."""

    settings: Settings
    prompt: str | None
    resume: SessionId | None
    text_mode: bool


async def run_headless(invocation: Invocation, runtime: Runtime, console: Console) -> int:
    """Run the task of ``invocation`` and return the process exit code."""
    try:
        settings = load_settings(invocation, runtime)
    except AtroxError as exc:
        # The configuration could not be read, so only the flag and the kind of
        # output can say which format was wanted.
        wanted = resolve_format(invocation.output_format, "auto", console.stdout_is_terminal)
        return _startup_failure(console, exc, jsonl=wanted == "jsonl")
    config = settings.loaded.config
    text_mode = (
        resolve_format(invocation.output_format, config.cli.format, console.stdout_is_terminal)
        == "text"
    )
    try:
        prompt = _read_prompt(invocation, runtime)
        resume = session_to_resume(invocation, settings)
        if prompt is None and resume is None:
            raise AtroxError("nothing to run: give a task with -p")
        if prompt is None and resume is not None:
            _require_unfinished_turn(settings, resume)
    except AtroxError as exc:
        return _startup_failure(console, exc, jsonl=not text_mode)
    if not config.guardrails.enabled and not text_mode:
        # In text mode the renderer shows the session's own warning; the user of a
        # JSONL consumer deserves to see it too.
        console.err("atrox: GUARDRAILS OFF: no approval prompts and no policy checks.")
    if (
        config.guardrails.enabled
        and config.permissions.workspace == "auto"
        and not settings.workspace_trusted
        and not text_mode
    ):
        # The session's own warning says the same; in text mode the renderer shows it.
        console.err(
            "atrox: this workspace is not trusted, so the session starts tainted: actions "
            "that always ask are denied here and memory writes go to .agent/inbox/. "
            f"If you trust this project, run `atrox trust {settings.project_dir}`."
        )
    task = asyncio.current_task()
    if task is None:  # pragma: no cover - a coroutine always runs in a task
        raise RuntimeError("run_headless must run in a task")
    interrupts = _Interrupts(asyncio.get_running_loop(), task)
    restore = runtime.on_interrupt(interrupts.signal)
    try:
        job = _Job(settings=settings, prompt=prompt, resume=resume, text_mode=text_mode)
        return await _run_job(job, invocation, runtime, console, interrupts)
    finally:
        restore()


def headless_config(loaded: LoadedConfig) -> AtroxConfig:
    """Return the configuration of a headless run: ``accept-edits`` unless a mode was chosen.

    Nobody can be asked in a headless run, so a question is a denial, and the
    ``default`` mode's question before every file edit would make ``-p`` unable to
    edit files. A headless run therefore lets edits inside the workspace through
    unless the user picked a mode (user config, environment or ``--permission-mode``;
    an explicit ``default`` is respected). Everything that always asks (pushes,
    host-executed files, outward tools) is still denied with a message.
    """
    config = loaded.config
    if loaded.sources.get("permissions.mode", SOURCE_DEFAULT) != SOURCE_DEFAULT:
        return config
    permissions = config.permissions.model_copy(update={"mode": "accept-edits"})
    return config.model_copy(update={"permissions": permissions})


async def _run_job(
    job: _Job, invocation: Invocation, runtime: Runtime, console: Console, interrupts: _Interrupts
) -> int:
    """Start the session, run the turn, close the session; return the exit code."""
    settings = job.settings
    session = build_session(
        headless_config(settings.loaded),
        workspace=settings.workspace,
        resume=job.resume,
        ignored=settings.loaded.ignored,
        env=runtime.env,
        wiring=runtime.wiring,
        project_permissions=settings.loaded.project_permissions,
        # Project skills load, and sessions start untainted, only for a project
        # the user trusted (also one without a config file).
        project_trusted=settings.workspace_trusted,
        # Headless: nobody can be asked. What needs approval is denied with a
        # message telling the model so (`permissions.unattended` can change that).
        responder=None,
    )
    result: TurnResult | None = None
    started = False
    try:
        status: Callable[[str], None] | None = (
            (lambda message: console.err(f"atrox: {message}")) if job.text_mode else None
        )
        await session.start(status)
        started = True
        interrupts.session = session
        renderer = _renderer(invocation, settings, runtime, console, job.text_mode)
        pump = asyncio.create_task(
            _pump(session.subscribe(name="cli", maxsize=CLI_QUEUE_SIZE), renderer, session, console)
        )
        try:
            result = await (
                session.run(job.prompt) if job.prompt is not None else session.resume_turn()
            )
            result = await _outlast_outages(session, result, settings, runtime)
        finally:
            # Also on cancellation: close the session (which ends the event stream)
            # and let the renderer write what is left.
            try:
                await session.close()
            finally:
                await pump
                with contextlib.suppress(OSError, ValueError):
                    renderer.finish()
    except asyncio.CancelledError:
        current = asyncio.current_task()
        if interrupts.presses == 0 or current is None:
            raise  # cancelled from outside, not by Ctrl+C
        current.uncancel()
    except (AtroxError, OSError) as exc:
        # OSError: the home directory cannot be written, the disk is full ...
        if not started:
            return _startup_failure(console, exc, jsonl=not job.text_mode)
        console.error(str(exc))
        return EXIT_FAILED
    code = exit_code_for(result, interrupted_by_user=interrupts.presses > 0)
    if started and code not in (EXIT_OK, EXIT_FAILED):
        console.err(f"atrox: session saved; continue it with: atrox --resume {session.session_id}")
    return code


async def _outlast_outages(
    session: Session, result: TurnResult, settings: Settings, runtime: Runtime
) -> TurnResult:
    """Wait for a model server that went away, then carry the turn on (``[watchdog]``).

    Only with ``watchdog.interactive_wait_s`` above 0: the watchdog checks the server
    with back-off (and runs the user's restart command if one is set), publishing
    each step as a ``model.*`` warning, and the turn is resumed once it answers. As in
    the terminal UI (``atrox.app.outages``), one turn's outages share one back-off,
    one cap on the time spent waiting (``interactive_wait_s``) and the turn's step,
    token and time budgets: a resumed turn only gets what is left of them. At the
    cap the turn stays ``provider_unavailable``: exit code 3, resumable.
    """
    config = settings.loaded.config
    limit = config.watchdog.interactive_wait_s
    if limit <= 0 or result.reason != UNAVAILABLE:
        return result
    wiring = runtime.wiring
    clock = wiring.clock if wiring is not None and wiring.clock is not None else SystemClock()
    outages = TurnOutages.of(config, cap_s=limit)
    outages.spent(result)

    def notify(step: WatchdogNotice) -> None:
        outages.observe(step)
        session.tell_model_status(step)

    watchdog = model_watchdog(
        config,
        clock,
        env=runtime.env,
        wiring=wiring,
        # Every run of the restart command is audited, from here as from a goal.
        audit=audit_log(config, workspace=settings.workspace, clock=clock),
        notify=notify,
    )
    while result.reason == UNAVAILABLE:
        problem = result.detail or "the model server is not there"
        if await outages.recover(watchdog, problem, monotonic=clock.monotonic) is not None:
            return result
        result = await session.resume_turn(limits=outages.left())
        outages.spent(result)
    return result


def startup_error_code(exc: BaseException) -> str:
    """Return the ``error`` event code for a failure that kept a session from starting."""
    if isinstance(exc, ConfigError):
        return "startup.config"
    if isinstance(exc, ProviderError):
        return "startup.provider"
    if isinstance(exc, SandboxError):
        return "startup.sandbox"
    if isinstance(exc, SessionError | FileLockedError):
        return "startup.session"
    return "startup.failed"


def _startup_failure(console: Console, exc: BaseException, *, jsonl: bool) -> int:
    """Report that nothing could run; in JSONL mode also as one ``error`` line."""
    console.error(str(exc))
    if jsonl:
        envelope = Envelope(
            session_id=IdGenerator().session_id(),
            seq=1,
            ts=SystemClock().now(),
            event=ErrorEvent(
                code=startup_error_code(exc),
                message=str(exc),
                error_type=type(exc).__name__,
                fatal=True,
            ),
        )
        with contextlib.suppress(OSError, ValueError):
            console.out(encode(envelope) + "\n")
    return EXIT_USAGE


def _read_prompt(invocation: Invocation, runtime: Runtime) -> str | None:
    """Return the task; ``-`` reads it from standard input."""
    if invocation.prompt != "-":
        return invocation.prompt
    # A task is UTF-8 whatever the platform's code page is (a redirected stdin
    # is cp1252 on Windows), possibly with the byte order mark PowerShell adds.
    binary = getattr(runtime.stdin, "buffer", None)
    raw: str | bytes = binary.read() if binary is not None else runtime.stdin.read()
    text = raw.decode("utf-8-sig", errors="replace") if isinstance(raw, bytes) else raw
    text = text.removeprefix("\ufeff").strip()
    if not text:
        raise AtroxError("-p - was given but standard input is empty")
    return text


def _require_unfinished_turn(settings: Settings, session_id: SessionId) -> None:
    """Refuse to "carry on" a session that has nothing unfinished.

    Carrying on tells the model its last response was interrupted; after a turn
    that completed that would be false, and it would be written into the history.

    Raises:
        SessionError: If the session's last turn was not interrupted.
    """
    paths = AppPaths.from_config(settings.loaded.config)
    reason = why_not_resumable(load_session(paths, session_id))
    if reason is not None:
        raise SessionError(f"nothing to carry on: {reason}; give a task with -p")


def session_to_resume(invocation: Invocation, settings: Settings) -> SessionId | None:
    """Return the stored session ``--resume`` or ``--continue`` names, if either was given.

    Raises:
        AtroxError: If the session does not exist, the id is ambiguous, or there
            is no session to continue in the workspace.
    """
    paths = AppPaths.from_config(settings.loaded.config)
    if invocation.resume is not None:
        return find_session(paths, invocation.resume)
    if invocation.continue_last:
        latest = latest_session(paths, settings.workspace)
        if latest is None:
            raise AtroxError(
                f"no session to continue in {settings.workspace} (see `atrox sessions list --all`)"
            )
        return latest
    return None


def _renderer(
    invocation: Invocation, settings: Settings, runtime: Runtime, console: Console, text_mode: bool
) -> Renderer:
    if not text_mode:
        return JsonlRenderer(console.out)
    cli = settings.loaded.config.cli
    return TextRenderer(
        console.out,
        console.err,
        style=console.style(cli.color, runtime.env),
        preview_lines=cli.tool_preview_lines,
        show_reasoning=(
            invocation.show_reasoning
            if invocation.show_reasoning is not None
            else cli.show_reasoning
        ),
    )


async def _pump(
    subscription: Subscription, renderer: Renderer, session: Session, console: Console
) -> None:
    """Render events until the stream ends.

    Never raises: a renderer that cannot write must not take the session down.
    """
    try:
        async for envelope in subscription:
            renderer.handle(envelope)
    except SubscriberOverflowError:
        console.error("the output fell too far behind the session; some events were not shown")
    except (OSError, ValueError):
        # Standard output is gone (`atrox -p ... | head`): nobody is reading, so
        # stop the turn instead of working on unseen.
        subscription.close()
        session.interrupt("the output was closed")
