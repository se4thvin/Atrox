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

from atrox.app import Session, build_session, find_session, latest_session
from atrox.app.paths import AppPaths
from atrox.cli.args import Invocation
from atrox.cli.console import Console
from atrox.cli.render import JsonlRenderer, TextRenderer
from atrox.cli.runtime import Runtime, Settings, load_settings
from atrox.core import AtroxError, SessionId, SubscriberOverflowError
from atrox.engine import TurnResult
from atrox.events import Subscription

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
        prompt = _read_prompt(invocation, runtime)
        resume = _session_to_resume(invocation, settings)
    except AtroxError as exc:
        console.error(str(exc))
        return EXIT_USAGE
    if prompt is None and resume is None:
        console.error("nothing to run: give a task with -p")
        return EXIT_USAGE
    config = settings.loaded.config
    text_mode = (
        resolve_format(invocation.output_format, config.cli.format, console.stdout_is_terminal)
        == "text"
    )
    if not config.guardrails.enabled and not text_mode:
        # In text mode the renderer shows the session's own warning; the user of a
        # JSONL consumer deserves to see it too.
        console.err("atrox: GUARDRAILS OFF: no approval prompts and no policy checks.")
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


async def _run_job(
    job: _Job, invocation: Invocation, runtime: Runtime, console: Console, interrupts: _Interrupts
) -> int:
    """Start the session, run the turn, close the session; return the exit code."""
    settings = job.settings
    session = build_session(
        settings.loaded.config,
        workspace=settings.workspace,
        resume=job.resume,
        ignored=settings.loaded.ignored,
        env=runtime.env,
        wiring=runtime.wiring,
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
        console.error(str(exc))
        return EXIT_FAILED if started else EXIT_USAGE
    code = exit_code_for(result, interrupted_by_user=interrupts.presses > 0)
    if started and code not in (EXIT_OK, EXIT_FAILED):
        console.err(f"atrox: session saved; continue it with: atrox --resume {session.session_id}")
    return code


def _read_prompt(invocation: Invocation, runtime: Runtime) -> str | None:
    """Return the task; ``-`` reads it from standard input."""
    if invocation.prompt != "-":
        return invocation.prompt
    text = runtime.stdin.read().strip()
    if not text:
        raise AtroxError("-p - was given but standard input is empty")
    return text


def _session_to_resume(invocation: Invocation, settings: Settings) -> SessionId | None:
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
