"""Starting the terminal UI: build and start the session, run the app, close the session.

:func:`launch` is the ``interactive`` entry point of the group ``atrox.frontends``
(``atrox.app.frontend``): ``atrox`` on a terminal calls it with an
:class:`~atrox.app.InteractiveRequest`.

The session is started *before* the application takes over the screen, with its
progress written to standard error (asking the model server, starting the
sandbox), so a startup failure (no model server, no Docker, an unknown session) is
reported by the command line like for a headless run, as plain text, exit code 2.
The one exception is a model server that does not answer: the launcher waits for it
like a goal does (the model-server watchdog, paced for a person: ``atrox.tui.waiting``),
saying on standard error when it checks again, and opens the session once it answers;
Ctrl+C stops waiting. Once the UI runs, it waits for the server itself.

``/sessions resume`` and ``/sessions fork`` end the application with the session to
open next (:attr:`AtroxApp.switch_to`); the launcher then closes the current
session and opens that one, in the same process.
"""

import asyncio
from collections.abc import Callable, Coroutine
from typing import Any

from textual.pilot import Pilot

from atrox.app import InteractiveRequest, Session, build_session
from atrox.app.goalctl import Goals, mode_chosen
from atrox.core import AtroxError, ProviderUnavailable, SessionId
from atrox.goals.watchdog import MODEL_DOWN, NoticeKind, Watchdog, WatchdogNotice
from atrox.tui.app import AtroxApp, GoalsFactory
from atrox.tui.responder import TuiResponder
from atrox.tui.waiting import ui_watchdog

__all__ = ["AutoPilot", "launch", "run_tui"]

AutoPilot = Callable[[Pilot[object]], Coroutine[Any, Any, None]]
"""Drives the application in a test (Textual's ``auto_pilot``)."""

_EXIT_OK = 0
_EXIT_RELOAD_FAILED = 2


def launch(request: InteractiveRequest) -> int:
    """Run the terminal UI for ``request`` and return the process exit code.

    Raises:
        AtroxError: If the session cannot be started (the caller reports it).
        OSError: If ATROX's home directory cannot be written.
    """
    return asyncio.run(run_tui(request))


async def run_tui(
    request: InteractiveRequest, *, headless: bool = False, auto_pilot: AutoPilot | None = None
) -> int:
    """Open the session of ``request`` in the UI, and the next one after a switch.

    Args:
        request: What to open.
        headless: Run without a terminal (tests).
        auto_pilot: Drives the application (tests); called again for every
            application a switch of sessions opens.
    """
    target: SessionId | None = request.resume
    code = _EXIT_OK
    while True:
        responder = TuiResponder()
        session = await _start_session(request, target, responder)
        config = request.loaded.config
        offer = (
            not request.project_trusted
            and request.reload is not None
            and config.permissions.workspace == "auto"
            and config.guardrails.enabled
        )
        try:
            chosen = mode_chosen(request.loaded)
            app = AtroxApp(
                session,
                responder=responder,
                env=request.env,
                offer_trust=offer,
                goals=_goals_of(session, chosen=chosen),
            )
            returned = await app.run_async(headless=headless, auto_pilot=auto_pilot)
            code = returned if returned is not None else _EXIT_OK
        finally:
            await session.close()
        if app.trusted_now and request.reload is not None:
            # Trusted before any turn ran: start a new session with the project's
            # settings and skills. The empty session is left behind (it shows in
            # `atrox sessions list` with no turns).
            request.status("project trusted; reopening the session with its settings")
            try:
                request = request.reload()
            except (AtroxError, OSError) as exc:
                request.status(f"could not reopen the session: {exc}")
                request.status(
                    f"session saved; continue it with: atrox --resume {session.session_id}"
                )
                return _EXIT_RELOAD_FAILED
            continue
        request.status(f"session saved; continue it with: atrox --resume {session.session_id}")
        if app.switch_to is None:
            return code
        target = app.switch_to


def _goals_of(session: Session, *, chosen: bool) -> GoalsFactory:
    """The goals of the session's workspace; their work sessions are built like it.

    ``chosen`` says whether the user set ``permissions.mode``: if not, goal sessions
    use ``accept-edits`` (``atrox.app.goalctl.goal_permission_mode``), and what still
    needs approval is put before you on a card.
    """
    return lambda responder: Goals.for_session(session, responder=responder, mode_chosen=chosen)


async def _start_session(
    request: InteractiveRequest, target: SessionId | None, responder: TuiResponder
) -> Session:
    """Build and start the session; wait for a model server that does not answer yet.

    Raises:
        AtroxError: If the session cannot be started for another reason.
    """
    watchdog: Watchdog | None = None
    while True:
        session = build_session(
            request.loaded.config,
            workspace=request.workspace,
            resume=target,
            ignored=request.loaded.ignored,
            env=request.env,
            wiring=request.wiring,
            project_permissions=request.loaded.project_permissions,
            responder=responder,
            project_trusted=request.project_trusted,
        )
        try:
            await session.start(request.status)
        except ProviderUnavailable as exc:
            problem = f"{MODEL_DOWN}: {exc}"
        else:
            return session
        if watchdog is None:
            watchdog = _startup_watchdog(request)
        # Without a deadline the watchdog only returns once the server answers
        # (Ctrl+C cancels the wait like the start it replaces).
        await watchdog.recover(problem)


def _startup_watchdog(request: InteractiveRequest) -> Watchdog:
    """The watchdog the launcher waits with, telling each step on standard error."""

    def notify(step: WatchdogNotice) -> None:
        if step.kind is NoticeKind.WAITING:
            request.status(
                f"model server unavailable — retrying in {step.wait_s:g}s "
                f"(check {step.attempt}; Ctrl+C stops): {step.problem}"
            )
        elif step.kind is NoticeKind.BACK:
            request.status("the model server answers; opening the session")
        else:
            request.status(step.message)

    return ui_watchdog(
        request.loaded.config,
        env=request.env,
        wiring=request.wiring,
        workspace=request.workspace,
        notify=notify,
    )
