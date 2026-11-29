"""Starting the terminal UI: build and start the session, run the app, close the session.

:func:`launch` is the ``interactive`` entry point of the group ``atrox.frontends``
(``atrox.app.frontend``): ``atrox`` on a terminal calls it with an
:class:`~atrox.app.InteractiveRequest`.

The session is started *before* the application takes over the screen, with its
progress written to standard error (asking the model server, starting the
sandbox), so a startup failure (no model server, no Docker, an unknown session) is
reported by the command line like for a headless run, as plain text, exit code 2.

``/sessions resume`` and ``/sessions fork`` end the application with the session to
open next (:attr:`AtroxApp.switch_to`); the launcher then closes the current
session and opens that one, in the same process.
"""

import asyncio
from collections.abc import Callable, Coroutine
from typing import Any

from textual.pilot import Pilot

from atrox.app import InteractiveRequest, build_session
from atrox.core import SessionId
from atrox.tui.app import AtroxApp
from atrox.tui.responder import TuiResponder

__all__ = ["AutoPilot", "launch", "run_tui"]

AutoPilot = Callable[[Pilot[object]], Coroutine[Any, Any, None]]
"""Drives the application in a test (Textual's ``auto_pilot``)."""

_EXIT_OK = 0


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
        await session.start(request.status)
        config = request.loaded.config
        offer = (
            not request.project_trusted
            and request.reload is not None
            and config.permissions.workspace == "auto"
            and config.guardrails.enabled
        )
        try:
            app = AtroxApp(
                session,
                responder=responder,
                env=request.env,
                project_trusted=request.project_trusted,
                offer_trust=offer,
            )
            returned = await app.run_async(headless=headless, auto_pilot=auto_pilot)
            code = returned if returned is not None else _EXIT_OK
        finally:
            await session.close()
        if app.trusted_now and request.reload is not None:
            # Trusted before any turn ran: start again with the project's settings,
            # skills and hooks, untainted. The empty session is left behind.
            request.status("project trusted; reopening the session with its settings")
            request = request.reload()
            continue
        request.status(f"session saved; continue it with: atrox --resume {session.session_id}")
        if app.switch_to is None:
            return code
        target = app.switch_to
