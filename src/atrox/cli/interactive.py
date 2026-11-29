"""``atrox`` on a terminal: hand over to the interactive front end (the terminal UI).

The command line does what is its own business (load the configuration, apply the
project's trust, find the session ``--resume`` or ``--continue`` names) and passes
the result to the front end as an :class:`~atrox.app.InteractiveRequest`. The front
end is looked up by name (``atrox.app.find_interactive_launcher``): ``atrox.cli`` and
``atrox.tui`` share a layer and do not import each other.

When it opens
-------------

* ``atrox`` with nothing to run, on a terminal;
* ``atrox --resume ID`` / ``atrox --continue`` / ``atrox sessions resume ID`` without
  ``-p``, on a terminal: the UI opens on that session.

"On a terminal" means standard input and standard output are both terminals. With
``-p``, or when either is piped, nothing changes: the run is headless.
"""

from typing import Final

from atrox.app import InteractiveRequest, find_interactive_launcher
from atrox.cli.args import Invocation
from atrox.cli.console import Console
from atrox.cli.headless import EXIT_USAGE, session_to_resume
from atrox.cli.runtime import Runtime, load_settings
from atrox.core import AtroxError

__all__ = ["NO_FRONTEND_MESSAGE", "run_interactive", "wants_interactive"]

NO_FRONTEND_MESSAGE: Final[str] = (
    "the terminal UI is not installed with this copy of atrox (reinstall it, or run a "
    "task headless with -p)"
)


def wants_interactive(invocation: Invocation, runtime: Runtime, console: Console) -> bool:
    """Whether ``invocation`` opens the interactive front end (see the module docstring)."""
    if invocation.command == "interactive":
        return True
    if invocation.command not in ("run", "sessions.resume") or invocation.prompt is not None:
        return False
    return console.stdout_is_terminal and _is_terminal(runtime)


def run_interactive(invocation: Invocation, runtime: Runtime, console: Console) -> int:
    """Open the interactive front end for ``invocation`` and return the exit code."""
    if not (console.stdout_is_terminal and _is_terminal(runtime)):
        console.error("nothing to do: give a task with -p (see `atrox --help`)")
        return EXIT_USAGE
    try:
        launcher = (
            runtime.interactive if runtime.interactive is not None else find_interactive_launcher()
        )
    except ImportError as exc:
        console.error(f"the terminal UI could not be loaded: {exc}")
        return EXIT_USAGE
    if launcher is None:
        console.error(NO_FRONTEND_MESSAGE)
        return EXIT_USAGE
    try:
        return launcher(_request(invocation, runtime, console))
    except (AtroxError, OSError) as exc:
        # Nothing ran: bad configuration, model server not there, Docker missing,
        # unknown session, a home directory that cannot be written.
        console.error(str(exc))
        return EXIT_USAGE


def _request(invocation: Invocation, runtime: Runtime, console: Console) -> InteractiveRequest:
    """Load the configuration and build the request; again on ``reload``.

    Raises:
        AtroxError: If the configuration or the session cannot be loaded.
    """
    settings = load_settings(invocation, runtime)
    return InteractiveRequest(
        loaded=settings.loaded,
        workspace=settings.workspace,
        env=runtime.env,
        status=lambda message: console.err(f"atrox: {message}"),
        resume=session_to_resume(invocation, settings),
        wiring=runtime.wiring,
        project_trusted=settings.workspace_trusted,
        reload=lambda: _request(invocation, runtime, console),
    )


def _is_terminal(runtime: Runtime) -> bool:
    try:
        return runtime.stdin.isatty()
    except (OSError, ValueError):
        return False
