"""The ``atrox`` console entry point.

``main`` parses the command line and hands over to the command: a subcommand, a
headless run (``-p``), or the interactive terminal UI when there is nothing to run
and a terminal to run it on (:mod:`atrox.cli.interactive`). The parser needs
nothing but the standard library; the commands, and with them the rest of ATROX
(pydantic models, the HTTP client), are imported only when one actually runs, so
``atrox --help`` and usage errors answer at once.

This package is the one place that writes to standard output and standard error
(through :class:`~atrox.cli.console.Console`); everything below it emits events.
"""

import asyncio
import sys
from collections.abc import Sequence
from typing import TYPE_CHECKING, Final

from atrox.cli.args import Invocation, parse
from atrox.cli.opsargs import OPS_COMMANDS

if TYPE_CHECKING:
    from atrox.cli.console import Console
    from atrox.cli.runtime import Runtime

__all__ = ["main", "run"]

_EXIT_OK: Final[int] = 0
_EXIT_INTERNAL: Final[int] = 1
_EXIT_INTERRUPTED: Final[int] = 130
_DEBUG_VARIABLE: Final[str] = "ATROX_DEBUG"


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``atrox`` command and return its process exit code.

    ``--version``, ``--help`` and usage errors leave through the ``SystemExit`` that
    argparse raises.

    Args:
        argv: Arguments without the program name. Defaults to ``sys.argv[1:]``.

    Returns:
        The process exit code.
    """
    invocation = parse(argv)
    # Imported late: see the module docstring.
    from atrox.cli.console import system_console  # noqa: PLC0415
    from atrox.cli.runtime import Runtime  # noqa: PLC0415

    return run(invocation, Runtime(), system_console())


def run(invocation: Invocation, runtime: "Runtime", console: "Console") -> int:
    """Run a parsed command with the given runtime and console (the testable core).

    This is the process boundary: an exception no command handled is reported in
    one line (the traceback with ``ATROX_DEBUG=1``) and becomes exit code 1.
    """
    try:
        return _dispatch(invocation, runtime, console)
    except KeyboardInterrupt:
        console.err("atrox: interrupted")
        return _EXIT_INTERRUPTED
    except Exception as exc:
        if runtime.env.get(_DEBUG_VARIABLE):
            raise
        console.error(
            f"internal error: {type(exc).__name__}: {exc} "
            f"(set {_DEBUG_VARIABLE}=1 for the traceback)"
        )
        return _EXIT_INTERNAL


def _dispatch(  # noqa: PLR0911 - one return per command
    invocation: Invocation, runtime: "Runtime", console: "Console"
) -> int:
    from atrox.cli import commands  # noqa: PLC0415
    from atrox.cli.headless import run_headless  # noqa: PLC0415
    from atrox.cli.interactive import run_interactive, wants_interactive  # noqa: PLC0415

    command = invocation.command
    if wants_interactive(invocation, runtime, console):
        return run_interactive(invocation, runtime, console)
    if command in ("run", "sessions.resume"):
        return asyncio.run(run_headless(invocation, runtime, console))
    if command == "sessions.list":
        return commands.sessions_list(invocation, runtime, console)
    if command == "sessions.show":
        return commands.sessions_show(invocation, runtime, console)
    if command == "sessions.fork":
        return commands.sessions_fork(invocation, runtime, console)
    if command == "config.show":
        return commands.config_show(invocation, runtime, console)
    if command == "doctor":
        return asyncio.run(commands.doctor(invocation, runtime, console))
    if command.startswith("trust."):
        return commands.trust_command(invocation, runtime, console)
    if command.startswith("eval."):
        return _eval(invocation, runtime, console)
    if command.startswith("goal."):
        from atrox.cli.goalcmd import run_goal  # noqa: PLC0415

        return asyncio.run(run_goal(invocation, runtime, console))
    if command in OPS_COMMANDS:
        from atrox.cli.ops import run_ops  # noqa: PLC0415

        return asyncio.run(run_ops(invocation, runtime, console))
    return asyncio.run(commands.sandbox_command(invocation, runtime, console))


def _eval(invocation: Invocation, runtime: "Runtime", console: "Console") -> int:
    """Run an ``atrox eval`` command."""
    command = invocation.command
    if command == "eval.tbench":
        from atrox.cli.tbenchcmd import eval_tbench  # noqa: PLC0415

        return asyncio.run(eval_tbench(invocation, runtime, console))
    from atrox.cli import evalcmd  # noqa: PLC0415

    if command == "eval.run":
        return asyncio.run(evalcmd.eval_run(invocation, runtime, console))
    if command == "eval.report":
        return evalcmd.eval_report(invocation, console)
    return evalcmd.eval_compare(invocation, console)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
