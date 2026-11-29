"""The streams the command line writes to.

``atrox.cli`` is the one package that writes to standard output and standard error:
library code emits events and never prints (``docs/ARCHITECTURE.md`` section 5), and
this front end turns the events into output. All of it goes through a
:class:`Console`, so tests pass their own streams and nothing calls ``print``.

Standard output carries the result (the JSONL event stream, or the transcript in
text mode, or a command's listing). Everything about the run itself (progress,
warnings, errors, hints) goes to standard error, so piping standard output into
another program stays clean.
"""

import contextlib
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final, TextIO

__all__ = ["Console", "Style", "system_console"]

_RESET: Final[str] = "\x1b[0m"


@dataclass(frozen=True, slots=True)
class Style:
    """Optional ANSI colouring of text output.

    Attributes:
        enabled: Whether escape sequences are written at all.
    """

    enabled: bool = False

    def _wrap(self, code: str, text: str) -> str:
        return f"\x1b[{code}m{text}{_RESET}" if self.enabled and text else text

    def dim(self, text: str) -> str:
        """Return ``text`` in the terminal's dim colour."""
        return self._wrap("2", text)

    def bold(self, text: str) -> str:
        """Return ``text`` in bold."""
        return self._wrap("1", text)

    def green(self, text: str) -> str:
        """Return ``text`` in green."""
        return self._wrap("32", text)

    def red(self, text: str) -> str:
        """Return ``text`` in red."""
        return self._wrap("31", text)

    def yellow(self, text: str) -> str:
        """Return ``text`` in yellow."""
        return self._wrap("33", text)

    def cyan(self, text: str) -> str:
        """Return ``text`` in cyan."""
        return self._wrap("36", text)


class Console:
    """Standard output and standard error of one command.

    Attributes:
        stdout: Where results go.
        stderr: Where progress, warnings and errors go.
    """

    def __init__(self, stdout: TextIO, stderr: TextIO) -> None:
        """Wrap the two streams."""
        self.stdout: Final[TextIO] = stdout
        self.stderr: Final[TextIO] = stderr

    @property
    def stdout_is_terminal(self) -> bool:
        """Whether standard output is a terminal (and not a pipe or a file)."""
        return _is_terminal(self.stdout)

    @property
    def stderr_is_terminal(self) -> bool:
        """Whether standard error is a terminal."""
        return _is_terminal(self.stderr)

    def out(self, text: str) -> None:
        """Write ``text`` to standard output as it is, and flush."""
        self.stdout.write(text)
        self.stdout.flush()

    def line(self, text: str = "") -> None:
        """Write ``text`` and a newline to standard output."""
        self.out(text + "\n")

    def err(self, text: str) -> None:
        """Write ``text`` and a newline to standard error.

        A standard error that has gone away is not worth failing for.
        """
        with contextlib.suppress(OSError, ValueError):
            self.stderr.write(text + "\n")
            self.stderr.flush()

    def error(self, message: str) -> None:
        """Report a failure of the command itself on standard error."""
        self.err(f"atrox: error: {message}")

    def style(self, setting: str, env: Mapping[str, str]) -> Style:
        """Return the colouring for text on standard output.

        Args:
            setting: ``cli.color``: ``always``, ``never`` or ``auto`` (colour on a
                terminal unless ``NO_COLOR`` is set).
            env: The environment (for ``NO_COLOR`` and ``TERM``).
        """
        if setting == "always":
            return Style(enabled=True)
        if setting == "never" or env.get("NO_COLOR") or env.get("TERM") == "dumb":
            return Style(enabled=False)
        return Style(enabled=self.stdout_is_terminal)


def system_console() -> Console:
    """Return the console of this process, set up for UTF-8.

    The event protocol is UTF-8 with LF line ends whatever the platform's
    default encoding is, and model output is full of characters a legacy code page
    cannot write; characters a stream still cannot show are replaced, not raised.
    Standard input is read as UTF-8 as well (``-p -``), with or without a byte order
    mark.
    """
    reconfigure_input = getattr(sys.stdin, "reconfigure", None)
    if reconfigure_input is not None:
        with contextlib.suppress(OSError, ValueError):
            reconfigure_input(encoding="utf-8-sig", errors="replace")
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            with contextlib.suppress(OSError, ValueError):
                reconfigure(encoding="utf-8", errors="replace", newline="\n")
    _enable_windows_ansi()
    return Console(sys.stdout, sys.stderr)


def _is_terminal(stream: TextIO) -> bool:
    try:
        return stream.isatty()
    except (OSError, ValueError):
        return False


def _enable_windows_ansi() -> None:
    """Ask the Windows console to interpret ANSI escape sequences."""
    if sys.platform == "win32":
        import ctypes  # noqa: PLC0415 - Windows only

        enable_virtual_terminal = 0x0004
        kernel32 = ctypes.windll.kernel32
        for handle_id in (-11, -12):  # standard output, standard error
            handle = kernel32.GetStdHandle(handle_id)
            mode = ctypes.c_uint32()
            # Fails for a pipe or a file, which need no switching.
            if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
                kernel32.SetConsoleMode(handle, mode.value | enable_virtual_terminal)
