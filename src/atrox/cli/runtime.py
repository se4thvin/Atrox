"""What a command needs from the process it runs in, and loading the configuration.

A :class:`Runtime` gathers the process-level inputs of a command (environment,
current directory, standard input, where the user's configuration file is, how
Ctrl+C is delivered), so the commands themselves read nothing global and tests run
them with their own values.
"""

import os
import signal
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import FrameType
from typing import Final, TextIO

from atrox.app import Wiring
from atrox.cli.args import Invocation
from atrox.core import LoadedConfig, load_config

__all__ = [
    "OVERRIDES_SOURCE",
    "Runtime",
    "Settings",
    "install_sigint",
    "load_settings",
]

OVERRIDES_SOURCE: Final[str] = "command line"
"""The source label of values set by command-line options."""

InterruptInstaller = Callable[[Callable[[], None]], Callable[[], None]]
"""Arranges for a callback to run on every Ctrl+C; returns a function that undoes it."""


def install_sigint(callback: Callable[[], None]) -> Callable[[], None]:
    """Call ``callback`` on every ``SIGINT`` (Ctrl+C) until the returned function runs.

    The callback runs inside the signal handler, between two bytecodes of the main
    thread: it must only hand over to the event loop
    (``loop.call_soon_threadsafe``). ``signal.signal`` is used instead of
    ``loop.add_signal_handler``, which Windows does not have.
    """

    def handler(signum: int, frame: FrameType | None) -> None:
        del signum, frame
        callback()

    previous = signal.signal(signal.SIGINT, handler)

    def restore() -> None:
        signal.signal(signal.SIGINT, previous)

    return restore


@dataclass(frozen=True, slots=True)
class Runtime:
    """The process-level inputs of a command.

    Attributes:
        env: The environment (configuration variables, API keys, ``NO_COLOR``).
        cwd: The current directory; the workspace unless ``--workspace`` is given.
        stdin: Standard input (``-p -`` reads the task from it).
        user_config: The user's configuration file; ``None`` means
            ``~/.atrox/config.toml``.
        wiring: Replacements for what the composition root would construct (tests).
        on_interrupt: Arranges Ctrl+C handling; tests pass their own to press it.
    """

    env: Mapping[str, str] = field(default_factory=lambda: os.environ)
    cwd: Path = field(default_factory=Path.cwd)
    stdin: TextIO = field(default_factory=lambda: sys.stdin)
    user_config: Path | None = None
    wiring: Wiring | None = None
    on_interrupt: InterruptInstaller = install_sigint


@dataclass(frozen=True, slots=True)
class Settings:
    """The configuration a command runs with.

    Attributes:
        loaded: The loaded configuration, with its sources and ignored settings.
        workspace: The project directory, resolved.
    """

    loaded: LoadedConfig
    workspace: Path


def load_settings(invocation: Invocation, runtime: Runtime) -> Settings:
    """Load the configuration for ``invocation``.

    The project file is the one of ``--workspace`` (or of the current directory).
    Without ``--workspace``, a ``sandbox.workspace`` from the user's configuration
    names the workspace.

    Raises:
        ConfigError: If a file cannot be read or the merged configuration is not
            valid.
    """
    project_dir = (invocation.workspace or runtime.cwd).resolve()
    loaded = load_config(
        project_dir=project_dir,
        user_config=runtime.user_config,
        env=runtime.env,
        overrides=invocation.overrides,
        project_trusted=invocation.trust_project,
        overrides_source=OVERRIDES_SOURCE,
    )
    configured = loaded.config.sandbox.workspace
    workspace = configured.resolve() if configured is not None else project_dir
    return Settings(loaded=loaded, workspace=workspace)
