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

from atrox.app import AppPaths, InteractiveLauncher, TrustState, TrustStore, Wiring
from atrox.app.trust import fingerprint, read_project_config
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
        interactive: The interactive front end to open; ``None`` means the one
            registered in the package metadata (the terminal UI).
    """

    env: Mapping[str, str] = field(default_factory=lambda: os.environ)
    cwd: Path = field(default_factory=Path.cwd)
    stdin: TextIO = field(default_factory=lambda: sys.stdin)
    user_config: Path | None = None
    wiring: Wiring | None = None
    on_interrupt: InterruptInstaller = install_sigint
    interactive: InteractiveLauncher | None = None


@dataclass(frozen=True, slots=True)
class Settings:
    """The configuration a command runs with.

    Attributes:
        loaded: The loaded configuration, with its sources and ignored settings.
        workspace: The project directory, resolved.
        project_dir: The directory whose ``.atrox/config.toml`` is the project file.
        trust: Why the project file is or is not applied in full: ``flag``
            (``--trust-project``), ``stored`` (trusted with ``atrox trust``),
            ``changed`` (trusted once, but its configuration changed since) or
            ``none``.
        workspace_trusted: Whether the user trusts the project at all
            (``--trust-project``, or ``atrox trust`` for its configuration as it
            is now, also when it has no configuration file). An untrusted
            workspace starts every session tainted (``atrox.safety.taint``).
    """

    loaded: LoadedConfig
    workspace: Path
    project_dir: Path
    trust: str = "none"
    workspace_trusted: bool = False


def load_settings(
    invocation: Invocation, runtime: Runtime, *, trust_store: bool = True
) -> Settings:
    """Load the configuration for ``invocation``.

    The project file is the one of ``--workspace`` (or of the current directory).
    Without ``--workspace``, a ``sandbox.workspace`` from the user's configuration
    names the workspace.

    The project file is applied in full if ``--trust-project`` is given, or if the
    user trusted the project with ``atrox trust`` and the file has not changed
    since. The trust store is found through a first, untrusted load: where the
    ATROX home is must not depend on the file whose trust is in question.

    The project file is read exactly once. The bytes that are hashed for the trust
    check are the bytes that are parsed, so a file swapped in between (the
    workspace is writable from the sandbox) cannot be applied as trusted.

    With ``trust_store=False`` the user's trust decisions are not consulted (an
    evaluation, which must not depend on them): only ``--trust-project`` trusts.

    Raises:
        ConfigError: If a file cannot be read, the merged configuration is not
            valid, or the trust store is damaged.
    """
    project_dir = (invocation.workspace or runtime.cwd).resolve()
    content = read_project_config(project_dir)

    def load(trusted: bool) -> LoadedConfig:
        return load_config(
            project_dir=project_dir,
            user_config=runtime.user_config,
            env=runtime.env,
            overrides=invocation.overrides,
            project_trusted=trusted,
            overrides_source=OVERRIDES_SOURCE,
            project_content=content,
        )

    loaded = load(invocation.trust_project)
    trust = "flag" if invocation.trust_project else "none"
    workspace_trusted = invocation.trust_project
    if trust_store and not invocation.trust_project:
        store = TrustStore(AppPaths.from_config(loaded.config).trust_file)
        state = store.state(project_dir, fingerprint(content))
        workspace_trusted = state is TrustState.TRUSTED
        if loaded.project_config is not None:
            if state is TrustState.TRUSTED:
                loaded, trust = load(True), "stored"
            elif state is TrustState.CHANGED:
                trust = "changed"
    configured = loaded.config.sandbox.workspace
    workspace = configured.resolve() if configured is not None else project_dir
    return Settings(
        loaded=loaded,
        workspace=workspace,
        project_dir=project_dir,
        trust=trust,
        workspace_trusted=workspace_trusted,
    )
