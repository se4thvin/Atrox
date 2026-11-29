"""How the command line hands over to an interactive front end.

``atrox.cli`` and ``atrox.tui`` share a layer and never import each other
(``docs/ARCHITECTURE.md`` section 2, rule 1). What they share lives here, one layer
down: the :class:`InteractiveRequest` the command line fills in, and the
:data:`InteractiveLauncher` signature a front end implements.

The front end is found by name, not imported: it registers itself as the entry point
``interactive`` of the group ``atrox.frontends`` in the package metadata
(``pyproject.toml``), and :func:`find_interactive_launcher` loads whatever is
registered. Another front end can take the place of the built-in terminal UI the
same way.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Final

from atrox.app.session import StatusCallback, Wiring
from atrox.core import LoadedConfig, SessionId

__all__ = [
    "FRONTEND_GROUP",
    "INTERACTIVE_FRONTEND",
    "InteractiveLauncher",
    "InteractiveRequest",
    "find_interactive_launcher",
]

FRONTEND_GROUP: Final[str] = "atrox.frontends"
"""The entry-point group front ends register in."""

INTERACTIVE_FRONTEND: Final[str] = "interactive"
"""The entry-point name of the front end ``atrox`` opens on a terminal."""


@dataclass(frozen=True, slots=True)
class InteractiveRequest:
    """What an interactive front end is asked to open.

    Attributes:
        loaded: The loaded configuration, with its sources and ignored settings.
        workspace: The project directory, resolved.
        env: The environment (API keys, ``NO_COLOR``, the theme choice).
        status: Writes one line about the run where the user sees it outside the
            UI (standard error): progress while the session starts, and how to
            resume it afterwards.
        resume: Id of a stored session to open; ``None`` starts a new one.
        wiring: Replacements for what the composition root would construct (tests).
        project_trusted: Whether the user trusts the project (``atrox trust``,
            ``--trust-project``): project skills load and sessions start untainted
            only then.
        reload: Loads the request again (the configuration with the project's
            trust as it is now); the front end calls it after the user trusted the
            project from the UI. ``None`` when that is not possible.
    """

    loaded: LoadedConfig
    workspace: Path
    env: Mapping[str, str]
    status: StatusCallback
    resume: SessionId | None = None
    wiring: Wiring | None = None
    project_trusted: bool = False
    reload: "Callable[[], InteractiveRequest] | None" = None


InteractiveLauncher = Callable[[InteractiveRequest], int]
"""Runs an interactive session to its end and returns the process exit code.

It may raise ``AtroxError`` (or ``OSError``) if the session cannot be started; the
caller reports that like any other startup failure."""


def find_interactive_launcher() -> InteractiveLauncher | None:
    """Return the registered interactive front end, or ``None`` if there is none.

    Raises:
        ImportError: If a front end is registered but cannot be imported.
    """
    for entry in metadata.entry_points(group=FRONTEND_GROUP):
        if entry.name == INTERACTIVE_FRONTEND:
            launcher: InteractiveLauncher = entry.load()
            return launcher
    return None
