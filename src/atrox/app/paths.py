"""Where ATROX keeps its own files, derived from ``paths.home``."""

import os
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from atrox.core import AtroxConfig
from atrox.safety import workspace_id_for

__all__ = [
    "HOME_DEPTH",
    "LONG_PATHS_HINT",
    "WINDOWS_MAX_PATH",
    "AppPaths",
    "goals_root",
    "home_path_problem",
    "windows_long_paths_enabled",
    "workspace_key",
]

WINDOWS_MAX_PATH: Final[int] = 259
"""The longest path Windows opens without long paths enabled (260 less the NUL)."""
HOME_DEPTH: Final[int] = 100
"""How many characters ATROX adds below its home for its own files, at most.

The deepest are a goal's files (``goals/<workspace id>/goal_<ulid>/verify/0001.log``)
and the temporary files of their atomic writes. The integrity and quarantine blobs,
whose names are 64-character content hashes, go deeper, but they are always written
and read through extended-length paths (``atrox.core.fsutil.extended_path``), and
the snapshot repositories run git with ``core.longPaths``. Not counted: the files of
installed plugins, whose depth is the plugin's own.
"""

LONG_PATHS_HINT: Final[str] = (
    r"enable long paths (LongPathsEnabled = 1 under "
    r"HKLM\SYSTEM\CurrentControlSet\Control\FileSystem)"
)
"""How to lift the 260-character limit, for the messages that mention it."""
_LONG_PATHS_KEY: Final[str] = r"SYSTEM\CurrentControlSet\Control\FileSystem"


def windows_long_paths_enabled() -> bool:
    """Whether Windows lets programs open paths past 260 characters (always true elsewhere).

    Reads ``LongPathsEnabled`` from the registry; Python declares itself long-path
    aware, so the setting is all it takes. An unreadable setting counts as off.
    """
    enabled = True
    if sys.platform == "win32":
        import winreg  # noqa: PLC0415 - Windows only

        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, _LONG_PATHS_KEY) as key:
                value, _ = winreg.QueryValueEx(key, "LongPathsEnabled")
        except OSError:
            value = 0
        enabled = bool(value == 1)
    return enabled


def home_path_problem(
    home: Path,
    *,
    depth: int = HOME_DEPTH,
    windows: bool | None = None,
    long_paths: Callable[[], bool] = windows_long_paths_enabled,
) -> str | None:
    """Why ``home`` is too deep for Windows' path limit, or ``None`` if it is not.

    On Windows without long paths enabled, a home longer than ``WINDOWS_MAX_PATH``
    less ``depth`` characters cannot hold every file ATROX writes below it. Other
    systems have no such limit.

    Args:
        home: The ATROX home (absolute, or made so).
        depth: How deep ATROX writes below it (:data:`HOME_DEPTH`).
        windows: Whether the limit applies; defaults to running on Windows.
        long_paths: Whether long paths are enabled (Windows only).
    """
    if not (os.name == "nt" if windows is None else windows):
        return None
    length = len(str(home.absolute()))
    room = WINDOWS_MAX_PATH - depth
    if length <= room or long_paths():
        return None
    return (
        f"{home} is {length} characters long; Windows opens paths of at most 260 "
        f"characters while long paths are off, so the files ATROX writes below it "
        f"need it to be at most {room}"
    )


def goals_root(paths: "AppPaths", workspace: Path) -> Path:
    """The host directory of the goals of ``workspace`` (under the ATROX home)."""
    return paths.home / "goals" / workspace_id_for(workspace)


@dataclass(frozen=True, slots=True)
class AppPaths:
    """The directories under the ATROX home (``~/.atrox`` by default).

    Nothing is created here; each directory is created by whatever first writes to
    it.

    Attributes:
        home: The home directory itself.
    """

    home: Path

    @classmethod
    def from_config(cls, config: AtroxConfig) -> "AppPaths":
        """Return the paths for ``config`` (``paths.home``)."""
        return cls(home=config.paths.home)

    @property
    def sessions(self) -> Path:
        """Session files, one ``<session id>.jsonl`` each."""
        return self.home / "sessions"

    @property
    def traces(self) -> Path:
        """Event traces and metrics, ``<session id>.jsonl`` and ``.metrics.jsonl``."""
        return self.home / "traces"

    @property
    def audit(self) -> Path:
        """The hash-chained audit log, one for the whole home (``atrox.safety.audit``)."""
        return self.home / "audit"

    @property
    def integrity(self) -> Path:
        """The manifests of the protected workspace files, one directory per workspace."""
        return self.home / "integrity"

    @property
    def trust_file(self) -> Path:
        """The projects the user has trusted (``atrox.app.trust``)."""
        return self.home / "trust" / "projects.json"


def workspace_key(path: str | os.PathLike[str]) -> str:
    """Return a form of a workspace path that is equal for equal directories.

    The path is made absolute and its symbolic links resolved; on Windows the case
    is folded as well, because drive letters and names differing only in case
    are the same directory there.
    """
    return os.path.normcase(str(Path(path).resolve()))
