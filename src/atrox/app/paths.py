"""Where ATROX keeps its own files, derived from ``paths.home``."""

import os
from dataclasses import dataclass
from pathlib import Path

from atrox.core import AtroxConfig
from atrox.safety import workspace_id_for

__all__ = ["AppPaths", "goals_root", "workspace_key"]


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
