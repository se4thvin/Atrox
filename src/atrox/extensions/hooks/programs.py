"""Finding the program a hook runs, without ever picking one planted in the project.

A hook names its program by a bare name (``bash``, ``python3``, ``node``) or by a
path. ``shutil.which`` and Windows' ``CreateProcess`` both look in the *current
directory* before ``PATH`` on Windows, so a ``bash.bat`` or ``python3.cmd`` checked
into a repository would run on the host every time a hook fires, without any
approval. :class:`ProgramFinder` therefore resolves every bare name to an absolute
path itself, from ``PATH`` alone:

* empty and relative ``PATH`` entries (``.``, ``bin``) are skipped;
* entries inside the current directory or the project root (or equal to them)
  are skipped;
* on Windows the extensions of ``PATHEXT`` are tried, on POSIX only executable
  files count.

A name with a directory part is a path: an absolute one is used as written, a
relative one is taken from the project root (the hook's working directory), so it
never depends on where ATROX was started. Such a file inside the project is pinned
by the hook's approval (``HookCommand.files``).
"""

import os
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path, PurePath
from typing import Final

__all__ = ["ProgramFinder"]

_DEFAULT_PATHEXT: Final[str] = ".COM;.EXE;.BAT;.CMD"


class ProgramFinder:
    """Resolves program names to absolute paths from ``PATH``, never from the project."""

    def __init__(
        self,
        env: Mapping[str, str],
        *,
        excluded: Iterable[Path],
        windows: bool | None = None,
    ) -> None:
        """Create a finder.

        Args:
            env: The environment whose ``PATH`` (and ``PATHEXT``) is searched.
            excluded: Directories whose programs are never used (the project root;
                the current directory is always excluded too).
            windows: Whether to search the Windows way; ``None`` asks the platform.
        """
        self._windows: Final[bool] = sys.platform == "win32" if windows is None else windows
        self._path: Final[str] = _lookup(env, "PATH", self._windows) or ""
        pathext = _lookup(env, "PATHEXT", self._windows) or _DEFAULT_PATHEXT
        self._extensions: Final[tuple[str, ...]] = tuple(
            ext.lower() for ext in pathext.split(";") if ext.startswith(".")
        )
        roots = [Path.cwd(), *excluded]
        self._excluded: Final[tuple[str, ...]] = tuple(
            self._key(root) for root in roots if self._key(root)
        )

    def find(self, name: str) -> str | None:
        """Return the absolute path of the program ``name`` on ``PATH``, if there is one."""
        for raw in self._path.split(os.pathsep):
            entry = raw.strip().strip('"')
            if not entry or not os.path.isabs(entry) or self._is_excluded(entry):
                continue
            for candidate in self._candidates(Path(entry), name):
                if self._runnable(candidate):
                    return str(candidate)
        return None

    def program(self, name: str, base: Path) -> str:
        """Return what to start for ``name``: an absolute path.

        A bare name is looked up with :meth:`find`; a relative path is taken from
        ``base`` (the project root); an absolute path is used as it is.

        Raises:
            FileNotFoundError: A bare name that is on no usable ``PATH`` entry.
        """
        if _has_directory(name):
            path = Path(name)
            return str(path if path.is_absolute() else base / path)
        found = self.find(name)
        if found is None:
            raise FileNotFoundError(
                f"`{name}` is not on PATH (the current directory and the project are not searched)"
            )
        return found

    def _candidates(self, directory: Path, name: str) -> Sequence[Path]:
        if not self._windows:
            return (directory / name,)
        if PurePath(name).suffix.lower() in self._extensions:
            return (directory / name,)
        return tuple(directory / f"{name}{ext}" for ext in self._extensions)

    def _runnable(self, path: Path) -> bool:
        try:
            if not path.is_file():
                return False
        except OSError:
            return False
        return self._windows or os.access(path, os.X_OK)

    def _is_excluded(self, entry: str) -> bool:
        key = self._key(Path(entry))
        return any(
            key == root or key.startswith(root.rstrip(os.sep) + os.sep) for root in self._excluded
        )

    def _key(self, path: Path) -> str:
        try:
            text = str(path.resolve())
        except (OSError, RuntimeError, ValueError):
            text = os.path.abspath(path)
        return os.path.normcase(text) if self._windows else text


def _lookup(env: Mapping[str, str], name: str, windows: bool) -> str | None:
    """Read ``name`` from ``env``; on Windows the names ignore case (``Path``)."""
    if not windows:
        return env.get(name)
    return next((value for key, value in env.items() if key.upper() == name), None)


def _has_directory(name: str) -> bool:
    return "/" in name or "\\" in name or PurePath(name).is_absolute()
