"""Which projects the user has trusted: ``<home>/trust/projects.json``.

A project's ``.atrox/config.toml`` belongs to whatever repository is opened, so its
security-sensitive settings are ignored unless the user trusts the project
(``atrox.core.config``). This module remembers that decision between runs.

Trust is given to a *directory with its configuration as it is now*: an entry holds
the resolved project path and the SHA-256 of the project's configuration file at the
moment it was trusted. If the file changes afterwards (a ``git pull`` brings a new
one), the project counts as :attr:`TrustState.CHANGED` and is treated as untrusted
until the user trusts it again. A project without a configuration file is recorded
with the hash of no content, so a file that appears later needs trusting too.

Nothing here ever trusts a project on its own: entries are only written by
:meth:`TrustStore.trust`, which the ``atrox trust`` command calls.

The file is JSON, written atomically (temp file, ``fsync``, rename) and readable
and writable by its owner only, in a directory only the owner can enter::

    {"version": 1,
     "projects": {"<normalised path>": {"path": "/home/me/project",
                                        "config_sha256": "9f86...",
                                        "trusted_at": "2026-11-28T12:00:00.000000Z"}}}

A file that cannot be read as this is an error, not "nothing is trusted" and not
"everything is": the user is told to repair or delete it.
"""

import contextlib
import hashlib
import json
import os
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Final

from atrox.app.paths import workspace_key
from atrox.core import ConfigError, atomic_write_bytes
from atrox.core.config import CONFIG_DIR_NAME, CONFIG_FILE_NAME

__all__ = [
    "TRUST_FORMAT_VERSION",
    "TrustState",
    "TrustStore",
    "TrustedProject",
    "config_fingerprint",
]

TRUST_FORMAT_VERSION: Final[int] = 1
_OWNER_ONLY_FILE: Final[int] = 0o600
_OWNER_ONLY_DIR: Final[int] = 0o700


class TrustState(Enum):
    """What the store says about a project."""

    TRUSTED = "trusted"
    CHANGED = "changed"
    UNTRUSTED = "untrusted"


@dataclass(frozen=True, slots=True)
class TrustedProject:
    """One entry of the trust store.

    Attributes:
        path: The resolved project directory.
        config_sha256: SHA-256 of the project's configuration file when it was
            trusted (of no content, if there was no file).
        trusted_at: When the user trusted it.
    """

    path: str
    config_sha256: str
    trusted_at: str


def config_fingerprint(project_dir: Path) -> str:
    """Return the SHA-256 of ``<project_dir>/.atrox/config.toml`` as hex.

    A missing file gives the hash of no content.

    Raises:
        ConfigError: If the file exists and cannot be read.
    """
    path = project_dir / CONFIG_DIR_NAME / CONFIG_FILE_NAME
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        data = b""
    except OSError as exc:
        raise ConfigError(f"{path}: cannot read config file: {exc}") from exc
    return hashlib.sha256(data).hexdigest()


class TrustStore:
    """The trusted projects of one ATROX home.

    Attributes:
        path: The store's file; created by the first :meth:`trust`.
    """

    def __init__(self, path: Path) -> None:
        """Create a store over ``path``; nothing is read or written yet."""
        self.path: Final[Path] = path

    def projects(self) -> tuple[TrustedProject, ...]:
        """Return every entry, sorted by path.

        Raises:
            ConfigError: If the file exists and is not a valid trust store.
        """
        return tuple(sorted(self._read().values(), key=lambda entry: entry.path))

    def state(self, project_dir: Path) -> TrustState:
        """Return whether ``project_dir`` is trusted with its configuration as it is now.

        Raises:
            ConfigError: If the store or the project's configuration cannot be read.
        """
        entry = self._read().get(workspace_key(project_dir))
        if entry is None:
            return TrustState.UNTRUSTED
        if entry.config_sha256 != config_fingerprint(project_dir):
            return TrustState.CHANGED
        return TrustState.TRUSTED

    def trust(self, project_dir: Path, trusted_at: str) -> TrustedProject:
        """Record that the user trusts ``project_dir`` as it is now.

        Raises:
            ConfigError: If ``project_dir`` is not a directory, or the store or the
                project's configuration cannot be read.
            OSError: If the store cannot be written.
        """
        resolved = project_dir.resolve()
        if not resolved.is_dir():
            raise ConfigError(f"not a directory: {resolved}")
        entries = self._read()
        entry = TrustedProject(
            path=str(resolved),
            config_sha256=config_fingerprint(resolved),
            trusted_at=trusted_at,
        )
        entries[workspace_key(resolved)] = entry
        self._write(entries)
        return entry

    def revoke(self, project_dir: Path) -> bool:
        """Forget ``project_dir``; return whether it had an entry.

        Raises:
            ConfigError: If the store cannot be read.
            OSError: If the store cannot be written.
        """
        entries = self._read()
        if entries.pop(workspace_key(project_dir), None) is None:
            return False
        self._write(entries)
        return True

    def _read(self) -> dict[str, TrustedProject]:
        try:
            raw = self.path.read_bytes()
        except (FileNotFoundError, NotADirectoryError):
            # No store (or no directory it could be in): nothing is trusted.
            return {}
        except OSError as exc:
            raise ConfigError(f"{self.path}: cannot read the trust store: {exc}") from exc
        try:
            data: Any = json.loads(raw)
            if not isinstance(data, dict) or data.get("version") != TRUST_FORMAT_VERSION:
                raise ValueError("not a version 1 trust store")
            projects = data["projects"]
            if not isinstance(projects, dict):
                raise ValueError("`projects` is not an object")
            entries: dict[str, TrustedProject] = {}
            for key, value in projects.items():
                fields = (value["path"], value["config_sha256"], value["trusted_at"])
                if not all(isinstance(field, str) for field in fields):
                    raise ValueError(f"entry {key!r} has a field that is not text")
                # Keyed again by the path itself: a hand-edited key cannot make
                # another directory trusted.
                entries[workspace_key(fields[0])] = TrustedProject(*fields)
        except (ValueError, KeyError, TypeError) as exc:
            raise ConfigError(
                f"{self.path}: the trust store is damaged ({exc}); repair or delete it "
                "(deleting it makes every project untrusted again)"
            ) from exc
        return entries

    def _write(self, entries: dict[str, TrustedProject]) -> None:
        document = {
            "version": TRUST_FORMAT_VERSION,
            "projects": {
                key: {
                    "path": entry.path,
                    "config_sha256": entry.config_sha256,
                    "trusted_at": entry.trusted_at,
                }
                for key, entry in sorted(entries.items())
            },
        }
        directory = self.path.parent
        directory.mkdir(parents=True, exist_ok=True)
        # Owner-only: another account must not be able to add a project. (On
        # Windows these calls change little; the home directory's ACL protects it.)
        with contextlib.suppress(OSError):
            os.chmod(directory, _OWNER_ONLY_DIR)
        if not self.path.exists():
            # Create it with the final mode, so the atomic write (which keeps the
            # mode of the file it replaces) never leaves a wider one behind.
            fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, _OWNER_ONLY_FILE)
            os.close(fd)
        atomic_write_bytes(self.path, json.dumps(document, indent=2).encode("utf-8") + b"\n")
        with contextlib.suppress(OSError):
            os.chmod(self.path, _OWNER_ONLY_FILE)
