"""Checking a plugin again right before one of its programs runs.

A session loads only plugins whose tree hashes to the approved digest
(:mod:`atrox.extensions.plugins.active`). A file can still change *after* that:
during the session, or between the load and a later reconnect. So every launch
of a plugin program (a hook run, an MCP server start or restart) asks a
:class:`PluginGuard` first, and the program does not start if the guard says no:

* every file the program names (the hook's command and arguments, the server's
  command and arguments, relative ones taken from its working directory) that
  lies in the plugin is hashed again, in full, and compared with the approved
  tree;
* the rest of the tree is compared by its listing (path, size, modification time
  and inode of every file). When the listing differs from the one last verified,
  the whole tree is hashed again and must still have the approved digest.

A plugin whose tree no longer matches stays refused for the rest of the session.
The listing comparison is a fast path: content changed in place with the size and
modification time restored is only caught for the files a program names, and at
the next session start (which hashes everything).
"""

import asyncio
import hashlib
import os
import shlex
import threading
from collections.abc import AsyncIterator, Iterable, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Final

from atrox.core import PluginError
from atrox.extensions.hooks import HookCommand
from atrox.extensions.mcp.config import McpServerConfig, StdioServerConfig
from atrox.extensions.mcp.connection import SessionContext, SessionFactory
from atrox.extensions.mcp.model import McpSession
from atrox.extensions.plugins.store import PluginStore
from atrox.extensions.plugins.tree import MAX_PLUGIN_FILES, scan_tree

__all__ = ["CHANGED_REASON", "PluginGuard", "TreeVerifier", "plugin_of"]

CHANGED_REASON: Final[str] = "its files changed since you approved it"
"""What :meth:`TreeVerifier.check` says when the tree's digest is not the approved one."""

_PREFIX: Final[str] = "plugin:"
_SKIPPED: Final[frozenset[str]] = frozenset({".git"})

Listing = tuple[tuple[str, int, int, int], ...]


def plugin_of(origin: str) -> str | None:
    """Return the plugin named by a hook id or server source ``plugin:<name>/...``."""
    if not origin.startswith(_PREFIX):
        return None
    name = origin[len(_PREFIX) :].split("/", 1)[0]
    return name or None


class TreeVerifier:
    """Verifies one installed plugin directory against its approved digest."""

    def __init__(self, root: Path, digest: str) -> None:
        """Verify ``root`` against the tree digest ``digest``."""
        self._root: Final[Path] = root
        self._digest: Final[str] = digest
        self._lock: Final[threading.Lock] = threading.Lock()
        self._listing: Listing | None = None
        self._hashes: dict[str, str] = {}
        self._broken: str | None = None

    def check(self, executed: Iterable[Path] = ()) -> str | None:
        """Return why the plugin may not run now, or ``None`` if it is as approved.

        Args:
            executed: Files the program about to run names; those inside the
                plugin are hashed again in full.

        Reads files; call it from a worker thread in async code.
        """
        with self._lock:
            if self._broken is not None:
                return self._broken
            reason = self._verify_tree()
            if reason is None:
                reason = self._verify_files(executed)
            if reason is not None:
                self._broken = reason
            return reason

    def _verify_tree(self) -> str | None:
        try:
            listing = _listing(self._root)
        except OSError as exc:
            return f"its files cannot be read: {exc}"
        if listing is not None and listing == self._listing:
            return None
        try:
            tree = scan_tree(self._root)
        except PluginError as exc:
            return str(exc)
        if tree.digest != self._digest:
            return CHANGED_REASON
        self._listing = listing
        self._hashes = {entry.path: entry.sha256 for entry in tree.entries}
        return None

    def _verify_files(self, executed: Iterable[Path]) -> str | None:
        root = self._root.resolve()
        for path in executed:
            try:
                real = path.resolve()
            except (OSError, RuntimeError):
                continue
            if not real.is_relative_to(root) or not real.is_file():
                continue
            relative = real.relative_to(root).as_posix()
            try:
                digest = hashlib.sha256(real.read_bytes()).hexdigest()
            except OSError:
                return f"{relative} cannot be read"
            if self._hashes.get(relative) != digest:
                return f"{relative} changed since you approved it"
        return None


class PluginGuard:
    """The verifiers of a session's installed plugins, by plugin name."""

    def __init__(self, verifiers: Mapping[str, TreeVerifier]) -> None:
        """Guard the plugins of ``verifiers``."""
        self._verifiers: Final[dict[str, TreeVerifier]] = dict(verifiers)

    @classmethod
    def for_store(cls, store: PluginStore) -> "PluginGuard":
        """Guard the enabled plugins recorded in ``store``."""
        return cls(
            {
                record.name: TreeVerifier(store.plugin_dir(record), record.tree_hash)
                for record in store.installed()
                if record.enabled
            }
        )

    def __bool__(self) -> bool:
        """Whether any plugin is guarded."""
        return bool(self._verifiers)

    def check_hook(self, hook: HookCommand) -> str | None:
        """Return why the plugin hook ``hook`` may not run now (``None``: it may).

        Hooks that do not come from a plugin are not this guard's business.
        """
        name = plugin_of(hook.id)
        if name is None:
            return None
        words = [hook.command, *hook.args] if hook.args is not None else _split(hook.command)
        return self._check(name, _paths(words, None))

    def check_server(self, config: McpServerConfig) -> str | None:
        """Return why the plugin MCP server ``config`` may not start now (``None``: it may)."""
        name = plugin_of(config.source)
        if name is None:
            return None
        if isinstance(config, StdioServerConfig):
            base = Path(config.cwd) if config.cwd else None
            return self._check(name, _paths([config.command, *config.args], base))
        return self._check(name, ())

    def session_factory(self, inner: SessionFactory) -> SessionFactory:
        """Wrap ``inner`` so that a changed plugin's server is never started."""

        @asynccontextmanager
        async def guarded(
            config: McpServerConfig, context: SessionContext
        ) -> AsyncIterator[McpSession]:
            reason = await asyncio.to_thread(self.check_server, config)
            if reason is not None:
                raise OSError(f"not started: {reason}")
            async with inner(config, context) as session:
                yield session

        return guarded

    def _check(self, name: str, executed: Iterable[Path]) -> str | None:
        verifier = self._verifiers.get(name)
        if verifier is None:
            return f"the plugin {name} is not installed and enabled"
        reason = verifier.check(executed)
        return None if reason is None else f"the plugin {name}: {reason}"


def _split(command: str) -> list[str]:
    try:
        return shlex.split(command, posix=True)
    except ValueError:
        return command.split()


def _paths(words: Iterable[str], base: Path | None) -> list[Path]:
    found: list[Path] = []
    for word in words:
        for piece in word.split("="):
            text = piece.strip()
            if not text or text.startswith("-"):
                continue
            path = Path(text)
            if path.is_absolute():
                found.append(path)
            elif base is not None:
                found.append(base / path)
    return found


def _listing(root: Path) -> Listing | None:
    """The stat listing of the files below ``root``; ``None`` if it is too large."""
    found: list[tuple[str, int, int, int]] = []
    pending: list[tuple[Path, str]] = [(root, "")]
    while pending:
        directory, prefix = pending.pop()
        with os.scandir(directory) as entries:
            for entry in entries:
                relative = f"{prefix}{entry.name}"
                if entry.is_dir(follow_symlinks=False):
                    if entry.name not in _SKIPPED:
                        pending.append((Path(entry.path), f"{relative}/"))
                    continue
                info = entry.stat(follow_symlinks=True)
                found.append((relative, info.st_size, info.st_mtime_ns, info.st_ino))
                if len(found) > MAX_PLUGIN_FILES:
                    return None
    return tuple(sorted(found))
