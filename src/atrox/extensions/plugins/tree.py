"""The files of a plugin: a bounded, link-safe walk, the tree hash, a verified copy.

A plugin is pinned by the hash of its whole tree, not just of its manifest: a
hook script or an MCP server's code is as much a part of what the user approved
as the manifest naming it. :func:`scan_tree` lists every file below a plugin
root, sorted, with its size and SHA-256; :attr:`PluginTree.digest` hashes that
listing. Any change to any file (content, name, a file added or removed) gives a
different digest.

A plugin comes from somebody else, so the walk trusts nothing:

* a symbolic link (or Windows junction) that leads out of the plugin root is
  refused, and so is a link to a directory (which could loop); a link to a file
  inside the plugin is hashed as that file;
* at most ``MAX_PLUGIN_FILES`` files, ``MAX_FILE_BYTES`` per file and
  ``MAX_PLUGIN_BYTES`` in all, ``MAX_TREE_DEPTH`` levels;
* ``.git`` directories are not part of a plugin and are skipped.

Every refusal is a :class:`~atrox.core.PluginError`. :func:`copy_tree` copies the
listed files into a new directory and checks each file's hash as it copies, so
the installed copy is exactly the tree that was shown to the user.
"""

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from atrox.core import PluginError

__all__ = [
    "MAX_FILE_BYTES",
    "MAX_PLUGIN_BYTES",
    "MAX_PLUGIN_FILES",
    "MAX_TREE_DEPTH",
    "PluginTree",
    "TreeEntry",
    "copy_tree",
    "scan_tree",
    "tree_changes",
]

MAX_PLUGIN_FILES: Final[int] = 5000
"""Most files a plugin may have."""
MAX_FILE_BYTES: Final[int] = 32 * 1024 * 1024
"""Largest single file of a plugin."""
MAX_PLUGIN_BYTES: Final[int] = 128 * 1024 * 1024
"""Largest total size of a plugin."""
MAX_TREE_DEPTH: Final[int] = 24
"""Deepest directory nesting below the plugin root."""

_SKIPPED_DIRECTORIES: Final[frozenset[str]] = frozenset({".git"})
_CHUNK: Final[int] = 1024 * 1024


@dataclass(frozen=True, slots=True)
class TreeEntry:
    """One file of a plugin.

    Attributes:
        path: Relative to the plugin root, ``/``-separated.
        size: Its size in bytes.
        sha256: The SHA-256 (hex) of its content.
    """

    path: str
    size: int
    sha256: str


@dataclass(frozen=True, slots=True)
class PluginTree:
    """The files of one plugin directory, sorted by path.

    Attributes:
        root: The directory that was scanned.
        entries: Its files.
        digest: SHA-256 (hex) over the listing: what an install pins.
    """

    root: Path
    entries: tuple[TreeEntry, ...]
    digest: str

    @property
    def total_bytes(self) -> int:
        """The size of all files together."""
        return sum(entry.size for entry in self.entries)


def scan_tree(root: Path) -> PluginTree:
    """List and hash every file below ``root`` (see the module docstring).

    Raises:
        PluginError: ``root`` is not a directory, or the tree breaks a limit or
            has a link that leads out of it or to a directory.
    """
    try:
        real_root = root.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise PluginError(f"the plugin directory cannot be read: {exc}") from exc
    if not real_root.is_dir():
        raise PluginError("the plugin source is not a directory")
    entries: list[TreeEntry] = []
    total = 0
    pending: list[tuple[Path, str, int]] = [(real_root, "", 0)]
    while pending:
        directory, prefix, depth = pending.pop()
        if depth > MAX_TREE_DEPTH:
            raise PluginError(f"the plugin is nested deeper than {MAX_TREE_DEPTH} directories")
        for entry in _entries(directory):
            relative = f"{prefix}{entry.name}"
            if _is_link(entry):
                target = _inside_target(Path(entry.path), real_root, relative)
                if target.is_dir():
                    raise PluginError(f"`{relative}` is a link to a directory; not supported")
                file_path = target
            elif entry.is_dir(follow_symlinks=False):
                if entry.name not in _SKIPPED_DIRECTORIES:
                    pending.append((Path(entry.path), f"{relative}/", depth + 1))
                continue
            elif entry.is_file(follow_symlinks=False):
                file_path = Path(entry.path)
            else:
                raise PluginError(f"`{relative}` is not a regular file")
            if len(entries) >= MAX_PLUGIN_FILES:
                raise PluginError(f"the plugin has more than {MAX_PLUGIN_FILES} files")
            size, digest = _hash_file(file_path, relative, MAX_PLUGIN_BYTES - total)
            total += size
            entries.append(TreeEntry(relative, size, digest))
    entries.sort(key=lambda item: item.path)
    return PluginTree(root=root, entries=tuple(entries), digest=_listing_digest(entries))


def copy_tree(tree: PluginTree, destination: Path) -> PluginTree:
    """Copy the files of ``tree`` into the new directory ``destination``.

    Each file is checked against its hash in ``tree`` while it is copied; the
    copy is then scanned again and must have the same digest.

    Returns:
        The scan of the copy.

    Raises:
        PluginError: A file changed since ``tree`` was scanned, or the copy is
            not identical. ``destination`` is left for the caller to remove.
        OSError: A file cannot be written.
    """
    destination.mkdir(parents=True, exist_ok=False)
    source_root = tree.root.resolve()
    for entry in tree.entries:
        source = _inside_target(
            source_root.joinpath(*entry.path.split("/")), source_root, entry.path
        )
        target = destination.joinpath(*entry.path.split("/"))
        target.parent.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        size = 0
        with source.open("rb") as reader, target.open("xb") as writer:
            while chunk := reader.read(_CHUNK):
                size += len(chunk)
                if size > entry.size:
                    break
                digest.update(chunk)
                writer.write(chunk)
        if size != entry.size or digest.hexdigest() != entry.sha256:
            raise PluginError(f"`{entry.path}` changed while the plugin was being copied")
    copied = scan_tree(destination)
    if copied.digest != tree.digest:
        raise PluginError("the copied plugin is not identical to the one that was shown")
    return copied


def tree_changes(before: PluginTree, after: PluginTree) -> tuple[tuple[str, str], ...]:
    """Return ``(change, path)`` pairs between two trees, sorted by path.

    ``change`` is ``added``, ``removed`` or ``changed``.
    """
    old = {entry.path: entry.sha256 for entry in before.entries}
    new = {entry.path: entry.sha256 for entry in after.entries}
    changes: list[tuple[str, str]] = []
    for path in sorted(old.keys() | new.keys()):
        if path not in old:
            changes.append(("added", path))
        elif path not in new:
            changes.append(("removed", path))
        elif old[path] != new[path]:
            changes.append(("changed", path))
    return tuple(changes)


# --- internals ----------------------------------------------------------------------


def _entries(directory: Path) -> list["os.DirEntry[str]"]:
    try:
        with os.scandir(directory) as found:
            return sorted(found, key=lambda entry: entry.name)
    except OSError as exc:
        raise PluginError(f"a plugin directory cannot be read: {exc}") from exc


def _is_link(entry: "os.DirEntry[str]") -> bool:
    if entry.is_symlink():
        return True
    is_junction = getattr(entry, "is_junction", None)
    return bool(is_junction()) if callable(is_junction) else False


def _inside_target(path: Path, root: Path, relative: str) -> Path:
    """Return the real location of ``path``; refuse it if it is outside ``root``."""
    try:
        target = path.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise PluginError(f"`{relative}` is a link that cannot be followed") from exc
    if not target.is_relative_to(root):
        raise PluginError(f"`{relative}` is a link that leads out of the plugin directory")
    return target


def _hash_file(path: Path, relative: str, budget: int) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    try:
        with path.open("rb") as handle:
            while chunk := handle.read(_CHUNK):
                size += len(chunk)
                if size > MAX_FILE_BYTES:
                    raise PluginError(
                        f"`{relative}` is larger than {MAX_FILE_BYTES // (1024 * 1024)} MiB"
                    )
                if size > budget:
                    raise PluginError(
                        f"the plugin is larger than {MAX_PLUGIN_BYTES // (1024 * 1024)} MiB"
                    )
                digest.update(chunk)
    except OSError as exc:
        raise PluginError(f"`{relative}` cannot be read: {exc.strerror or exc}") from exc
    return size, digest.hexdigest()


def _listing_digest(entries: list[TreeEntry]) -> str:
    digest = hashlib.sha256(b"atrox-plugin-tree-v1\n")
    for entry in entries:
        digest.update(
            f"{entry.path}\0{entry.size}\0{entry.sha256}\n".encode("utf-8", "surrogatepass")
        )
    return digest.hexdigest()
