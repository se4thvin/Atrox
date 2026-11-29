"""Where installed plugins and added marketplaces are kept, below the ATROX home.

Layout::

    <home>/plugins/installed.json          what is installed, pinned and enabled
    <home>/plugins/marketplaces.json       the marketplaces the user added
    <home>/plugins/secrets/secrets.json    sensitive option values (owner only)
    <home>/plugins/cache/<name>/<digest>/  an installed plugin (never edited in place)
    <home>/plugins/marketplaces/<name>/    a marketplace cloned from git
    <home>/plugins/data/<name>/            ${PLUGIN_DATA}: kept across updates
    <home>/plugins/staging/<random>/       a fetch waiting for the user's answer

``installed.json``::

    {"version": 1,
     "plugins": {"review-kit": {
        "source": "https://example.com/kit.git#main", "origin": {...},
        "commit": "3f2a...", "tree_hash": "9c41...", "enabled": true,
        "directory": "cache/review-kit/9c41...", "version": "1.2.0",
        "layout": "claude", "user_config": {...}, "summary": [...]}}}

``user_config`` holds the values of options that are not ``sensitive``. Sensitive
values are kept apart in ``secrets/secrets.json``, written the way the MCP OAuth
tokens are (``atrox.extensions.mcp.auth``): replaced atomically, created private
from the first byte, mode ``0600`` in a ``0700`` directory on POSIX and a
protected owner-only access-control list on Windows. If that protection cannot be
applied, nothing is written.

``tree_hash`` is the digest of the whole plugin tree the user approved
(:mod:`atrox.extensions.plugins.tree`); ``summary`` is the list of components and
capabilities that was shown (what ``atrox plugin update`` compares against).
Files are written atomically. A missing or damaged file means nothing is
installed: the failure closes, it never enables anything. This module keeps the
record only; it fetches nothing and asks nobody.
"""

import contextlib
import json
import os
import re
import secrets
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Final

from atrox.core.fsutil import atomic_write_text
from atrox.extensions.mcp.auth import restrict_to_owner
from atrox.extensions.plugins.manifest import is_device_name

__all__ = [
    "PLUGINS_DIR",
    "InstalledPlugin",
    "MarketplaceRecord",
    "PluginStore",
]

PLUGINS_DIR: Final[str] = "plugins"
"""The plugins directory below the ATROX home."""

_VERSION: Final[int] = 1
_PART: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9._-]{1,128}")
_MAX_BYTES: Final[int] = 8 * 1024 * 1024
_INSTALLED: Final[str] = "installed.json"
_MARKETPLACES: Final[str] = "marketplaces.json"
_SECRETS: Final[tuple[str, str]] = ("secrets", "secrets.json")
_PRIVATE_DIR: Final[int] = 0o700
_PRIVATE_FILE: Final[int] = 0o600
_OPEN_FLAGS: Final[int] = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)


@dataclass(frozen=True, slots=True)
class InstalledPlugin:
    """One installed plugin.

    Attributes:
        name: The plugin's name.
        source: Where it came from, as one line.
        origin: How to fetch it again (``kind`` plus the source's fields).
        tree_hash: Digest of the approved tree.
        directory: The installed copy, relative to the plugins directory.
        enabled: Whether sessions load it.
        commit: The git commit it was fetched at; ``None`` for a local path.
        version: The version its manifest gives.
        layout: The layout it was read with.
        user_config: The values the user gave for options that are not
            sensitive (``${user_config.KEY}``); the sensitive ones are in the
            secrets file (:meth:`PluginStore.secrets`).
        summary: The components and capabilities that were approved, one per line.
    """

    name: str
    source: str
    origin: Mapping[str, Any]
    tree_hash: str
    directory: str
    enabled: bool = True
    commit: str | None = None
    version: str = ""
    layout: str = ""
    user_config: Mapping[str, str] = field(default_factory=dict)
    summary: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class MarketplaceRecord:
    """One marketplace the user added.

    Attributes:
        name: The marketplace's name (from its catalogue).
        source: What the user gave (a path or a git URL).
        kind: ``path`` (read in place) or ``git`` (cloned below the home).
        location: The directory: absolute for ``path``, relative to the plugins
            directory for ``git``.
        commit: The commit a git marketplace was cloned at.
    """

    name: str
    source: str
    kind: str
    location: str
    commit: str | None = None


class PluginStore:
    """The record of installed plugins and added marketplaces of one ATROX home."""

    def __init__(self, home: Path) -> None:
        """Use the plugins directory of the ATROX home ``home``."""
        self._root: Final[Path] = home / PLUGINS_DIR

    @property
    def root(self) -> Path:
        """``<home>/plugins``."""
        return self._root

    # --- plugins ----------------------------------------------------------------------

    def installed(self) -> tuple[InstalledPlugin, ...]:
        """Return every installed plugin, sorted by name."""
        records = self._read(_INSTALLED, "plugins")
        plugins: list[InstalledPlugin] = []
        for name in sorted(records):
            plugin = _plugin(name, records[name])
            if plugin is not None and self._inside(plugin.directory):
                plugins.append(plugin)
        return tuple(plugins)

    def get(self, name: str) -> InstalledPlugin | None:
        """Return the installed plugin ``name``, if there is one."""
        return next((plugin for plugin in self.installed() if plugin.name == name), None)

    def save(self, plugin: InstalledPlugin) -> None:
        """Record ``plugin``, replacing an earlier record of the same name.

        Raises:
            OSError: The file cannot be written.
        """
        records = self._read(_INSTALLED, "plugins")
        records[plugin.name] = _plugin_json(plugin)
        self._write(_INSTALLED, "plugins", records)

    def set_enabled(self, name: str, enabled: bool) -> InstalledPlugin | None:
        """Enable or disable ``name``; return the new record (``None``: not installed)."""
        plugin = self.get(name)
        if plugin is None:
            return None
        updated = replace(plugin, enabled=enabled)
        self.save(updated)
        return updated

    def forget(self, name: str) -> InstalledPlugin | None:
        """Remove the record of ``name`` (not its files); return what was removed."""
        plugin = self.get(name)
        if plugin is None:
            return None
        records = self._read(_INSTALLED, "plugins")
        records.pop(name, None)
        self._write(_INSTALLED, "plugins", records)
        return plugin

    def plugin_dir(self, plugin: InstalledPlugin) -> Path:
        """Return the installed copy of ``plugin``."""
        return self._root.joinpath(*plugin.directory.split("/"))

    def cache_dir(self, name: str, digest: str) -> str:
        """Return where a copy of ``name`` with tree ``digest`` goes (relative)."""
        return f"cache/{name}/{digest[:16]}"

    def data_dir(self, name: str) -> Path:
        """Return the data directory of ``name`` (``${PLUGIN_DATA}``)."""
        return self._root / "data" / name

    def staging_dir(self) -> Path:
        """Return a new, not yet existing directory for one fetch."""
        return self._root / "staging" / secrets.token_hex(8)

    # --- sensitive option values ------------------------------------------------------

    def secrets(self, name: str) -> dict[str, str]:
        """Return the sensitive option values of the plugin ``name`` (empty if none)."""
        raw = self._read_secrets().get(name, {})
        return {str(key): str(value) for key, value in raw.items()} if isinstance(raw, dict) else {}

    def save_secrets(self, name: str, values: Mapping[str, str]) -> None:
        """Replace the sensitive option values of ``name`` (none: forget them).

        Raises:
            OSError: The file cannot be written or protected; nothing is stored.
        """
        data = self._read_secrets()
        if values:
            data[name] = dict(sorted(values.items()))
        elif name not in data:
            return
        else:
            data.pop(name)
        self._write_private(data)

    def _read_secrets(self) -> dict[str, Any]:
        path = self._root.joinpath(*_SECRETS)
        try:
            with path.open("rb") as handle:
                raw = handle.read(_MAX_BYTES + 1)
            data: object = json.loads(raw.decode("utf-8")) if len(raw) <= _MAX_BYTES else {}
        except (OSError, ValueError, RecursionError):
            return {}
        if not isinstance(data, dict) or data.get("version") != _VERSION:
            return {}
        plugins = data.get("plugins")
        return dict(plugins) if isinstance(plugins, dict) else {}

    def _write_private(self, plugins: Mapping[str, Any]) -> None:
        path = self._root.joinpath(*_SECRETS)
        directory = path.parent
        directory.mkdir(mode=_PRIVATE_DIR, parents=True, exist_ok=True)
        # The directory lets nobody else in before the temporary file is created.
        restrict_to_owner(directory)
        payload = json.dumps(
            {"version": _VERSION, "plugins": dict(sorted(plugins.items()))},
            indent=2,
            sort_keys=True,
        ).encode("utf-8")
        temp = path.with_name(f".{path.name}.{secrets.token_hex(8)}.tmp")
        try:
            descriptor = os.open(temp, _OPEN_FLAGS, _PRIVATE_FILE)
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            restrict_to_owner(temp)
            os.replace(temp, path)
        except BaseException:
            with contextlib.suppress(OSError):
                temp.unlink()
            raise

    # --- marketplaces -----------------------------------------------------------------

    def marketplaces(self) -> tuple[MarketplaceRecord, ...]:
        """Return the added marketplaces, sorted by name."""
        records = self._read(_MARKETPLACES, "marketplaces")
        found: list[MarketplaceRecord] = []
        for name in sorted(records):
            record = _marketplace(name, records[name])
            if record is not None and (record.kind == "path" or self._inside(record.location)):
                found.append(record)
        return tuple(found)

    def marketplace_dir(self, record: MarketplaceRecord) -> Path:
        """Return the directory of ``record``."""
        if record.kind == "path":
            return Path(record.location)
        return self._root.joinpath(*record.location.split("/"))

    def save_marketplace(self, record: MarketplaceRecord) -> None:
        """Record ``record``, replacing one of the same name.

        Raises:
            OSError: The file cannot be written.
        """
        records = self._read(_MARKETPLACES, "marketplaces")
        records[record.name] = {
            "source": record.source,
            "kind": record.kind,
            "location": record.location,
            "commit": record.commit,
        }
        self._write(_MARKETPLACES, "marketplaces", records)

    def forget_marketplace(self, name: str) -> MarketplaceRecord | None:
        """Remove the record of the marketplace ``name``; return what was removed."""
        record = next((item for item in self.marketplaces() if item.name == name), None)
        if record is None:
            return None
        records = self._read(_MARKETPLACES, "marketplaces")
        records.pop(name, None)
        self._write(_MARKETPLACES, "marketplaces", records)
        return record

    # --- files ------------------------------------------------------------------------

    def _inside(self, relative: str) -> bool:
        """Whether ``relative`` is a stored path this store could have written.

        ``/``-separated parts of letters, digits, ``.``, ``_`` and ``-`` only, none
        of them ``.`` or ``..``: a damaged record can never name a place outside
        the plugins directory (no backslash, drive, device or parent part).
        """
        parts = relative.split("/")
        return bool(relative) and all(
            _PART.fullmatch(part) is not None
            and part not in (".", "..")
            and not is_device_name(part)
            for part in parts
        )

    def _read(self, file: str, key: str) -> dict[str, Any]:
        path = self._root / file
        try:
            with path.open("rb") as handle:
                raw = handle.read(_MAX_BYTES + 1)
            if len(raw) > _MAX_BYTES:
                return {}
            data: object = json.loads(raw.decode("utf-8"))
        except (OSError, ValueError, RecursionError):
            return {}
        if not isinstance(data, dict) or data.get("version") != _VERSION:
            return {}
        records = data.get(key)
        if not isinstance(records, dict):
            return {}
        return {str(name): value for name, value in records.items() if isinstance(value, dict)}

    def _write(self, file: str, key: str, records: Mapping[str, Any]) -> None:
        self._root.mkdir(parents=True, exist_ok=True)
        text = json.dumps(
            {"version": _VERSION, key: dict(sorted(records.items()))},
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
        )
        atomic_write_text(self._root / file, text + "\n")


def _plugin(name: str, raw: Mapping[str, Any]) -> InstalledPlugin | None:
    try:
        origin = raw.get("origin", {})
        user_config = raw.get("user_config", {})
        summary = raw.get("summary", [])
        commit = raw.get("commit")
        if not (
            isinstance(raw["source"], str)
            and isinstance(raw["tree_hash"], str)
            and isinstance(raw["directory"], str)
            and isinstance(origin, dict)
            and isinstance(user_config, dict)
            and isinstance(summary, list)
            and (commit is None or isinstance(commit, str))
        ):
            return None
        return InstalledPlugin(
            name=name,
            source=raw["source"],
            origin=origin,
            tree_hash=raw["tree_hash"],
            directory=raw["directory"],
            enabled=raw.get("enabled") is True,
            commit=commit,
            version=str(raw.get("version", "")),
            layout=str(raw.get("layout", "")),
            user_config={str(k): str(v) for k, v in user_config.items()},
            summary=tuple(str(line) for line in summary),
        )
    except KeyError:
        return None


def _plugin_json(plugin: InstalledPlugin) -> dict[str, Any]:
    return {
        "source": plugin.source,
        "origin": dict(plugin.origin),
        "commit": plugin.commit,
        "tree_hash": plugin.tree_hash,
        "directory": plugin.directory,
        "enabled": plugin.enabled,
        "version": plugin.version,
        "layout": plugin.layout,
        "user_config": dict(plugin.user_config),
        "summary": list(plugin.summary),
    }


def _marketplace(name: str, raw: Mapping[str, Any]) -> MarketplaceRecord | None:
    source, kind, location = raw.get("source"), raw.get("kind"), raw.get("location")
    commit = raw.get("commit")
    if not (
        isinstance(source, str)
        and kind in ("path", "git")
        and isinstance(location, str)
        and (commit is None or isinstance(commit, str))
    ):
        return None
    return MarketplaceRecord(name, source, str(kind), location, commit)
