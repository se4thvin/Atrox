"""Plugin marketplaces: catalogue files that say where plugins can be fetched from.

A marketplace is a directory (usually a git repository) holding one or both of::

    .claude-plugin/marketplace.json     Claude Code's format (Codex reads it too)
    .agents/plugins/marketplace.json    Codex's format

Both have a ``name`` and a ``plugins`` list; each entry has a ``name`` and a
``source``. When both files exist their entries are merged, the Claude Code
file's winning per plugin name. Sources understood:

* a relative path: ``"./plugins/x"`` (Claude Code), ``{"source": "local",
  "path": "./plugins/x"}`` (Codex), or a bare name below ``metadata.pluginRoot``.
  It must stay inside the marketplace directory;
* ``{"source": "github", "repo": "owner/repo", "ref"?, "sha"?}``;
* ``{"source": "url", "url": "<git url>", "ref"?, "sha"?}``;
* ``{"source": "git-subdir", "url": ..., "path": ..., "ref"?, "sha"?}``.

``npm``, ``archive`` and ``command`` sources are reported and not offered (a
``command`` source would run a program to *produce* the plugin). A Codex entry
whose ``policy.installation`` is ``NOT_AVAILABLE`` is left out. Nothing here
fetches anything: :mod:`atrox.extensions.plugins.install` does.
"""

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from atrox.core import PluginError
from atrox.extensions.mcp.config import read_config_text
from atrox.extensions.plugins.manifest import component_path, is_device_name, is_plugin_name

__all__ = [
    "MARKETPLACE_FILES",
    "GitSource",
    "LocalSource",
    "Marketplace",
    "MarketplaceEntry",
    "PluginSource",
    "check_git_url",
    "is_marketplace_name",
    "read_marketplace",
]

MARKETPLACE_FILES: Final[tuple[tuple[str, ...], ...]] = (
    (".claude-plugin", "marketplace.json"),
    (".agents", "plugins", "marketplace.json"),
)
"""Where a marketplace's catalogue is, in order of precedence."""

_MARKETPLACE_NAME: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_SHA: Final[re.Pattern[str]] = re.compile(r"[0-9a-f]{40}")
_SCP_LIKE: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9._-]+@[A-Za-z0-9.-]+:[^:/\\][^:]*")
_GITHUB_REPO: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")


@dataclass(frozen=True, slots=True)
class LocalSource:
    """A plugin inside the marketplace directory.

    Attributes:
        path: Relative to the marketplace directory, ``/``-separated.
    """

    path: str

    def describe(self) -> str:
        """Return the source as one line."""
        return f"./{self.path}"


@dataclass(frozen=True, slots=True)
class GitSource:
    """A plugin in a git repository.

    Attributes:
        url: The repository to clone.
        ref: A branch or tag to check out; ``None`` for the default branch.
        sha: A full commit id to check out (wins over ``ref``).
        subdir: The plugin's directory inside the repository; ``""`` for the root.
        local: Whether a ``file://`` URL is allowed: only when the user typed it
            on the command line, never from a marketplace.
    """

    url: str
    ref: str | None = None
    sha: str | None = None
    subdir: str = ""
    local: bool = False

    def describe(self) -> str:
        """Return the source as one line."""
        text = self.url
        if self.sha or self.ref:
            text += f"#{self.sha or self.ref}"
        if self.subdir:
            text += f" ({self.subdir})"
        return text


PluginSource = LocalSource | GitSource
"""Where a marketplace says a plugin is."""


@dataclass(frozen=True, slots=True)
class MarketplaceEntry:
    """One plugin a marketplace offers.

    Attributes:
        name: The plugin's name.
        source: Where it is.
        description: One line about it.
        version: The version the marketplace names.
        category: Its category, if given.
    """

    name: str
    source: PluginSource
    description: str = ""
    version: str = ""
    category: str = ""


@dataclass(frozen=True, slots=True)
class Marketplace:
    """A marketplace's catalogue.

    Attributes:
        name: Its name.
        root: Its directory.
        plugins: What it offers, sorted by name.
        problems: Entries that were left out, and why.
        owner: Who publishes it.
        description: One line about it.
    """

    name: str
    root: Path
    plugins: tuple[MarketplaceEntry, ...] = ()
    problems: tuple[str, ...] = ()
    owner: str = ""
    description: str = ""

    def entry(self, name: str) -> MarketplaceEntry | None:
        """Return the entry of the plugin ``name``, if offered."""
        return next((entry for entry in self.plugins if entry.name == name), None)


def check_git_url(url: str, *, allow_local: bool) -> str:
    """Return the protocol of the git URL ``url`` if it is one ATROX fetches from.

    Every git source goes through this one check: the user's, a marketplace's
    and an update's. Allowed: ``https://``, ``ssh://`` and ``user@host:path``;
    ``file://`` only with ``allow_local`` (the user typed it). Refused: any other
    scheme (``http://``, ``git://``), remote helpers (``<helper>::<address>``,
    ``ext::``, ``fd::``, ``hg::``), a leading ``-``, whitespace and control
    characters.

    Raises:
        PluginError: The URL is refused; the message says why.
    """
    text = url.strip()
    if not text or text.startswith("-"):
        raise PluginError(f"`{url}` is not a git URL")
    if any(char.isspace() or not char.isprintable() for char in text):
        raise PluginError("a git URL may not hold spaces or control characters")
    if "::" in text:
        raise PluginError("git remote helpers (`<helper>::<address>`) are refused")
    lowered = text.lower()
    if lowered.startswith("https://"):
        return "https"
    if lowered.startswith("ssh://") or _SCP_LIKE.fullmatch(text):
        return "ssh"
    if lowered.startswith("file://"):
        if allow_local:
            return "file"
        raise PluginError("a `file://` git URL is accepted only when you type it yourself")
    raise PluginError(f"`{url}`: only https://, ssh:// and user@host:path git URLs are fetched")


def is_marketplace_name(name: str) -> bool:
    """Return whether ``name`` can name a marketplace (and is not one ATROX reserves)."""
    return (
        _MARKETPLACE_NAME.fullmatch(name) is not None
        and ".." not in name
        and not name.lower().startswith("atrox")
        and name.lower() not in ("builtin", "inline", "local")
        and not is_device_name(name)
    )


def read_marketplace(root: Path) -> Marketplace:
    """Read the catalogue of the marketplace at ``root``.

    Raises:
        PluginError: There is no catalogue, it cannot be read, or it has no
            usable name.
    """
    documents: list[tuple[str, Mapping[str, Any]]] = []
    for parts in MARKETPLACE_FILES:
        path = root.joinpath(*parts)
        if path.is_file():
            documents.append(("/".join(parts), _read(path, "/".join(parts))))
    if not documents:
        raise PluginError(
            "not a marketplace: no .claude-plugin/marketplace.json or "
            ".agents/plugins/marketplace.json"
        )
    first_file, first = documents[0]
    name = first.get("name")
    if not isinstance(name, str) or not is_marketplace_name(name):
        raise PluginError(f"{first_file}: `name` is missing or not a usable marketplace name")
    entries: dict[str, MarketplaceEntry] = {}
    problems: list[str] = []
    for where, document in documents:
        for entry in _entries(root, where, document, problems):
            if entry.name in entries:
                problems.append(f"{where}: {entry.name}: listed already; the first is used")
                continue
            entries[entry.name] = entry
    owner = first.get("owner")
    interface = first.get("interface")
    description = first.get("description")
    metadata = first.get("metadata")
    if not isinstance(description, str) and isinstance(metadata, Mapping):
        description = metadata.get("description")
    if not isinstance(description, str) and isinstance(interface, Mapping):
        description = interface.get("displayName")
    return Marketplace(
        name=name,
        root=root,
        plugins=tuple(entries[key] for key in sorted(entries)),
        problems=tuple(problems),
        owner=str(owner.get("name", "")) if isinstance(owner, Mapping) else "",
        description=description if isinstance(description, str) else "",
    )


# --- internals ----------------------------------------------------------------------


def _read(path: Path, where: str) -> Mapping[str, Any]:
    try:
        text = read_config_text(path)
        data: object = json.loads(text or "")
    except RecursionError:
        raise PluginError(f"{where}: the JSON is nested too deeply") from None
    except json.JSONDecodeError as exc:
        raise PluginError(f"{where}: not valid JSON: {exc}") from exc
    except ValueError as exc:
        raise PluginError(f"{where}: {exc}") from exc
    if not isinstance(data, dict):
        raise PluginError(f"{where}: not a JSON object")
    return {str(key): value for key, value in data.items()}


def _entries(
    root: Path, where: str, document: Mapping[str, Any], problems: list[str]
) -> list[MarketplaceEntry]:
    plugins = document.get("plugins")
    if not isinstance(plugins, list):
        problems.append(f"{where}: `plugins` must be a list")
        return []
    metadata = document.get("metadata")
    plugin_root = metadata.get("pluginRoot") if isinstance(metadata, Mapping) else None
    found: list[MarketplaceEntry] = []
    for index, raw in enumerate(plugins):
        if not isinstance(raw, Mapping):
            problems.append(f"{where}: plugins[{index}] is not an object")
            continue
        name = raw.get("name")
        if not isinstance(name, str) or not is_plugin_name(name):
            problems.append(f"{where}: plugins[{index}]: not a usable plugin name")
            continue
        policy = raw.get("policy")
        if isinstance(policy, Mapping) and policy.get("installation") == "NOT_AVAILABLE":
            continue
        try:
            source = _source(root, raw.get("source"), plugin_root)
        except PluginError as exc:
            problems.append(f"{where}: {name}: {exc}")
            continue
        found.append(
            MarketplaceEntry(
                name=name,
                source=source,
                description=_text(raw.get("description")),
                version=_text(raw.get("version")),
                category=_text(raw.get("category")),
            )
        )
    return found


def _source(root: Path, value: object, plugin_root: object) -> PluginSource:
    if isinstance(value, str):
        return _local(root, value, plugin_root)
    if not isinstance(value, Mapping):
        raise PluginError("`source` must be a path or an object")
    kind = value.get("source")
    ref, sha = _ref(value)
    if kind == "local":
        path = value.get("path")
        if not isinstance(path, str):
            raise PluginError("a local source needs a `path`")
        return _local(root, path, None)
    if kind == "github":
        repo = value.get("repo")
        if not isinstance(repo, str) or _GITHUB_REPO.fullmatch(repo) is None:
            raise PluginError("a github source needs `repo` as `owner/name`")
        return GitSource(f"https://github.com/{repo}.git", ref, sha)
    if kind in ("url", "git", "git-subdir"):
        url = value.get("url")
        if not isinstance(url, str) or not url.strip():
            raise PluginError(f"a {kind} source needs a `url`")
        subdir = value.get("path", "") if kind == "git-subdir" else ""
        if not isinstance(subdir, str):
            raise PluginError("`path` must be a string")
        check_git_url(url, allow_local=False)
        return GitSource(url.strip(), ref, sha, _relative(subdir))
    raise PluginError(f"`{kind}` sources are not supported")


def _local(root: Path, value: str, plugin_root: object) -> LocalSource:
    text = value.strip()
    if isinstance(plugin_root, str) and not text.startswith(("./", "../")):
        text = f"{plugin_root.rstrip('/')}/{text}"
    path = component_path(root, text)
    return LocalSource(path.relative_to(root).as_posix())


def _relative(value: str) -> str:
    parts = [part for part in re.split(r"[\\/]+", value.strip()) if part not in ("", ".")]
    if ".." in parts or value.strip().startswith(("/", "\\")):
        raise PluginError(f"`{value}` is not a path inside the repository")
    return "/".join(parts)


def _ref(value: Mapping[str, Any]) -> tuple[str | None, str | None]:
    ref, sha = value.get("ref"), value.get("sha")
    if ref is not None and (not isinstance(ref, str) or not ref or ref.startswith("-")):
        raise PluginError("`ref` must be a branch or tag name")
    if sha is not None and (not isinstance(sha, str) or _SHA.fullmatch(sha) is None):
        raise PluginError("`sha` must be a full 40-character commit id")
    return ref, sha


def _text(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""
