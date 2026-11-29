"""Finding and validating a plugin's manifest, in any of the three layouts.

Layouts, the first one found wins (``docs/DESIGN.md`` section 8)::

    plugin.json                  Agent Plugins 1.0 ("$schema" + "name"; vendor
                                 data under "extensions": {"<reverse-dns>": {...}})
    .claude-plugin/plugin.json   Claude Code (only "name" required)
    .codex-plugin/plugin.json    Codex's compatibility manifest
    (none)                       inferred from skills/, commands/, agents/,
                                 hooks/hooks.json, mcp.json, .mcp.json

Component paths in a manifest (``commands``, ``agents``, ``skills``, ``hooks``,
``mcpServers``) are relative to the plugin root. An absolute path, a path that
climbs out with ``..`` or one that resolves outside the root through a link is
refused (that component is a problem; the plugin still loads). The fields of the
Agent Plugins schema, the Claude Code manifest and the Codex manifest are
accepted; components ATROX does not have (LSP servers, output styles, themes,
monitors, channels, Codex apps ...) are reported and skipped. An unknown key is a
warning.

Names. A plugin name is 1-64 characters of lowercase letters, digits, ``.`` and
``-``, starting and ending with a letter or digit, without ``..`` or ``--`` (the
Agent Plugins pattern; Claude Code's kebab-case names pass). A name ATROX uses
itself (:data:`RESERVED_PLUGIN_NAMES`, anything starting with ``atrox``) is
refused, so a plugin cannot pose as part of the harness.
"""

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

from atrox.core import PluginError
from atrox.extensions.mcp.config import read_config_text
from atrox.extensions.plugins.model import (
    PluginLayout,
    PluginManifest,
    PluginProblem,
    UserConfigOption,
)

__all__ = [
    "AGENT_PLUGINS_SCHEMA",
    "INFERRED_MARKERS",
    "MANIFEST_FILES",
    "RESERVED_PLUGIN_NAMES",
    "WINDOWS_DEVICE_NAMES",
    "component_path",
    "detect_layout",
    "is_device_name",
    "is_plugin_name",
    "read_manifest",
]

AGENT_PLUGINS_SCHEMA: Final[str] = "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json"
"""The ``$schema`` of an Agent Plugins 1.0 manifest."""

MANIFEST_FILES: Final[tuple[tuple[PluginLayout, tuple[str, ...]], ...]] = (
    (PluginLayout.AGENT_PLUGINS, ("plugin.json",)),
    (PluginLayout.CLAUDE, (".claude-plugin", "plugin.json")),
    (PluginLayout.CODEX, (".codex-plugin", "plugin.json")),
)
"""Manifest locations in order of precedence."""

INFERRED_MARKERS: Final[tuple[str, ...]] = (
    "skills",
    "commands",
    "agents",
    "hooks/hooks.json",
    "mcp.json",
    ".mcp.json",
)
"""What makes a directory without a manifest a plugin."""

RESERVED_PLUGIN_NAMES: Final[frozenset[str]] = frozenset(
    {
        "atrox",
        "builtin",
        "core",
        "inline",
        "local",
        "mcp",
        "plugin",
        "plugins",
        "project",
        "user",
        "skill",
        "skills",
        "tool-search",
        "call-tool",
    }
)
"""Plugin names that stand for ATROX itself or for its other sources."""

WINDOWS_DEVICE_NAMES: Final[frozenset[str]] = frozenset(
    {"con", "prn", "aux", "nul", "conin$", "conout$"}
    | {f"com{n}" for n in range(10)}
    | {f"lpt{n}" for n in range(10)}
)
"""Names Windows treats as devices in any directory."""

_NAME: Final[re.Pattern[str]] = re.compile(r"[a-z0-9](?:[a-z0-9.-]{0,62}[a-z0-9])?")
_COMPONENT_KEYS: Final[frozenset[str]] = frozenset(
    {"commands", "agents", "skills", "hooks", "mcpServers"}
)
_METADATA_KEYS: Final[frozenset[str]] = frozenset(
    {
        "$schema",
        "name",
        "displayName",
        "version",
        "description",
        "author",
        "homepage",
        "repository",
        "license",
        "keywords",
        "metadata",
        "defaultEnabled",
        "engines",
        "interface",
        "category",
    }
)
_HANDLED_KEYS: Final[frozenset[str]] = frozenset({"userConfig", "network", "extensions"})
_UNSUPPORTED_KEYS: Final[frozenset[str]] = frozenset(
    {
        "lspServers",
        "outputStyles",
        "workflows",
        "channels",
        "experimental",
        "dependencies",
        "apps",
        "onboardingSkill",
    }
)
_CONFIG_TYPES: Final[frozenset[str]] = frozenset(
    {"string", "number", "boolean", "directory", "file"}
)
_CONFIG_KEY: Final[re.Pattern[str]] = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_OPENAI: Final[str] = "com.openai"


def is_plugin_name(name: str) -> bool:
    """Return whether ``name`` is a valid, unreserved plugin name.

    Windows device names (``con``, ``nul``, ``com1`` ..., also before a ``.``) are
    refused: the name becomes a directory below the ATROX home.
    """
    return (
        _NAME.fullmatch(name) is not None
        and ".." not in name
        and "--" not in name
        and name not in RESERVED_PLUGIN_NAMES
        and not name.startswith("atrox")
        and not is_device_name(name)
    )


def is_device_name(name: str) -> bool:
    """Return whether ``name`` is (or starts as) a Windows device name such as ``nul``."""
    return name.split(".", 1)[0].lower() in WINDOWS_DEVICE_NAMES


def detect_layout(root: Path) -> tuple[PluginLayout, Path | None]:
    """Return the layout of the plugin at ``root`` and its manifest file, if any.

    Raises:
        PluginError: ``root`` has neither a manifest nor any standard component.
    """
    for layout, parts in MANIFEST_FILES:
        path = root.joinpath(*parts)
        if path.is_file():
            return layout, path
    if any(root.joinpath(*marker.split("/")).exists() for marker in INFERRED_MARKERS):
        return PluginLayout.INFERRED, None
    raise PluginError(
        "not a plugin: no plugin.json, .claude-plugin/plugin.json or .codex-plugin/plugin.json, "
        "and none of skills/, commands/, agents/, hooks/hooks.json, mcp.json, .mcp.json"
    )


def read_manifest(
    root: Path, *, name: str | None = None
) -> tuple[PluginManifest, tuple[PluginProblem, ...]]:
    """Read and validate the manifest of the plugin at ``root``.

    Args:
        root: The plugin directory.
        name: The name to use when the plugin has no manifest (a marketplace
            entry's name); defaults to the directory's name.

    Returns:
        The manifest, and the problems found in it (skipped components,
        unknown keys, other manifests that were not used).

    Raises:
        PluginError: There is no plugin here, the manifest cannot be read or is
            not a JSON object, or the plugin's name is missing or not valid.
    """
    layout, path = detect_layout(root)
    problems: list[PluginProblem] = []
    if path is None:
        chosen = name if name is not None else root.name
        _check_name(chosen)
        return PluginManifest(name=chosen, layout=layout), ()
    relative = path.relative_to(root).as_posix()
    data = _read_json(path, relative)
    raw_name = data.get("name")
    if not isinstance(raw_name, str) or not raw_name:
        raise PluginError(f"{relative}: `name` is missing")
    _check_name(raw_name)
    plugin = raw_name
    for other_layout, parts in MANIFEST_FILES:
        if other_layout is not layout and root.joinpath(*parts).is_file():
            problems.append(
                PluginProblem(
                    plugin,
                    "/".join(parts),
                    f"also present; {relative} takes precedence and this one is not read",
                    skipped=False,
                )
            )
    if layout is PluginLayout.AGENT_PLUGINS and data.get("$schema") != AGENT_PLUGINS_SCHEMA:
        problems.append(
            PluginProblem(
                plugin,
                relative,
                f"`$schema` is not {AGENT_PLUGINS_SCHEMA}; read as Agent Plugins 1.0 anyway",
                skipped=False,
            )
        )
    for key in sorted(str(key) for key in data):
        if key in _UNSUPPORTED_KEYS:
            problems.append(
                PluginProblem(plugin, f"{relative}: {key}", "ATROX does not support this component")
            )
        elif key not in _METADATA_KEYS | _COMPONENT_KEYS | _HANDLED_KEYS:
            problems.append(
                PluginProblem(plugin, f"{relative}: {key}", "unknown key; ignored", skipped=False)
            )
    extensions = _extensions(data.get("extensions"), plugin, relative, problems)
    hooks_value = data.get("hooks")
    openai = extensions.get(_OPENAI)
    if hooks_value is None and isinstance(openai, Mapping):
        hooks_value = openai.get("hooks")
    if isinstance(openai, Mapping) and "apps" in openai:
        problems.append(
            PluginProblem(
                plugin, f"{relative}: extensions.{_OPENAI}.apps", "apps are not supported"
            )
        )
    manifest = PluginManifest(
        name=plugin,
        layout=layout,
        manifest=relative,
        version=_text(data.get("version")),
        description=_text(data.get("description")),
        author=_author(data.get("author")),
        homepage=_text(data.get("homepage")),
        repository=_repository(data.get("repository")),
        license=_text(data.get("license")),
        keywords=_strings(data.get("keywords")),
        commands=_paths_or_object(data.get("commands"), "commands", plugin, relative, problems),
        agents=_paths(data.get("agents"), "agents", plugin, relative, problems),
        skills=_paths(data.get("skills"), "skills", plugin, relative, problems),
        hooks=_paths_or_object(hooks_value, "hooks", plugin, relative, problems),
        mcp_servers=_paths_or_object(
            data.get("mcpServers"), "mcpServers", plugin, relative, problems
        ),
        user_config=_user_config(data.get("userConfig"), plugin, relative, problems),
        network_hosts=_network(data.get("network")),
        extensions=extensions,
    )
    return manifest, tuple(problems)


def component_path(root: Path, value: str) -> Path:
    """Return the location of the plugin-relative path ``value`` below ``root``.

    ``./x``, ``x`` and ``.`` are accepted.

    Raises:
        PluginError: ``value`` is absolute, climbs out of ``root``, or resolves
            (through a link) to a place outside it.
    """
    text = value.strip()
    if not text:
        raise PluginError("the path is empty")
    if text.startswith(("/", "\\")) or re.match(r"[A-Za-z]:", text) or "\0" in text:
        raise PluginError(f"`{value}` is not a path relative to the plugin")
    parts = [part for part in re.split(r"[\\/]+", text) if part not in ("", ".")]
    if ".." in parts:
        raise PluginError(f"`{value}` leads out of the plugin directory")
    path = root.joinpath(*parts)
    try:
        real_root = root.resolve()
        real = path.resolve()
    except (OSError, RuntimeError) as exc:
        raise PluginError(f"`{value}` cannot be resolved") from exc
    if not real.is_relative_to(real_root):
        raise PluginError(f"`{value}` leads out of the plugin directory")
    return path


# --- internals ----------------------------------------------------------------------


def _check_name(name: str) -> None:
    if not is_plugin_name(name):
        raise PluginError(
            f"`{name}` is not a usable plugin name (lowercase letters, digits, `.` and `-`, "
            "at most 64 characters, not a name ATROX reserves)"
        )


def _read_json(path: Path, relative: str) -> Mapping[str, Any]:
    try:
        text = read_config_text(path)
    except ValueError as exc:
        raise PluginError(f"{relative}: {exc}") from exc
    if text is None:
        raise PluginError(f"{relative}: missing")
    try:
        data: object = json.loads(text)
    except RecursionError:
        raise PluginError(f"{relative}: the JSON is nested too deeply") from None
    except json.JSONDecodeError as exc:
        raise PluginError(f"{relative}: not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise PluginError(f"{relative}: not a JSON object")
    return {str(key): value for key, value in data.items()}


def _text(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


def _strings(value: object) -> tuple[str, ...]:
    if not isinstance(value, list):
        return ()
    return tuple(item for item in value if isinstance(item, str))


def _author(value: object) -> str:
    if isinstance(value, Mapping):
        return _text(value.get("name"))
    return _text(value)


def _repository(value: object) -> str:
    if isinstance(value, Mapping):
        return _text(value.get("url"))
    return _text(value)


def _paths(
    value: object, key: str, plugin: str, relative: str, problems: list[PluginProblem]
) -> tuple[str, ...] | None:
    if value is None:
        return None
    if isinstance(value, str):
        return (value,)
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return tuple(value)
    problems.append(
        PluginProblem(plugin, f"{relative}: {key}", "must be a path or a list of paths")
    )
    return None


def _paths_or_object(
    value: object, key: str, plugin: str, relative: str, problems: list[PluginProblem]
) -> tuple[str, ...] | Mapping[str, Any] | None:
    if isinstance(value, Mapping):
        return {str(name): item for name, item in value.items()}
    return _paths(value, key, plugin, relative, problems)


def _extensions(
    value: object, plugin: str, relative: str, problems: list[PluginProblem]
) -> Mapping[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        problems.append(PluginProblem(plugin, f"{relative}: extensions", "must be an object"))
        return {}
    found: dict[str, Any] = {}
    for namespace, content in value.items():
        if not isinstance(content, Mapping) or "." not in str(namespace):
            problems.append(
                PluginProblem(
                    plugin,
                    f"{relative}: extensions.{namespace}",
                    "must be an object under a reverse-domain name",
                )
            )
            continue
        found[str(namespace)] = content
    return found


def _user_config(
    value: object, plugin: str, relative: str, problems: list[PluginProblem]
) -> tuple[UserConfigOption, ...]:
    if value is None:
        return ()
    if not isinstance(value, Mapping):
        problems.append(PluginProblem(plugin, f"{relative}: userConfig", "must be an object"))
        return ()
    options: list[UserConfigOption] = []
    for raw_key in sorted(value, key=str):
        key, spec = str(raw_key), value[raw_key]
        where = f"{relative}: userConfig.{key}"
        if _CONFIG_KEY.fullmatch(key) is None or not isinstance(spec, Mapping):
            problems.append(PluginProblem(plugin, where, "not a usable option; skipped"))
            continue
        kind = spec.get("type", "string")
        if kind not in _CONFIG_TYPES:
            problems.append(PluginProblem(plugin, where, f"unknown type `{kind}`; skipped"))
            continue
        default = spec.get("default")
        options.append(
            UserConfigOption(
                key=key,
                type=str(kind),
                title=_text(spec.get("title")),
                description=_text(spec.get("description")),
                sensitive=spec.get("sensitive") is True,
                required=spec.get("required") is True,
                default=None if default is None else _scalar(default),
            )
        )
    return tuple(options)


def _scalar(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _network(value: object) -> tuple[str, ...]:
    if isinstance(value, Mapping):
        return tuple(sorted(set(_strings(value.get("hosts")))))
    return ()
