"""Import MCP server definitions from other tools' configuration files.

Each ``from_*`` function is pure: it takes the text of one configuration file and
returns the servers in ATROX's own ``mcpServers`` shape (see ``config.py``),
ready to be merged into ``~/.atrox/mcp.json``. None of them raises, whatever the
text: a file that cannot be parsed comes back as a skipped entry. Secrets are
never copied out of the environment: references are rewritten to ``${VAR}`` and
stay references.

=============  ==========================================  =========================
Source         File                                        Notes
=============  ==========================================  =========================
``claude``     ``~/.claude.json``, ``<project>/.mcp.json``  user scope, plus the
                                                           project's local scope
``codex``      ``~/.codex/config.toml``                    ``[mcp_servers.<name>]``
``cursor``     ``~/.cursor/mcp.json``                      ``${env:VAR}`` rewritten
``goose``      ``~/.config/goose/config.yaml``             ``extensions:`` of type
                                                           ``stdio`` / ``streamable_http``
``lmstudio``   ``~/.lmstudio/mcp.json``                    Cursor's notation
=============  ==========================================  =========================

:func:`import_servers` is the one function that touches the disk: it reads the
default files of a source under a given home directory (tests pass a temporary
one) and combines the results. The ``atrox mcp import`` command will be a thin
wrapper around it.
"""

import json
import re
import tomllib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Literal, get_args

import yaml

from atrox.extensions.mcp.config import (
    PROJECT_MCP_FILE_NAME,
    parse_mcp_servers,
    read_config_text,
    server_to_json,
)

__all__ = [
    "IMPORT_SOURCES",
    "ImportResult",
    "ImportSource",
    "SkippedServer",
    "default_import_paths",
    "from_claude",
    "from_codex",
    "from_cursor",
    "from_goose",
    "from_lmstudio",
    "import_servers",
]

ImportSource = Literal["claude", "codex", "cursor", "goose", "lmstudio"]
IMPORT_SOURCES: Final[tuple[ImportSource, ...]] = get_args(ImportSource)
"""The names accepted by ``atrox mcp import --from``."""

_CURSOR_ENV: Final[re.Pattern[str]] = re.compile(r"\$\{env:([A-Za-z_][A-Za-z0-9_]*)\}")
_GOOSE_STDIO: Final[str] = "stdio"
_GOOSE_HTTP: Final[str] = "streamable_http"


@dataclass(frozen=True, slots=True)
class SkippedServer:
    """A definition that was found but not imported.

    Attributes:
        name: The server's name in the source file (empty for a whole file).
        reason: Why it was skipped, in words fit to show the user.
    """

    name: str
    reason: str


@dataclass(frozen=True, slots=True)
class ImportResult:
    """What an importer found.

    Attributes:
        servers: ``mcpServers`` entries by server name, sorted by name. Every
            entry has been checked by the ATROX configuration parser.
        skipped: Definitions that could not be imported, in file order.
    """

    servers: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    skipped: tuple[SkippedServer, ...] = ()

    def to_json(self) -> str:
        """Return the servers as the text of an ``mcp.json`` file."""
        return json.dumps({"mcpServers": self.servers}, indent=2, ensure_ascii=False) + "\n"


def from_claude(text: str, *, project_dir: Path | None = None) -> ImportResult:
    """Import from Claude Code's ``~/.claude.json`` or a project's ``.mcp.json``.

    Args:
        text: The file's content.
        project_dir: If given, servers Claude Code stores for that project
            (``projects.<path>.mcpServers``, its "local" scope) are included and
            win over user-scope servers of the same name.
    """

    def convert() -> ImportResult:
        data = _load_json(text)
        if isinstance(data, ImportResult):
            return data
        entries: dict[str, Any] = dict(_mapping(data.get("mcpServers")))
        if project_dir is not None:
            wanted = _path_key(str(project_dir))
            for path, project in _mapping(data.get("projects")).items():
                if _path_key(str(path)) == wanted:
                    entries.update(_mapping(_mapping(project).get("mcpServers")))
        return _finish(entries, lambda name, entry: entry)

    return _contained(convert)


def from_cursor(text: str) -> ImportResult:
    """Import from Cursor's ``mcp.json`` (``${env:VAR}`` becomes ``${VAR}``)."""

    def convert() -> ImportResult:
        data = _load_json(text)
        if isinstance(data, ImportResult):
            return data
        return _finish(_mapping(data.get("mcpServers")), lambda name, entry: _rewrite(entry))

    return _contained(convert)


def from_lmstudio(text: str) -> ImportResult:
    """Import from LM Studio's ``mcp.json``, which follows Cursor's notation."""
    return from_cursor(text)


def from_codex(text: str) -> ImportResult:
    """Import from Codex's ``config.toml`` (the ``[mcp_servers.<name>]`` tables)."""

    def convert() -> ImportResult:
        try:
            data = tomllib.loads(text)
        except tomllib.TOMLDecodeError as exc:
            return ImportResult(skipped=(SkippedServer("", f"not valid TOML: {exc}"),))
        return _finish(_mapping(data.get("mcp_servers")), _codex_entry)

    return _contained(convert)


def from_goose(text: str) -> ImportResult:
    """Import from Goose's ``config.yaml`` (the ``extensions:`` section).

    Built-in and platform extensions are Goose's own and are skipped.
    """

    def convert() -> ImportResult:
        try:
            data = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            return ImportResult(skipped=(SkippedServer("", f"cannot read the YAML: {exc}"),))
        return _finish(_mapping(_mapping(data).get("extensions")), _goose_entry)

    return _contained(convert)


def default_import_paths(
    source: ImportSource, *, home: Path, project_dir: Path | None = None
) -> tuple[Path, ...]:
    """Return the files :func:`import_servers` reads for ``source``, in order.

    Args:
        source: The tool to import from.
        home: The user's home directory.
        project_dir: The current project, for sources with project files.
    """
    paths: list[Path]
    if source == "claude":
        paths = [home / ".claude.json"]
        if project_dir is not None:
            paths.append(project_dir / PROJECT_MCP_FILE_NAME)
    elif source == "codex":
        paths = [home / ".codex" / "config.toml"]
    elif source == "cursor":
        paths = [home / ".cursor" / "mcp.json"]
        if project_dir is not None:
            paths.append(project_dir / ".cursor" / "mcp.json")
    elif source == "goose":
        paths = [
            home / ".config" / "goose" / "config.yaml",
            home / "AppData" / "Roaming" / "Block" / "goose" / "config" / "config.yaml",
        ]
    else:
        paths = [home / ".lmstudio" / "mcp.json"]
    return tuple(paths)


def import_servers(
    source: ImportSource, *, home: Path, project_dir: Path | None = None
) -> ImportResult:
    """Read the default files of ``source`` and return every server found.

    Missing files are skipped; a later file wins for a server name defined twice.

    Args:
        source: The tool to import from.
        home: The user's home directory (tests pass a temporary directory).
        project_dir: The current project, for sources with project files.
    """
    servers: dict[str, Mapping[str, Any]] = {}
    skipped: list[SkippedServer] = []
    for path in default_import_paths(source, home=home, project_dir=project_dir):
        try:
            text = read_config_text(path)
        except ValueError as exc:
            skipped.append(SkippedServer("", f"{path.name}: {exc}"))
            continue
        if text is None:
            continue
        if source == "claude":
            result = from_claude(text, project_dir=project_dir)
        else:
            result = _PARSERS[source](text)
        servers.update(result.servers)
        skipped.extend(result.skipped)
    return ImportResult({name: servers[name] for name in sorted(servers)}, tuple(skipped))


_PARSERS: Final[Mapping[str, Callable[[str], ImportResult]]] = {
    "codex": from_codex,
    "cursor": from_cursor,
    "goose": from_goose,
    "lmstudio": from_lmstudio,
}


# --- internals ----------------------------------------------------------------------


def _contained(convert: Callable[[], ImportResult]) -> ImportResult:
    """Run an importer so that no input, however malformed, makes it raise.

    The files belong to other programs and may be damaged or hostile. Parsers
    report most damage themselves; what is left is nesting deep enough to exhaust
    the interpreter's stack, in the parser or in the conversion after it.
    """
    try:
        return convert()
    except RecursionError:
        return ImportResult(skipped=(SkippedServer("", "the file is nested too deeply"),))


class _Skip(Exception):  # noqa: N818 - control flow, not an error
    """Internal: this definition is not imported; the message says why."""


def _load_json(text: str) -> Mapping[str, Any] | ImportResult:
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        return ImportResult(skipped=(SkippedServer("", f"not valid JSON: {exc}"),))
    if not isinstance(data, Mapping):
        return ImportResult(skipped=(SkippedServer("", "the file is not a JSON object"),))
    return data


def _mapping(value: object) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _path_key(path: str) -> str:
    """Normalise a project path for comparison (separators, trailing slash, drive case)."""
    return path.replace("\\", "/").rstrip("/").casefold()


def _finish(
    entries: Mapping[str, Any], convert: Callable[[str, Mapping[str, Any]], Mapping[str, Any]]
) -> ImportResult:
    """Convert each source entry, then keep those the ATROX parser accepts."""
    servers: dict[str, Mapping[str, Any]] = {}
    skipped: list[SkippedServer] = []
    for raw_name, raw_entry in entries.items():
        name = str(raw_name)
        if not isinstance(raw_entry, Mapping):
            skipped.append(SkippedServer(name, "the definition is not an object"))
            continue
        try:
            entry = convert(name, raw_entry)
        except _Skip as exc:
            skipped.append(SkippedServer(name, str(exc)))
            continue
        parsed = parse_mcp_servers({"mcpServers": {name: entry}})
        if parsed.problems:
            skipped.append(SkippedServer(name, parsed.problems[0].reason))
            continue
        # Round-tripping through the parser drops keys ATROX does not use.
        servers[name] = server_to_json(parsed.servers[name])
    return ImportResult({name: servers[name] for name in sorted(servers)}, tuple(skipped))


def _rewrite(value: Any) -> Any:
    """Rewrite Cursor's ``${env:VAR}`` to ``${VAR}`` in every string of ``value``."""
    if isinstance(value, str):
        return _CURSOR_ENV.sub(r"${\1}", value)
    if isinstance(value, Mapping):
        return {key: _rewrite(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_rewrite(item) for item in value]
    return value


def _reference(variable: object) -> str:
    return f"${{{variable}}}"


def _codex_entry(name: str, table: Mapping[str, Any]) -> Mapping[str, Any]:
    del name
    entry: dict[str, Any] = {}
    if "url" in table:
        headers: dict[str, Any] = dict(_mapping(table.get("http_headers")))
        for header, variable in _mapping(table.get("env_http_headers")).items():
            headers[header] = _reference(variable)
        if table.get("bearer_token_env_var"):
            headers["Authorization"] = f"Bearer {_reference(table['bearer_token_env_var'])}"
        entry = {"type": "http", "url": table["url"], "headers": headers}
        oauth = _mapping(table.get("oauth"))
        scopes = table.get("scopes")
        settings = {
            "clientId": oauth.get("client_id"),
            "scope": " ".join(map(str, scopes)) if isinstance(scopes, list) and scopes else None,
        }
        if any(settings.values()):
            entry["oauth"] = {key: value for key, value in settings.items() if value}
    else:
        env: dict[str, Any] = dict(_mapping(table.get("env")))
        forwarded = table.get("env_vars")
        for item in forwarded if isinstance(forwarded, list) else []:
            variable = item.get("name") if isinstance(item, Mapping) else item
            if isinstance(variable, str) and variable not in env:
                env[variable] = _reference(variable)
        entry = {
            "command": table.get("command"),
            "args": table.get("args"),
            "env": env,
            "cwd": table.get("cwd"),
        }
    if table.get("enabled") is False:
        entry["disabled"] = True
    entry["startupTimeoutSec"] = table.get("startup_timeout_sec")
    entry["toolTimeoutSec"] = table.get("tool_timeout_sec")
    return entry


def _goose_entry(name: str, extension: Mapping[str, Any]) -> Mapping[str, Any]:
    del name
    kind = extension.get("type")
    env: dict[str, Any] = dict(_mapping(extension.get("envs")))
    keys = extension.get("env_keys")
    for variable in keys if isinstance(keys, list) else []:
        # Goose keeps these values in the system keyring; here they become
        # references the user has to provide through the environment.
        if isinstance(variable, str) and variable not in env:
            env[variable] = _reference(variable)
    entry: dict[str, Any]
    if kind == _GOOSE_STDIO:
        entry = {
            "command": extension.get("cmd"),
            "args": extension.get("args"),
            "env": env,
            "cwd": extension.get("cwd"),
        }
    elif kind == _GOOSE_HTTP:
        entry = {"type": "http", "url": extension.get("uri"), "headers": extension.get("headers")}
        scopes = extension.get("scopes")
        settings = {
            "clientId": extension.get("client_id"),
            "scope": " ".join(map(str, scopes)) if isinstance(scopes, list) and scopes else None,
        }
        if any(settings.values()):
            entry["oauth"] = {key: value for key, value in settings.items() if value}
    elif kind == "sse":
        entry = {"type": "sse", "url": extension.get("uri")}
    else:
        raise _Skip(f"`{kind}` extensions are part of Goose itself, not MCP servers to import")
    if extension.get("enabled") is False:
        entry["disabled"] = True
    timeout = extension.get("timeout")
    if isinstance(timeout, int | float) and not isinstance(timeout, bool) and timeout > 0:
        entry["toolTimeoutSec"] = timeout
    return entry
