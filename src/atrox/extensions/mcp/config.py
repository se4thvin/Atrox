"""MCP server configuration: the Claude-compatible ``mcpServers`` format.

A configuration file is a JSON object with one key, ``mcpServers``, that maps a
server name to its definition::

    {
      "mcpServers": {
        "files":  {"command": "uvx", "args": ["mcp-server-files", "${HOME}"],
                   "env": {"LOG": "${LOG_LEVEL:-warn}"}, "cwd": "/tmp"},
        "issues": {"type": "http", "url": "https://mcp.example.com/mcp",
                   "headers": {"Authorization": "Bearer ${ISSUES_TOKEN}"},
                   "alwaysLoad": true},
        "old":    {"command": "old-server", "disabled": true}
      }
    }

* A definition with ``command`` is a **stdio** server (``args``, ``env``, ``cwd``).
* A definition with ``type: "http"`` (also spelled ``streamable-http`` /
  ``streamableHttp``) or just a ``url`` is a **Streamable HTTP** server
  (``headers``, optional ``oauth`` object). The retired HTTP+SSE transport
  (``type: "sse"``) is not supported and is reported as a problem.
* ``alwaysLoad`` keeps the server's tools in the prompt when tool search would
  otherwise defer them; ``disabled`` (or ``enabled: false``) keeps the definition
  but does not start it.
* ``startupTimeoutSec`` / ``toolTimeoutSec`` override the default time limits.
* ``${VAR}`` and ``${VAR:-default}`` are expanded from the environment in
  ``command``, ``args``, ``env`` values, ``cwd``, ``url`` and ``headers`` values. A
  variable that is unset and has no default makes that one server a problem; the
  others still load.

Sources, later ones winning per server name: ``<home>/mcp.json`` (the user's own),
then ``<project>/.mcp.json`` (shared with Claude Code), then
``<project>/.atrox/mcp.json``. Project files can start arbitrary commands, so
their servers are only *returned as pending* until the user has trusted the
project (the same idea as ``IgnoredSetting`` in ``atrox.core.config``): an
untrusted project can neither add a server nor replace one of the user's.

Nothing here raises for bad input: a file that cannot be read or a definition that
is not valid ends up in ``problems``, worded for the user.
"""

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Literal

from atrox.core.config import CONFIG_DIR_NAME

__all__ = [
    "MCP_FILE_NAME",
    "PROJECT_MCP_FILE_NAME",
    "HttpServerConfig",
    "LoadedMcpConfig",
    "McpConfigProblem",
    "McpServerConfig",
    "OAuthSettings",
    "ParsedServers",
    "PendingServer",
    "StdioServerConfig",
    "expand_variables",
    "load_mcp_config",
    "parse_mcp_servers",
    "server_to_json",
]

MCP_FILE_NAME: Final[str] = "mcp.json"
"""File name inside an ATROX config directory (``~/.atrox``, ``<project>/.atrox``)."""
PROJECT_MCP_FILE_NAME: Final[str] = ".mcp.json"
"""Project-root file shared with Claude Code."""

_SERVERS_KEY: Final[str] = "mcpServers"
_HTTP_TYPES: Final[frozenset[str]] = frozenset({"http", "streamable-http", "streamablehttp"})
_MAX_TIMEOUT_S: Final[float] = 86_400.0
_VARIABLE: Final[re.Pattern[str]] = re.compile(
    r"\$\{(?P<name>[A-Za-z_][A-Za-z0-9_]*)(?::-(?P<default>[^}]*))?\}"
)
_PENDING_REASON: Final[str] = (
    "defined by the project; it is not started until you trust this project"
)
_STDIO_KEYS: Final[frozenset[str]] = frozenset({"command", "args", "env", "cwd"})
_HTTP_KEYS: Final[frozenset[str]] = frozenset({"url", "headers", "oauth"})


@dataclass(frozen=True, slots=True, kw_only=True)
class OAuthSettings:
    """Optional OAuth details of an HTTP server.

    Attributes:
        client_id: A pre-registered client id. Without it the client registers
            itself dynamically.
        scope: Space-separated scopes to request.
    """

    client_id: str | None = None
    scope: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class StdioServerConfig:
    """A server started as a child process and spoken to over stdin/stdout.

    Attributes:
        name: The server's name (the key in ``mcpServers``).
        command: Executable to run.
        args: Its arguments.
        env: Extra environment variables. The child otherwise gets only a small
            safe set (``PATH``, home directory, ...), not the whole environment.
        cwd: Working directory; ``None`` means the directory ATROX runs in.
        always_load: Keep this server's tools in the prompt (never deferred).
        disabled: Defined but not started.
        startup_timeout_s: Time limit for connecting, or ``None`` for the default.
        tool_timeout_s: Time limit for one tool call, or ``None`` for the default.
        source: The file the definition came from (empty if built in code).
    """

    name: str
    command: str
    args: tuple[str, ...] = ()
    env: Mapping[str, str] = field(default_factory=dict)
    cwd: str | None = None
    always_load: bool = False
    disabled: bool = False
    startup_timeout_s: float | None = None
    tool_timeout_s: float | None = None
    source: str = ""

    @property
    def transport(self) -> Literal["stdio"]:
        """The transport kind, ``"stdio"``."""
        return "stdio"


@dataclass(frozen=True, slots=True, kw_only=True)
class HttpServerConfig:
    """A server reached over Streamable HTTP.

    Attributes:
        name: The server's name (the key in ``mcpServers``).
        url: The MCP endpoint.
        headers: Extra HTTP headers sent with every request.
        oauth: OAuth details, if given.
        always_load: Keep this server's tools in the prompt (never deferred).
        disabled: Defined but not started.
        startup_timeout_s: Time limit for connecting, or ``None`` for the default.
        tool_timeout_s: Time limit for one tool call, or ``None`` for the default.
        source: The file the definition came from (empty if built in code).
    """

    name: str
    url: str
    headers: Mapping[str, str] = field(default_factory=dict)
    oauth: OAuthSettings | None = None
    always_load: bool = False
    disabled: bool = False
    startup_timeout_s: float | None = None
    tool_timeout_s: float | None = None
    source: str = ""

    @property
    def transport(self) -> Literal["http"]:
        """The transport kind, ``"http"``."""
        return "http"


McpServerConfig = StdioServerConfig | HttpServerConfig
"""Either kind of server definition; tell them apart with ``transport``."""


@dataclass(frozen=True, slots=True)
class McpConfigProblem:
    """A definition (or a whole file) that could not be used.

    Attributes:
        server: The server's name; empty when the file itself is the problem.
        source: The file it came from.
        reason: What is wrong, in words fit to show the user.
    """

    server: str
    source: str
    reason: str


@dataclass(frozen=True, slots=True)
class PendingServer:
    """A project-defined server that is waiting for the project to be trusted.

    Attributes:
        config: The definition, with ``${VAR}`` references left unexpanded so that
            showing it to the user cannot reveal a secret from the environment.
        reason: Why it was not started, in words fit to show the user.
    """

    config: McpServerConfig
    reason: str = _PENDING_REASON


@dataclass(frozen=True, slots=True)
class ParsedServers:
    """The result of :func:`parse_mcp_servers`: definitions by name, and the rejects."""

    servers: Mapping[str, McpServerConfig]
    problems: tuple[McpConfigProblem, ...] = ()


@dataclass(frozen=True, slots=True)
class LoadedMcpConfig:
    """The result of :func:`load_mcp_config`.

    Attributes:
        servers: The definitions to use (including disabled ones), sorted by name.
        pending_trust: Project definitions held back until the project is trusted,
            sorted by name.
        problems: Files and definitions that could not be used.
    """

    servers: tuple[McpServerConfig, ...] = ()
    pending_trust: tuple[PendingServer, ...] = ()
    problems: tuple[McpConfigProblem, ...] = ()


class _Invalid(Exception):  # noqa: N818 - control flow, not an error
    """Internal: one definition is not usable; the message says why."""


def expand_variables(text: str, env: Mapping[str, str]) -> str:
    """Expand ``${VAR}`` and ``${VAR:-default}`` in ``text`` from ``env``.

    A set variable wins over its default, even when it is empty. Text that merely
    looks similar (``$VAR``, ``${}``, ``${1}``) is left alone.

    Raises:
        KeyError: A referenced variable is not in ``env`` and has no default. The
            key is the variable's name.
    """

    def replace(match: re.Match[str]) -> str:
        name = match.group("name")
        if name in env:
            return env[name]
        default = match.group("default")
        if default is None:
            raise KeyError(name)
        return str(default)

    return _VARIABLE.sub(replace, text)


def parse_mcp_servers(
    data: object,
    *,
    source: str = "",
    env: Mapping[str, str] | None = None,
) -> ParsedServers:
    """Parse the content of a configuration file (the object holding ``mcpServers``).

    Args:
        data: The parsed JSON document.
        source: Where it came from; recorded in the definitions and the problems.
        env: Environment for ``${VAR}`` expansion. ``None`` leaves every reference
            unexpanded (used for definitions that are only shown, not started).

    Returns:
        The usable definitions by name, and one problem per unusable one.
    """
    if not isinstance(data, Mapping):
        return ParsedServers({}, (McpConfigProblem("", source, "the file is not a JSON object"),))
    entries = data.get(_SERVERS_KEY, {})
    if not isinstance(entries, Mapping):
        problem = McpConfigProblem("", source, f"`{_SERVERS_KEY}` must be an object")
        return ParsedServers({}, (problem,))
    servers: dict[str, McpServerConfig] = {}
    problems: list[McpConfigProblem] = []
    for raw_name, definition in entries.items():
        name = str(raw_name)
        try:
            servers[name] = _parse_server(name, definition, source, env)
        except _Invalid as exc:
            problems.append(McpConfigProblem(name, source, str(exc)))
    return ParsedServers(servers, tuple(problems))


def load_mcp_config(
    *,
    home: Path,
    project_dir: Path | None = None,
    env: Mapping[str, str],
    project_trusted: bool = False,
) -> LoadedMcpConfig:
    """Load the MCP servers of a session from the user and project files.

    Missing files are skipped. See the module docstring for the order and the
    trust rule.

    Args:
        home: The ATROX home directory (``paths.home`` of the configuration);
            ``<home>/mcp.json`` is the user file.
        project_dir: The project root, or ``None`` for no project files.
        env: Environment for ``${VAR}`` expansion (normally ``os.environ``).
        project_trusted: Whether the user has trusted this project.

    Returns:
        The definitions to use, the ones waiting for trust, and the problems.
    """
    user_file = home / MCP_FILE_NAME
    problems: list[McpConfigProblem] = []
    servers: dict[str, McpServerConfig] = {}
    _load_file(user_file, env, servers, problems)

    pending: dict[str, PendingServer] = {}
    if project_dir is not None:
        for path in (
            project_dir / PROJECT_MCP_FILE_NAME,
            project_dir / CONFIG_DIR_NAME / MCP_FILE_NAME,
        ):
            # Started in the home directory, the project file *is* the user file.
            if _same_file(path, user_file):
                continue
            if project_trusted:
                _load_file(path, env, servers, problems)
                continue
            held: dict[str, McpServerConfig] = {}
            _load_file(path, None, held, problems)
            pending.update({name: PendingServer(config) for name, config in held.items()})

    return LoadedMcpConfig(
        servers=tuple(servers[name] for name in sorted(servers)),
        pending_trust=tuple(pending[name] for name in sorted(pending)),
        problems=tuple(problems),
    )


def server_to_json(config: McpServerConfig) -> dict[str, Any]:
    """Return the ``mcpServers`` entry that describes ``config`` (without its name)."""
    entry: dict[str, Any]
    if isinstance(config, StdioServerConfig):
        entry = {"command": config.command}
        if config.args:
            entry["args"] = list(config.args)
        if config.env:
            entry["env"] = dict(config.env)
        if config.cwd is not None:
            entry["cwd"] = config.cwd
    else:
        entry = {"type": "http", "url": config.url}
        if config.headers:
            entry["headers"] = dict(config.headers)
        if config.oauth is not None:
            oauth = {"clientId": config.oauth.client_id, "scope": config.oauth.scope}
            entry["oauth"] = {key: value for key, value in oauth.items() if value is not None}
    if config.always_load:
        entry["alwaysLoad"] = True
    if config.disabled:
        entry["disabled"] = True
    if config.startup_timeout_s is not None:
        entry["startupTimeoutSec"] = config.startup_timeout_s
    if config.tool_timeout_s is not None:
        entry["toolTimeoutSec"] = config.tool_timeout_s
    return entry


# --- internals ----------------------------------------------------------------------


def _load_file(
    path: Path,
    env: Mapping[str, str] | None,
    servers: dict[str, McpServerConfig],
    problems: list[McpConfigProblem],
) -> None:
    """Parse ``path`` into ``servers`` (replacing same-named entries) and ``problems``."""
    try:
        text = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return
    except (OSError, UnicodeDecodeError) as exc:
        problems.append(McpConfigProblem("", str(path), f"cannot read the file: {exc}"))
        return
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        problems.append(McpConfigProblem("", str(path), f"not valid JSON: {exc}"))
        return
    parsed = parse_mcp_servers(data, source=str(path), env=env)
    servers.update(parsed.servers)
    problems.extend(parsed.problems)


def _same_file(first: Path, second: Path) -> bool:
    try:
        return first.resolve() == second.resolve()
    except OSError:
        return False


def _parse_server(
    name: str, definition: object, source: str, env: Mapping[str, str] | None
) -> McpServerConfig:
    if not name.strip():
        raise _Invalid("the server name is empty")
    if not isinstance(definition, Mapping):
        raise _Invalid("the definition must be an object")
    kind = definition.get("type")
    if kind is not None and not isinstance(kind, str):
        raise _Invalid("`type` must be a string")
    transport = (kind or "").lower()
    if transport == "sse":
        raise _Invalid(
            "the HTTP+SSE transport is retired and not supported; "
            'use the server\'s Streamable HTTP endpoint (`"type": "http"`)'
        )
    disabled = _flag(definition, "disabled") or not _flag(definition, "enabled", default=True)
    common: dict[str, Any] = {
        "name": name,
        "always_load": _flag(definition, "alwaysLoad"),
        "disabled": disabled,
        "startup_timeout_s": _timeout(definition, "startupTimeoutSec"),
        "tool_timeout_s": _timeout(definition, "toolTimeoutSec"),
        "source": source,
    }
    expand = _Expander(env)
    untyped_http = not transport and "url" in definition and "command" not in definition
    if transport in _HTTP_TYPES or untyped_http:
        _reject_keys(definition, _STDIO_KEYS, "an HTTP server")
        url = expand(_string(definition, "url", required=True), "url")
        if not url.lower().startswith(("http://", "https://")):
            raise _Invalid("`url` must start with http:// or https://")
        return HttpServerConfig(
            url=url,
            headers=_string_map(definition, "headers", expand),
            oauth=_oauth(definition),
            **common,
        )
    if transport in ("", "stdio"):
        _reject_keys(definition, _HTTP_KEYS, "a stdio server")
        command = expand(_string(definition, "command", required=True), "command")
        if not command.strip():
            raise _Invalid("`command` is empty")
        cwd = _string(definition, "cwd", required=False)
        return StdioServerConfig(
            command=command,
            args=_string_list(definition, "args", expand),
            env=_string_map(definition, "env", expand),
            cwd=expand(cwd, "cwd") if cwd else None,
            **common,
        )
    raise _Invalid(f"unknown transport type `{kind}` (expected `stdio` or `http`)")


class _Expander:
    """Expands variables in one definition, or passes text through when ``env`` is None."""

    def __init__(self, env: Mapping[str, str] | None) -> None:
        self._env = env

    def __call__(self, text: str, where: str) -> str:
        if self._env is None:
            return text
        try:
            return expand_variables(text, self._env)
        except KeyError as exc:
            variable = str(exc.args[0])
            raise _Invalid(
                f"`{where}` uses ${{{variable}}}, but the environment variable {variable} "
                f"is not set (write ${{{variable}:-default}} to give it a default)"
            ) from None


def _reject_keys(definition: Mapping[Any, Any], keys: frozenset[str], kind: str) -> None:
    present = sorted(key for key in keys if key in definition)
    if present:
        names = ", ".join(f"`{key}`" for key in present)
        raise _Invalid(f"{names} cannot be used with {kind}")


def _string(definition: Mapping[Any, Any], key: str, *, required: bool) -> str:
    value = definition.get(key)
    if value is None:
        if required:
            raise _Invalid(f"`{key}` is missing")
        return ""
    if not isinstance(value, str):
        raise _Invalid(f"`{key}` must be a string")
    return value


def _flag(definition: Mapping[Any, Any], key: str, *, default: bool = False) -> bool:
    value = definition.get(key, default)
    if not isinstance(value, bool):
        raise _Invalid(f"`{key}` must be true or false")
    return value


def _timeout(definition: Mapping[Any, Any], key: str) -> float | None:
    value = definition.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise _Invalid(f"`{key}` must be a number of seconds")
    if not 0 < value <= _MAX_TIMEOUT_S:
        raise _Invalid(f"`{key}` must be greater than 0 and at most {_MAX_TIMEOUT_S:g}")
    return float(value)


def _string_list(definition: Mapping[Any, Any], key: str, expand: _Expander) -> tuple[str, ...]:
    value = definition.get(key)
    if value is None:
        return ()
    if not isinstance(value, list):
        raise _Invalid(f"`{key}` must be a list of strings")
    items: list[str] = []
    for index, item in enumerate(value):
        # Numbers are a common slip (`"args": ["--port", 8080]`); booleans are not.
        if isinstance(item, bool) or not isinstance(item, str | int | float):
            raise _Invalid(f"`{key}[{index}]` must be a string")
        items.append(expand(str(item), f"{key}[{index}]"))
    return tuple(items)


def _string_map(definition: Mapping[Any, Any], key: str, expand: _Expander) -> dict[str, str]:
    value = definition.get(key)
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise _Invalid(f"`{key}` must be an object of strings")
    result: dict[str, str] = {}
    for item_key, item in value.items():
        if isinstance(item, bool) or not isinstance(item, str | int | float):
            raise _Invalid(f"`{key}.{item_key}` must be a string")
        result[str(item_key)] = expand(str(item), f"{key}.{item_key}")
    return result


def _oauth(definition: Mapping[Any, Any]) -> OAuthSettings | None:
    value = definition.get("oauth")
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise _Invalid("`oauth` must be an object")
    client_id = _string(value, "clientId", required=False) or None
    scope = _string(value, "scope", required=False) or None
    return OAuthSettings(client_id=client_id, scope=scope)
