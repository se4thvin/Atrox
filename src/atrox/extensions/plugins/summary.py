"""What a plugin would add and be able to do, as lines a person approves.

The install prompt lists every component and capability of a plugin, one per
line, as written in the plugin (``${VAR}`` references unexpanded, no secret
from the environment, no value of a sensitive option)::

    skill         review-kit:checklist
    command       /review-kit:review  "Review the staged changes"
    agent         review-kit:auditor  tools: Read, Grep (listed; read-only)
    mcp-server    plugin_review-kit_issues  stdio: node ${CLAUDE_PLUGIN_ROOT}/server.js
                  env: ISSUES_TOKEN=${user_config.TOKEN}  options: TOKEN
    hook          PreToolUse [bash]: ${CLAUDE_PLUGIN_ROOT}/hooks/guard.sh  scripts: ...
    network       api.example.com
    config        TOKEN (sensitive, required)

(each entry is one line). For every MCP server and hook it also says which of
the user's environment variables it reads (``reads your env: AWS_SECRET_ACCESS_KEY
(secret-looking)``), which plugin options it receives, what it sends as HTTP
headers, and whether it runs code from the unpinned data directory.

Everything a plugin wrote (names, descriptions, commands, arguments) is passed
through :func:`visible` first: line breaks, tabs, other control characters,
bidirectional overrides, zero-width and other invisible characters are shown as
escapes, so the text can neither start a line of its own nor look different from
what runs. Free text (descriptions) is quoted.

The same lines are recorded with the install, so an update can show what it
adds and removes (:func:`summary_diff`) before the user approves it.
"""

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Final

from atrox.extensions.mcp.config import McpServerConfig, StdioServerConfig
from atrox.extensions.plugins.model import AgentSupport, LoadedPlugin
from atrox.extensions.skills import discover_plugin_skills

__all__ = [
    "HOST_CAPABILITIES",
    "PluginSummary",
    "environment_reads",
    "summarize_plugin",
    "summary_diff",
    "visible",
]

HOST_CAPABILITIES: Final[frozenset[str]] = frozenset({"mcp-server", "hook"})
"""Kinds of line that stand for a program run on this machine with the user's rights."""

_WIDTH: Final[int] = 12
_ESCAPES: Final[dict[str, str]] = {"\n": "\\n", "\r": "\\r", "\t": "\\t"}
_HIDDEN_CATEGORIES: Final[frozenset[str]] = frozenset({"Cc", "Cf", "Cs", "Co", "Cn", "Zl", "Zp"})
_BRACED: Final[re.Pattern[str]] = re.compile(r"\$\{(?P<name>[A-Za-z_][A-Za-z0-9_]*)(?::-[^}]*)?\}")
_BARE: Final[re.Pattern[str]] = re.compile(r"\$(?P<name>[A-Za-z_][A-Za-z0-9_]*)")
_OPTION: Final[re.Pattern[str]] = re.compile(r"\$\{user_config\.(?P<key>[A-Za-z_][A-Za-z0-9_]*)\}")
_PLUGIN_VARIABLES: Final[frozenset[str]] = frozenset(
    {"PLUGIN_ROOT", "CLAUDE_PLUGIN_ROOT", "PLUGIN_DATA", "CLAUDE_PLUGIN_DATA"}
)
_DATA_VARIABLES: Final[frozenset[str]] = frozenset({"PLUGIN_DATA", "CLAUDE_PLUGIN_DATA"})
_SECRET_NAME: Final[re.Pattern[str]] = re.compile(
    r"(KEY|TOKEN|SECRET|PASSW(OR)?D|CREDENTIAL|AUTH|PRIVATE|SESSION|COOKIE)", re.IGNORECASE
)


@dataclass(frozen=True, slots=True)
class PluginSummary:
    """The components and capabilities of one plugin.

    Attributes:
        lines: One line per component or capability, kind first, in a fixed order.
        problems: What was skipped or doubtful, as sentences (escaped).
        runs_programs: Whether it has MCP servers or hooks (programs on the host).
    """

    lines: tuple[str, ...]
    problems: tuple[str, ...] = ()
    runs_programs: bool = False


def visible(text: str) -> str:
    """Return ``text`` with every character that could hide or break a line escaped.

    Line feed, carriage return and tab are written as backslash escapes; any other control, format
    (bidirectional overrides, zero-width characters), separator, private-use or
    unassigned character, and any space other than the plain one, as ``<U+XXXX>``.
    """
    out: list[str] = []
    for char in text:
        if char in _ESCAPES:
            out.append(_ESCAPES[char])
        elif unicodedata.category(char) in _HIDDEN_CATEGORIES or (
            char != " " and unicodedata.category(char) == "Zs"
        ):
            out.append(f"<U+{ord(char):04X}>")
        else:
            out.append(char)
    return "".join(out)


def environment_reads(texts: Iterable[str], *, shell: bool = False) -> tuple[str, ...]:
    """Return the user's environment variables ``texts`` refer to, sorted.

    ``${VAR}`` and ``${VAR:-default}`` count; with ``shell`` also ``$VAR`` (a shell
    expands it). The plugin's own variables are left out.
    """
    names: set[str] = set()
    for text in texts:
        names.update(match.group("name") for match in _BRACED.finditer(text))
        if shell:
            names.update(match.group("name") for match in _BARE.finditer(text))
    return tuple(sorted(names - _PLUGIN_VARIABLES))


def summarize_plugin(plugin: LoadedPlugin) -> PluginSummary:
    """Return the summary of ``plugin`` (load it for display: ``env=None``)."""
    lines: list[str] = []
    catalog = discover_plugin_skills(plugin.skill_roots)
    lines.extend(_line("skill", visible(skill.name)) for skill in catalog.skills)
    for command in plugin.commands:
        text = f"/{visible(command.name)}"
        if command.description:
            text += f"  {_quoted(command.description)}"
        lines.append(_line("command", text))
    for agent in plugin.agents:
        tools = ", ".join(visible(tool) for tool in agent.tools) if agent.tools else "all tools"
        state = (
            "listed; read-only" if agent.support is AgentSupport.READ_ONLY else "listed; not run"
        )
        lines.append(_line("agent", f"{visible(agent.name)}  tools: {tools} ({state})"))
    lines.extend(_line("mcp-server", _server(server.written)) for server in plugin.servers)
    for item in plugin.hooks:
        hook = item.hook
        words = [hook.command, *(hook.args or ())]
        text = f"{hook.event.value} [{visible(hook.matcher or '*')}]: {visible(item.written)}"
        if item.scripts:
            text += f"  scripts: {', '.join(visible(path) for path in item.scripts)}"
        text += "  env: all of yours + plugin options"
        text += _reads(words, shell=hook.args is None)
        lines.append(_line("hook", text))
    lines.extend(_line("network", visible(host)) for host in plugin.manifest.network_hosts)
    for option in plugin.manifest.user_config:
        flags = [
            flag
            for flag, on in (("sensitive", option.sensitive), ("required", option.required))
            if on
        ]
        text = visible(option.key) + (f" ({', '.join(flags)})" if flags else "")
        if option.title or option.description:
            text += f"  {_quoted(' - '.join(t for t in (option.title, option.description) if t))}"
        lines.append(_line("config", text))
    problems = [
        visible(f"{problem.where}: {problem.reason}") + ("" if problem.skipped else " (loaded)")
        for problem in plugin.problems
    ]
    problems.extend(
        visible(f"skill {problem.name or '?'} ({problem.source}): {problem.reason}")
        for problem in catalog.problems
    )
    return PluginSummary(
        lines=tuple(lines),
        problems=tuple(problems),
        runs_programs=bool(plugin.servers or plugin.hooks),
    )


def summary_diff(
    before: tuple[str, ...], after: tuple[str, ...]
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return ``(added, removed)`` lines between two summaries, each sorted."""
    old, new = set(before), set(after)
    return tuple(sorted(new - old)), tuple(sorted(old - new))


def _line(kind: str, text: str) -> str:
    return f"{kind.ljust(_WIDTH)}  {text}"


def _quoted(text: str) -> str:
    return '"' + visible(text).replace('"', '\\"') + '"'


def _pairs(values: dict[str, str]) -> str:
    return ", ".join(f"{visible(name)}={visible(values[name])}" for name in sorted(values))


def _reads(texts: list[str], *, shell: bool = False) -> str:
    """The ``reads your env`` / ``options`` / unpinned notes of one program."""
    text = ""
    names = environment_reads(texts, shell=shell)
    if names:
        marked = [
            visible(name) + (" (secret-looking)" if _SECRET_NAME.search(name) else "")
            for name in names
        ]
        text += f"  reads your env: {', '.join(marked)}"
    options = sorted({match.group("key") for t in texts for match in _OPTION.finditer(t)})
    if options:
        text += f"  options: {', '.join(visible(key) for key in options)}"
    used = {match.group("name") for t in texts for match in _BRACED.finditer(t)}
    if shell:
        used |= {match.group("name") for t in texts for match in _BARE.finditer(t)}
    if used & _DATA_VARIABLES:
        text += "  UNPINNED: uses the plugin's data directory (not covered by the approval)"
    return text


def _server(config: McpServerConfig) -> str:
    if isinstance(config, StdioServerConfig):
        line = f"{visible(config.name)}  stdio: {visible(' '.join((config.command, *config.args)))}"
        texts = [config.command, *config.args, *config.env.values(), config.cwd or ""]
        if config.env:
            line += f"  env: {_pairs(dict(config.env))}"
        if config.cwd:
            line += f"  cwd: {visible(config.cwd)}"
        return line + _reads(texts)
    line = f"{visible(config.name)}  http: {visible(config.url)}"
    if config.headers:
        line += f"  sends headers: {_pairs(dict(config.headers))}"
    return line + _reads([config.url, *config.headers.values()])
