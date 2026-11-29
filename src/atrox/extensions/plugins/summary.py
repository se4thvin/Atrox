"""What a plugin would add and be able to do, as lines a person approves.

The install prompt lists every component and capability of a plugin, one per
line, as written in the plugin (``${VAR}`` references unexpanded, no secret
from the environment, no value of a sensitive option)::

    skill         review-kit:checklist
    command       /review-kit:review  Review the staged changes
    agent         review-kit:auditor  tools: Read, Grep (read-only; can run)
    mcp-server    plugin_review-kit_issues  stdio: node ${CLAUDE_PLUGIN_ROOT}/server.js  env: TOKEN
    hook          PreToolUse [bash]: ${CLAUDE_PLUGIN_ROOT}/hooks/guard.sh  scripts: hooks/guard.sh
    network       api.example.com
    config        TOKEN (sensitive, required)

The same lines are recorded with the install, so an update can show what it
adds and removes (:func:`summary_diff`) before the user approves it.
"""

import re
from dataclasses import dataclass
from typing import Final

from atrox.extensions.mcp.config import McpServerConfig, StdioServerConfig
from atrox.extensions.plugins.model import AgentSupport, LoadedPlugin
from atrox.extensions.skills import discover_plugin_skills

__all__ = ["HOST_CAPABILITIES", "PluginSummary", "summarize_plugin", "summary_diff"]

HOST_CAPABILITIES: Final[frozenset[str]] = frozenset({"mcp-server", "hook"})
"""Kinds of line that stand for a program run on this machine with the user's rights."""

_WIDTH: Final[int] = 12
_BREAKS: Final[re.Pattern[str]] = re.compile(r"\s*[\r\n\t\v\f]+\s*")


@dataclass(frozen=True, slots=True)
class PluginSummary:
    """The components and capabilities of one plugin.

    Attributes:
        lines: One line per component or capability, kind first, in a fixed order.
        problems: What was skipped or doubtful, as sentences.
        runs_programs: Whether it has MCP servers or hooks (programs on the host).
    """

    lines: tuple[str, ...]
    problems: tuple[str, ...] = ()
    runs_programs: bool = False


def summarize_plugin(plugin: LoadedPlugin) -> PluginSummary:
    """Return the summary of ``plugin`` (load it for display: ``env=None``)."""
    lines: list[str] = []
    catalog = discover_plugin_skills(plugin.skill_roots)
    lines.extend(_line("skill", skill.name) for skill in catalog.skills)
    for command in plugin.commands:
        text = f"/{command.name}"
        if command.description:
            text += f"  {command.description}"
        lines.append(_line("command", text))
    for agent in plugin.agents:
        tools = ", ".join(agent.tools) if agent.tools else "all tools"
        state = (
            "read-only; can run" if agent.support is AgentSupport.READ_ONLY else "listed, not run"
        )
        lines.append(_line("agent", f"{agent.name}  tools: {tools} ({state})"))
    lines.extend(_line("mcp-server", _server(server.written)) for server in plugin.servers)
    for item in plugin.hooks:
        hook = item.hook
        text = f"{hook.event.value} [{hook.matcher or '*'}]: {item.written}"
        if item.scripts:
            text += f"  scripts: {', '.join(item.scripts)}"
        lines.append(_line("hook", text))
    lines.extend(_line("network", host) for host in plugin.manifest.network_hosts)
    for option in plugin.manifest.user_config:
        flags = [
            flag
            for flag, on in (("sensitive", option.sensitive), ("required", option.required))
            if on
        ]
        lines.append(_line("config", option.key + (f" ({', '.join(flags)})" if flags else "")))
    problems = [
        f"{problem.where}: {problem.reason}" + ("" if problem.skipped else " (loaded)")
        for problem in plugin.problems
    ]
    problems.extend(
        f"skill {problem.name or '?'} ({problem.source}): {problem.reason}"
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
    return f"{kind.ljust(_WIDTH)}  {_BREAKS.sub(' ', text).strip()}"


def _server(config: McpServerConfig) -> str:
    if isinstance(config, StdioServerConfig):
        text = f"{config.name}  stdio: {' '.join((config.command, *config.args))}"
        if config.env:
            text += f"  env: {', '.join(sorted(config.env))}"
        if config.cwd:
            text += f"  cwd: {config.cwd}"
        return text
    text = f"{config.name}  http: {config.url}"
    if config.headers:
        text += f"  headers: {', '.join(sorted(config.headers))}"
    return text
