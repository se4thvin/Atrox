"""Value types of the plugin loader: layouts, manifests, components, problems."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final

from atrox.extensions.hooks import HookCommand
from atrox.extensions.mcp.config import McpServerConfig
from atrox.extensions.skills import SkillRoot

__all__ = [
    "AGENT_TOOL_NAMES",
    "READ_ONLY_AGENT_TOOLS",
    "AgentSupport",
    "LoadedPlugin",
    "PluginAgent",
    "PluginCommand",
    "PluginHook",
    "PluginLayout",
    "PluginManifest",
    "PluginProblem",
    "PluginServer",
    "UserConfigOption",
    "agent_runs_with",
]

AGENT_TOOL_NAMES: Final[Mapping[str, str]] = MappingProxyType(
    {"read": "read", "grep": "grep", "glob": "glob", "ls": "glob", "bash": "bash"}
)
"""A subagent's tool (lower case, without a ``Bash(...)`` pattern) -> the ATROX tool
it runs with. ``bash`` is ATROX's read-only shell: only the read-only allow-list
runs, whatever pattern the definition gives."""

READ_ONLY_AGENT_TOOLS: Final[frozenset[str]] = frozenset(
    {"Read", "Grep", "Glob", "LS", "Bash", "read", "grep", "glob", "ls", "bash"}
)
"""Tool names (Claude Code's and ATROX's spelling) a runnable subagent may list."""


def agent_runs_with(tools: Sequence[str] | None) -> tuple[str, ...] | None:
    """Return the ATROX tools a subagent runs with, or ``None`` if it cannot run.

    It runs when it lists its tools and every one is read-only (see
    :data:`AGENT_TOOL_NAMES`); ``Bash(git log:*)`` counts as ``bash``. A
    definition without ``tools`` wants every tool, so it does not run.
    """
    if not tools:
        return None
    chosen: set[str] = set()
    for entry in tools:
        mapped = AGENT_TOOL_NAMES.get(entry.split("(", 1)[0].strip().lower())
        if mapped is None:
            return None
        chosen.add(mapped)
    return tuple(sorted(chosen))


class PluginLayout(Enum):
    """Which packaging convention a plugin follows; the first one found wins."""

    AGENT_PLUGINS = "agent-plugins"
    """Agent Plugins 1.0: ``plugin.json`` at the root (with ``$schema``)."""
    CLAUDE = "claude"
    """Claude Code: ``.claude-plugin/plugin.json``."""
    CODEX = "codex"
    """Codex: ``.codex-plugin/plugin.json``."""
    INFERRED = "inferred"
    """No manifest: components found in the standard folders."""


@dataclass(frozen=True, slots=True)
class UserConfigOption:
    """One value a plugin asks the user for (Claude Code's ``userConfig``).

    Attributes:
        key: The name used in ``${user_config.KEY}``.
        type: ``string``, ``number``, ``boolean``, ``directory`` or ``file``.
        title: Short label.
        description: What the value is for.
        sensitive: Whether it is a secret (never shown back, never in a summary).
        required: Whether installing needs it.
        default: The default value, as text; ``None`` for none.
    """

    key: str
    type: str = "string"
    title: str = ""
    description: str = ""
    sensitive: bool = False
    required: bool = False
    default: str | None = None


@dataclass(frozen=True, slots=True)
class PluginManifest:
    """What a plugin says about itself, validated.

    Component fields are ``None`` when the manifest does not set them (the
    defaults apply); otherwise they hold what the manifest gives: a tuple of
    plugin-relative paths, or an inline object.

    Attributes:
        name: The plugin's name: the namespace of its components.
        layout: The convention it was read with.
        manifest: The manifest file, relative to the plugin root (empty: none).
        version: The version string, as written.
        description: One line about the plugin.
        author: The author's name.
        homepage: The homepage URL.
        repository: The repository URL.
        license: The license identifier.
        keywords: Search keywords.
        commands: ``commands``: replaces the default ``commands/`` folder.
        agents: ``agents``: replaces the default ``agents/`` folder.
        skills: ``skills``: folders added to the default ``skills/``.
        hooks: ``hooks``: files (or one inline object) merged with ``hooks/hooks.json``.
        mcp_servers: ``mcpServers``: files (or an inline map) merged with the
            plugin's ``mcp.json`` and ``.mcp.json``.
        user_config: The values the plugin asks for.
        network_hosts: Hosts the plugin says it contacts (``network.hosts``).
        extensions: The vendor namespaces of an Agent Plugins ``extensions``
            object, with their content.
    """

    name: str
    layout: PluginLayout
    manifest: str = ""
    version: str = ""
    description: str = ""
    author: str = ""
    homepage: str = ""
    repository: str = ""
    license: str = ""
    keywords: tuple[str, ...] = ()
    commands: tuple[str, ...] | Mapping[str, Any] | None = None
    agents: tuple[str, ...] | None = None
    skills: tuple[str, ...] | None = None
    hooks: tuple[str, ...] | Mapping[str, Any] | None = None
    mcp_servers: tuple[str, ...] | Mapping[str, Any] | None = None
    user_config: tuple[UserConfigOption, ...] = ()
    network_hosts: tuple[str, ...] = ()
    extensions: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class PluginProblem:
    """A part of a plugin that was skipped, or loaded with a caveat.

    Attributes:
        plugin: The plugin's name (empty if it has none yet).
        where: The file or component, relative to the plugin root.
        reason: What is wrong, in words fit to show the user.
        skipped: Whether the part was left out (``False``: only a warning).
    """

    plugin: str
    where: str
    reason: str
    skipped: bool = True


@dataclass(frozen=True, slots=True)
class PluginCommand:
    """A slash command shipped by a plugin (a Markdown file).

    Attributes:
        name: ``<plugin>:<command>``; typed as ``/<plugin>:<command>``.
        plugin: The plugin's name.
        description: One line for menus.
        argument_hint: What arguments it expects, e.g. ``[file]``.
        allowed_tools: The ``allowed-tools`` entries; a hint, grants nothing.
        model: The model it asks for, if any (not honoured; informational).
        body: The prompt template (the Markdown after the frontmatter).
        source: The file, relative to the plugin root.
    """

    name: str
    plugin: str
    description: str
    body: str
    argument_hint: str = ""
    allowed_tools: tuple[str, ...] = ()
    model: str = ""
    source: str = ""

    def render(self, arguments: str = "") -> str:
        """Return the prompt for ``/<name> <arguments>``.

        ``$ARGUMENTS`` becomes the whole argument text and ``$1`` ... ``$9`` the
        words of it (missing ones become empty). A template that names no
        argument gets the arguments appended on a line of their own.
        """
        words = arguments.split()
        text = self.body.replace("$ARGUMENTS", arguments)
        for index in range(9, 0, -1):
            text = text.replace(f"${index}", words[index - 1] if index <= len(words) else "")
        mentions = "$ARGUMENTS" in self.body or any(f"${i}" in self.body for i in range(1, 10))
        if arguments.strip() and not mentions:
            text = f"{text}\n\n{arguments.strip()}"
        return text


class AgentSupport(Enum):
    """Whether ATROX can run a plugin's subagent."""

    READ_ONLY = "read-only"
    """Its tools are all read-only: it runs as a read-only subagent (``agent`` tool)."""
    UNSUPPORTED = "unsupported"
    """It wants tools that change things (or does not say): listed, not run."""


@dataclass(frozen=True, slots=True)
class PluginAgent:
    """A named subagent definition shipped by a plugin (a Markdown file).

    Attributes:
        name: ``<plugin>:<agent>``.
        plugin: The plugin's name.
        description: When to use it.
        tools: The tools it may use; ``None`` when the file does not say (all).
        model: The model it asks for, if any (informational).
        prompt: Its system prompt (the Markdown after the frontmatter).
        support: Whether ATROX can run it.
        source: The file, relative to the plugin root.
        runs_with: For a runnable one: the ATROX tools it gets (``read``,
            ``grep``, ``glob``, the read-only ``bash``).
    """

    name: str
    plugin: str
    description: str
    prompt: str
    tools: tuple[str, ...] | None = None
    model: str = ""
    support: AgentSupport = AgentSupport.UNSUPPORTED
    source: str = ""
    runs_with: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class PluginServer:
    """An MCP server shipped by a plugin.

    Attributes:
        name: The session-wide server name, ``plugin_<plugin>_<server>``: its
            tools are ``mcp__plugin_<plugin>_<server>__<tool>``.
        short: The name the plugin gives it.
        written: The definition with ``${VAR}`` references left as written (for
            summaries; never holds a value from the environment or a secret).
        config: The definition to start, variables expanded; ``None`` when the
            plugin was loaded for display only, or the definition needs a
            variable that is not set.
    """

    name: str
    short: str
    written: McpServerConfig
    config: McpServerConfig | None = None


@dataclass(frozen=True, slots=True)
class PluginHook:
    """A lifecycle hook shipped by a plugin.

    Attributes:
        hook: The hook, ready for ``HookRunner`` (plugin variables expanded).
        written: The command as written in the plugin (for summaries).
        scripts: Files of the plugin the command names, relative to its root.
    """

    hook: HookCommand
    written: str
    scripts: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class LoadedPlugin:
    """Everything one plugin contributes, namespaced and in a fixed order.

    Attributes:
        manifest: The validated manifest.
        root: The plugin's directory on the host.
        skill_roots: Skill folders for ``discover_skills(plugin_roots=...)``.
        servers: MCP servers, sorted by name.
        hooks: Lifecycle hooks, in configuration order.
        commands: Slash commands, sorted by name.
        agents: Subagent definitions, sorted by name.
        problems: What was skipped or doubtful.
        secrets: The values of its sensitive options, to keep out of events.
    """

    manifest: PluginManifest
    root: Path
    skill_roots: tuple[SkillRoot, ...] = ()
    servers: tuple[PluginServer, ...] = ()
    hooks: tuple[PluginHook, ...] = ()
    commands: tuple[PluginCommand, ...] = ()
    agents: tuple[PluginAgent, ...] = ()
    problems: tuple[PluginProblem, ...] = ()
    secrets: tuple[str, ...] = ()

    @property
    def name(self) -> str:
        """The plugin's name."""
        return self.manifest.name
