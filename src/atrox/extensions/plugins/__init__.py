"""Plugins and marketplaces (``docs/DESIGN.md`` section 8).

One loader for the three plugin layouts, Agent Plugins 1.0 (root ``plugin.json``),
Claude Code (``.claude-plugin/``) and Codex (``.codex-plugin/``), plus plugins
without a manifest. A plugin bundles skills, MCP servers, hooks, slash commands
and subagent definitions, all namespaced by the plugin's name.

* ``manifest``: layout detection and manifest validation, component paths.
* ``loader``: :func:`load_plugin`, the components and the plugin variables.
* ``tree``: the bounded, link-safe scan and the tree hash that pins an install.
* ``summary``: the components and capabilities a person approves.
* ``marketplace``: ``.claude-plugin/marketplace.json`` and
  ``.agents/plugins/marketplace.json`` catalogues.
* ``store``: installed plugins and marketplaces below ``<home>/plugins``.
* ``install``: fetching (local copy or git through the injected process runner),
  the two-step install with the user's answer in between, updates, removal.
* ``active``: the plugins a session loads (enabled and unchanged).
* ``guard``: the check made right before each plugin hook run and MCP server
  start, so a plugin changed mid-session does not run either.

Trust. Installing is always a person's decision: nothing here installs without
:meth:`PluginInstaller.complete` being given the digest that was shown, and there
is no automatic update. Once installed, a plugin's components run with the
user's authority, like the user's own configuration; but only while its tree
hashes to the approved digest. Any change disables it until approved again.
"""

from atrox.extensions.plugins.active import ActivePlugins, load_installed
from atrox.extensions.plugins.guard import PluginGuard, TreeVerifier, plugin_of
from atrox.extensions.plugins.install import (
    DEFAULT_GIT_MAX_BYTES,
    DEFAULT_GIT_MAX_FILES,
    DEFAULT_GIT_TIMEOUT_S,
    GitFetcher,
    GitRequest,
    InstallPlan,
    MarketplaceRequest,
    PathRequest,
    PluginInstaller,
    SourceRequest,
    check_user_config,
    parse_source,
)
from atrox.extensions.plugins.loader import (
    load_plugin,
    plugin_variables,
    server_name,
    substitute,
)
from atrox.extensions.plugins.manifest import (
    AGENT_PLUGINS_SCHEMA,
    RESERVED_PLUGIN_NAMES,
    WINDOWS_DEVICE_NAMES,
    component_path,
    detect_layout,
    is_device_name,
    is_plugin_name,
    read_manifest,
)
from atrox.extensions.plugins.marketplace import (
    MARKETPLACE_FILES,
    GitSource,
    LocalSource,
    Marketplace,
    MarketplaceEntry,
    PluginSource,
    check_git_url,
    is_marketplace_name,
    read_marketplace,
)
from atrox.extensions.plugins.model import (
    AGENT_TOOL_NAMES,
    READ_ONLY_AGENT_TOOLS,
    AgentSupport,
    LoadedPlugin,
    PluginAgent,
    PluginCommand,
    PluginHook,
    PluginLayout,
    PluginManifest,
    PluginProblem,
    PluginServer,
    UserConfigOption,
    agent_runs_with,
)
from atrox.extensions.plugins.store import (
    PLUGINS_DIR,
    InstalledPlugin,
    MarketplaceRecord,
    PluginStore,
)
from atrox.extensions.plugins.summary import (
    HOST_CAPABILITIES,
    PluginSummary,
    environment_reads,
    summarize_plugin,
    summary_diff,
    visible,
)
from atrox.extensions.plugins.tree import PluginTree, TreeEntry, copy_tree, scan_tree, tree_changes

__all__ = [
    "AGENT_PLUGINS_SCHEMA",
    "AGENT_TOOL_NAMES",
    "DEFAULT_GIT_MAX_BYTES",
    "DEFAULT_GIT_MAX_FILES",
    "DEFAULT_GIT_TIMEOUT_S",
    "HOST_CAPABILITIES",
    "MARKETPLACE_FILES",
    "PLUGINS_DIR",
    "READ_ONLY_AGENT_TOOLS",
    "RESERVED_PLUGIN_NAMES",
    "WINDOWS_DEVICE_NAMES",
    "ActivePlugins",
    "AgentSupport",
    "GitFetcher",
    "GitRequest",
    "GitSource",
    "InstallPlan",
    "InstalledPlugin",
    "LoadedPlugin",
    "LocalSource",
    "Marketplace",
    "MarketplaceEntry",
    "MarketplaceRecord",
    "MarketplaceRequest",
    "PathRequest",
    "PluginAgent",
    "PluginCommand",
    "PluginGuard",
    "PluginHook",
    "PluginInstaller",
    "PluginLayout",
    "PluginManifest",
    "PluginProblem",
    "PluginServer",
    "PluginSource",
    "PluginStore",
    "PluginSummary",
    "PluginTree",
    "SourceRequest",
    "TreeEntry",
    "TreeVerifier",
    "UserConfigOption",
    "agent_runs_with",
    "check_git_url",
    "check_user_config",
    "component_path",
    "copy_tree",
    "detect_layout",
    "environment_reads",
    "is_device_name",
    "is_marketplace_name",
    "is_plugin_name",
    "load_installed",
    "load_plugin",
    "parse_source",
    "plugin_of",
    "plugin_variables",
    "read_manifest",
    "read_marketplace",
    "scan_tree",
    "server_name",
    "substitute",
    "summarize_plugin",
    "summary_diff",
    "tree_changes",
    "visible",
]
