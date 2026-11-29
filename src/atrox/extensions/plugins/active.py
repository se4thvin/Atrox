"""The plugins a session uses: installed, enabled and unchanged since approval.

:func:`load_installed` reads the record of the ATROX home and, for each enabled
plugin in name order, hashes its installed tree again. A plugin whose tree is
not the one the user approved (a file edited, added or removed since, by
anybody) is **not loaded**: it is reported in :attr:`ActivePlugins.changed` and
stays off until the user reviews it (``atrox plugin update``). The rest are
loaded with their recorded options, and their components are offered in that
fixed order.

Names cannot collide between plugins: every component carries its plugin's
name, and plugin names are unique in the record. A plugin MCP server whose
name equals a server of the user's own configuration is left out by the
composition root, which knows both.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field

from atrox.core import PluginError
from atrox.extensions.hooks import HookCommand
from atrox.extensions.plugins.guard import CHANGED_REASON, PluginGuard, TreeVerifier
from atrox.extensions.plugins.loader import load_plugin
from atrox.extensions.plugins.model import (
    LoadedPlugin,
    PluginAgent,
    PluginCommand,
    PluginProblem,
    PluginServer,
)
from atrox.extensions.plugins.store import PluginStore
from atrox.extensions.skills import SkillRoot

__all__ = ["ActivePlugins", "load_installed"]


@dataclass(frozen=True, slots=True)
class ActivePlugins:
    """The plugins of a session and what kept the others out.

    Attributes:
        plugins: The loaded plugins, sorted by name.
        disabled: Installed plugins the user turned off.
        changed: Enabled plugins whose files changed since they were approved;
            not loaded.
        problems: Plugins that could not be loaded, and components skipped.
        verifiers: The tree verifier of each loaded plugin, already verified
            once: build the session's :class:`PluginGuard` from them, so the
            session hashes each plugin in full only once.
    """

    plugins: tuple[LoadedPlugin, ...] = ()
    disabled: tuple[str, ...] = ()
    changed: tuple[str, ...] = ()
    problems: tuple[PluginProblem, ...] = ()
    verifiers: Mapping[str, TreeVerifier] = field(default_factory=dict)

    @property
    def guard(self) -> PluginGuard:
        """The check before each run of one of these plugins' programs."""
        return PluginGuard(self.verifiers)

    @property
    def skill_roots(self) -> tuple[SkillRoot, ...]:
        """Skill folders of every plugin, for ``discover_skills(plugin_roots=...)``."""
        return tuple(root for plugin in self.plugins for root in plugin.skill_roots)

    @property
    def servers(self) -> tuple[PluginServer, ...]:
        """MCP servers of every plugin."""
        return tuple(server for plugin in self.plugins for server in plugin.servers)

    @property
    def hooks(self) -> tuple[HookCommand, ...]:
        """Lifecycle hooks of every plugin, ready to run."""
        return tuple(item.hook for plugin in self.plugins for item in plugin.hooks)

    @property
    def secrets(self) -> tuple[str, ...]:
        """Sensitive option values of every plugin, to keep out of events."""
        return tuple(value for plugin in self.plugins for value in plugin.secrets)

    @property
    def commands(self) -> tuple[PluginCommand, ...]:
        """Slash commands of every plugin."""
        return tuple(command for plugin in self.plugins for command in plugin.commands)

    @property
    def agents(self) -> tuple[PluginAgent, ...]:
        """Subagent definitions of every plugin."""
        return tuple(agent for plugin in self.plugins for agent in plugin.agents)


def load_installed(store: PluginStore, *, env: Mapping[str, str]) -> ActivePlugins:
    """Load the enabled, unchanged plugins of ``store`` (see the module docstring).

    Reads and hashes files: call it from a worker thread in async code. Never
    raises for a plugin; what fails is a problem.
    """
    plugins: list[LoadedPlugin] = []
    disabled: list[str] = []
    changed: list[str] = []
    problems: list[PluginProblem] = []
    verifiers: dict[str, TreeVerifier] = {}
    for record in store.installed():
        if not record.enabled:
            disabled.append(record.name)
            continue
        directory = store.plugin_dir(record)
        # The one full hash of the session; the verifier keeps it for the
        # checks before each hook run and server start (PluginGuard).
        verifier = TreeVerifier(directory, record.tree_hash)
        reason = verifier.check()
        if reason is not None:
            changed.append(record.name)
            if reason != CHANGED_REASON:
                problems.append(PluginProblem(record.name, record.directory, reason))
            continue
        try:
            plugin = load_plugin(
                directory,
                name=record.name,
                data_dir=store.data_dir(record.name),
                user_config={**record.user_config, **store.secrets(record.name)},
                env=env,
            )
        except PluginError as exc:
            problems.append(PluginProblem(record.name, record.directory, str(exc)))
            continue
        if plugin.name != record.name:
            problems.append(
                PluginProblem(record.name, record.directory, f"its manifest names it {plugin.name}")
            )
            continue
        plugins.append(plugin)
        verifiers[record.name] = verifier
        problems.extend(plugin.problems)
    return ActivePlugins(
        tuple(plugins), tuple(disabled), tuple(changed), tuple(problems), verifiers
    )
