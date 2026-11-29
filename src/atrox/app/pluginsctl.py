"""Plugins: the session extension and the operations behind ``atrox plugin``.

What a session gets from installed plugins (``docs/DESIGN.md`` section 8):

* their skills (through the skills extension: ``plugin_roots``), MCP servers
  (through the MCP extension: ``plugin_<plugin>_<server>``) and hooks (through
  the hooks extension), each loaded only while the plugin's tree hashes to the
  digest the user approved (:func:`atrox.extensions.plugins.load_installed`);
* their slash commands and subagent definitions, from :func:`plugins_extension`,
  which the front ends reach through ``Session.plugins_overview`` and
  ``Session.render_command``;
* a ``plugins.changed`` warning for a plugin whose files changed since it was
  approved (it is off until ``atrox plugin update`` is approved), and
  ``plugins.problem`` for what was skipped.

Installing is always a person's decision. :func:`plugin_installer` builds the
installer; the front end calls ``prepare``, shows the plan, asks, and only then
:func:`complete_install` with the digest it showed. Every install, update,
removal and enable/disable is written to the audit log.
"""

import asyncio
from collections.abc import Mapping
from pathlib import Path
from typing import Final

from atrox.app.parts import Contribution, PluginsSummary, SessionParts
from atrox.app.paths import AppPaths
from atrox.app.safetyctl import record_user_action
from atrox.core import AtroxConfig, Clock
from atrox.extensions.plugins import (
    ActivePlugins,
    GitFetcher,
    InstalledPlugin,
    InstallPlan,
    PluginInstaller,
    PluginProblem,
    PluginStore,
    load_installed,
)
from atrox.sandbox import AsyncioProcessRunner

__all__ = [
    "PLUGINS_CHANGED",
    "PLUGINS_PROBLEM",
    "PLUGIN_DISABLED_ACTION",
    "PLUGIN_ENABLED_ACTION",
    "PLUGIN_INSTALLED_ACTION",
    "PLUGIN_REMOVED_ACTION",
    "PLUGIN_UPDATED_ACTION",
    "active_plugins",
    "complete_install",
    "plugin_installer",
    "plugin_store",
    "plugins_extension",
    "plugins_of",
    "remove_plugin",
    "set_plugin_enabled",
]

PLUGINS_CHANGED: Final[str] = "plugins.changed"
"""Warning code: a plugin's files changed since approval; it is not loaded."""
PLUGINS_PROBLEM: Final[str] = "plugins.problem"
"""Warning code: a plugin, or one of its components, could not be used."""
PLUGIN_INSTALLED_ACTION: Final[str] = "plugins.installed"
"""Audit action: the user approved and installed a plugin."""
PLUGIN_UPDATED_ACTION: Final[str] = "plugins.updated"
"""Audit action: the user approved a new version of a plugin."""
PLUGIN_REMOVED_ACTION: Final[str] = "plugins.removed"
"""Audit action: the user removed a plugin."""
PLUGIN_ENABLED_ACTION: Final[str] = "plugins.enabled"
"""Audit action: the user enabled a plugin."""
PLUGIN_DISABLED_ACTION: Final[str] = "plugins.disabled"
"""Audit action: the user disabled a plugin."""

_MAX_LISTED: Final[int] = 10


def plugin_store(config: AtroxConfig) -> PluginStore:
    """Return the plugin record of the configured ATROX home."""
    return PluginStore(AppPaths.from_config(config).home)


def active_plugins(
    home: Path, env: Mapping[str, str], workspace: Path | None = None
) -> ActivePlugins:
    """Return the plugins a session of ``home`` in ``workspace`` loads.

    Reads and hashes every plugin once. An ATROX home inside the workspace loads
    no plugin: the record and the trees would sit where the agent can write both.
    """
    if workspace is not None and _inside(home, workspace):
        return ActivePlugins(
            problems=(
                PluginProblem(
                    "",
                    str(home),
                    "the ATROX home is inside the workspace, where the agent could rewrite "
                    "the plugins and their record; no plugin is loaded",
                ),
            )
        )
    return load_installed(PluginStore(home), env=env)


def plugins_of(parts: SessionParts) -> ActivePlugins:
    """The session's plugins (hashed once while it starts), or a fresh load."""
    if parts.plugins is not None:
        return parts.plugins
    return active_plugins(parts.paths.home, parts.env, parts.workspace)


def _inside(home: Path, workspace: Path) -> bool:
    try:
        return home.resolve().is_relative_to(workspace.resolve())
    except (OSError, RuntimeError):
        return True


def plugin_installer(
    config: AtroxConfig, *, env: Mapping[str, str], cwd: Path, clock: Clock | None = None
) -> PluginInstaller:
    """Return an installer for the configured home; git runs as a host process."""
    fetcher = GitFetcher(AsyncioProcessRunner(clock), env=env)
    return PluginInstaller(plugin_store(config), fetcher, cwd=cwd)


def complete_install(  # noqa: PLR0913 - keyword-only parts of one approval
    config: AtroxConfig,
    workspace: Path,
    *,
    installer: PluginInstaller,
    plan: InstallPlan,
    approved_digest: str,
    user_config: Mapping[str, str] | None = None,
) -> tuple[InstalledPlugin, str | None]:
    """Install the approved ``plan`` and record it in the audit log.

    Returns:
        The record, and why the audit log could not be written (``None``: written).

    Raises:
        PluginError: The staged tree is not the approved one, or an option is
            not valid. Nothing is installed.
        OSError: The files cannot be moved or the record written.
    """
    updating = plan.previous is not None
    record = installer.complete(plan, approved_digest=approved_digest, user_config=user_config)
    problem = record_user_action(
        config,
        workspace,
        PLUGIN_UPDATED_ACTION if updating else PLUGIN_INSTALLED_ACTION,
        record.name,
        details={
            "source": record.source,
            "commit": record.commit,
            "tree_hash": record.tree_hash,
            "components": list(record.summary),
        },
    )
    return record, problem


def remove_plugin(
    config: AtroxConfig, workspace: Path, name: str, *, keep_data: bool = False
) -> tuple[InstalledPlugin | None, str | None]:
    """Uninstall ``name``; return its record (``None``: not installed) and an audit problem."""
    installer = plugin_installer(config, env={}, cwd=workspace)
    record = installer.remove(name, keep_data=keep_data)
    if record is None:
        return None, None
    problem = record_user_action(
        config, workspace, PLUGIN_REMOVED_ACTION, name, details={"tree_hash": record.tree_hash}
    )
    return record, problem


def set_plugin_enabled(
    config: AtroxConfig, workspace: Path, name: str, *, enabled: bool
) -> tuple[InstalledPlugin | None, str | None]:
    """Enable or disable ``name``; return its record and an audit problem."""
    record = plugin_store(config).set_enabled(name, enabled)
    if record is None:
        return None, None
    action = PLUGIN_ENABLED_ACTION if enabled else PLUGIN_DISABLED_ACTION
    return record, record_user_action(config, workspace, action, name)


async def plugins_extension(parts: SessionParts) -> Contribution:
    """The extension that reports a session's plugins, their commands and agents."""
    active = await asyncio.to_thread(plugins_of, parts)
    if active.changed:
        names = list(active.changed)
        parts.warn(
            PLUGINS_CHANGED,
            f"{len(names)} plugin{'s' if len(names) != 1 else ''} changed since you approved "
            f"{'them' if len(names) != 1 else 'it'} and {'are' if len(names) != 1 else 'is'} "
            f"off: {', '.join(names[:_MAX_LISTED])}. Review with `atrox plugin update NAME`",
            {"plugins": names},
        )
    for problem in active.problems:
        state = "skipped" if problem.skipped else "loaded"
        parts.warn(
            PLUGINS_PROBLEM,
            f"plugin {problem.plugin} ({problem.where}) {state}: {problem.reason}",
            {"plugin": problem.plugin, "where": problem.where, "skipped": problem.skipped},
        )
    if not (active.plugins or active.changed or active.disabled or active.problems):
        return Contribution()
    return Contribution(
        plugins_summary=PluginsSummary(
            plugins=tuple(plugin.name for plugin in active.plugins),
            commands=active.commands,
            agents=active.agents,
            disabled=active.disabled,
            changed=active.changed,
        )
    )
