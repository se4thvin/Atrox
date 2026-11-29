"""Lifecycle hooks: the session extension and the operations behind ``atrox hooks``.

What a session gets from :func:`hooks_extension` (``docs/PERMISSIONS.md``, Hooks):

1. The hooks are read from the user's ``<home>/hooks.json`` and the project's
   ``.claude/settings.json``, ``.claude/settings.local.json``, ``.codex/hooks.json``
   and ``.atrox/hooks.json`` (``atrox.extensions.hooks.load_hooks_config``), then
   from the installed plugins (approved with the plugin, whose tree is pinned). A
   project hook runs only if the user approved that exact definition, scripts
   included (``atrox hooks trust``); the others are named in a
   ``hooks.pending_trust`` warning.
2. A :class:`~atrox.extensions.hooks.HookRunner` runs them on the host, through a
   real process runner (hooks are the user's programs; the sandbox's fake backend
   in tests does not apply to them).
3. The scripts the hooks run (``LoadedHooks.script_paths``, pending ones included)
   are handed to the policy as host-executed files, so the agent cannot rewrite
   one without a person seeing it.
4. Decisions are written to the audit log (``hook.decision``) by the engine.

An approval given while a session runs takes effect at the next hook event:
the session reads the configuration again (:attr:`Contribution.reload_hooks`).
"""

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final

from atrox.app.mcpctl import TrustOutcome
from atrox.app.parts import Contribution, SessionParts
from atrox.app.paths import AppPaths
from atrox.app.pluginsctl import active_plugins, plugins_of
from atrox.app.safetyctl import record_user_action
from atrox.core import AtroxConfig
from atrox.extensions.hooks import (
    USER_HOOKS_FILE,
    HookCommand,
    HookRunner,
    LoadedHooks,
    hook_fingerprint,
    hook_trust_store,
    load_hooks_config,
)
from atrox.extensions.plugins import ActivePlugins
from atrox.sandbox import AsyncioProcessRunner

__all__ = [
    "HOOKS_CONFIG_PROBLEM",
    "HOOKS_PENDING_TRUST",
    "HOOK_APPROVED_ACTION",
    "HookRow",
    "HooksOverview",
    "approve_hooks",
    "hooks_extension",
    "hooks_overview",
    "pending_hooks",
]

HOOKS_CONFIG_PROBLEM: Final[str] = "hooks.config_problem"
"""Warning code: a hooks file or definition could not be used."""
HOOKS_PENDING_TRUST: Final[str] = "hooks.pending_trust"
"""Warning code: project hooks wait for the user's approval and do not run."""
HOOK_APPROVED_ACTION: Final[str] = "hooks.approved"
"""Audit action: the user approved a project hook definition."""


@dataclass(frozen=True, slots=True)
class HookRow:
    """One configured hook, for ``atrox hooks list`` and the TUI.

    Attributes:
        id: ``<origin>:<event>[group][index]``; what an approval is recorded under.
        event: The hook event.
        matcher: Its matcher (empty: everything).
        command: The command as written (``${VAR}`` unexpanded).
        source: The file that defines it.
        status: ``"active"`` (it runs), ``"pending"`` (a project hook never
            approved) or ``"changed"`` (its definition or a script it runs changed
            since it was approved).
        fingerprint: What an approval pins (empty for the user's own hooks).
        scripts: The project files it runs, whose content the approval pins.
    """

    id: str
    event: str
    matcher: str
    command: str
    source: str
    status: str
    fingerprint: str = ""
    scripts: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class HooksOverview:
    """Every hook of a workspace, and what could not be used."""

    user_file: Path
    hooks: tuple[HookRow, ...] = ()
    problems: tuple[str, ...] = ()


def _load(config: AtroxConfig, workspace: Path, env: Mapping[str, str]) -> LoadedHooks:
    return _load_all(config, workspace, env)[0]


def _load_all(
    config: AtroxConfig,
    workspace: Path,
    env: Mapping[str, str],
    plugins: ActivePlugins | None = None,
) -> tuple[LoadedHooks, ActivePlugins]:
    home = AppPaths.from_config(config).home
    loaded = load_hooks_config(home=home, project_dir=workspace, env=env)
    active = plugins if plugins is not None else active_plugins(home, env, workspace)
    plugin_hooks = active.hooks
    if not plugin_hooks:
        return loaded, active
    # Approved with their plugin (whose whole tree is pinned): they run like the
    # user's own hooks, after them.
    return replace(loaded, hooks=(*loaded.hooks, *plugin_hooks)), active


def _row(hook: HookCommand, status: str, fingerprint: str = "") -> HookRow:
    return HookRow(
        id=hook.id,
        event=hook.event.value,
        matcher=hook.matcher,
        command=hook.display,
        source=hook.source,
        status=status,
        fingerprint=fingerprint,
        scripts=tuple(path for path, _ in hook.files),
    )


def hooks_overview(
    config: AtroxConfig, workspace: Path, *, env: Mapping[str, str]
) -> HooksOverview:
    """Return every hook of ``workspace``: active ones first, then the waiting ones."""
    loaded = _load(config, workspace, env)
    rows = [
        _row(hook, "active", hook_fingerprint(hook) if hook.project else "")
        for hook in loaded.hooks
    ]
    rows.extend(
        _row(item.hook, "changed" if item.changed else "pending", item.fingerprint)
        for item in loaded.pending_trust
    )
    problems = tuple(
        f"{problem.hook_id or 'the file'} in {problem.source}: {problem.reason}"
        for problem in loaded.problems
    )
    return HooksOverview(AppPaths.from_config(config).home / USER_HOOKS_FILE, tuple(rows), problems)


def pending_hooks(
    config: AtroxConfig, workspace: Path, *, env: Mapping[str, str]
) -> tuple[HookRow, ...]:
    """Return the project hooks that wait for approval, with what an approval pins."""
    overview = hooks_overview(config, workspace, env=env)
    return tuple(row for row in overview.hooks if row.status in ("pending", "changed"))


def approve_hooks(
    config: AtroxConfig,
    workspace: Path,
    approvals: Mapping[str, str],
    *,
    env: Mapping[str, str],
) -> TrustOutcome:
    """Approve project hooks, each exactly in the definition (and scripts) shown.

    The configuration and the scripts are read again and every fingerprint
    recomputed: a hook whose definition or script changed after it was shown is
    not approved but reported in ``mismatched``.

    Args:
        config: The configuration.
        workspace: The project the hooks belong to.
        approvals: ``{hook id: fingerprint shown}`` (``HookRow.fingerprint``).
        env: The environment (not used to expand anything that is shown).

    Raises:
        OSError: If the approvals file cannot be written.
    """
    pending = {item.hook.id: item for item in _load(config, workspace, env).pending_trust}
    store = hook_trust_store(AppPaths.from_config(config).home)
    approved: list[str] = []
    mismatched: list[str] = []
    problem: str | None = None
    for hook_id, shown in approvals.items():
        item = pending.get(hook_id)
        if item is None:
            continue
        if item.fingerprint != shown:
            mismatched.append(hook_id)
            continue
        store.approve(workspace, hook_id, item.fingerprint)
        approved.append(hook_id)
        problem = (
            record_user_action(
                config,
                workspace,
                HOOK_APPROVED_ACTION,
                hook_id,
                details={
                    "fingerprint": item.fingerprint,
                    "source": item.hook.source,
                    "command": item.hook.display,
                    "scripts": [path for path, _ in item.hook.files],
                },
            )
            or problem
        )
    return TrustOutcome(
        changed=tuple(approved),
        unknown=tuple(hook_id for hook_id in approvals if hook_id not in pending),
        mismatched=tuple(mismatched),
        audit_problem=problem,
    )


async def hooks_extension(parts: SessionParts) -> Contribution:
    """The extension that gives a session its lifecycle hooks."""
    loaded, active = await asyncio.to_thread(
        _load_all, parts.config, parts.workspace, parts.env, plugins_of(parts)
    )
    for problem in loaded.problems:
        where = f"hook `{problem.hook_id}`" if problem.hook_id else "the file"
        parts.warn(
            HOOKS_CONFIG_PROBLEM,
            f"hooks: {where} in {problem.source} was not used: {problem.reason}",
            {"hook": problem.hook_id, "source": problem.source},
        )
    if loaded.pending_trust:
        ids = [item.hook.id for item in loaded.pending_trust]
        changed = [item.hook.id for item in loaded.pending_trust if item.changed]
        parts.warn(
            HOOKS_PENDING_TRUST,
            f"{len(ids)} hook{'s' if len(ids) != 1 else ''} defined by this project "
            f"{'do' if len(ids) != 1 else 'does'} not run until approved: {', '.join(ids)}"
            + (f" (changed since you approved: {', '.join(changed)})" if changed else "")
            + ". Review and approve with `atrox hooks trust`",
            {"hooks": ids, "changed": changed},
        )
    # Also without any hook: one approved later in the session must find a runner.
    runner = HookRunner(
        loaded.hooks,
        runner=AsyncioProcessRunner(parts.clock),
        bus=parts.bus,
        project_dir=parts.workspace,
        env=parts.env,
        # A plugin hook runs only while its plugin is still the approved tree.
        verify=active.guard.check_hook,
        secrets=active.secrets,
    )

    async def reload(protect: Callable[[tuple[str, ...]], Awaitable[None]]) -> None:
        again, _ = await asyncio.to_thread(
            _load_all, parts.config, parts.workspace, parts.env, active
        )
        # The scripts are protected before any hook that runs them can fire.
        await protect(again.script_paths)
        runner.replace_hooks(again.hooks)

    return Contribution(hooks=runner, reload_hooks=reload, host_executed_paths=loaded.script_paths)
