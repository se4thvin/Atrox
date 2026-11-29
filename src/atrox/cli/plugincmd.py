"""``atrox plugin ...``: install, list, update, remove, enable and disable plugins.

Installing and updating always put the plugin in front of a person: the command
fetches it, prints every component and capability (MCP servers with their
commands, hooks with their scripts, network hosts, options) and asks on the
terminal. There is no flag that answers for the user, and off a terminal the
command refuses. The install records the digest of the exact tree that was
shown; if the fetched files changed before the answer, nothing is installed.
The work is done by :mod:`atrox.app.pluginsctl`; this module only words it.
"""

import asyncio
import getpass
import json
import sys
from collections.abc import Mapping
from typing import Final, TextIO

from atrox.app.pluginsctl import (
    complete_install,
    plugin_installer,
    plugin_store,
    remove_plugin,
    set_plugin_enabled,
)
from atrox.cli.args import Invocation
from atrox.cli.console import Console
from atrox.cli.render import clean_text
from atrox.cli.runtime import Runtime, Settings
from atrox.core import PluginError
from atrox.extensions.plugins import (
    HOST_CAPABILITIES,
    InstallPlan,
    PluginInstaller,
    UserConfigOption,
    load_installed,
    scan_tree,
    visible,
)

__all__ = [
    "marketplace_add",
    "marketplace_list",
    "marketplace_remove",
    "plugin_disable",
    "plugin_enable",
    "plugin_install",
    "plugin_list",
    "plugin_remove",
    "plugin_update",
]

_OK: Final[int] = 0
_PROBLEM: Final[int] = 1
_USAGE: Final[int] = 2
_MAX_FILES_SHOWN: Final[int] = 40


async def plugin_install(
    invocation: Invocation, runtime: Runtime, console: Console, settings: Settings
) -> int:
    """``atrox plugin install SOURCE``: fetch, show, ask, install."""
    try:
        values = _options(invocation.options)
    except ValueError as exc:
        console.error(str(exc))
        return _USAGE
    if not runtime.stdin.isatty():
        console.error(
            "installing a plugin needs a person to approve it: run this in a terminal "
            "(there is no unattended install)"
        )
        return _PROBLEM
    config = settings.loaded.config
    installer = plugin_installer(config, env=runtime.env, cwd=runtime.cwd)
    console.err(clean_text(f"atrox: fetching {invocation.names[0]} ..."))
    plan = await installer.prepare(invocation.names[0])
    return await _approve(runtime, console, settings, plan, installer=installer, values=values)


async def plugin_update(
    invocation: Invocation, runtime: Runtime, console: Console, settings: Settings
) -> int:
    """``atrox plugin update NAME``: fetch again, show what changed, ask, install."""
    name = invocation.names[0]
    config = settings.loaded.config
    if plugin_store(config).get(name) is None:
        console.error(f"{name} is not installed (see `atrox plugin list`)")
        return _PROBLEM
    if not runtime.stdin.isatty():
        console.error("updating a plugin needs a person to approve it: run this in a terminal")
        return _PROBLEM
    installer = plugin_installer(config, env=runtime.env, cwd=runtime.cwd)
    console.err(clean_text(f"atrox: fetching {name} again ..."))
    plan = await installer.prepare_update(name)
    installed_ok = _installed_intact(settings, name)
    if plan.unchanged and installed_ok:
        installer.discard(plan)
        console.line(clean_text(f"{name} is up to date ({plan.digest[:16]})"))
        return _OK
    return await _approve(runtime, console, settings, plan, installer=installer, values={})


async def plugin_list(
    invocation: Invocation, runtime: Runtime, console: Console, settings: Settings
) -> int:
    """``atrox plugin list``: the installed plugins and their state."""
    store = plugin_store(settings.loaded.config)
    records = store.installed()
    active = await asyncio.to_thread(load_installed, store, env=runtime.env)
    loaded = {plugin.name: plugin for plugin in active.plugins}

    def state(name: str, enabled: bool) -> str:
        if not enabled:
            return "disabled"
        if name in active.changed:
            return "changed"
        return "active" if name in loaded else "failed"

    rows = [
        {
            "name": record.name,
            "version": record.version,
            "layout": record.layout,
            "state": state(record.name, record.enabled),
            "source": record.source,
            "commit": record.commit,
            "tree_hash": record.tree_hash,
            "components": list(record.summary),
        }
        for record in records
    ]
    if invocation.as_json:
        _dump(console, {"plugins": rows})
        return _OK
    if not rows:
        console.err("no plugins installed (`atrox plugin install SOURCE`)")
        return _OK
    table = [["NAME", "VERSION", "STATE", "LAYOUT", "SOURCE"]]
    table.extend(
        [
            record.name,
            visible(record.version) or "-",
            state(record.name, record.enabled),
            record.layout,
            visible(record.source),
        ]
        for record in records
    )
    _table(console, table)
    for name in active.changed:
        console.err(
            clean_text(
                f"atrox: {name} changed since you approved it and is off; review it with "
                f"`atrox plugin update {name}`"
            )
        )
    for problem in active.problems:
        console.err(clean_text(f"atrox: {problem.plugin} ({problem.where}): {problem.reason}"))
    return _OK


async def plugin_remove(
    invocation: Invocation, runtime: Runtime, console: Console, settings: Settings
) -> int:
    """``atrox plugin remove NAME``."""
    del runtime
    name = invocation.names[0]
    record, problem = await asyncio.to_thread(
        remove_plugin,
        settings.loaded.config,
        settings.workspace,
        name,
        keep_data=invocation.keep_data,
    )
    if record is None:
        console.error(f"{name} is not installed")
        return _PROBLEM
    console.line(clean_text(f"removed {name}"))
    _audit_warning(console, problem)
    return _OK


async def plugin_enable(
    invocation: Invocation, runtime: Runtime, console: Console, settings: Settings
) -> int:
    """``atrox plugin enable NAME``."""
    return await _toggle(invocation, console, settings, enabled=True)


async def plugin_disable(
    invocation: Invocation, runtime: Runtime, console: Console, settings: Settings
) -> int:
    """``atrox plugin disable NAME``."""
    return await _toggle(invocation, console, settings, enabled=False)


async def marketplace_add(
    invocation: Invocation, runtime: Runtime, console: Console, settings: Settings
) -> int:
    """``atrox plugin marketplace add SOURCE``."""
    installer = plugin_installer(settings.loaded.config, env=runtime.env, cwd=runtime.cwd)
    record, marketplace = await installer.add_marketplace(invocation.names[0])
    commit = f" at {record.commit[:12]}" if record.commit else ""
    console.line(
        clean_text(
            f"added marketplace {record.name}{commit}: {len(marketplace.plugins)} plugin"
            f"{'s' if len(marketplace.plugins) != 1 else ''}"
        )
    )
    for problem in marketplace.problems:
        console.err(clean_text(f"atrox: {problem}"))
    console.err(f"atrox: install one with `atrox plugin install NAME@{record.name}`")
    return _OK


async def marketplace_list(
    invocation: Invocation, runtime: Runtime, console: Console, settings: Settings
) -> int:
    """``atrox plugin marketplace list``."""
    installer = plugin_installer(settings.loaded.config, env=runtime.env, cwd=runtime.cwd)
    found = await asyncio.to_thread(installer.marketplaces)
    if invocation.as_json:
        _dump(
            console,
            {
                "marketplaces": [
                    {
                        "name": record.name,
                        "source": record.source,
                        "commit": record.commit,
                        "error": error,
                        "plugins": [
                            {
                                "name": entry.name,
                                "description": entry.description,
                                "version": entry.version,
                                "source": entry.source.describe(),
                            }
                            for entry in (market.plugins if market is not None else ())
                        ],
                        "problems": list(market.problems) if market is not None else [],
                    }
                    for record, market, error in found
                ]
            },
        )
        return _OK
    if not found:
        console.err("no marketplaces (`atrox plugin marketplace add SOURCE`)")
        return _OK
    for record, market, error in found:
        console.line(f"{record.name}  ({visible(record.source)})")
        if market is None:
            console.line(clean_text(f"    cannot be read: {error}"))
            continue
        for entry in market.plugins:
            text = f"    {entry.name}@{record.name}"
            if entry.description:
                text += f'  "{visible(entry.description)}"'
            console.line(text)
        for problem in market.problems:
            console.err(f"atrox: {record.name}: {visible(problem)}")
    return _OK


async def marketplace_remove(
    invocation: Invocation, runtime: Runtime, console: Console, settings: Settings
) -> int:
    """``atrox plugin marketplace remove NAME``."""
    installer = plugin_installer(settings.loaded.config, env=runtime.env, cwd=runtime.cwd)
    record = await asyncio.to_thread(installer.remove_marketplace, invocation.names[0])
    if record is None:
        console.error(f"{invocation.names[0]} is not an added marketplace")
        return _PROBLEM
    console.line(clean_text(f"removed marketplace {record.name} (installed plugins stay)"))
    return _OK


# --- internals ----------------------------------------------------------------------


async def _approve(  # noqa: PLR0913 - the parts of one approval
    runtime: Runtime,
    console: Console,
    settings: Settings,
    plan: InstallPlan,
    *,
    installer: PluginInstaller,
    values: Mapping[str, str],
) -> int:
    """Show ``plan``, ask for its options and the approval, install it if approved."""
    try:
        _show_plan(console, plan)
        secret = sorted(
            option.key
            for option in plan.plugin.manifest.user_config
            if option.sensitive and option.key in values
        )
        if secret:
            console.error(
                f"--set is refused for sensitive options ({', '.join(secret)}): it would "
                "stay in your shell history; enter the value when asked"
            )
            return _USAGE
        chosen = dict(values)
        kept = (
            {**plan.previous.user_config, **installer.store.secrets(plan.name)}
            if plan.previous is not None
            else {}
        )
        for option in plan.plugin.manifest.user_config:
            given = option.key in chosen or option.key in kept
            if given or option.default is not None or not option.required:
                continue
            answer = _ask_option(console, runtime.stdin, option)
            if not answer:
                console.error(f"the option {option.key} is required; nothing installed")
                return _PROBLEM
            chosen[option.key] = answer
        verb = "Update" if plan.previous is not None else "Install"
        console.out(f"{verb} {plan.name} with everything listed above? [y/N] ")
        if runtime.stdin.readline().strip().lower() not in ("y", "yes"):
            console.err("atrox: nothing installed")
            return _PROBLEM
        record, problem = await asyncio.to_thread(
            complete_install,
            settings.loaded.config,
            settings.workspace,
            installer=installer,
            plan=plan,
            approved_digest=plan.digest,
            user_config=chosen,
        )
    except PluginError as exc:
        console.error(str(exc))
        return _PROBLEM
    finally:
        installer.discard(plan)
    console.line(
        clean_text(
            f"{'updated' if plan.previous else 'installed'} {record.name} ({record.tree_hash[:16]})"
        )
    )
    _audit_warning(console, problem)
    return _OK


def _show_plan(console: Console, plan: InstallPlan) -> None:
    manifest = plan.plugin.manifest
    title = f"{plan.name} {visible(manifest.version)}".strip()
    console.line(f"Plugin   {title}  ({manifest.layout.value} layout)")
    if manifest.description:
        console.line(f'Says     "{visible(manifest.description)}"  (written by the plugin)')
    console.line(f"Source   {visible(plan.source)}")
    if plan.commit:
        console.line(f"Commit   {plan.commit}")
    console.line(f"Files    {len(plan.tree.entries)}, {plan.tree.total_bytes} bytes")
    console.line(f"Digest   {plan.digest}")
    if plan.previous is not None:
        console.line(f"Replaces {plan.previous.tree_hash}")
        for change, path in plan.file_changes[:_MAX_FILES_SHOWN]:
            console.line(f"  file {change:<8} {visible(path)}")
        if len(plan.file_changes) > _MAX_FILES_SHOWN:
            console.line(f"  ... and {len(plan.file_changes) - _MAX_FILES_SHOWN} more files")
        console.line("")
        console.line("Components added or changed:" if plan.added else "No new components.")
        for line in plan.added:
            console.line(f"  + {visible(line)}")
        for line in plan.removed:
            console.line(f"  - {visible(line)}")
    console.line("")
    console.line("Components and capabilities:" if plan.summary.lines else "No components.")
    for line in plan.summary.lines:
        console.line(f"  {visible(line)}")
    console.line(
        "Quoted text and names come from the plugin; \\n, \\t and <U+XXXX> mark "
        "characters it contains that would otherwise be invisible or break the line."
    )
    if plan.summary.runs_programs:
        kinds = " and ".join(sorted(HOST_CAPABILITIES))
        console.line("")
        console.line(f"Its {kinds} entries are programs that run on this machine with your rights.")
    for problem in plan.summary.problems:
        console.err(f"atrox: skipped or doubtful: {visible(problem)}")


def _ask_option(console: Console, stdin: TextIO, option: UserConfigOption) -> str:
    label = visible(option.title or option.key)
    about = f': "{visible(option.description)}"' if option.description else ""
    hidden = " (not shown as you type)" if option.sensitive and stdin is sys.stdin else ""
    console.out(f"{label} ({visible(option.key)}){about}{hidden}: ")
    if option.sensitive and stdin is sys.stdin:
        return getpass.getpass(prompt="").strip()
    return stdin.readline().strip()


def _installed_intact(settings: Settings, name: str) -> bool:
    store = plugin_store(settings.loaded.config)
    record = store.get(name)
    if record is None:
        return False
    try:
        return scan_tree(store.plugin_dir(record)).digest == record.tree_hash
    except PluginError:
        return False


async def _toggle(
    invocation: Invocation, console: Console, settings: Settings, *, enabled: bool
) -> int:
    name = invocation.names[0]
    record, problem = await asyncio.to_thread(
        set_plugin_enabled, settings.loaded.config, settings.workspace, name, enabled=enabled
    )
    if record is None:
        console.error(f"{name} is not installed")
        return _PROBLEM
    console.line(clean_text(f"{'enabled' if enabled else 'disabled'} {name}"))
    _audit_warning(console, problem)
    return _OK


def _options(pairs: tuple[str, ...]) -> dict[str, str]:
    values: dict[str, str] = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or not key.strip():
            raise ValueError(f"--set takes KEY=VALUE, not {pair!r}")
        values[key.strip()] = value
    return values


def _audit_warning(console: Console, problem: str | None) -> None:
    if problem is not None:
        console.err(f"atrox: warning: not recorded in the audit log: {problem}")


def _dump(console: Console, data: object) -> None:
    console.line(json.dumps(data, indent=2, ensure_ascii=False, default=str))


def _table(console: Console, rows: list[list[str]]) -> None:
    widths = [max(len(row[column]) for row in rows) for column in range(len(rows[0]))]
    for row in rows:
        cells = "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True))
        console.line(clean_text(cells.rstrip()))
