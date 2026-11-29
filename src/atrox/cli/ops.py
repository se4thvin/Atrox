"""The subcommands of :mod:`atrox.cli.opsargs`: MCP, hooks, plugins, undo, integrity ...

Each function takes the parsed :class:`~atrox.cli.args.Invocation`, the
:class:`~atrox.cli.runtime.Runtime` and the :class:`~atrox.cli.console.Console` and
returns the exit code: ``0`` on success, ``1`` when the subject is not in order (an
audit log that does not verify, nothing to undo, a server that failed), ``2`` for a
usage or configuration error. The work itself is done by ``atrox.app``; this module
only words it.
"""

import asyncio
import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import UTC, datetime
from types import MappingProxyType
from typing import Any, Final

from atrox.app.hooksctl import HookRow, approve_hooks, hooks_overview, pending_hooks
from atrox.app.hygiene import Hygiene
from atrox.app.integrityctl import (
    quarantine_listing,
    quarantined_version,
    restore_quarantined_version,
)
from atrox.app.mcpctl import (
    McpOverview,
    ServerRow,
    TrustOutcome,
    approve_servers,
    approve_tools,
    import_mcp_servers,
    login_server,
    mcp_overview,
    pending_servers,
    pending_tools,
    probe_servers,
    revoke_servers,
)
from atrox.app.mcppins import PendingTool
from atrox.app.memoryctl import garden_memory, memory_overview
from atrox.app.paths import AppPaths
from atrox.app.safetyctl import rewind_workspace, snapshot_diff, snapshots_overview, verify_audit
from atrox.app.skillsctl import find_skills
from atrox.cli.args import Invocation
from atrox.cli.console import Console
from atrox.cli.plugincmd import (
    marketplace_add,
    marketplace_list,
    marketplace_remove,
    plugin_disable,
    plugin_enable,
    plugin_install,
    plugin_list,
    plugin_remove,
    plugin_update,
)
from atrox.cli.render import clean_text
from atrox.cli.runtime import Runtime, Settings, load_settings
from atrox.core import AtroxError, ConfigError, NothingToUndo, SystemClock
from atrox.events import format_ts

__all__ = ["OPS_HANDLERS", "run_ops"]

_OK: Final[int] = 0
_PROBLEM: Final[int] = 1
_USAGE: Final[int] = 2
_PATCH_LINES: Final[int] = 400

Handler = Callable[[Invocation, Runtime, Console, Settings], Awaitable[int]]


async def run_ops(invocation: Invocation, runtime: Runtime, console: Console) -> int:
    """Run one of the subcommands of :data:`atrox.cli.opsargs.OPS_COMMANDS`."""
    try:
        settings = load_settings(invocation, runtime)
    except ConfigError as exc:
        console.error(str(exc))
        return _USAGE
    handler = OPS_HANDLERS[invocation.command]
    try:
        return await handler(invocation, runtime, console, settings)
    except NothingToUndo as exc:
        console.error(str(exc))
        return _PROBLEM
    except (AtroxError, OSError) as exc:
        console.error(str(exc))
        return _PROBLEM


def _dump(console: Console, data: Any) -> None:
    console.line(json.dumps(data, indent=2, ensure_ascii=False, default=str))


def _table(console: Console, rows: list[list[str]]) -> None:
    widths = [max(len(row[column]) for row in rows) for column in range(len(rows[0]))]
    for row in rows:
        console.line(
            clean_text(
                "  ".join(
                    cell.ljust(width) for cell, width in zip(row, widths, strict=True)
                ).rstrip()
            )
        )


# --- mcp ------------------------------------------------------------------------------


async def _mcp_list(
    invocation: Invocation, runtime: Runtime, console: Console, settings: Settings
) -> int:
    config = settings.loaded.config
    overview: McpOverview
    if invocation.probe:
        console.err("atrox: connecting to each usable server once ...")
        overview = await probe_servers(config, settings.workspace, env=runtime.env)
    else:
        overview = await asyncio.to_thread(
            mcp_overview, config, settings.workspace, env=runtime.env
        )
    if invocation.as_json:
        _dump(
            console,
            {
                "user_file": str(overview.user_file),
                "servers": [
                    {
                        "name": row.name,
                        "transport": row.transport,
                        "target": row.target,
                        "source": row.source,
                        "status": row.status,
                        "fingerprint": row.fingerprint or None,
                        "state": row.state or None,
                        "tools": row.tools if row.state else None,
                        "error": row.error or None,
                    }
                    for row in overview.servers
                ],
                "problems": list(overview.problems),
            },
        )
        return _OK
    for problem in overview.problems:
        console.err(clean_text(f"atrox: warning: {problem}"))
    if not overview.servers:
        console.err(f"no MCP servers (add them to {overview.user_file}, or `atrox mcp import`)")
        return _OK
    header = ["NAME", "STATUS", "TRANSPORT", "TARGET", "SOURCE"]
    if invocation.probe:
        header += ["STATE", "TOOLS"]
    rows = [header]
    for row in overview.servers:
        cells = [row.name, row.status, row.transport, row.target, row.source]
        if invocation.probe:
            cells += [row.state or "-", str(row.tools) if row.state else "-"]
        rows.append(cells)
    _table(console, rows)
    failed = [row for row in overview.servers if row.error]
    for row in failed:
        console.err(clean_text(f"atrox: {row.name}: {row.error}"))
    if any(row.status in ("pending", "changed") for row in overview.servers):
        console.err("atrox: project servers wait for approval: see `atrox mcp trust`")
    return _PROBLEM if failed else _OK


async def _mcp_import(
    invocation: Invocation, runtime: Runtime, console: Console, settings: Settings
) -> int:
    outcome = await asyncio.to_thread(
        import_mcp_servers,
        settings.loaded.config,
        settings.workspace,
        invocation.names[0],
        env=runtime.env,
        overwrite=invocation.overwrite,
        dry_run=invocation.dry_run,
    )
    for skipped in outcome.skipped:
        console.err(clean_text(f"atrox: skipped {skipped}"))
    if not outcome.added:
        kept = f" ({', '.join(outcome.existing)} already defined; --overwrite replaces)"
        console.line(
            f"nothing to import from {outcome.source}" + (kept if outcome.existing else "")
        )
        return _OK
    verb = "would add" if invocation.dry_run else "added"
    console.line(clean_text(f"{verb} from {outcome.source}: {', '.join(outcome.added)}"))
    if outcome.written is not None:
        console.line(f"written to {outcome.written}")
    return _OK


async def _mcp_trust(  # noqa: PLR0911 - one return per outcome
    invocation: Invocation, runtime: Runtime, console: Console, settings: Settings
) -> int:
    config, workspace = settings.loaded.config, settings.workspace
    if invocation.revoke:
        if not invocation.names and not invocation.everything:
            console.error("name the servers whose approval to take back, or give --all")
            return _USAGE
        outcome = await asyncio.to_thread(
            revoke_servers, config, workspace, invocation.names, everything=invocation.everything
        )
        return _report_trust(console, outcome, "approval taken back")
    if invocation.tool:
        return await _trust_tools(invocation, runtime, console, settings)
    rows = await asyncio.to_thread(pending_servers, config, workspace, env=runtime.env)
    tools = await asyncio.to_thread(pending_tools, config, workspace, env=runtime.env)
    if not invocation.names and not invocation.everything:
        return _show_pending(console, rows, tools)
    by_name = {row.name: row for row in rows}
    chosen = list(by_name) if invocation.everything else list(dict.fromkeys(invocation.names))
    unknown = [name for name in chosen if name not in by_name]
    shown = [by_name[name] for name in chosen if name in by_name]
    for name in unknown:
        console.err(clean_text(f"atrox: {name}: no such server waits here (see `atrox mcp list`)"))
    if not shown:
        console.err("atrox: nothing changed")
        return _PROBLEM
    approvals = _confirmed(
        invocation,
        runtime,
        console,
        {row.name: row.fingerprint for row in shown},
        lambda: _show_servers(console, shown),
    )
    if approvals is None:
        return _PROBLEM
    outcome = await asyncio.to_thread(
        approve_servers, config, workspace, approvals, env=runtime.env
    )
    code = _report_trust(console, outcome, "approved")
    return _PROBLEM if unknown else code


async def _trust_tools(
    invocation: Invocation, runtime: Runtime, console: Console, settings: Settings
) -> int:
    config, workspace = settings.loaded.config, settings.workspace
    changes = await asyncio.to_thread(pending_tools, config, workspace, env=runtime.env)
    by_tool = {change.tool: change for change in changes}
    chosen = list(by_tool) if invocation.everything else list(dict.fromkeys(invocation.names))
    if not chosen:
        return _show_pending(console, (), changes)
    unknown = [tool for tool in chosen if tool not in by_tool]
    shown = [by_tool[tool] for tool in chosen if tool in by_tool]
    for tool in unknown:
        console.err(clean_text(f"atrox: {tool}: no changed definition of it is waiting"))
    if not shown:
        return _PROBLEM

    def show() -> None:
        for change in shown:
            console.line(clean_text(f"{change.tool}  (MCP server `{change.server}`)"))
            console.line(f"    approved before  {change.approved or '-'}")
            console.line(f"    new definition   {change.proposed}")

    approvals = _confirmed(
        invocation, runtime, console, {change.tool: change.proposed for change in shown}, show
    )
    if approvals is None:
        return _PROBLEM
    outcome = await asyncio.to_thread(approve_tools, config, workspace, approvals, env=runtime.env)
    code = _report_trust(console, outcome, "approved")
    return _PROBLEM if unknown else code


def _confirmed(
    invocation: Invocation,
    runtime: Runtime,
    console: Console,
    shown: dict[str, str],
    show: Callable[[], None],
) -> dict[str, str] | None:
    """Show what would be approved and return ``{name: fingerprint shown}`` if confirmed.

    The approval carries the fingerprint that was displayed, so what is approved is
    what the user saw. Confirmed by ``--fingerprint`` (one name) or, on a terminal,
    by answering ``y``. ``None`` means nothing is to be approved.
    """
    show()
    if invocation.fingerprint is not None:
        if len(shown) != 1:
            console.error("--fingerprint goes with exactly one name")
            return None
        if not invocation.fingerprint.strip():
            # An empty value is not a fingerprint: it must never mean "what was shown".
            console.error("--fingerprint needs the fingerprint shown above")
            return None
        ((name, _),) = shown.items()
        # The fingerprint the user gives is what is approved; a definition that
        # is not that one any more is refused by the approval itself.
        return {name: invocation.fingerprint.strip()}
    if not runtime.stdin.isatty():
        console.error(
            "approving needs a confirmation: run this in a terminal, or pass the "
            "fingerprint shown above with --fingerprint"
        )
        return None
    console.out(f"Approve {len(shown)} definition{'s' if len(shown) != 1 else ''} as shown? [y/N] ")
    answer = runtime.stdin.readline().strip().lower()
    if answer not in ("y", "yes"):
        console.err("atrox: nothing approved")
        return None
    return shown


def _report_trust(
    console: Console, outcome: TrustOutcome, verb: str, again: str = "atrox mcp trust"
) -> int:
    if outcome.changed:
        console.line(clean_text(f"{verb}: {', '.join(outcome.changed)}"))
    for name in outcome.mismatched:
        console.err(
            clean_text(
                f"atrox: {name} changed after it was shown and was NOT approved; "
                f"review it again with `{again}`"
            )
        )
    for name in outcome.unknown:
        console.err(clean_text(f"atrox: {name}: nothing of that name waits for approval"))
    if outcome.audit_problem is not None:
        console.err(f"atrox: warning: not recorded in the audit log: {outcome.audit_problem}")
    if not outcome.changed:
        console.err("atrox: nothing changed")
    ok = outcome.changed and not outcome.unknown and not outcome.mismatched
    return _OK if ok else _PROBLEM


def _show_servers(console: Console, rows: "Sequence[ServerRow]") -> None:
    for row in rows:
        note = " (CHANGED since you approved it)" if row.status == "changed" else ""
        console.line(clean_text(f"{row.name}{note}  from {row.source}"))
        definition = json.dumps(row.definition, indent=2, ensure_ascii=False)
        for line in definition.splitlines():
            console.line(clean_text(f"    {line}"))
        console.line(f"    fingerprint {row.fingerprint}")


def _show_pending(
    console: Console, rows: "Sequence[ServerRow]", tools: "Sequence[PendingTool]"
) -> int:
    if not rows and not tools:
        console.line("no project MCP server or changed tool waits for approval")
        return _OK
    if rows:
        _show_servers(console, rows)
        console.line("")
        console.line("A project server runs on this machine as your user, outside the sandbox.")
        console.line("Approve one with `atrox mcp trust NAME` (or all with `--all`).")
    if tools:
        if rows:
            console.line("")
        console.line("Tools whose definition changed (disabled until approved):")
        for change in tools:
            console.line(
                clean_text(f"  {change.tool}  (server `{change.server}`) now {change.proposed}")
            )
        console.line("Approve with `atrox mcp trust --tool NAME` (or `--tool --all`).")
    return _OK


async def _mcp_login(
    invocation: Invocation, runtime: Runtime, console: Console, settings: Settings
) -> int:
    async def announce(server: str, url: str) -> None:
        console.line(clean_text(f"{server}: open this address to sign in:\n  {url}"))

    row = await login_server(
        settings.loaded.config,
        settings.workspace,
        invocation.names[0],
        env=runtime.env,
        announce=announce,
    )
    if row.error:
        console.error(clean_text(f"{row.name}: {row.error}"))
        return _PROBLEM
    console.line(clean_text(f"{row.name}: {row.state or 'connected'}, {row.tools} tools"))
    return _OK


# --- undo, rewind, snapshots ----------------------------------------------------------


# --- hooks ----------------------------------------------------------------------------


async def _hooks_list(
    invocation: Invocation, runtime: Runtime, console: Console, settings: Settings
) -> int:
    overview = await asyncio.to_thread(
        hooks_overview, settings.loaded.config, settings.workspace, env=runtime.env
    )
    if invocation.as_json:
        _dump(
            console,
            {
                "user_file": str(overview.user_file),
                "hooks": [
                    {
                        "id": row.id,
                        "event": row.event,
                        "matcher": row.matcher,
                        "command": row.command,
                        "source": row.source,
                        "status": row.status,
                        "fingerprint": row.fingerprint or None,
                        "scripts": list(row.scripts),
                    }
                    for row in overview.hooks
                ],
                "problems": list(overview.problems),
            },
        )
        return _OK
    for problem in overview.problems:
        console.err(clean_text(f"atrox: warning: {problem}"))
    if not overview.hooks:
        console.err(f"no hooks (add them to {overview.user_file})")
        return _OK
    rows = [["ID", "STATUS", "EVENT", "MATCHER", "COMMAND"]]
    rows.extend(
        [row.id, row.status, row.event, row.matcher or "*", _one_line(row.command, 60)]
        for row in overview.hooks
    )
    _table(console, rows)
    if any(row.status in ("pending", "changed") for row in overview.hooks):
        console.err("atrox: project hooks wait for approval: see `atrox hooks trust`")
    return _OK


async def _hooks_trust(
    invocation: Invocation, runtime: Runtime, console: Console, settings: Settings
) -> int:
    config, workspace = settings.loaded.config, settings.workspace
    rows = await asyncio.to_thread(pending_hooks, config, workspace, env=runtime.env)
    if not invocation.names and not invocation.everything:
        if not rows:
            console.line("no project hook waits for approval")
            return _OK
        _show_hooks(console, rows)
        console.line("")
        console.line("A project hook runs on this machine as your user, outside the sandbox.")
        console.line("Approve one with `atrox hooks trust ID` (or all with `--all`).")
        return _OK
    by_id = {row.id: row for row in rows}
    chosen = list(by_id) if invocation.everything else list(dict.fromkeys(invocation.names))
    unknown = [hook_id for hook_id in chosen if hook_id not in by_id]
    shown = [by_id[hook_id] for hook_id in chosen if hook_id in by_id]
    for hook_id in unknown:
        console.err(
            clean_text(f"atrox: {hook_id}: no such hook waits here (see `atrox hooks list`)")
        )
    if not shown:
        console.err("atrox: nothing changed")
        return _PROBLEM
    approvals = _confirmed(
        invocation,
        runtime,
        console,
        {row.id: row.fingerprint for row in shown},
        lambda: _show_hooks(console, shown),
    )
    if approvals is None:
        return _PROBLEM
    outcome = await asyncio.to_thread(approve_hooks, config, workspace, approvals, env=runtime.env)
    code = _report_trust(console, outcome, "approved", "atrox hooks trust")
    return _PROBLEM if unknown else code


def _show_hooks(console: Console, rows: "Sequence[HookRow]") -> None:
    for row in rows:
        note = " (CHANGED since you approved it)" if row.status == "changed" else ""
        console.line(clean_text(f"{row.id}{note}  from {row.source}"))
        console.line(clean_text(f"    on {row.event}, matcher {row.matcher or '*'}"))
        console.line(clean_text(f"    runs {row.command}"))
        for script in row.scripts:
            console.line(clean_text(f"    script {script} (its content is pinned too)"))
        console.line(f"    fingerprint {row.fingerprint}")


async def _rewind(
    invocation: Invocation, runtime: Runtime, console: Console, settings: Settings
) -> int:
    steps = invocation.steps if invocation.command == "rewind" and invocation.steps else 1
    result, restored, problem = await rewind_workspace(
        settings.loaded.config,
        settings.workspace,
        steps,
        force=invocation.force,
        env=runtime.env,
    )
    what = "the last write step" if steps == 1 else f"the last {steps} write steps"
    console.line(clean_text(f"undid {what}: the workspace is as {restored.reason}"))
    console.line(
        f"restored {result.restored} ({format_ts(restored.created)}); "
        f"the state before the undo is {result.undo_snapshot}"
    )
    if problem is not None:
        console.err(f"atrox: warning: not recorded in the audit log: {problem}")
    return _OK


async def _snapshots_list(
    invocation: Invocation, runtime: Runtime, console: Console, settings: Settings
) -> int:
    overview = await snapshots_overview(settings.loaded.config, settings.workspace, env=runtime.env)
    undoable = {snapshot_id: index for index, snapshot_id in enumerate(overview.undoable, 1)}
    if invocation.as_json:
        _dump(
            console,
            {
                "store": str(overview.store_dir),
                "size_bytes": overview.size.bytes if overview.size is not None else None,
                "snapshots": [
                    {
                        "id": snapshot.id,
                        "kind": snapshot.kind.value,
                        "reason": snapshot.reason,
                        "created": format_ts(snapshot.created),
                        "session_id": snapshot.session_id,
                        "tool_call_id": snapshot.tool_call_id,
                        "undo_steps": undoable.get(snapshot.id),
                    }
                    for snapshot in overview.snapshots
                ],
            },
        )
        return _OK
    if not overview.snapshots:
        console.err(f"no snapshots of {settings.workspace} yet")
        return _OK
    rows = [["SNAPSHOT", "CREATED (UTC)", "KIND", "UNDO", "REASON"]]
    rows.extend(
        [
            snapshot.id,
            format_ts(snapshot.created)[:19].replace("T", " "),
            snapshot.kind.value,
            f"rewind {undoable[snapshot.id]}" if snapshot.id in undoable else "",
            snapshot.reason,
        ]
        for snapshot in overview.snapshots
    )
    _table(console, rows)
    if overview.size is not None:
        console.err(
            f"atrox: {overview.size.snapshots} snapshots, "
            f"{overview.size.bytes / (1024 * 1024):.1f} MiB in {overview.store_dir}"
        )
    return _OK


async def _snapshots_diff(
    invocation: Invocation, runtime: Runtime, console: Console, settings: Settings
) -> int:
    if len(invocation.names) > 2:  # noqa: PLR2004 - "one or two"
        console.error("give one or two snapshots")
        return _USAGE
    second = invocation.names[1] if len(invocation.names) > 1 else None
    old, new, diff = await snapshot_diff(
        settings.loaded.config, settings.workspace, invocation.names[0], second, env=runtime.env
    )
    console.line(f"from {old.id} ({old.reason})")
    console.line(f"to   {new.id} ({new.reason})")
    if not diff.files:
        console.line("no changes")
        return _OK
    for change in diff.files:
        counts = (
            f"+{change.added} -{change.deleted}"
            if change.added is not None and change.deleted is not None
            else "binary"
        )
        console.line(clean_text(f"  {counts:>12}  {change.path}"))
    lines = diff.patch.splitlines()
    console.line("")
    for line in lines[:_PATCH_LINES]:
        console.line(clean_text(line))
    if diff.truncated or len(lines) > _PATCH_LINES:
        console.err("atrox: the patch was cut")
    return _OK


# --- audit ----------------------------------------------------------------------------


async def _audit_verify(
    invocation: Invocation, runtime: Runtime, console: Console, settings: Settings
) -> int:
    del runtime
    report = await asyncio.to_thread(verify_audit, settings.loaded.config)
    location = AppPaths.from_config(settings.loaded.config).audit
    if invocation.as_json:
        _dump(
            console,
            {
                "ok": report.ok,
                "log": str(location),
                "records": report.records,
                "last_seq": report.last_seq,
                "last_hash": report.last_hash,
                "issues": [
                    {"kind": str(issue.kind), "message": issue.message, "seq": issue.seq}
                    for issue in report.issues
                ],
                "recovered": [issue.message for issue in report.recovered],
            },
        )
        return _OK if report.ok else _PROBLEM
    for issue in report.recovered:
        console.err(clean_text(f"atrox: note: {issue.message}"))
    if report.ok:
        console.line(
            f"audit log ok: {report.records} records, chain intact up to seq {report.last_seq} "
            f"({location})"
        )
        return _OK
    console.line(f"audit log DAMAGED ({location}):")
    for issue in report.issues:
        where = f" (seq {issue.seq})" if issue.seq is not None else ""
        console.line(clean_text(f"  {issue.kind}: {issue.message}{where}"))
    return _PROBLEM


# --- integrity ------------------------------------------------------------------------


def _when(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, UTC).strftime("%Y-%m-%d %H:%M:%S UTC")


async def _integrity_list(
    invocation: Invocation, runtime: Runtime, console: Console, settings: Settings
) -> int:
    del runtime
    listing = await asyncio.to_thread(
        quarantine_listing, settings.loaded.config, settings.workspace
    )
    if invocation.as_json:
        _dump(
            console,
            {
                "files": [record.to_json() for record in listing.files],
                "dropped": listing.dropped,
                "limit": listing.limit,
            },
        )
        return _OK
    if not listing.files:
        console.line("no rejected versions are kept for this workspace")
    else:
        rows = [["ID", "PATH", "SIZE", "KEPT", "BY"]]
        for record in listing.files:
            rows.append(
                [
                    record.id,
                    record.path,
                    str(record.size),
                    _when(record.kept_at_ms),
                    record.tool or "-",
                ]
            )
        _table(console, rows)
    console.line(
        f"the newest {listing.limit} are kept; {listing.dropped} older ones were dropped"
        if listing.dropped
        else f"the newest {listing.limit} are kept, oldest dropped first"
    )
    return _OK


async def _integrity_show(
    invocation: Invocation, runtime: Runtime, console: Console, settings: Settings
) -> int:
    del runtime
    record, data = await asyncio.to_thread(
        quarantined_version, settings.loaded.config, settings.workspace, invocation.names[0]
    )
    console.line(
        clean_text(
            f"{record.id}: {record.path}, {record.size} bytes, sha256 {record.sha256}, "
            f"kept {_when(record.kept_at_ms)} ({record.reason or 'rejected'}"
            f"{', ' + record.tool if record.tool else ''})"
        )
    )
    console.line("")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        console.line(f"(binary content, {len(data)} bytes)")
        return _OK
    for line in text.splitlines()[:_PATCH_LINES]:
        console.line(clean_text(line))
    if len(text.splitlines()) > _PATCH_LINES:
        console.err("atrox: the content was cut")
    return _OK


async def _integrity_restore(
    invocation: Invocation, runtime: Runtime, console: Console, settings: Settings
) -> int:
    del runtime
    record = await asyncio.to_thread(
        restore_quarantined_version,
        settings.loaded.config,
        settings.workspace,
        invocation.names[0],
    )
    console.line(
        clean_text(
            f"restored {record.path} from {record.id}; recorded in the audit log, and the "
            "integrity check now takes this content as yours"
        )
    )
    return _OK


# --- memory ---------------------------------------------------------------------------


async def _memory_show(
    invocation: Invocation, runtime: Runtime, console: Console, settings: Settings
) -> int:
    del invocation, runtime
    overview = await asyncio.to_thread(memory_overview, settings.workspace)
    if not overview.exists:
        console.line(f"no memory yet ({overview.directory} does not exist)")
        return _OK
    console.line(
        f"{overview.directory}: {overview.notes} notes ({overview.active} active), "
        f"{overview.inbox} in the inbox, {overview.sessions} handoff entries"
    )
    console.line("")
    console.out(clean_text(overview.index.rstrip("\n") + "\n"))
    for problem in overview.invalid:
        console.err(clean_text(f"atrox: not a valid note: {problem}"))
    if overview.inbox:
        console.err(
            f"atrox: {overview.inbox} notes wait in {overview.directory / 'inbox'} "
            "(written by a session that read untrusted content)"
        )
    if overview.progress:
        console.line("")
        console.out(clean_text(overview.progress.rstrip("\n") + "\n"))
    return _OK


async def _memory_garden(
    invocation: Invocation, runtime: Runtime, console: Console, settings: Settings
) -> int:
    del runtime
    outcome = await asyncio.to_thread(garden_memory, settings.workspace, apply=invocation.apply)
    report = outcome.report
    console.line(clean_text(report.summary()))
    diff = report.diff()
    if diff:
        console.line("")
        console.out(clean_text(diff))
    if invocation.apply:
        console.line(f"\napplied: {outcome.applied} files changed")
    elif report.edits:
        console.err("atrox: nothing was changed; `atrox memory garden --apply` writes this")
    return _OK


# --- skills ---------------------------------------------------------------------------


async def _skills_list(
    invocation: Invocation, runtime: Runtime, console: Console, settings: Settings
) -> int:
    config = settings.loaded.config
    catalog = await asyncio.to_thread(
        find_skills,
        settings.workspace,
        atrox_home=AppPaths.from_config(config).home,
        project_trusted=settings.loaded.project_trusted,
        env=runtime.env,
    )
    if invocation.as_json:
        _dump(
            console,
            {
                "skills": [
                    {
                        "name": skill.name,
                        "description": skill.description,
                        "scope": str(skill.scope),
                        "source": skill.source,
                        "directory": str(skill.directory),
                        "model_invocable": skill.model_invocable,
                    }
                    for skill in catalog.skills
                ],
                "pending_trust": [pending.skill.name for pending in catalog.pending_trust],
                "problems": [
                    {"name": problem.name, "source": problem.source, "reason": problem.reason}
                    for problem in catalog.problems
                ],
            },
        )
        return _OK
    if catalog.skills:
        rows = [["NAME", "SOURCE", "DESCRIPTION"]]
        rows.extend(
            [
                skill.name + ("" if skill.model_invocable else " (user only)"),
                skill.source,
                _one_line(skill.description),
            ]
            for skill in catalog.skills
        )
        _table(console, rows)
    else:
        console.err("no skills")
    if catalog.pending_trust:
        names = ", ".join(pending.skill.name for pending in catalog.pending_trust)
        console.err(clean_text(f"atrox: held back, the project is not trusted: {names}"))
        console.err("atrox: `atrox trust` lets sessions use the project's skills")
    for problem in catalog.problems:
        console.err(
            clean_text(f"atrox: {problem.name or '?'} ({problem.source}): {problem.reason}")
        )
    if not config.skills.enabled:
        console.err("atrox: note: skills.enabled is false, so sessions use none of these")
    return _OK


async def _gc(
    invocation: Invocation, runtime: Runtime, console: Console, settings: Settings
) -> int:
    """``atrox gc``: the clean-up of ``[hygiene]`` (``atrox.app.hygiene``)."""
    clock = runtime.wiring.clock if runtime.wiring is not None and runtime.wiring.clock else None
    hygiene = Hygiene(
        settings.loaded.config,
        clock=clock if clock is not None else SystemClock(),
        workspaces=(settings.workspace,),
        env=runtime.env,
        runner=runtime.wiring.runner if runtime.wiring is not None else None,
        dry_run=invocation.dry_run,
    )
    report = await hygiene.collect()
    if invocation.as_json:
        _dump(console, report.to_json())
        return _PROBLEM if report.errors else _OK
    for item in report.removed:
        console.line(clean_text(f"{item.kind:<10} {item.why:<5} {item.size:>12}  {item.path}"))
    for path in report.rotated:
        console.line(clean_text(f"{'rotated':<10} {'size':<5} {'':>12}  {path}"))
    for name in report.archived:
        console.line(clean_text(f"{'archived':<10} {'size':<5} {'':>12}  audit/{name}"))
    for workspace, count, freed in report.snapshots:
        console.line(clean_text(f"{'snapshots':<10} {count:>5} {freed:>12}  {workspace}"))
    if report.live:
        console.line(f"kept {len(report.live)} file(s) a running session or supervisor holds")
    for error in report.errors:
        console.err(clean_text(f"atrox: warning: {error}"))
    for what in report.skipped:
        console.line(clean_text(f"not looked at: {what}"))
    console.line(clean_text(report.summary()))
    return _PROBLEM if report.errors else _OK


def _one_line(text: str, width: int = 80) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= width else flat[: width - 3] + "..."


OPS_HANDLERS: Final[Mapping[str, Handler]] = MappingProxyType(
    {
        "mcp.list": _mcp_list,
        "mcp.import": _mcp_import,
        "mcp.trust": _mcp_trust,
        "mcp.login": _mcp_login,
        "hooks.list": _hooks_list,
        "hooks.trust": _hooks_trust,
        "plugin.install": plugin_install,
        "plugin.list": plugin_list,
        "plugin.update": plugin_update,
        "plugin.remove": plugin_remove,
        "plugin.enable": plugin_enable,
        "plugin.disable": plugin_disable,
        "plugin.marketplace.add": marketplace_add,
        "plugin.marketplace.list": marketplace_list,
        "plugin.marketplace.remove": marketplace_remove,
        "undo": _rewind,
        "rewind": _rewind,
        "snapshots.list": _snapshots_list,
        "snapshots.diff": _snapshots_diff,
        "audit.verify": _audit_verify,
        "integrity.list": _integrity_list,
        "integrity.show": _integrity_show,
        "integrity.restore": _integrity_restore,
        "memory.show": _memory_show,
        "memory.garden": _memory_garden,
        "skills.list": _skills_list,
        "gc": _gc,
    }
)
"""The function behind each command name."""
