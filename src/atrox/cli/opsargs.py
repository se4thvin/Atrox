"""The parser of the subcommands that look after a workspace's extensions and safety net.

``atrox mcp``, ``hooks``, ``plugin``, ``undo``, ``rewind``, ``snapshots``, ``audit``,
``integrity``, ``memory``, ``skills`` and ``gc``. Kept apart from :mod:`atrox.cli.args`
so that module stays the grammar of running a task; like it, this module imports
nothing from ATROX's lower layers.

The grammar::

    atrox mcp list [--probe] [--json]
    atrox mcp import SOURCE [--overwrite] [--dry-run]
    atrox mcp trust [NAME ...] [--all] [--revoke] [--tool] [--fingerprint FP]
    atrox mcp login NAME
    atrox hooks list [--json]
    atrox hooks trust [ID ...] [--all] [--fingerprint FP]
    atrox plugin install SOURCE [--set KEY=VALUE ...]
    atrox plugin list [--json]
    atrox plugin update NAME
    atrox plugin remove NAME [--keep-data]
    atrox plugin enable|disable NAME
    atrox plugin marketplace add SOURCE
    atrox plugin marketplace list [--json]
    atrox plugin marketplace remove NAME
    atrox undo [--force]
    atrox rewind N [--force]
    atrox snapshots list [--json]
    atrox snapshots diff SNAPSHOT [OTHER]
    atrox audit verify [--json]
    atrox integrity list [--json]
    atrox integrity show ID
    atrox integrity restore ID
    atrox memory show
    atrox memory garden [--apply]
    atrox skills list [--json]
    atrox gc [--dry-run] [--json]
"""

import argparse
from collections.abc import Callable, Mapping
from typing import Any, Final

__all__ = ["OPS_COMMANDS", "add_ops_commands", "ops_command", "ops_values"]

OPS_COMMANDS: Final[frozenset[str]] = frozenset(
    {
        "mcp.list",
        "mcp.import",
        "mcp.trust",
        "mcp.login",
        "hooks.list",
        "hooks.trust",
        "plugin.install",
        "plugin.list",
        "plugin.update",
        "plugin.remove",
        "plugin.enable",
        "plugin.disable",
        "plugin.marketplace.add",
        "plugin.marketplace.list",
        "plugin.marketplace.remove",
        "undo",
        "rewind",
        "snapshots.list",
        "snapshots.diff",
        "audit.verify",
        "integrity.list",
        "integrity.show",
        "integrity.restore",
        "memory.show",
        "memory.garden",
        "skills.list",
        "gc",
    }
)
"""The :attr:`~atrox.cli.args.Invocation.command` values of these subcommands."""

_GROUPS_WITHOUT_ACTION: Final[frozenset[str]] = frozenset({"undo", "rewind", "gc"})

AddOptions = Callable[[argparse.ArgumentParser], None]
"""Adds the configuration options (``--workspace``, ``--model`` ...) to a parser."""


def _steps(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a whole number: {text!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def _json_flag(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--json", dest="as_json", action="store_true", help="one JSON object")


def _force_flag(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--force",
        action="store_true",
        help="also overwrite files that are in the way although no snapshot holds them "
        "(their content is lost)",
    )


def add_ops_commands(commands: Any, add_config_options: AddOptions) -> None:
    """Add the subcommands of this module to ``commands`` (``add_subparsers()``)."""
    _add_mcp(commands, add_config_options)
    _add_hooks(commands, add_config_options)
    _add_plugin(commands, add_config_options)

    undo = commands.add_parser(
        "undo",
        help="restore the workspace to before the last write step of the agent",
        description="Restore the workspace to the snapshot taken before the agent's last "
        "write step (an edit, a write, a shell command ...). The undo is itself "
        "undoable: the state it replaces is snapshotted first.",
        allow_abbrev=False,
    )
    _force_flag(undo)
    add_config_options(undo)
    rewind = commands.add_parser(
        "rewind",
        help="undo the last N write steps at once",
        allow_abbrev=False,
    )
    rewind.add_argument("steps", metavar="N", type=_steps, help="how many write steps")
    _force_flag(rewind)
    add_config_options(rewind)

    gc = commands.add_parser(
        "gc",
        help="remove old traces, sessions, spilled output and snapshots ([hygiene] limits)",
        description="Clean up what grows without bound over days of work: traces, session "
        "files, spilled tool output (.agent/logs/out), goal logs, snapshots, old "
        "quarantined versions and leftover temporary files, by the limits of [hygiene]. "
        "The audit log is archived, never deleted. Nothing a running session or "
        "supervisor holds is touched.",
        allow_abbrev=False,
    )
    gc.add_argument("--dry-run", action="store_true", help="only say what would be removed")
    gc.add_argument("--json", dest="as_json", action="store_true", help="one JSON object")
    add_config_options(gc)

    snapshots = commands.add_parser(
        "snapshots", help="list and compare the workspace's snapshots", allow_abbrev=False
    )
    snapshots_sub = snapshots.add_subparsers(dest="action", metavar="ACTION", required=True)
    listing = snapshots_sub.add_parser("list", help="every snapshot, newest last")
    _json_flag(listing)
    add_config_options(listing)
    diff = snapshots_sub.add_parser(
        "diff",
        help="what changed between two snapshots (default: between one and the next)",
        allow_abbrev=False,
    )
    diff.add_argument("names", metavar="SNAPSHOT", nargs="+", help="one or two snapshot ids")
    add_config_options(diff)

    audit = commands.add_parser("audit", help="check the audit log", allow_abbrev=False)
    audit_sub = audit.add_subparsers(dest="action", metavar="ACTION", required=True)
    verify = audit_sub.add_parser(
        "verify", help="check every record and the hash chain of the audit log"
    )
    _json_flag(verify)
    add_config_options(verify)
    _add_integrity(commands, add_config_options)

    memory = commands.add_parser(
        "memory", help="show and clean up the workspace's memory (.agent/)", allow_abbrev=False
    )
    memory_sub = memory.add_subparsers(dest="action", metavar="ACTION", required=True)
    add_config_options(memory_sub.add_parser("show", help="the memory index, inbox and handoff"))
    garden = memory_sub.add_parser(
        "garden", help="find superseded, duplicate and stale notes and propose a clean-up"
    )
    garden.add_argument("--apply", action="store_true", help="write the proposed changes")
    add_config_options(garden)

    skills = commands.add_parser("skills", help="list the Agent Skills", allow_abbrev=False)
    skills_sub = skills.add_subparsers(dest="action", metavar="ACTION", required=True)
    skills_list = skills_sub.add_parser(
        "list", help="the skills a session here would have, and those held back"
    )
    _json_flag(skills_list)
    add_config_options(skills_list)


def _add_mcp(commands: Any, add_config_options: AddOptions) -> None:
    mcp = commands.add_parser("mcp", help="manage MCP servers", allow_abbrev=False)
    mcp_sub = mcp.add_subparsers(dest="action", metavar="ACTION", required=True)
    listing = mcp_sub.add_parser("list", help="the configured servers", allow_abbrev=False)
    listing.add_argument(
        "--probe", action="store_true", help="connect to each usable server and count its tools"
    )
    _json_flag(listing)
    add_config_options(listing)
    importing = mcp_sub.add_parser(
        "import",
        help="copy the servers of another tool into ~/.atrox/mcp.json",
        allow_abbrev=False,
    )
    importing.add_argument(
        "names", metavar="SOURCE", nargs=1, help="claude, codex, cursor, goose or lmstudio"
    )
    importing.add_argument(
        "--overwrite", action="store_true", help="replace servers of the same name"
    )
    importing.add_argument("--dry-run", action="store_true", help="show what would be added")
    add_config_options(importing)
    trust = mcp_sub.add_parser(
        "trust",
        help="approve servers defined by this project (without names: show them)",
        description="Project servers (.mcp.json) run only after you approve their exact "
        "definition. Without a name this lists what waits, with the definition each "
        "approval would pin.",
        allow_abbrev=False,
    )
    trust.add_argument("names", metavar="NAME", nargs="*", help="the servers to approve")
    trust.add_argument("--all", dest="everything", action="store_true", help="every waiting server")
    trust.add_argument("--revoke", action="store_true", help="take approvals back")
    trust.add_argument(
        "--tool",
        action="store_true",
        help="the names are tools whose definition changed (disabled until approved)",
    )
    trust.add_argument(
        "--fingerprint",
        metavar="FP",
        default=None,
        help="approve without a prompt: the fingerprint (or tool definition hash) shown "
        "by `atrox mcp trust`; refused if the definition is not that one any more",
    )
    add_config_options(trust)
    login = mcp_sub.add_parser(
        "login", help="connect to a server and complete its OAuth sign-in", allow_abbrev=False
    )
    login.add_argument("names", metavar="NAME", nargs=1, help="the server")
    add_config_options(login)


def _add_hooks(commands: Any, add_config_options: AddOptions) -> None:
    hooks = commands.add_parser("hooks", help="manage lifecycle hooks", allow_abbrev=False)
    hooks_sub = hooks.add_subparsers(dest="action", metavar="ACTION", required=True)
    listing = hooks_sub.add_parser(
        "list", help="the configured hooks and their status", allow_abbrev=False
    )
    _json_flag(listing)
    add_config_options(listing)
    trust = hooks_sub.add_parser(
        "trust",
        help="approve hooks defined by this project (without ids: show them)",
        description="Project hooks (.claude/settings.json, .codex/hooks.json, "
        ".atrox/hooks.json) run on this machine only after you approve their exact "
        "definition and the scripts they run. Without an id this lists what waits.",
        allow_abbrev=False,
    )
    trust.add_argument("names", metavar="ID", nargs="*", help="the hooks to approve")
    trust.add_argument("--all", dest="everything", action="store_true", help="every waiting hook")
    trust.add_argument(
        "--fingerprint",
        metavar="FP",
        default=None,
        help="approve without a prompt: the fingerprint shown by `atrox hooks trust`; "
        "refused if the definition or a script is not that one any more",
    )
    add_config_options(trust)


def _add_plugin(commands: Any, add_config_options: AddOptions) -> None:
    plugin = commands.add_parser(
        "plugin",
        help="install and manage plugins and marketplaces",
        description="Plugins bundle skills, MCP servers, hooks, slash commands and "
        "subagents (Agent Plugins 1.0, Claude Code and Codex layouts). Installing always "
        "shows every component and asks; a plugin whose files change afterwards is off "
        "until you approve it again with `atrox plugin update`.",
        allow_abbrev=False,
    )
    plugin_sub = plugin.add_subparsers(dest="action", metavar="ACTION", required=True)
    install = plugin_sub.add_parser(
        "install",
        help="fetch a plugin, show what it adds and install it if you approve",
        description="SOURCE is a directory, a git URL (optionally #branch, #tag or "
        "#commit), github:owner/repo[#ref], or a plugin of an added marketplace: "
        "marketplace:NAME, NAME@MARKETPLACE. Needs a terminal: a person approves it.",
        allow_abbrev=False,
    )
    install.add_argument("names", metavar="SOURCE", nargs=1, help="where the plugin is")
    install.add_argument(
        "--set",
        dest="options",
        metavar="KEY=VALUE",
        action="append",
        default=[],
        help="a value for one of the plugin's options (repeatable)",
    )
    add_config_options(install)
    listing = plugin_sub.add_parser("list", help="the installed plugins", allow_abbrev=False)
    _json_flag(listing)
    add_config_options(listing)
    update = plugin_sub.add_parser(
        "update",
        help="fetch a plugin again, show what changed and install it if you approve",
        allow_abbrev=False,
    )
    update.add_argument("names", metavar="NAME", nargs=1, help="the plugin")
    add_config_options(update)
    remove = plugin_sub.add_parser("remove", help="uninstall a plugin", allow_abbrev=False)
    remove.add_argument("names", metavar="NAME", nargs=1, help="the plugin")
    remove.add_argument(
        "--keep-data", action="store_true", help="keep its data directory (${PLUGIN_DATA})"
    )
    add_config_options(remove)
    for action, text in (("enable", "turn a plugin on"), ("disable", "turn a plugin off")):
        toggle = plugin_sub.add_parser(action, help=text, allow_abbrev=False)
        toggle.add_argument("names", metavar="NAME", nargs=1, help="the plugin")
        add_config_options(toggle)
    market = plugin_sub.add_parser(
        "marketplace", help="add, list and remove plugin marketplaces", allow_abbrev=False
    )
    market_sub = market.add_subparsers(dest="sub_action", metavar="ACTION", required=True)
    add = market_sub.add_parser(
        "add",
        help="add a marketplace (a directory or a git URL); adding it again refreshes it",
        allow_abbrev=False,
    )
    add.add_argument("names", metavar="SOURCE", nargs=1, help="where the marketplace is")
    add_config_options(add)
    market_list = market_sub.add_parser(
        "list", help="the marketplaces and the plugins they offer", allow_abbrev=False
    )
    _json_flag(market_list)
    add_config_options(market_list)
    market_remove = market_sub.add_parser("remove", help="forget a marketplace", allow_abbrev=False)
    market_remove.add_argument("names", metavar="NAME", nargs=1, help="the marketplace")
    add_config_options(market_remove)


def _add_integrity(commands: Any, add_config_options: AddOptions) -> None:
    integrity = commands.add_parser(
        "integrity",
        help="the versions of protected files the integrity check rejected",
        description="When ATROX undoes a change to a host-executed or instruction file "
        "(git hooks and config, .vscode, AGENTS.md ...) that nobody approved, it keeps the "
        "rejected version. The newest 256 are kept; older ones are dropped.",
        allow_abbrev=False,
    )
    sub = integrity.add_subparsers(dest="action", metavar="ACTION", required=True)
    listing = sub.add_parser("list", help="every kept version, oldest first")
    _json_flag(listing)
    add_config_options(listing)
    show = sub.add_parser("show", help="print a kept version", allow_abbrev=False)
    show.add_argument("names", metavar="ID", nargs=1, help="the version (q0001 ...)")
    add_config_options(show)
    restore = sub.add_parser(
        "restore",
        help="put a kept version back at its path (recorded in the audit log)",
        allow_abbrev=False,
    )
    restore.add_argument("names", metavar="ID", nargs=1, help="the version (q0001 ...)")
    add_config_options(restore)


def ops_command(group: str, action: str | None, sub_action: str | None = None) -> str | None:
    """Return the command name of ``group``/``action``, or ``None`` if not one of these.

    ``sub_action`` is the third word of ``atrox plugin marketplace add|list|remove``.
    """
    command = group if group in _GROUPS_WITHOUT_ACTION else f"{group}.{action}"
    if sub_action is not None:
        command = f"{command}.{sub_action}"
    return command if command in OPS_COMMANDS else None


def ops_values(values: Mapping[str, Any]) -> dict[str, Any]:
    """Pick the parsed values these subcommands add to an ``Invocation``."""
    names = values.get("names") or ()
    return {
        "names": tuple(str(name) for name in names),
        "steps": values.get("steps"),
        "force": bool(values.get("force")),
        "probe": bool(values.get("probe")),
        "apply": bool(values.get("apply")),
        "overwrite": bool(values.get("overwrite")),
        "dry_run": bool(values.get("dry_run")),
        "everything": bool(values.get("everything")),
        "revoke": bool(values.get("revoke")),
        "tool": bool(values.get("tool")),
        "fingerprint": values.get("fingerprint"),
        "options": tuple(str(option) for option in values.get("options") or ()),
        "keep_data": bool(values.get("keep_data")),
    }
