"""The subcommands: ``sessions``, ``config show``, ``sandbox`` and ``doctor``.

Each function takes the parsed :class:`~atrox.cli.args.Invocation`, the
:class:`~atrox.cli.runtime.Runtime` and the :class:`~atrox.cli.console.Console`, and
returns the process exit code: ``0`` on success, ``1`` when the command's subject is
not in order (a failing ``doctor`` check, a sandbox that will not start), ``2`` for
a usage or configuration error.
"""

import json
import tomllib
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final

from atrox.app import (
    AppPaths,
    CheckStatus,
    TrustStore,
    find_session,
    fork_session,
    list_sessions,
    load_session,
    run_doctor,
    sandbox_down,
    sandbox_status,
    sandbox_up,
)
from atrox.app.trust import fingerprint, read_project_config
from atrox.cli.args import Invocation
from atrox.cli.console import Console, Style
from atrox.cli.render import clean_text
from atrox.cli.runtime import Runtime, Settings, load_settings
from atrox.core import (
    AssistantMessage,
    AtroxError,
    ConfigError,
    LoadedConfig,
    Message,
    SandboxConfig,
    SystemClock,
    ToolMessage,
    load_config,
)
from atrox.events import format_ts
from atrox.sandbox import container_name_for
from atrox.sandbox.interactive import run_attached, shell_argv

__all__ = [
    "config_show",
    "doctor",
    "format_config",
    "sandbox_command",
    "sessions_fork",
    "sessions_list",
    "sessions_show",
    "trust_command",
]

_OK: Final[int] = 0
_PROBLEM: Final[int] = 1
_USAGE: Final[int] = 2
_PREVIEW_CHARS: Final[int] = 100
_KIB: Final[int] = 1024


def _settings(invocation: Invocation, runtime: Runtime, console: Console) -> Settings | None:
    """Load the configuration, reporting a failure; ``None`` means "exit 2"."""
    try:
        return load_settings(invocation, runtime)
    except ConfigError as exc:
        console.error(str(exc))
        return None


# --- sessions -------------------------------------------------------------------------


def sessions_list(invocation: Invocation, runtime: Runtime, console: Console) -> int:
    """``atrox sessions list``: the stored sessions, most recently used first."""
    settings = _settings(invocation, runtime, console)
    if settings is None:
        return _USAGE
    paths = AppPaths.from_config(settings.loaded.config)
    workspace = None if invocation.all_workspaces else settings.workspace
    sessions = list_sessions(paths, workspace=workspace)
    if invocation.as_json:
        console.line(
            json.dumps(
                [
                    {
                        "session_id": s.session_id,
                        "created_at": s.created_at,
                        "modified": s.modified.isoformat(),
                        "model": s.model,
                        "workspace": s.workspace,
                        "parent_session_id": s.parent_session_id,
                        "size_bytes": s.size_bytes,
                    }
                    for s in sessions
                ],
                indent=2,
            )
        )
        return _OK
    if not sessions:
        where = "" if invocation.all_workspaces else f" for {settings.workspace} (try --all)"
        console.err(f"no sessions{where}")
        return _OK
    rows = [["SESSION", "LAST USED (UTC)", "MODEL", "SIZE"]]
    if invocation.all_workspaces:
        rows[0].append("WORKSPACE")
    for s in sessions:
        row = [
            s.session_id + (" (fork)" if s.parent_session_id else ""),
            s.modified.strftime("%Y-%m-%d %H:%M"),
            s.model,
            f"{max(1, s.size_bytes // _KIB)} KiB",
        ]
        if invocation.all_workspaces:
            row.append(s.workspace or "-")
        rows.append(row)
    _table(console, rows)
    return _OK


def sessions_show(invocation: Invocation, runtime: Runtime, console: Console) -> int:
    """``atrox sessions show ID``: a session's facts, turns and messages in brief."""
    settings = _settings(invocation, runtime, console)
    if settings is None:
        return _USAGE
    paths = AppPaths.from_config(settings.loaded.config)
    try:
        stored = load_session(paths, find_session(paths, invocation.session or ""))
    except AtroxError as exc:
        console.error(str(exc))
        return _USAGE
    header = stored.header
    if invocation.as_json:
        console.line(
            json.dumps(
                {
                    "session_id": header.session_id,
                    "created_at": header.created_at,
                    "model": header.model,
                    "profile": header.profile,
                    "workspace": header.workspace,
                    "parent_session_id": header.parent_session_id,
                    "forked_at_message": header.forked_at_message,
                    "tools": [spec.name for spec in header.prefix.tools],
                    "next_seq": stored.next_seq,
                    "turns": [
                        {
                            "turn_id": turn.turn_id,
                            "reason": turn.reason,
                            "state": turn.state,
                            "steps": turn.steps,
                            "input_tokens": turn.input_tokens,
                            "output_tokens": turn.output_tokens,
                        }
                        for turn in stored.turns
                    ],
                    "messages": [m.model_dump(mode="json") for m in stored.messages],
                },
                indent=2,
            )
        )
        return _OK
    console.line(f"session   {header.session_id}")
    console.line(f"created   {header.created_at}")
    console.line(
        f"model     {header.model}" + (f" (profile {header.profile})" if header.profile else "")
    )
    console.line(f"workspace {header.workspace or '-'}")
    if header.parent_session_id:
        console.line(
            f"forked    from {header.parent_session_id} at message {header.forked_at_message}"
        )
    console.line(f"tools     {', '.join(spec.name for spec in header.prefix.tools)}")
    console.line(f"turns     {len(stored.turns)}")
    for number, turn in enumerate(stored.turns, start=1):
        console.line(
            f"  {number}. {turn.reason}: {turn.steps} steps, "
            f"{turn.input_tokens:,} in / {turn.output_tokens:,} out tokens"
        )
    console.line(f"messages  {len(stored.messages)}")
    for index, message in enumerate(stored.messages):
        console.line(f"  {index:>3} {_describe_message(message)}")
    if stored.turns and stored.turns[-1].state == "interrupted":
        console.err(
            f"the last turn was interrupted; continue it with: atrox --resume {header.session_id}"
        )
    return _OK


def sessions_fork(invocation: Invocation, runtime: Runtime, console: Console) -> int:
    """``atrox sessions fork ID [--at N]``: copy a session and print the new id."""
    settings = _settings(invocation, runtime, console)
    if settings is None:
        return _USAGE
    paths = AppPaths.from_config(settings.loaded.config)
    try:
        source = find_session(paths, invocation.session or "")
        forked = fork_session(paths, source, upto=invocation.at)
    except AtroxError as exc:
        console.error(str(exc))
        return _USAGE
    console.line(forked.header.session_id)
    console.err(
        f"forked {source} with {len(forked.messages)} messages; continue it with: "
        f'atrox --resume {forked.header.session_id} -p "..."'
    )
    return _OK


def _describe_message(message: Message) -> str:
    if isinstance(message, AssistantMessage):
        calls = ", ".join(call.name for call in message.tool_calls)
        text = _brief(message.text)
        return "assistant " + " ".join(
            part for part in (text, f"[calls: {calls}]" if calls else "") if part
        )
    if isinstance(message, ToolMessage):
        return f"tool      {'(error) ' if message.is_error else ''}{_brief(message.text)}"
    return f"{message.role:<9} {_brief(message.text)}"


def _brief(text: str) -> str:
    lines = clean_text(text).strip().splitlines()
    if not lines:
        return ""
    first = lines[0].strip()
    cut = first[: _PREVIEW_CHARS - 3] + "..." if len(first) > _PREVIEW_CHARS else first
    return cut + (" ..." if len(lines) > 1 and not cut.endswith("...") else "")


def _table(console: Console, rows: list[list[str]]) -> None:
    widths = [max(len(row[column]) for row in rows) for column in range(len(rows[0]))]
    for row in rows:
        console.line(
            "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip()
        )


# --- config ---------------------------------------------------------------------------


def config_show(invocation: Invocation, runtime: Runtime, console: Console) -> int:
    """``atrox config show [--sources]``: the effective configuration."""
    settings = _settings(invocation, runtime, console)
    if settings is None:
        return _USAGE
    loaded = settings.loaded
    if invocation.as_json:
        console.line(
            json.dumps(
                {
                    "config": loaded.config.model_dump(mode="json"),
                    "sources": dict(loaded.sources),
                    "ignored": [
                        {"key": item.key, "source": item.source, "reason": item.reason}
                        for item in loaded.ignored
                    ],
                    "user_config": str(loaded.user_config) if loaded.user_config else None,
                    "project_config": str(loaded.project_config) if loaded.project_config else None,
                    "project_trusted": loaded.project_trusted,
                    "trust": settings.trust,
                },
                indent=2,
            )
        )
        return _OK
    console.out(format_config(loaded, sources=invocation.sources, trust=settings.trust))
    if loaded.ignored and not invocation.sources:
        keys = ", ".join(item.key for item in loaded.ignored)
        console.err(
            f"atrox: warning: ignored from the untrusted project config: {keys} "
            "(see `atrox config show --sources`; `atrox trust` applies them)"
        )
    return _OK


_TRUST_NOTES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "flag": "trusted for this run: --trust-project",
        "stored": "trusted: atrox trust",
        "changed": "untrusted: it changed since `atrox trust`",
        "none": "untrusted",
    }
)


def format_config(loaded: LoadedConfig, *, sources: bool, trust: str = "none") -> str:
    """Return the configuration as TOML text.

    With ``sources``, every value is followed by a comment naming where it comes
    from, the files that were looked at are listed first (with why the project
    file is or is not trusted, ``Settings.trust``), and the settings that were
    ignored are listed last (as comments, so the text stays valid TOML).
    """
    lines: list[str] = []
    if sources:
        lines.append("# Sources, weakest first: defaults, user config, project config,")
        lines.append("# environment (ATROX_<SECTION>__<KEY>), command line.")
        lines.append(f"# user config:    {_file_note(loaded.user_config)}")
        note = _TRUST_NOTES.get(trust, trust)
        lines.append(f"# project config: {_file_note(loaded.project_config)} [{note}]")
        lines.append("")
    _format_table(
        loaded.config.model_dump(mode="json"), "", loaded.sources if sources else None, lines
    )
    if sources and loaded.ignored:
        lines.append("")
        lines.append("# Ignored settings (not applied):")
        lines.extend(
            f"#   {item.key}  from {item.source}: {item.reason}" for item in loaded.ignored
        )
        lines.append("# Set them in the user config, or trust the project: atrox trust")
    return "\n".join(lines).rstrip("\n") + "\n"


def _file_note(path: Path | None) -> str:
    if path is None:
        return "(same as the user config)"
    return f"{path}" + ("" if path.is_file() else " (not found)")


def _format_table(
    table: Mapping[str, Any], prefix: str, sources: Mapping[str, str] | None, lines: list[str]
) -> None:
    scalars = {key: value for key, value in table.items() if not isinstance(value, dict)}
    tables = {key: value for key, value in table.items() if isinstance(value, dict)}
    if prefix and scalars:
        if lines and lines[-1] != "":
            lines.append("")
        lines.append(f"[{prefix[:-1]}]")
    entries = [(key, _toml_value(key, value)) for key, value in scalars.items()]
    width = max((len(text) for _, text in entries), default=0)
    for key, text in entries:
        if sources is None:
            lines.append(text)
        else:
            lines.append(f"{text.ljust(width)}  # {sources.get(prefix + key, 'default')}")
    for key, value in tables.items():
        _format_table(value, f"{prefix}{key}.", sources, lines)


def _toml_value(key: str, value: object) -> str:
    if value is None:
        # TOML has no null: an unset key is simply absent.
        return f"# {key} is not set"
    if isinstance(value, bool):
        return f"{key} = {'true' if value else 'false'}"
    return f"{key} = {_toml_literal(value)}"


def _toml_literal(value: object) -> str:
    """Return ``value`` as a TOML value (arrays and inline tables included)."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float):
        return str(value)
    if isinstance(value, list | tuple):
        return "[" + ", ".join(_toml_literal(item) for item in value) + "]"
    if isinstance(value, dict):
        items = (
            f"{name} = {_toml_literal(item)}" for name, item in value.items() if item is not None
        )
        return "{ " + ", ".join(items) + " }"
    return json.dumps(str(value), ensure_ascii=False)


# --- trust ----------------------------------------------------------------------------


def trust_command(invocation: Invocation, runtime: Runtime, console: Console) -> int:
    """``atrox trust [DIR]``, ``atrox trust --list`` and ``atrox trust --revoke [DIR]``.

    Trusting is always the user's explicit act: this command is the only thing
    that writes the trust store.
    """
    try:
        # Loaded without the project's restricted settings, whatever the store says:
        # what is listed as "now applies" is exactly what trusting changes.
        settings = load_settings(invocation, runtime)
        store = TrustStore(AppPaths.from_config(settings.loaded.config).trust_file)
        action = invocation.command.removeprefix("trust.")
        if action == "list":
            return _trust_list(store, console, as_json=invocation.as_json)
        target = (invocation.path or settings.project_dir).resolve()
        if action == "revoke":
            if store.revoke(target):
                console.line(f"no longer trusted: {target}")
                return _OK
            console.error(f"{target} is not a trusted project (see `atrox trust --list`)")
            return _PROBLEM
        # One read: the settings shown below and the recorded hash are of the
        # same bytes.
        content = read_project_config(target)
        before = load_config(
            project_dir=target,
            user_config=runtime.user_config,
            env=runtime.env,
            project_content=content,
        )
        after = load_config(
            project_dir=target,
            user_config=runtime.user_config,
            env=runtime.env,
            project_content=content,
            project_trusted=True,
        )
        values = _flatten(tomllib.loads(content.decode("utf-8")))
        entry = store.trust(target, format_ts(SystemClock().now()), fingerprint(content))
    except (AtroxError, OSError) as exc:
        console.error(str(exc))
        return _USAGE
    console.line(f"trusted: {entry.path}")
    never = {item.key for item in after.ignored}
    applied = [item for item in before.ignored if item.key not in never]
    if applied:
        console.line("these settings of its .atrox/config.toml now apply:")
        for item in applied:
            shown = json.dumps(values.get(item.key), ensure_ascii=False, default=str)
            console.line(clean_text(f"  {item.key} = {shown}"))
    else:
        console.line("its .atrox/config.toml has no security-sensitive settings right now")
    if never:
        # The master switch, the sandbox choice and the permission mode are the
        # user's alone; trusting a project does not hand them over.
        console.line("these stay ignored (set them in your own config or on the command line):")
        for key in sorted(never):
            console.line(clean_text(f"  {key}"))
    console.err(
        "atrox: trust holds for the file as it is now; if it changes, run `atrox trust` again"
    )
    return _OK


def _flatten(table: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Return ``table`` as dotted key -> value, tables flattened."""
    flat: dict[str, Any] = {}
    for key, value in table.items():
        if isinstance(value, dict) and value:
            flat.update(_flatten(value, f"{prefix}{key}."))
        else:
            flat[f"{prefix}{key}"] = value
    return flat


def _trust_list(store: TrustStore, console: Console, *, as_json: bool) -> int:
    projects = store.projects()
    states = {entry.path: store.state(Path(entry.path)).value for entry in projects}
    if as_json:
        console.line(
            json.dumps(
                [
                    {
                        "path": entry.path,
                        "config_sha256": entry.config_sha256,
                        "trusted_at": entry.trusted_at,
                        "state": states[entry.path],
                    }
                    for entry in projects
                ],
                indent=2,
            )
        )
        return _OK
    if not projects:
        console.err("no trusted projects")
        return _OK
    rows = [["PROJECT", "TRUSTED AT (UTC)", "STATE"]]
    rows.extend(
        [
            entry.path,
            entry.trusted_at[:16].replace("T", " "),
            "trusted" if states[entry.path] == "trusted" else "config changed: not applied",
        ]
        for entry in projects
    )
    _table(console, rows)
    return _OK


# --- sandbox --------------------------------------------------------------------------


async def sandbox_command(invocation: Invocation, runtime: Runtime, console: Console) -> int:
    """``atrox sandbox up|down|status|shell``."""
    settings = _settings(invocation, runtime, console)
    if settings is None:
        return _USAGE
    config = settings.loaded.config.sandbox.model_copy(update={"workspace": settings.workspace})
    if config.backend == "host":
        console.error(
            "sandbox.backend is `host`: there is no container to manage "
            "(use `--sandbox docker` to manage the docker sandbox)"
        )
        return _USAGE
    try:
        guardrails = settings.loaded.config.guardrails.enabled
        return await _sandbox_action(invocation, runtime, console, config, guardrails=guardrails)
    except AtroxError as exc:
        console.error(str(exc))
        return _PROBLEM


async def _sandbox_action(
    invocation: Invocation,
    runtime: Runtime,
    console: Console,
    config: SandboxConfig,
    *,
    guardrails: bool,
) -> int:
    runner = runtime.wiring.runner if runtime.wiring is not None else None
    name = container_name_for(config)
    action = invocation.command.removeprefix("sandbox.")
    if action == "up":
        console.err(f"atrox: starting {name} (builds the image first if it is missing)")
        info = await sandbox_up(
            config,
            runner,
            build=invocation.build,
            replace=invocation.replace,
            guardrails=guardrails,
        )
        console.line(f"{info.name}: {info.status} ({info.image})")
        return _OK
    if action == "down":
        await sandbox_down(config, runner, remove_volumes=invocation.volumes)
        console.line(f"{name}: removed")
        return _OK
    info = await sandbox_status(config, runner)
    if action == "status":
        facts = [info.status]
        if info.image:
            facts.append(info.image)
        if info.workspace:
            facts.append(f"workspace {info.workspace}")
        console.line(f"{info.name}: {', '.join(facts)}")
        return _OK if info.running else _PROBLEM
    if not info.running:
        console.error(f"{name} is {info.status}; start it with `atrox sandbox up`")
        return _PROBLEM
    return await run_attached(shell_argv(config, tty=runtime.stdin.isatty()))


# --- doctor ---------------------------------------------------------------------------


async def doctor(invocation: Invocation, runtime: Runtime, console: Console) -> int:
    """``atrox doctor``: run the checks and print them; ``1`` if any failed."""
    loaded: LoadedConfig | None = None
    error: str | None = None
    workspace = (invocation.workspace or runtime.cwd).resolve()
    try:
        settings = load_settings(invocation, runtime)
        loaded, workspace = settings.loaded, settings.workspace
    except ConfigError as exc:
        error = str(exc)
    wiring = runtime.wiring
    results = await run_doctor(
        loaded,
        workspace=workspace,
        config_error=error,
        env=runtime.env,
        runner=wiring.runner if wiring is not None else None,
        prober=wiring.prober if wiring is not None else None,
    )
    cli = loaded.config.cli.color if loaded is not None else "auto"
    style = console.style(cli, runtime.env)
    width = max(len(result.name) for result in results)
    for result in results:
        detail = result.detail.replace("\n", "\n" + " " * (width + 9))
        console.line(f"{_badge(result.status, style)} {result.name.ljust(width)}  {detail}")
        if result.fix and result.status is not CheckStatus.OK:
            console.line(f"{' ' * (width + 9)}fix: {result.fix}")
    failed = sum(result.status is CheckStatus.FAIL for result in results)
    warned = sum(result.status is CheckStatus.WARN for result in results)
    if failed:
        console.line(f"\n{failed} problem{'s' if failed != 1 else ''} to fix before atrox can run.")
    elif warned:
        console.line(f"\nReady, with {warned} warning{'s' if warned != 1 else ''}.")
    else:
        console.line("\nReady.")
    return _PROBLEM if failed else _OK


def _badge(status: CheckStatus, style: Style) -> str:
    if status is CheckStatus.OK:
        return style.green("[ ok ]")
    if status is CheckStatus.WARN:
        return style.yellow("[warn]")
    return style.red("[FAIL]")
