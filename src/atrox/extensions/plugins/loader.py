"""Loading one plugin: its skills, MCP servers, hooks, commands and agents.

:func:`load_plugin` reads a plugin directory in any layout
(:mod:`atrox.extensions.plugins.manifest`) and returns a
:class:`~atrox.extensions.plugins.model.LoadedPlugin` whose components carry the
plugin's namespace:

* **skills**: ``skills/`` plus the manifest's ``skills`` folders, handed to the
  skills loader as plugin roots; skill ``x`` is ``<plugin>:x``.
* **MCP servers**: ``mcp.json`` (Agent Plugins), then ``.mcp.json`` (Claude
  Code), then the manifest's ``mcpServers`` (files or an inline map), later
  definitions winning per name. Server ``s`` runs as ``plugin_<plugin>_<s>``, so
  its tools are ``mcp__plugin_<plugin>_<s>__<tool>``.
* **hooks**: ``hooks/hooks.json`` plus the manifest's ``hooks`` (files or an
  inline object; for Codex also ``extensions["com.openai"].hooks``), read by the
  hooks loader. Hook ids start with ``plugin:<plugin>/``.
* **commands**: Markdown files in ``commands/`` (or the manifest's
  ``commands``); ``commands/review.md`` is ``/<plugin>:review``, a subfolder adds a
  segment (``commands/git/log.md`` is ``/<plugin>:git:log``).
* **hooks** also get ``PLUGIN_ROOT``, ``PLUGIN_DATA`` (and the ``CLAUDE_``
  spellings) and every option as ``CLAUDE_PLUGIN_OPTION_<KEY>`` and
  ``ATROX_PLUGIN_OPTION_<KEY>`` in their environment.
* **agents**: Markdown files in ``agents/`` (or the manifest's ``agents``) with a
  Claude Code subagent frontmatter (``name``, ``description``, ``tools``,
  ``model``); ``<plugin>:<name>``.

Variables, in MCP definitions and hook commands: ``${PLUGIN_ROOT}`` and
``${CLAUDE_PLUGIN_ROOT}`` are the plugin's directory, ``${PLUGIN_DATA}`` and
``${CLAUDE_PLUGIN_DATA}`` its data directory (kept across updates),
``${user_config.KEY}`` a value the user gave at install. ``${VAR}`` and
``${VAR:-default}`` are then expanded from the environment as in the user's own
MCP and hook files. As in Claude Code, ``${user_config.KEY}`` is refused in a
shell-form hook command, where a value could become shell syntax.

Nothing here raises for a broken component: it becomes a
:class:`~atrox.extensions.plugins.model.PluginProblem` and the rest loads. A
plugin whose manifest cannot be used raises :class:`~atrox.core.PluginError`.
Everything is returned in a fixed order, so the same files give the same result.
"""

import json
import re
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any, Final

from atrox.core import PluginError
from atrox.extensions.hooks import HookCommand, parse_hooks, referenced_files
from atrox.extensions.mcp.config import parse_mcp_servers, read_config_text
from atrox.extensions.plugins.manifest import component_path, read_manifest
from atrox.extensions.plugins.model import (
    READ_ONLY_AGENT_TOOLS,
    AgentSupport,
    LoadedPlugin,
    PluginAgent,
    PluginCommand,
    PluginHook,
    PluginManifest,
    PluginProblem,
    PluginServer,
)
from atrox.extensions.skills import (
    SKILL_FILE_NAME,
    SkillFileError,
    SkillRoot,
    SkillScope,
    parse_allowed_tools,
    parse_skill_file,
)

__all__ = [
    "MAX_COMPONENT_FILES",
    "MAX_MARKDOWN_BYTES",
    "load_plugin",
    "plugin_variables",
    "server_name",
    "substitute",
]

MAX_MARKDOWN_BYTES: Final[int] = 256 * 1024
"""Largest command or agent file that is read."""
MAX_COMPONENT_FILES: Final[int] = 500
"""Most command (or agent) files read from one plugin."""

_MAX_DEPTH: Final[int] = 3
_SEGMENT: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_ROOT_NAMES: Final[tuple[str, ...]] = ("PLUGIN_ROOT", "CLAUDE_PLUGIN_ROOT")
_DATA_NAMES: Final[tuple[str, ...]] = ("PLUGIN_DATA", "CLAUDE_PLUGIN_DATA")
_PLUGIN_VARIABLE: Final[re.Pattern[str]] = re.compile(
    r"\$\{(?P<braced>(?:CLAUDE_)?PLUGIN_(?:ROOT|DATA))\}|\$(?P<bare>(?:CLAUDE_)?PLUGIN_(?:ROOT|DATA))\b"
)
_USER_CONFIG: Final[re.Pattern[str]] = re.compile(
    r"\$\{user_config\.(?P<key>[A-Za-z_][A-Za-z0-9_]*)\}"
)
_MCP_FILES: Final[tuple[str, ...]] = ("mcp.json", ".mcp.json")
_SERVERS_KEY: Final[str] = "mcpServers"
_HOOKS_FILE: Final[str] = "hooks/hooks.json"


def server_name(plugin: str, server: str) -> str:
    """Return the session-wide name of a plugin's MCP server, ``plugin_<p>_<s>``."""
    return f"plugin_{plugin}_{server}"


def plugin_variables(root: Path, data_dir: Path | None) -> dict[str, str]:
    """Return the plugin variables for a plugin at ``root`` with data in ``data_dir``."""
    variables = {name: root.as_posix() for name in _ROOT_NAMES}
    if data_dir is not None:
        variables.update({name: data_dir.as_posix() for name in _DATA_NAMES})
    return variables


def substitute(
    text: str, variables: Mapping[str, str], user_config: Mapping[str, str] | None
) -> str:
    """Replace the plugin variables in ``text`` (see the module docstring).

    ``${VAR}`` references to other variables are left for the environment.

    Raises:
        KeyError: A plugin variable or ``user_config`` key has no value; the key
            is its name.
    """

    def plugin(match: re.Match[str]) -> str:
        name = match.group("braced") or match.group("bare")
        if name not in variables:
            raise KeyError(name)
        return variables[name]

    def option(match: re.Match[str]) -> str:
        key = match.group("key")
        if user_config is None or key not in user_config:
            raise KeyError(f"user_config.{key}")
        return user_config[key]

    return _USER_CONFIG.sub(option, _PLUGIN_VARIABLE.sub(plugin, text))


def load_plugin(
    root: Path,
    *,
    name: str | None = None,
    data_dir: Path | None = None,
    user_config: Mapping[str, str] | None = None,
    env: Mapping[str, str] | None = None,
) -> LoadedPlugin:
    """Load the plugin at ``root`` (see the module docstring).

    Args:
        root: The plugin directory.
        name: The name for a plugin without a manifest (default: the
            directory's name). A manifest's own name always wins.
        data_dir: Its data directory (``${PLUGIN_DATA}``); ``None`` leaves
            definitions that use it unusable.
        user_config: The values the user gave; ``None`` loads for display only.
        env: Environment for ``${VAR}``; ``None`` loads for display only: MCP
            servers then have no runnable ``config`` and hooks are as written.

    Raises:
        PluginError: The manifest is missing, unreadable or invalid.
    """
    root = root.absolute()
    manifest, found = read_manifest(root, name=name)
    problems = list(found)
    variables = plugin_variables(root, data_dir)
    runnable = env is not None and user_config is not None
    context = _Context(
        manifest=manifest,
        root=root,
        problems=problems,
        variables=variables,
        user_config=user_config,
        env=env if runnable else None,
    )
    return LoadedPlugin(
        manifest=manifest,
        root=root,
        skill_roots=_skill_roots(context),
        servers=_servers(context),
        hooks=_hooks(context),
        commands=_commands(context),
        agents=_agents(context),
        problems=tuple(problems),
        secrets=context.secrets(),
    )


class _Context:
    """What the component loaders of one plugin share."""

    def __init__(  # noqa: PLR0913 - plain holder
        self,
        *,
        manifest: PluginManifest,
        root: Path,
        problems: list[PluginProblem],
        variables: Mapping[str, str],
        user_config: Mapping[str, str] | None,
        env: Mapping[str, str] | None,
    ) -> None:
        self.manifest = manifest
        self.root = root
        self.problems = problems
        self.variables = variables
        self.user_config = user_config
        self.env = env

    @property
    def plugin(self) -> str:
        return self.manifest.name

    def text(self, markdown: str) -> str:
        """Substitute the plugin variables that have a value in Markdown text."""

        def known(match: re.Match[str]) -> str:
            name = match.group("braced") or match.group("bare")
            return self.variables.get(name, match.group(0))

        return _PLUGIN_VARIABLE.sub(known, markdown)

    def hook_env(self) -> tuple[tuple[str, str], ...]:
        """The environment a plugin hook gets on top of the session's.

        ``PLUGIN_ROOT`` / ``PLUGIN_DATA`` and the ``CLAUDE_`` spellings, and each
        option value as ``CLAUDE_PLUGIN_OPTION_<KEY>`` and ``ATROX_PLUGIN_OPTION_<KEY>``.
        """
        env = dict(self.variables)
        for key, value in (self.user_config or {}).items():
            env[f"CLAUDE_PLUGIN_OPTION_{key}"] = value
            env[f"ATROX_PLUGIN_OPTION_{key}"] = value
        return tuple(sorted(env.items()))

    def secrets(self) -> tuple[str, ...]:
        """The values of the sensitive options that were given."""
        given = self.user_config or {}
        return tuple(
            sorted(
                given[option.key]
                for option in self.manifest.user_config
                if option.sensitive and given.get(option.key)
            )
        )

    def substitute_all(self, text: str) -> str:
        """Substitute the plugin variables and the user's values in ``text``."""
        return substitute(text, self.variables, self.user_config)

    def problem(self, where: str, reason: str, *, skipped: bool = True) -> None:
        self.problems.append(PluginProblem(self.plugin, where, reason, skipped))

    def path(self, value: str, where: str) -> Path | None:
        try:
            return component_path(self.root, value)
        except PluginError as exc:
            self.problem(where, str(exc))
            return None

    def relative(self, path: Path) -> str:
        try:
            return path.relative_to(self.root).as_posix()
        except ValueError:
            return path.name


# --- skills -------------------------------------------------------------------------


def _skill_roots(context: _Context) -> tuple[SkillRoot, ...]:
    candidates: list[tuple[str, Path]] = []
    default = context.root / "skills"
    if default.is_dir():
        candidates.append(("skills", default))
    for value in context.manifest.skills or ():
        path = context.path(value, f"skills: {value}")
        if path is not None:
            candidates.append((value, path))
    roots: list[SkillRoot] = []
    seen: set[Path] = set()
    for value, path in candidates:
        if not path.is_dir():
            context.problem(f"skills: {value}", "not a directory")
            continue
        if (path / SKILL_FILE_NAME).is_file():
            context.problem(
                f"skills: {value}",
                "a SKILL.md directly in a skills folder is not supported; put each skill "
                "in a folder of its own",
            )
            continue
        key = path.resolve()
        if key in seen:
            continue
        seen.add(key)
        label = f"plugin {context.plugin}/{context.relative(path) or '.'}"
        roots.append(SkillRoot(path, SkillScope.PLUGIN, label, namespace=context.plugin))
    return tuple(roots)


# --- MCP servers --------------------------------------------------------------------


def _servers(context: _Context) -> tuple[PluginServer, ...]:
    entries: dict[str, tuple[object, str]] = {}
    for source, document in _mcp_documents(context):
        servers = _server_entries(document)
        if servers is None:
            context.problem(source, f"`{_SERVERS_KEY}` must be an object")
            continue
        for short, entry in servers.items():
            entries[short] = (entry, source)
    found: list[PluginServer] = []
    for short in sorted(entries):
        entry, source = entries[short]
        qualified = server_name(context.plugin, short)
        where = f"{source}: {short}"
        label = f"plugin:{context.plugin}/{source}"
        written = parse_mcp_servers({_SERVERS_KEY: {qualified: entry}}, source=label, env=None)
        if written.problems or qualified not in written.servers:
            reason = written.problems[0].reason if written.problems else "not usable"
            context.problem(where, reason)
            continue
        config = None
        if context.env is not None:
            try:
                expanded = _walk_strings(entry, context.substitute_all)
            except KeyError as exc:
                context.problem(where, f"the variable `{exc.args[0]}` has no value")
            else:
                usable = parse_mcp_servers(
                    {_SERVERS_KEY: {qualified: expanded}}, source=label, env=context.env
                )
                if usable.problems:
                    context.problem(where, usable.problems[0].reason)
                config = usable.servers.get(qualified)
        found.append(PluginServer(qualified, short, written.servers[qualified], config))
    return tuple(found)


def _mcp_documents(context: _Context) -> list[tuple[str, object]]:
    documents: list[tuple[str, object]] = []
    for name in _MCP_FILES:
        path = context.root / name
        if path.is_file():
            document = _read_json(context, path, name)
            if document is not None:
                documents.append((name, document))
    declared = context.manifest.mcp_servers
    if isinstance(declared, Mapping):
        documents.append((f"{context.manifest.manifest}: mcpServers", {_SERVERS_KEY: declared}))
    else:
        for value in declared or ():
            where = f"mcpServers: {value}"
            file = context.path(value, where)
            if file is None:
                continue
            if not file.is_file():
                context.problem(where, "not a file (bundles are not supported)")
                continue
            document = _read_json(context, file, context.relative(file))
            if document is not None:
                documents.append((context.relative(file), document))
    return documents


def _server_entries(document: object) -> Mapping[str, object] | None:
    if not isinstance(document, Mapping):
        return None
    if _SERVERS_KEY in document:
        servers = document[_SERVERS_KEY]
        return {str(k): v for k, v in servers.items()} if isinstance(servers, Mapping) else None
    # A flat map of server definitions, as some plugins write their .mcp.json.
    return {str(k): v for k, v in document.items() if isinstance(v, Mapping)}


# --- hooks --------------------------------------------------------------------------


def _hooks(context: _Context) -> tuple[PluginHook, ...]:
    found: list[PluginHook] = []
    for source, file, document in _hook_documents(context):
        origin = f"plugin:{context.plugin}/{source}"
        host_source = str(file)
        written, problems = parse_hooks(document, origin=origin, source=host_source, env=None)
        for problem in problems:
            context.problem(f"{source}: {problem.hook_id or 'hooks'}", problem.reason)
        if context.env is None:
            found.extend(
                PluginHook(hook, hook.display, _scripts(context, hook)) for hook in written
            )
            continue
        refused: set[str] = set()
        prepared = _prepared_hooks(context, document, origin, refused)
        usable, problems = parse_hooks(prepared, origin=origin, source=host_source, env=context.env)
        by_id = {hook.id: hook for hook in usable}
        for problem in problems:
            if problem.hook_id not in refused:
                context.problem(f"{source}: {problem.hook_id or 'hooks'}", problem.reason)
        for hook in written:
            if hook.id in refused:
                continue
            run = by_id.get(hook.id)
            if run is None:
                continue
            found.append(
                PluginHook(
                    replace(run, written=hook.display, env=context.hook_env()),
                    hook.display,
                    _scripts(context, run),
                )
            )
    return tuple(found)


def _scripts(context: _Context, hook: HookCommand) -> tuple[str, ...]:
    """Return the plugin files ``hook`` names (plugin variables substituted)."""
    located = replace(
        hook,
        command=context.text(hook.command),
        args=None if hook.args is None else tuple(context.text(arg) for arg in hook.args),
    )
    return tuple(path for path, _ in referenced_files(located, context.root))


def _hook_documents(context: _Context) -> list[tuple[str, Path, object]]:
    """Return ``(where, file, document)`` for every hooks document, in order."""
    default = context.root.joinpath(*_HOOKS_FILE.split("/"))
    declared = context.manifest.hooks
    paths: list[Path] = [default] if default.is_file() else []
    if not isinstance(declared, Mapping):
        for value in declared or ():
            path = context.path(value, f"hooks: {value}")
            if path is None:
                continue
            if not path.is_file():
                context.problem(f"hooks: {value}", "not a file")
            elif all(path.resolve() != known.resolve() for known in paths):
                paths.append(path)
    documents: list[tuple[str, Path, object]] = []
    for path in paths:
        where = context.relative(path)
        document = _read_json(context, path, where)
        if document is None:
            continue
        if isinstance(document, Mapping) and "hooks" not in document:
            document = {"hooks": document}
        documents.append((where, path, document))
    if isinstance(declared, Mapping):
        inline = declared if "hooks" in declared else {"hooks": declared}
        manifest = context.manifest.manifest
        documents.append((manifest, context.root.joinpath(*manifest.split("/")), inline))
    return documents


def _prepared_hooks(context: _Context, document: object, origin: str, refused: set[str]) -> object:
    """Return ``document`` with the plugin variables substituted in every handler.

    The ids of handlers that cannot be used (a ``${user_config.*}`` in a shell
    command, a value that is missing) are added to ``refused``, with a problem.
    """
    if not isinstance(document, Mapping) or not isinstance(document.get("hooks"), Mapping):
        return document
    events: dict[str, object] = {}
    for event, groups in document["hooks"].items():
        if not isinstance(groups, list):
            events[str(event)] = groups
            continue
        new_groups: list[object] = []
        for group_index, group in enumerate(groups):
            handlers = group.get("hooks") if isinstance(group, Mapping) else None
            if not isinstance(handlers, list):
                new_groups.append(group)
                continue
            new_handlers: list[object] = []
            for index, handler in enumerate(handlers):
                hook_id = f"{origin}:{event}[{group_index}][{index}]"
                new_handlers.append(_prepared_handler(context, handler, hook_id, refused))
            new_groups.append({**group, "hooks": new_handlers})
        events[str(event)] = new_groups
    return {**document, "hooks": events}


def _prepared_handler(
    context: _Context, handler: object, hook_id: str, refused: set[str]
) -> object:
    if not isinstance(handler, Mapping):
        return handler
    command = handler.get("command")
    args = handler.get("args")
    if isinstance(command, str) and args is None and _USER_CONFIG.search(command):
        refused.add(hook_id)
        context.problem(
            hook_id,
            "`${user_config.*}` is not allowed in a shell-form hook command; use the exec "
            "form (`command` plus `args`)",
        )
        return handler
    try:
        prepared = dict(handler)
        if isinstance(command, str):
            prepared["command"] = substitute(command, context.variables, None)
        if isinstance(args, list):
            prepared["args"] = [
                context.substitute_all(arg) if isinstance(arg, str) else arg for arg in args
            ]
    except KeyError as exc:
        refused.add(hook_id)
        context.problem(hook_id, f"the variable `{exc.args[0]}` has no value")
        return handler
    return prepared


# --- commands and agents ------------------------------------------------------------


def _markdown_files(
    context: _Context, kind: str, declared: tuple[str, ...] | None
) -> list[tuple[str, Path]]:
    """Return ``(name, file)`` for the Markdown files of ``kind``, sorted by name."""
    sources: list[tuple[str, Path]] = []
    if declared is None:
        default = context.root / kind
        if default.is_dir():
            sources.append((kind, default))
    else:
        for value in declared:
            path = context.path(value, f"{kind}: {value}")
            if path is not None:
                sources.append((value, path))
    found: dict[str, Path] = {}
    for value, path in sources:
        if path.is_file():
            files = [(path.stem, path)] if path.suffix.lower() == ".md" else []
            if not files:
                context.problem(f"{kind}: {value}", "not a Markdown file")
        elif path.is_dir():
            files = _scan_markdown(context, path, kind)
        else:
            context.problem(f"{kind}: {value}", "does not exist")
            continue
        for name, file in files:
            if name in found:
                context.problem(context.relative(file), f"a {kind[:-1]} `{name}` exists already")
                continue
            found[name] = file
    return sorted(found.items())


def _scan_markdown(context: _Context, directory: Path, kind: str) -> list[tuple[str, Path]]:
    files: list[tuple[str, Path]] = []
    level: list[tuple[Path, tuple[str, ...]]] = [(directory, ())]
    for _ in range(_MAX_DEPTH):
        deeper: list[tuple[Path, tuple[str, ...]]] = []
        for folder, prefix in level:
            try:
                children = sorted(folder.iterdir(), key=lambda item: item.name)
            except OSError:
                continue
            for child in children:
                if child.name.startswith("."):
                    continue
                if child.is_dir():
                    deeper.append((child, (*prefix, child.name)))
                elif child.suffix.lower() == ".md" and child.is_file():
                    segments = (*prefix, child.stem)
                    if not all(_SEGMENT.fullmatch(part) for part in segments):
                        context.problem(context.relative(child), f"not a usable {kind[:-1]} name")
                        continue
                    if len(files) >= MAX_COMPONENT_FILES:
                        context.problem(
                            kind, f"more than {MAX_COMPONENT_FILES} files; the rest skipped"
                        )
                        return files
                    files.append((":".join(segments), child))
        level = deeper
    return files


def _commands(context: _Context) -> tuple[PluginCommand, ...]:
    declared = context.manifest.commands
    commands: list[PluginCommand] = []
    if isinstance(declared, Mapping):
        for name in sorted(declared):
            command = _inline_command(context, name, declared[name])
            if command is not None:
                commands.append(command)
        return tuple(commands)
    for name, path in _markdown_files(context, "commands", declared):
        parsed = _read_markdown(context, path)
        if parsed is None:
            continue
        frontmatter, body = parsed
        commands.append(_command(context, name, frontmatter, body, context.relative(path)))
    return tuple(commands)


def _inline_command(context: _Context, name: str, spec: object) -> PluginCommand | None:
    where = f"{context.manifest.manifest}: commands.{name}"
    if _SEGMENT.fullmatch(name) is None or not isinstance(spec, Mapping):
        context.problem(where, "not a usable command")
        return None
    content, source = spec.get("content"), spec.get("source")
    frontmatter: Mapping[str, Any]
    if isinstance(content, str):
        body, frontmatter, file = content.strip(), dict(spec), where
    elif isinstance(source, str):
        path = context.path(source, where)
        parsed = _read_markdown(context, path) if path is not None else None
        if path is None or parsed is None:
            return None
        frontmatter, body = parsed
        frontmatter = {**frontmatter, **{k: v for k, v in spec.items() if k != "source"}}
        file = context.relative(path)
    else:
        context.problem(where, "needs `content` or `source`")
        return None
    return _command(context, name, frontmatter, body, file)


def _command(
    context: _Context, name: str, frontmatter: Mapping[str, Any], body: str, source: str
) -> PluginCommand:
    description = _field(frontmatter, "description") or _first_line(body)
    hint = _field(frontmatter, "argument-hint") or _field(frontmatter, "argumentHint")
    tools = parse_allowed_tools(frontmatter.get("allowed-tools", frontmatter.get("allowedTools")))
    return PluginCommand(
        name=f"{context.plugin}:{name}",
        plugin=context.plugin,
        description=description,
        body=context.text(body),
        argument_hint=hint,
        allowed_tools=tools or (),
        model=_field(frontmatter, "model"),
        source=source,
    )


def _agents(context: _Context) -> tuple[PluginAgent, ...]:
    agents: dict[str, PluginAgent] = {}
    for file_name, path in _markdown_files(context, "agents", context.manifest.agents):
        parsed = _read_markdown(context, path)
        if parsed is None:
            continue
        frontmatter, body = parsed
        name = _field(frontmatter, "name") or file_name
        where = context.relative(path)
        if _SEGMENT.fullmatch(name) is None:
            context.problem(where, f"`{name}` is not a usable agent name")
            continue
        if name in agents:
            context.problem(where, f"an agent `{name}` exists already")
            continue
        description = _field(frontmatter, "description")
        if not description:
            context.problem(where, "has no description", skipped=False)
        tools = parse_allowed_tools(frontmatter.get("tools"))
        read_only = bool(tools) and all(tool in READ_ONLY_AGENT_TOOLS for tool in tools or ())
        agents[name] = PluginAgent(
            name=f"{context.plugin}:{name}",
            plugin=context.plugin,
            description=description,
            prompt=context.text(body),
            tools=tools,
            model=_field(frontmatter, "model"),
            support=AgentSupport.READ_ONLY if read_only else AgentSupport.UNSUPPORTED,
            source=where,
        )
    return tuple(agents[name] for name in sorted(agents))


# --- reading ------------------------------------------------------------------------


def _read_markdown(context: _Context, path: Path) -> tuple[Mapping[str, Any], str] | None:
    where = context.relative(path)
    try:
        with path.open("rb") as handle:
            raw = handle.read(MAX_MARKDOWN_BYTES + 1)
    except OSError as exc:
        context.problem(where, f"cannot be read: {exc.strerror or exc}")
        return None
    if len(raw) > MAX_MARKDOWN_BYTES:
        context.problem(where, f"larger than {MAX_MARKDOWN_BYTES // 1024} KiB; not read")
        return None
    try:
        text = raw.decode("utf-8-sig").replace("\r\n", "\n")
    except UnicodeDecodeError:
        context.problem(where, "not UTF-8 text")
        return None
    if not text.lstrip().startswith("---"):
        return {}, text.strip()
    try:
        parsed = parse_skill_file(text)
    except SkillFileError as exc:
        context.problem(where, str(exc).replace("SKILL.md", "the file"))
        return None
    return parsed.frontmatter, parsed.body


def _read_json(context: _Context, path: Path, where: str) -> object | None:
    try:
        text = read_config_text(path)
        if text is None:
            return None
        document: object = json.loads(text)
    except RecursionError:
        context.problem(where, "the JSON is nested too deeply")
        return None
    except json.JSONDecodeError as exc:
        context.problem(where, f"not valid JSON: {exc}")
        return None
    except ValueError as exc:
        context.problem(where, str(exc))
        return None
    return document


def _walk_strings(value: object, change: Callable[[str], str]) -> object:
    if isinstance(value, str):
        return change(value)
    if isinstance(value, Mapping):
        return {key: _walk_strings(item, change) for key, item in value.items()}
    if isinstance(value, list):
        return [_walk_strings(item, change) for item in value]
    return value


def _field(frontmatter: Mapping[str, Any], key: str) -> str:
    value = frontmatter.get(key)
    if isinstance(value, str):
        return " ".join(value.split())
    if isinstance(value, list):
        return ", ".join(str(item) for item in value)
    return ""


def _first_line(body: str) -> str:
    for line in body.splitlines():
        text = line.strip().lstrip("#").strip()
        if text:
            return text[:200]
    return ""
