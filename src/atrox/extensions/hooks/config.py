"""Hook configuration in the Claude Code ``hooks`` settings shape, and its trust rule.

A file holds an object with a ``hooks`` key (other keys are ignored, so a Claude
Code ``settings.json`` can be read as it is)::

    {"hooks": {
       "PreToolUse": [
         {"matcher": "bash",
          "hooks": [{"type": "command",
                     "command": "$CLAUDE_PROJECT_DIR/.claude/hooks/no-push.sh",
                     "timeout": 10}]}],
       "SessionStart": [
         {"hooks": [{"type": "command", "command": "python3",
                     "args": ["${HOME}/hooks/context.py"]}]}]}}

* Only ``type: "command"`` handlers run; ``http``, ``prompt``, ``agent`` and
  ``mcp_tool`` handlers, and handlers with an ``if`` condition, are reported as
  problems and skipped.
* **Shell form** (``command`` alone) runs through a shell: bash (on Windows Git
  Bash; without it, PowerShell), or the one named by ``"shell": "bash" |
  "powershell"``. ATROX does not rewrite the command line; ``$VAR`` and ``${VAR}``
  in it are expanded by that shell from the hook's environment, which carries
  ``ATROX_PROJECT_DIR`` and ``CLAUDE_PROJECT_DIR``.
* **Exec form** (``command`` plus an ``args`` list) runs the program directly, no
  shell. ``${VAR}`` and ``${VAR:-default}`` in ``command`` and in every argument
  are expanded by ATROX, each into its own argument, so a value can never become
  shell syntax. An unset variable without a default makes that hook a problem.
* ``timeout`` is in seconds: default 60, at most 600.

Files, all of which are used (hooks from every file run):

* the user's ``<home>/hooks.json``;
* the project's ``.claude/settings.json``, ``.claude/settings.local.json``,
  ``.codex/hooks.json`` and ``.atrox/hooks.json``.

A project hook is a command that would run on the user's machine with the user's
rights, written by whoever wrote the repository. It runs only after the user has
approved *that exact definition*: approvals are pinned to a fingerprint (event,
matcher, command, arguments and shell, as written, ``${VAR}`` unexpanded) and kept
in ``<home>/hooks/trust.json`` (the format of the MCP approvals file), outside every
project. Any change gives a new fingerprint and the hook waits again, flagged as
changed. Nothing here asks the user; :func:`hook_trust_store` records the answer.
"""

import hashlib
import json
import re
import shlex
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any, Final, Literal

from atrox.core.serialization import canonical_json
from atrox.extensions.hooks.matcher import matcher_error
from atrox.extensions.hooks.model import (
    DEFAULT_TIMEOUT_S,
    MAX_TIMEOUT_S,
    HookCommand,
    HookConfigProblem,
    HookEvent,
    LoadedHooks,
    PendingHook,
)
from atrox.extensions.mcp.config import expand_variables, read_config_text
from atrox.extensions.mcp.trust import McpTrustStore

__all__ = [
    "HOOKS_TRUST_FILE",
    "PROJECT_HOOK_FILES",
    "USER_HOOKS_FILE",
    "hook_fingerprint",
    "hook_trust_store",
    "load_hooks_config",
    "parse_hooks",
    "referenced_files",
]

USER_HOOKS_FILE: Final[str] = "hooks.json"
"""The user's hooks file inside the ATROX home directory."""
PROJECT_HOOK_FILES: Final[tuple[tuple[str, ...], ...]] = (
    (".claude", "settings.json"),
    (".claude", "settings.local.json"),
    (".codex", "hooks.json"),
    (".atrox", "hooks.json"),
)
"""Project files that may hold hooks, relative to the project root."""
HOOKS_TRUST_FILE: Final[tuple[str, ...]] = ("hooks", "trust.json")
"""The approvals of project hooks, below the ATROX home directory."""

_HOOKS_KEY: Final[str] = "hooks"
_PROJECT_VARIABLE: Final[re.Pattern[str]] = re.compile(
    r"\$(?:\{(?:CLAUDE|ATROX)_PROJECT_DIR\}|(?:CLAUDE|ATROX)_PROJECT_DIR\b)"
)
_SHELLS: Final[frozenset[str]] = frozenset({"bash", "powershell"})
_CHANGED_REASON: Final[str] = (
    "its definition changed since you approved it; it does not run until you approve "
    "the new definition"
)


def hook_trust_store(home: Path) -> McpTrustStore:
    """Return the record of approved project hooks, ``<home>/hooks/trust.json``.

    Approve a pending hook with ``store.approve(project_dir, pending.hook.id,
    pending.fingerprint)``.
    """
    return McpTrustStore(home, file=HOOKS_TRUST_FILE)


def parse_hooks(
    data: object,
    *,
    origin: str,
    source: str = "",
    env: Mapping[str, str] | None = None,
    project: bool = False,
) -> tuple[tuple[HookCommand, ...], tuple[HookConfigProblem, ...]]:
    """Read the ``hooks`` object of one parsed settings document.

    Args:
        data: The parsed JSON document.
        origin: First part of the hook ids: ``user`` or the project file's path.
        source: The file, recorded in definitions and problems.
        env: Environment for ``${VAR}`` in exec-form hooks; ``None`` leaves the
            references as written (for fingerprints and display).
        project: Whether a project file defined these hooks.

    Returns:
        The usable hooks in configuration order, and the problems.
    """
    if not isinstance(data, Mapping):
        return (), (HookConfigProblem("", source, "the file is not a JSON object"),)
    events = data.get(_HOOKS_KEY, {})
    if not isinstance(events, Mapping):
        return (), (HookConfigProblem("", source, f"`{_HOOKS_KEY}` must be an object"),)
    hooks: list[HookCommand] = []
    problems: list[HookConfigProblem] = []
    for raw_event, groups in events.items():
        name = str(raw_event)
        try:
            event = HookEvent(name)
        except ValueError:
            problems.append(
                HookConfigProblem(f"{origin}:{name}", source, f"ATROX has no `{name}` hook event")
            )
            continue
        if not isinstance(groups, list):
            problems.append(
                HookConfigProblem(f"{origin}:{name}", source, "must be a list of matcher groups")
            )
            continue
        for group_index, group in enumerate(groups):
            group_id = f"{origin}:{name}[{group_index}]"
            matcher = group.get("matcher", "") if isinstance(group, Mapping) else None
            handlers = group.get("hooks") if isinstance(group, Mapping) else None
            if not isinstance(matcher, str) or not isinstance(handlers, list):
                problems.append(
                    HookConfigProblem(
                        group_id, source, "a group needs a `hooks` list and a string `matcher`"
                    )
                )
                continue
            bad_matcher = matcher_error(matcher)
            if bad_matcher is not None:
                problems.append(HookConfigProblem(group_id, source, bad_matcher))
                continue
            for index, handler in enumerate(handlers):
                hook_id = f"{group_id}[{index}]"
                try:
                    hooks.append(
                        _parse_handler(
                            handler,
                            hook_id=hook_id,
                            event=event,
                            matcher=matcher,
                            source=source,
                            env=env,
                            project=project,
                        )
                    )
                except ValueError as exc:
                    problems.append(HookConfigProblem(hook_id, source, str(exc)))
    return tuple(hooks), tuple(problems)


def load_hooks_config(
    *,
    home: Path,
    project_dir: Path | None = None,
    env: Mapping[str, str],
) -> LoadedHooks:
    """Load the hooks of a session from the user file and the project files.

    Missing files are skipped; unreadable ones are problems. Project hooks are
    used only if approved as written (see the module docstring).

    Args:
        home: The ATROX home directory; ``<home>/hooks.json`` is the user file.
        project_dir: The project root, or ``None`` for no project files.
        env: Environment for ``${VAR}`` in exec-form hooks (normally ``os.environ``).
    """
    problems: list[HookConfigProblem] = []
    hooks: list[HookCommand] = []
    user_file = home / USER_HOOKS_FILE
    document = _read(user_file, problems)
    if document is not None:
        found, bad = parse_hooks(document, origin="user", source=str(user_file), env=env)
        hooks.extend(_with_files(hook, project_dir) for hook in found)
        problems.extend(bad)
    pending: list[PendingHook] = []
    if project_dir is not None:
        written: list[tuple[HookCommand, object, str]] = []
        for parts in PROJECT_HOOK_FILES:
            path = project_dir.joinpath(*parts)
            if _same_file(path, user_file):
                continue
            document = _read(path, problems)
            if document is None:
                continue
            origin = "/".join(parts)
            as_written, bad = parse_hooks(
                document, origin=origin, source=str(path), env=None, project=True
            )
            problems.extend(bad)
            written.extend(
                (_with_files(hook, project_dir), document, origin) for hook in as_written
            )
        approved = hook_trust_store(home).approved(project_dir) if written else {}
        for hook, document, origin in written:
            fingerprint = hook_fingerprint(hook)
            if approved.get(hook.id) != fingerprint:
                changed = hook.id in approved
                pending.append(
                    PendingHook(hook, fingerprint, changed)
                    if not changed
                    else PendingHook(hook, fingerprint, changed, _CHANGED_REASON)
                )
                continue
            expanded, bad = parse_hooks(
                document, origin=origin, source=hook.source, env=env, project=True
            )
            problems.extend(problem for problem in bad if problem.hook_id == hook.id)
            hooks.extend(
                replace(candidate, files=hook.files)
                for candidate in expanded
                if candidate.id == hook.id
            )
    every = (*hooks, *(item.hook for item in pending))
    scripts = sorted({path for hook in every for path, _ in hook.files})
    return LoadedHooks(tuple(hooks), tuple(pending), tuple(problems), tuple(scripts))


def hook_fingerprint(hook: HookCommand) -> str:
    """Return the SHA-256 (hex) that pins an approval to a hook definition.

    It covers what decides what runs: the event, the matcher, the command, the
    arguments and the shell, as written (pass the definition with ``${VAR}``
    unexpanded, as in :class:`PendingHook`), and the content of every project file
    the command names (``HookCommand.files``): an approved hook whose script is
    changed waits for approval again. The time limit is left out.
    """
    payload: dict[str, Any] = {
        "event": hook.event.value,
        "matcher": hook.matcher,
        "command": hook.command,
        "args": None if hook.args is None else list(hook.args),
        "shell": hook.shell,
        "files": [list(entry) for entry in hook.files],
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def referenced_files(hook: HookCommand, project_dir: Path) -> tuple[tuple[str, str], ...]:
    """Return the project files ``hook`` names, as ``(relative path, SHA-256)``.

    Every word of the command (split as a shell would, for the shell form) and
    every argument is read as a path, with ``$CLAUDE_PROJECT_DIR`` and
    ``$ATROX_PROJECT_DIR`` (also in ``${...}`` form) standing for the project root
    and relative paths taken from it, which is the hook's working directory. Each
    word that names an existing file inside the project is listed, sorted.
    Only files named directly count: what a script imports, sources or reads
    is not covered.
    """
    root = _resolved(project_dir)
    if root is None:
        return ()
    words: list[str]
    if hook.args is not None:
        words = [hook.command, *hook.args]
    else:
        try:
            words = shlex.split(hook.command, posix=True)
        except ValueError:
            words = hook.command.split()
    found: dict[str, str] = {}
    for word in words:
        for piece in word.split("="):  # --config=tools/x.py
            text = _PROJECT_VARIABLE.sub(lambda _: str(project_dir), piece).strip()
            if not text or text.startswith("-"):
                continue
            path = Path(text) if Path(text).is_absolute() else project_dir / text
            real = _resolved(path)
            if real is None or not real.is_relative_to(root) or not real.is_file():
                continue
            try:
                digest = hashlib.sha256(real.read_bytes()).hexdigest()
            except OSError:
                continue
            found[real.relative_to(root).as_posix()] = digest
    return tuple(sorted(found.items()))


# --- internals ----------------------------------------------------------------------


def _with_files(hook: HookCommand, project_dir: Path | None) -> HookCommand:
    if project_dir is None:
        return hook
    return replace(hook, files=referenced_files(hook, project_dir))


def _resolved(path: Path) -> Path | None:
    try:
        return path.resolve()
    except (OSError, RuntimeError, ValueError):
        return None


def _parse_handler(  # noqa: PLR0913 - the fields of one definition
    handler: object,
    *,
    hook_id: str,
    event: HookEvent,
    matcher: str,
    source: str,
    env: Mapping[str, str] | None,
    project: bool,
) -> HookCommand:
    """Build one :class:`HookCommand`; raises ``ValueError`` saying what is wrong."""
    if not isinstance(handler, Mapping):
        raise ValueError("a hook must be an object")
    kind = handler.get("type", "command")
    if kind != "command":
        raise ValueError(f"`{kind}` hooks are not supported; only `command` hooks run")
    if "if" in handler:
        raise ValueError("hooks with an `if` condition are not supported")
    command = handler.get("command")
    if not isinstance(command, str) or not command.strip():
        raise ValueError("`command` must be a non-empty string")
    raw_args = handler.get("args")
    args: tuple[str, ...] | None = None
    if raw_args is not None:
        if not isinstance(raw_args, list) or not all(isinstance(arg, str) for arg in raw_args):
            raise ValueError("`args` must be a list of strings")
        args = tuple(raw_args)
    shell = handler.get("shell", "default")
    if shell != "default" and shell not in _SHELLS:
        raise ValueError("`shell` must be `bash` or `powershell`")
    shell_name: Literal["default", "bash", "powershell"] = (
        "bash" if shell == "bash" else "powershell" if shell == "powershell" else "default"
    )
    timeout = handler.get("timeout", DEFAULT_TIMEOUT_S)
    if isinstance(timeout, bool) or not isinstance(timeout, int | float) or timeout <= 0:
        raise ValueError("`timeout` must be a positive number of seconds")
    written = command if args is None else " ".join((command, *args))
    if args is not None and env is not None:
        try:
            command = expand_variables(command, env)
            args = tuple(expand_variables(arg, env) for arg in args)
        except KeyError as exc:
            raise ValueError(f"the variable `{exc.args[0]}` is not set") from None
    return HookCommand(
        id=hook_id,
        event=event,
        matcher=matcher,
        command=command,
        args=args,
        shell=shell_name,
        timeout_s=min(float(timeout), MAX_TIMEOUT_S),
        source=source,
        project=project,
        written=written,
    )


def _read(path: Path, problems: list[HookConfigProblem]) -> object | None:
    """Return the parsed JSON of ``path``; ``None`` if missing or unusable (a problem)."""
    try:
        text = read_config_text(path)
        if text is None:
            return None
        document: object = json.loads(text)
    except RecursionError:
        problems.append(HookConfigProblem("", str(path), "the JSON is nested too deeply"))
        return None
    except json.JSONDecodeError as exc:
        problems.append(HookConfigProblem("", str(path), f"not valid JSON: {exc}"))
        return None
    except ValueError as exc:
        problems.append(HookConfigProblem("", str(path), str(exc)))
        return None
    return document


def _same_file(first: Path, second: Path) -> bool:
    try:
        return first.resolve() == second.resolve()
    except OSError:
        return False
