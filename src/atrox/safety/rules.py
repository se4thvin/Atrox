"""Permission rules: the pattern language, the rule model and the matcher.

A rule is a *pattern*, an *effect* (deny, ask or allow), a *source* and an id.

Pattern syntax
--------------

``tool``
    A tool name; ``*`` and ``?`` are wildcards. ``bash``, ``write``,
    ``mcp__github__*`` (every tool of the MCP server ``github``), ``mcp__*``.
    Matches every call of the tool.

``bash(words)`` - for shell tools
    The words of a command, split the way a shell splits them. ``bash(git status)``
    matches exactly that command; ``bash(npm run:*)`` (or ``bash(npm run *)``)
    matches every command that *starts* with those words. A word may contain
    ``*``/``?``. Matching is on words, never on substrings: ``bash(git push:*)``
    does not match ``echo git push``, and it does match ``git  'push'  origin``.

    A command line is several commands (``a && b``, ``$(c)``, ``bash -c '...'``).
    A **deny** or **ask** rule fires if *any* of them matches, including the ones
    found inside ``bash -c``, after ``sudo``/``env``/``timeout``, in ``find -exec``,
    and whatever directory the program is called from (``/usr/bin/git``).
    An **allow** rule covers a line only if *every* command written in it is
    matched by some allow rule, as written: no variable assignments (in front or
    on their own), the command word spelled exactly as in the rule, no redirection
    that writes a file (``/dev/null`` excepted), and a line the reader understood
    completely (no function definition, ``eval`` and the like). On the host
    backend an allow rule is narrower still: no redirection at all and no value
    the shell works out (``$VAR``, ``$(...)``, ``{a,b}``, ``*``); such a command
    asks. See :mod:`atrox.safety.shell` for what the reader understands.

``tool(glob)`` - for every other tool
    A glob over the workspace-relative paths the call touches: ``read(**/.env)``,
    ``write(src/**)``, ``edit(*.md)``. ``*`` and ``?`` stay inside one path
    component, ``**`` crosses components, and a pattern without a slash matches
    the file name at any depth. Paths are checked both as written and after
    resolving symbolic links in the sandbox. A deny or ask rule fires if *any*
    path matches (ignoring case, because the host file system may); an allow rule
    needs *every* path to match, and never matches a path whose real location is
    unknown.

``tool(host:pattern)``
    The host of every ``http``/``https`` URL among the call's string arguments:
    ``web_fetch(host:docs.python.org)``, ``web_fetch(host:*.example.com)``
    (subdomains only). Deny/ask: any URL; allow: all URLs, and at least one.

Precedence
----------

deny, then ask, then allow, whatever the source. Sources differ in what they may
*relax*: only the user's own config (``[[permissions.relax]]``, or naming an
outward-facing tool in ``allow``) and a person's answer in the session can lift a
built-in always-ask rule. Rules from a trusted project file can add denials and
asks and can allow ordinary calls, nothing more.
"""

import fnmatch
import hashlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Final, Literal

from atrox.core.errors import AtroxError, ConfigError
from atrox.core.serialization import canonical_json
from atrox.safety.commands import host_matches, url_host
from atrox.safety.paths import glob_matches
from atrox.safety.shell import Invocation, ShellAnalysis, analyse, split_words

__all__ = [
    "DEFAULT_SHELL_TOOLS",
    "Action",
    "Effect",
    "Pattern",
    "Rule",
    "RuleSource",
    "Subject",
    "action_digest",
    "allow_rule_for",
    "first_match",
    "invocation_matches",
    "parse_pattern",
    "parse_rules",
    "pattern_matches",
]

DEFAULT_SHELL_TOOLS: Final[frozenset[str]] = frozenset({"bash"})
"""Tools whose ``command`` argument is a shell command line."""
_HOST_PREFIX: Final[str] = "host:"
_PREFIX_SUFFIX: Final[str] = ":*"
_WILDCARDS: Final[frozenset[str]] = frozenset("*?[")
_BRACE: Final[re.Pattern[str]] = re.compile(r"\{[^{}]*(,|\.\.)[^{}]*\}")
PatternKind = Literal["any", "command", "path", "host"]


class Effect(StrEnum):
    """What a rule does with a call it matches."""

    DENY = "deny"
    ASK = "ask"
    ALLOW = "allow"


class RuleSource(StrEnum):
    """Where a rule comes from, which bounds what it may relax."""

    BUILTIN = "built-in"
    USER = "user"
    PROJECT = "project-trusted"
    SESSION = "session-approval"


@dataclass(frozen=True, slots=True)
class Pattern:
    """A parsed rule pattern; see the module docstring for the syntax.

    Attributes:
        text: The pattern as written.
        tool: Glob over the tool name.
        kind: ``any`` (no argument part), ``command``, ``path`` or ``host``.
        words: The command words of a ``command`` pattern.
        prefix: Whether a ``command`` pattern matches every command starting with
            ``words`` (``:*``) instead of exactly ``words``.
        glob: The path glob or host pattern of a ``path``/``host`` pattern.
    """

    text: str
    tool: str
    kind: PatternKind = "any"
    words: tuple[str, ...] = ()
    prefix: bool = False
    glob: str = ""


@dataclass(frozen=True, slots=True)
class Rule:
    """One permission rule.

    Attributes:
        id: Stable identifier recorded in events and the audit log
            (``user.deny.1``, ``project.allow.2``).
        effect: Deny, ask or allow.
        source: Where the rule comes from.
        pattern: What it matches.
    """

    id: str
    effect: Effect
    source: RuleSource
    pattern: Pattern


@dataclass(frozen=True, slots=True)
class Action:
    """Something the agent wants to do, as the policy sees it.

    Attributes:
        tool: Name of the tool (or, for another ``kind``, of the thing acted on:
            a plugin id, a host, a secret's name).
        arguments: The exact arguments; shown to the approver unchanged.
        read_only: The tool's own claim that it changes nothing.
        outward_facing: Whether the tool can act outside the sandbox.
        paths: Workspace-relative paths the call touches, from the arguments
            alone (``Tool.touches_paths``).
        resolved: The real location of each of ``paths`` after following symbolic
            links (``None`` for one that is outside the workspace or unknown), or
            ``None`` if nothing was resolved.
        kind: ``"tool_call"``, or one of the non-tool actions that always need a
            person: ``"plugin_install"``, ``"secret_use"``, ``"network_domain"``.
        tool_call_id: Id of the tool call, for events and the audit log.
        hook_ask: Set when a ``PreToolUse`` hook answered ``ask``: why it wants a
            person to decide. The policy then asks (unless a deny rule, plan mode
            or the master switch decides first); a hook can never allow more.
    """

    tool: str
    arguments: Mapping[str, Any] = field(default_factory=dict)
    read_only: bool = False
    outward_facing: bool = False
    paths: tuple[str, ...] = ()
    resolved: tuple[str | None, ...] | None = None
    kind: str = "tool_call"
    tool_call_id: str | None = None
    hook_ask: str | None = None


def action_digest(action: Action) -> str:
    """Return the SHA-256 of an action's kind, tool and exact arguments.

    It identifies "this very call" for a session approval and stands in for the
    arguments in the audit log, which may be large or hold file contents.
    """
    body = {"kind": action.kind, "tool": action.tool, "arguments": dict(action.arguments)}
    try:
        text = canonical_json(body)
    except AtroxError:
        # Arguments that are not valid JSON text (a lone surrogate): still one
        # stable digest per call, so the call can be decided and recorded.
        text = repr(sorted(body.items(), key=repr)).encode("utf-8", "backslashreplace").decode()
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class Subject:
    """An :class:`Action` with the facts rules match on worked out once.

    Attributes:
        action: The action.
        shell: The analysed command line of a shell tool, else ``None``.
        hosts: Hosts of the ``http``/``https`` URLs among the string arguments
            (``None`` for a URL whose host cannot be read).
        host: Whether shell commands run on the host instead of in a container;
            allow rules are then matched more narrowly.
    """

    action: Action
    shell: ShellAnalysis | None = None
    hosts: tuple[str | None, ...] = ()
    host: bool = False

    @classmethod
    def of(
        cls,
        action: Action,
        shell_tools: frozenset[str] = DEFAULT_SHELL_TOOLS,
        *,
        host: bool = False,
    ) -> "Subject":
        """Work out the facts for ``action``."""
        shell: ShellAnalysis | None = None
        if action.kind == "tool_call" and action.tool in shell_tools:
            command = action.arguments.get("command")
            shell = analyse(command if isinstance(command, str) else "")
        return cls(action=action, shell=shell, hosts=tuple(_hosts(action.arguments)), host=host)

    @property
    def all_paths(self) -> tuple[str, ...]:
        """The touched paths as written plus their known real locations."""
        resolved = self.action.resolved or ()
        return tuple(dict.fromkeys([*self.action.paths, *(p for p in resolved if p is not None)]))

    @property
    def location_unknown(self) -> bool:
        """Whether some touched path could not be resolved to a place in the workspace."""
        return self.action.resolved is not None and any(p is None for p in self.action.resolved)


def _hosts(arguments: Mapping[str, Any]) -> list[str | None]:
    found: list[str | None] = []
    for value in arguments.values():
        values = value if isinstance(value, list | tuple) else [value]
        for item in values:
            if isinstance(item, str) and item.lower().startswith(("http://", "https://")):
                found.append(url_host(item))
    return found


# --- parsing ------------------------------------------------------------------------


def parse_pattern(text: str, shell_tools: frozenset[str] = DEFAULT_SHELL_TOOLS) -> Pattern:
    """Parse one rule pattern.

    Raises:
        ConfigError: If ``text`` is not a valid pattern; the message says why.
    """
    raw = text.strip()
    if not raw:
        raise ConfigError("permission rule is empty")
    if "(" not in raw:
        _check_tool(raw, text)
        return Pattern(text=raw, tool=raw)
    if not raw.endswith(")"):
        raise ConfigError(f"permission rule {text!r}: expected `tool(...)`")
    tool, _, rest = raw.partition("(")
    spec = rest[:-1].strip()
    _check_tool(tool, text)
    if not spec:
        raise ConfigError(f"permission rule {text!r}: nothing between the brackets")
    if spec.startswith(_HOST_PREFIX):
        host = spec[len(_HOST_PREFIX) :].strip()
        if not host or "/" in host or " " in host:
            raise ConfigError(f"permission rule {text!r}: `host:` takes a host name")
        return Pattern(text=raw, tool=tool, kind="host", glob=host)
    if tool in shell_tools:
        prefix = spec.endswith(_PREFIX_SUFFIX)
        if prefix:
            spec = spec[: -len(_PREFIX_SUFFIX)]
        words = split_words(spec)
        if words is None:
            raise ConfigError(
                f"permission rule {text!r}: the command must be one plain command "
                "(no operators, redirections or unbalanced quotes)"
            )
        if words and words[-1] == "*":
            prefix, words = True, words[:-1]
        if not words:
            raise ConfigError(
                f"permission rule {text!r}: no command; write `{tool}` to match every call"
            )
        return Pattern(text=raw, tool=tool, kind="command", words=words, prefix=prefix)
    return Pattern(text=raw, tool=tool, kind="path", glob=spec)


def _check_tool(tool: str, text: str) -> None:
    if not tool or any(not (char.isalnum() or char in "_-*?") for char in tool):
        raise ConfigError(
            f"permission rule {text!r}: {tool!r} is not a tool name "
            "(letters, digits, `_`, `-`, and the wildcards `*` `?`)"
        )


def parse_rules(
    patterns: Sequence[str],
    effect: Effect,
    source: RuleSource,
    *,
    id_prefix: str,
    shell_tools: frozenset[str] = DEFAULT_SHELL_TOOLS,
) -> tuple[Rule, ...]:
    """Turn a config list into rules with the ids ``<id_prefix>.<effect>.<n>`` (from 1).

    Raises:
        ConfigError: If a pattern is not valid.
    """
    return tuple(
        Rule(
            id=f"{id_prefix}.{effect.value}.{number}",
            effect=effect,
            source=source,
            pattern=parse_pattern(text, shell_tools),
        )
        for number, text in enumerate(patterns, start=1)
    )


# --- matching -----------------------------------------------------------------------


def _plain_enough(invocation: Invocation, *, host: bool) -> bool:
    """Whether an allow rule may cover ``invocation`` at all.

    Always: no assignments in front, a command word that is known, and no
    redirection that writes a file (``echo x >> ~/.bashrc`` is not ``echo``). On the
    host backend, where the allow list is all that stands between the model and
    the machine, also: no redirection of any kind and no value the shell works out
    (expansion, command substitution, brace expansion, glob).
    """
    if invocation.assignments or (invocation.dynamic and invocation.dynamic[0]):
        return False
    for redirect in invocation.redirects:
        duplicates = redirect.op in (">&", "<&") and (
            redirect.target.isdigit() or redirect.target == "-"
        )
        if duplicates or (redirect.target == "/dev/null" and not redirect.dynamic):
            continue
        if host or redirect.writes:
            return False
    if not host:
        return True
    return not any(invocation.dynamic) and not any(
        _WILDCARDS.intersection(word) or _BRACE.search(word) for word in invocation.argv
    )


def invocation_matches(
    pattern: Pattern, invocation: Invocation, *, strict: bool, host: bool = False
) -> bool:
    """Whether a ``command`` pattern matches one command.

    Args:
        pattern: A pattern of kind ``command``.
        invocation: The command.
        strict: ``True`` for an allow rule: the command word must be spelled as in
            the rule and known (not an expansion), with no assignments in front
            and no redirection that writes a file. ``False`` for deny/ask: the
            program's directory is ignored.
        host: With ``strict``: the command runs on the host, so it must also have
            no redirection and no unknown value at all.
    """
    argv = invocation.argv
    words = pattern.words
    if not argv or len(argv) < len(words) or (not pattern.prefix and len(argv) != len(words)):
        return False
    if strict and not _plain_enough(invocation, host=host):
        return False
    head = argv[0] if strict else invocation.name
    if not (fnmatch.fnmatchcase(head, words[0]) or argv[0] == words[0]):
        return False
    return all(
        fnmatch.fnmatchcase(arg, word) for arg, word in zip(argv[1:], words[1:], strict=False)
    )


def pattern_matches(pattern: Pattern, subject: Subject, *, strict: bool) -> bool:  # noqa: PLR0911 - one exit per pattern kind
    """Whether ``pattern`` matches ``subject``.

    Args:
        pattern: The pattern.
        subject: The action and its facts.
        strict: ``True`` for an allow rule (everything must match), ``False`` for
            deny/ask (anything matching is enough). See the module docstring.
    """
    action = subject.action
    if action.kind != "tool_call" or not fnmatch.fnmatchcase(action.tool, pattern.tool):
        return False
    if pattern.kind == "any":
        return True
    if pattern.kind == "command":
        shell = subject.shell
        if shell is None:
            return False
        if not strict:
            return any(invocation_matches(pattern, inv, strict=False) for inv in shell.invocations)
        written = shell.written
        return (
            shell.readable
            and bool(written)
            and all(
                invocation_matches(pattern, inv, strict=True, host=subject.host) for inv in written
            )
        )
    if pattern.kind == "path":
        paths = subject.all_paths
        if not paths:
            return False
        if not strict:
            return any(glob_matches(pattern.glob, path, ignore_case=True) for path in paths)
        return not subject.location_unknown and all(
            glob_matches(pattern.glob, path) for path in paths
        )
    hosts = subject.hosts
    if not hosts:
        return False
    hits = [host is not None and _host_ok(host, pattern.glob) for host in hosts]
    return all(hits) if strict else any(hits)


def _host_ok(host: str, pattern: str) -> bool:
    if _WILDCARDS.intersection(pattern) and not pattern.startswith("*."):
        return fnmatch.fnmatchcase(host, pattern.lower())
    return host_matches(host, (pattern,))


def first_match(rules: Sequence[Rule], subject: Subject) -> Rule | None:
    """Return the first deny/ask rule that fires for ``subject``, if any."""
    for rule in rules:
        if pattern_matches(rule.pattern, subject, strict=False):
            return rule
    return None


def allow_rule_for(rules: Sequence[Rule], subject: Subject) -> Rule | None:
    """Return an allow rule that covers ``subject``, if the allow rules cover it.

    For a shell command line every written command must be matched by *some* rule
    (``npm test && git status`` is covered by ``bash(npm test)`` plus
    ``bash(git status)``); the rule matching the first command is returned.
    """
    shell = subject.shell
    if shell is None:
        for rule in rules:
            if pattern_matches(rule.pattern, subject, strict=True):
                return rule
        return None
    applicable = [
        rule
        for rule in rules
        if fnmatch.fnmatchcase(subject.action.tool, rule.pattern.tool)
        and rule.pattern.kind in ("any", "command")
    ]
    whole = next((rule for rule in applicable if rule.pattern.kind == "any"), None)
    if whole is not None:
        return whole
    # Every written command counts, also a bare `VAR=x` or `> file`: those match no
    # rule, so `PATH=./x; ls` is not covered by `bash(ls:*)`.
    written = shell.written
    if not shell.readable or not written:
        return None
    first: Rule | None = None
    for invocation in written:
        match = next(
            (
                r
                for r in applicable
                if invocation_matches(r.pattern, invocation, strict=True, host=subject.host)
            ),
            None,
        )
        if match is None:
            return None
        first = first or match
    return first
