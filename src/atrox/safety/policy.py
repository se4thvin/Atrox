"""The policy engine: who may do what, decided by harness code only.

Principle (``docs/DESIGN.md`` section 9): assume the model can be hijacked. Nothing
the model says grants an action. :class:`Policy` is a pure, deterministic function
from an action to *deny*, *ask* or *allow*; a model or classifier may be put in
front of it later, and then only to add denials.

How one action is decided (:meth:`Policy.evaluate`), first hit wins:

1. **Guardrails off** - the master switch. Everything is allowed, nothing is asked.
2. **Deny rules** (user, trusted project), and the memory files: a write to
   ``.agent/notes``, ``.agent/inbox``, ``.agent/log``, ``.agent/MEMORY.md`` or
   ``.agent/progress.md`` by anything but the memory tools is denied
   (``builtin.memory-file``).
3. **Plan mode** - a tool that is not read-only is denied.
3a. **A PreToolUse hook asks** (``Action.hook_ask``): ask, whatever else would allow
   the call. A hook can add a denial (the engine denies before asking the policy)
   or a question; it can never allow what the policy would not.
3b. **A tainted session** (:mod:`atrox.safety.taint`): if a built-in always-ask
   rule applies, ask, and nothing below stands in for a person's answer - no
   session approval, ``relax`` entry or allow rule, and no unattended responder.
4. **An exact session approval** - the user already said "allow for this session"
   to this very call (same tool, same arguments).
5. **Built-in always-ask rules** (:data:`BUILTIN_RULES`), unless relaxed - see below.
6. **Ask rules** (user, trusted project).
7. **Allow rules** (user, trusted project, session).
8. **Defaults**: read-only tools run; a shell command runs if the sandbox is a
   container and asks if it is the host; the harness's own bookkeeping tools run;
   a file edit inside the workspace runs in ``accept-edits`` mode and asks in
   ``default`` mode; any other tool asks.

Built-in always-ask rules cover what acts outside the sandbox or survives it:
outward-facing commands and tools, writes to files the host later runs, secrets,
plugin installs, new network domains. They can be lifted only by

* the master switch,
* a ``[[permissions.relax]]`` entry in the *user's* config,
* for ``builtin.outward-tool`` alone: the user naming the tool in their ``allow``
  list, or answering "allow for this session" for that tool,
* an exact session approval (step 4).

No rule from a project file relaxes them, trusted or not, and no rule at all
overrides a deny. In a tainted session none of these lift them either (except the
master switch): every such action is put before a person, "allow for this
session" counts for that one call only, and a run where nobody can be asked denies
it. A read of ``.agent/inbox`` (``builtin.memory-inbox-read``) is one of these
rules too: the inbox holds notes of tainted sessions nobody has approved yet.

:class:`PolicyGate` is the stateful part around the pure function: it resolves the
real location of touched paths, keeps the permission mode and the session
approvals, asks a person through an :class:`ApprovalResponder`, and writes every
decision to the audit log with the rule id, the approver and the mode. If the
audit log cannot be written while guardrails are on, the action is denied: nothing
runs unrecorded. With guardrails off the user has chosen that nothing blocks, so a
failed audit write is reported as an ``error`` event (``policy.audit_failed``) and
the action goes ahead.

What stays on with guardrails off: this module still audits every call and still
reports the state (``policy.mode_changed``, a warning, and ``by="guardrails_off"``
on every approval), and the snapshot store, loop guard, resource caps and denial
limits are not part of the policy at all.
"""

import asyncio
import fnmatch
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from enum import Enum, StrEnum
from types import MappingProxyType
from typing import Any, Final, Literal, Protocol

from atrox.core.config import PermissionsConfig, ProjectPermissions
from atrox.core.errors import AtroxError, ConfigError, SafetyError
from atrox.events import ErrorEvent, EventBus, PolicyModeChanged, WarningEvent
from atrox.safety.audit import Actor, AuditLog, Decision
from atrox.safety.commands import (
    RULE_DEPLOY,
    RULE_EMAIL,
    RULE_FORGE_WRITE,
    RULE_GIT_REMOTE_WRITE,
    RULE_HOST_EXECUTED_FILE,
    RULE_HTTP_WRITE,
    RULE_MEMORY_FILE,
    RULE_MEMORY_INBOX_READ,
    RULE_PACKAGE_PUBLISH,
    RULE_REMOTE_SHELL,
    RULE_SECRET_USE,
    RULE_UNPARSEABLE_SHELL,
    Finding,
    classify_shell,
    host_is_loopback,
    host_matches,
    memory_access,
)
from atrox.safety.paths import (
    PathResolver,
    host_executed,
    memory_file,
    memory_inbox,
    path_components,
    path_suffix_match,
)
from atrox.safety.rules import (
    DEFAULT_SHELL_TOOLS,
    Action,
    Effect,
    Pattern,
    Rule,
    RuleSource,
    Subject,
    action_digest,
    allow_rule_for,
    first_match,
    invocation_matches,
    parse_pattern,
    parse_rules,
    pattern_matches,
)
from atrox.safety.shell import Invocation
from atrox.safety.taint import TaintSource, TaintTracker

__all__ = [
    "BUILTIN_RULES",
    "DEFAULT_HARNESS_TOOLS",
    "DEFAULT_MEMORY_TOOLS",
    "RULE_GUARDRAILS_OFF",
    "RULE_NETWORK_DOMAIN",
    "RULE_OUTWARD_TOOL",
    "RULE_PLUGIN_INSTALL",
    "RULE_UNLISTED_ACTION",
    "RULE_UNRESOLVED_PATH",
    "ApprovalChoice",
    "ApprovalOrigin",
    "ApprovalPrompt",
    "ApprovalResponder",
    "ApprovalResponse",
    "BuiltinRule",
    "DenialLimits",
    "DenialTracker",
    "PermissionMode",
    "Policy",
    "PolicyDecision",
    "PolicyGate",
    "PolicyStatus",
    "SessionRule",
    "UnattendedResponder",
]

RULE_OUTWARD_TOOL: Final[str] = "builtin.outward-tool"
RULE_UNRESOLVED_PATH: Final[str] = "builtin.unresolved-path"
RULE_PLUGIN_INSTALL: Final[str] = "builtin.plugin-install"
RULE_NETWORK_DOMAIN: Final[str] = "builtin.network-domain"
RULE_UNLISTED_ACTION: Final[str] = "builtin.unlisted-action"
RULE_GUARDRAILS_OFF: Final[str] = "guardrails.off"
RULE_AUDIT_UNAVAILABLE: Final[str] = "audit.unavailable"
RULE_HOOK_ASK: Final[str] = "hook.ask"

DEFAULT_HARNESS_TOOLS: Final[frozenset[str]] = frozenset({"todo", "memory_write"})
"""Tools that only keep the harness's own notes under ``.agent/``; they run without
asking. (The memory layer decides itself where a write from a tainted session goes.)"""

DEFAULT_MEMORY_TOOLS: Final[frozenset[str]] = frozenset(
    {"memory_write", "memory_read", "memory_search"}
)
"""The memory tools: the only tools that may touch the protected memory files."""

_TARGET_CHARS: Final[int] = 300
_ACTION_KINDS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "plugin_install": RULE_PLUGIN_INSTALL,
        "secret_use": RULE_SECRET_USE,
        "network_domain": RULE_NETWORK_DOMAIN,
        # A change to an instruction file seen after a tool step (atrox.safety.integrity).
        "file_change": RULE_HOST_EXECUTED_FILE,
    }
)
GUARDRAILS_OFF_INDICATOR: Final[str] = "GUARDRAILS OFF"
_MAX_HOST_WRITES: Final[int] = 256
_GUARDRAILS_OFF_MESSAGE: Final[str] = (
    "Guardrails are OFF: every action is allowed without asking and without taint "
    "checks. Snapshots and undo, the audit log, the loop guard and the resource caps "
    "stay on."
)


class PermissionMode(StrEnum):
    """How much runs without asking (the master switch is separate)."""

    DEFAULT = "default"
    """Rules, always-ask classes, and a question before file edits."""
    ACCEPT_EDITS = "accept-edits"
    """As ``default``, but file edits inside the workspace run without asking."""
    PLAN = "plan"
    """Read-only tools only; everything else is denied."""


@dataclass(frozen=True, slots=True)
class BuiltinRule:
    """A built-in always-ask rule.

    Attributes:
        id: The rule id (``builtin.git-remote-write``).
        summary: What it covers, for documentation and prompts.
        relaxed_by_allow: Whether the user naming the tool in ``allow`` (or
            allowing the tool for the session) lifts it. ``False`` means only a
            ``[[permissions.relax]]`` entry or an exact session approval does.
    """

    id: str
    summary: str
    relaxed_by_allow: bool = False


def _builtin(*rules: BuiltinRule) -> Mapping[str, BuiltinRule]:
    return MappingProxyType({rule.id: rule for rule in rules})


BUILTIN_RULES: Final[Mapping[str, BuiltinRule]] = _builtin(
    BuiltinRule(RULE_GIT_REMOTE_WRITE, "git commands that change a remote (push ...)"),
    BuiltinRule(RULE_FORGE_WRITE, "gh/glab/hub commands that create or change something"),
    BuiltinRule(RULE_HTTP_WRITE, "HTTP requests that send data to a host that is not trusted"),
    BuiltinRule(RULE_REMOTE_SHELL, "connections to other machines (ssh, scp, rsync ...)"),
    BuiltinRule(RULE_EMAIL, "sending email"),
    BuiltinRule(RULE_PACKAGE_PUBLISH, "publishing packages or images"),
    BuiltinRule(RULE_DEPLOY, "deploying to clusters or cloud services"),
    BuiltinRule(RULE_HOST_EXECUTED_FILE, "writes to files the host later runs"),
    BuiltinRule(RULE_UNPARSEABLE_SHELL, "shell commands the policy cannot read"),
    BuiltinRule(RULE_SECRET_USE, "use of credentials"),
    BuiltinRule(RULE_OUTWARD_TOOL, "tools that act outside the sandbox", relaxed_by_allow=True),
    BuiltinRule(RULE_UNRESOLVED_PATH, "writes whose real location is unknown"),
    BuiltinRule(RULE_PLUGIN_INSTALL, "plugin installs"),
    BuiltinRule(RULE_NETWORK_DOMAIN, "network domains not yet allowed"),
    BuiltinRule(RULE_UNLISTED_ACTION, "actions of a kind the policy does not know"),
    BuiltinRule(RULE_MEMORY_INBOX_READ, "reads of the memory inbox (.agent/inbox)"),
)
"""Every built-in always-ask rule by id; the ids valid in ``[[permissions.relax]]``."""


@dataclass(frozen=True, slots=True)
class SessionRule:
    """An approval a person gave "for this session".

    Attributes:
        id: ``session.<n>``, recorded when the rule later allows a call.
        tool: The tool it is about.
        digest: :func:`~atrox.safety.rules.action_digest` of the approved call for
            an exact approval; ``None`` for an approval of every call of ``tool``.
    """

    id: str
    tool: str
    digest: str | None = None


@dataclass(frozen=True, slots=True)
class PolicyDecision:
    """What the policy says about one action.

    Attributes:
        effect: Deny, ask or allow.
        rule_id: The rule that decided (a config rule, a built-in rule, a mode or
            default rule such as ``mode.plan`` or ``default.read-only``).
        reason: Why, in words; a denial's reason is shown to the model.
        by: ``"policy"``, ``"guardrails_off"``, or the approver of an answer.
        source: Where the deciding rule comes from: a :class:`RuleSource` value,
            ``"mode"``, ``"default"`` or ``"guardrails"``.
        findings: The always-ask findings that made the policy ask.
        scope: What "allow for this session" would cover if this is an ask:
            ``"exact"`` (this call only) or ``"tool"`` (every call of the tool that
            would otherwise ask for the same default reason).
        taint: Set when the session is tainted and a person must decide: what
            tainted it. Only a person's answer settles such a question, and it
            counts for this one call.
        lifted: The always-ask findings this decision lets through without a
            new question: lifted by the user's ``relax`` entries or an approval
            given for the session; for an answer, the findings the person was
            shown. ``PolicyGate`` remembers an allowed call whose lifted findings
            include ``builtin.host-executed-file`` (:meth:`PolicyGate.approved_host_write`).
        person_only: Set on an ask that only a person's answer settles although
            the session is not tainted: a host-executed write after the integrity
            check could not verify everything (:meth:`PolicyGate.require_person_for_host_writes`).
    """

    effect: Effect
    rule_id: str
    reason: str
    by: str = "policy"
    source: str = "default"
    findings: tuple[Finding, ...] = ()
    scope: Literal["exact", "tool"] = "exact"
    taint: TaintSource | None = None
    lifted: tuple[Finding, ...] = ()
    person_only: bool = False


@dataclass(frozen=True, slots=True)
class _Relax:
    id: str
    rule: str
    pattern: Pattern | None


class Policy:
    """The rules of one session and the pure decision function over them.

    Immutable. The mode and the session approvals are passed to
    :meth:`evaluate`, so the same object answers for every state.
    """

    def __init__(  # noqa: PLR0913 - the parts of one session's rules
        self,
        permissions: PermissionsConfig | None = None,
        project: ProjectPermissions | None = None,
        *,
        sandboxed: bool = True,
        shell_tools: frozenset[str] = DEFAULT_SHELL_TOOLS,
        harness_tools: frozenset[str] = DEFAULT_HARNESS_TOOLS,
        memory_tools: frozenset[str] = DEFAULT_MEMORY_TOOLS,
        host_executed_paths: Sequence[str] = (),
    ) -> None:
        """Build the policy from configuration.

        Args:
            permissions: The user's ``[permissions]`` section.
            project: The rules of a *trusted* project file
                (``LoadedConfig.project_permissions``); ``None`` for none.
            sandboxed: Whether shell commands run in a container. With the host
                backend (``False``) a shell command asks unless a rule allows it.
            shell_tools: Tools whose ``command`` argument is a shell command line.
            harness_tools: Tools that only keep the harness's own notes.
            memory_tools: Tools that may touch the protected memory files.
            host_executed_paths: Workspace-relative files the host runs besides
                the built-in list: the scripts configured hooks run
                (``LoadedHooks.script_paths``). Writing to one, or naming one in a
                shell command, is ``builtin.host-executed-file``.

        Raises:
            ConfigError: If a rule pattern is not valid or a ``relax`` entry names
                an unknown built-in rule.
        """
        user = permissions if permissions is not None else PermissionsConfig()
        trusted = project if project is not None else ProjectPermissions()
        self._sandboxed: Final[bool] = sandboxed
        self._shell_tools: Final[frozenset[str]] = shell_tools
        self._harness_tools: Final[frozenset[str]] = harness_tools
        self._memory_tools: Final[frozenset[str]] = memory_tools
        self._scripts: Final[tuple[tuple[str, ...], ...]] = tuple(
            parts for parts in (path_components(path) for path in host_executed_paths) if parts
        )
        self._trusted_hosts: Final[tuple[str, ...]] = tuple(user.trusted_hosts)
        self.default_mode: Final[PermissionMode] = PermissionMode(user.mode)

        def rules(effect: Effect) -> tuple[Rule, ...]:
            return parse_rules(
                getattr(user, effect.value),
                effect,
                RuleSource.USER,
                id_prefix="user",
                shell_tools=shell_tools,
            ) + parse_rules(
                getattr(trusted, effect.value),
                effect,
                RuleSource.PROJECT,
                id_prefix="project",
                shell_tools=shell_tools,
            )

        self._deny: Final[tuple[Rule, ...]] = rules(Effect.DENY)
        self._ask: Final[tuple[Rule, ...]] = rules(Effect.ASK)
        self._allow: Final[tuple[Rule, ...]] = rules(Effect.ALLOW)
        relax: list[_Relax] = []
        for number, entry in enumerate(user.relax, start=1):
            if entry.rule not in BUILTIN_RULES:
                known = ", ".join(sorted(BUILTIN_RULES))
                raise ConfigError(
                    f"permissions.relax: unknown built-in rule {entry.rule!r}. Known: {known}"
                )
            pattern = parse_pattern(entry.match, shell_tools) if entry.match is not None else None
            relax.append(_Relax(f"user.relax.{number}", entry.rule, pattern))
        self._relax: Final[tuple[_Relax, ...]] = tuple(relax)

    @property
    def rules(self) -> tuple[Rule, ...]:
        """Every configured rule: deny, then ask, then allow."""
        return (*self._deny, *self._ask, *self._allow)

    @property
    def needs_real_paths(self) -> bool:
        """Whether read-only calls need their paths resolved too (a path rule exists)."""
        return any(rule.pattern.kind == "path" for rule in (*self._deny, *self._ask))

    def subject(self, action: Action) -> Subject:
        """Work out the facts rules match on for ``action``."""
        return Subject.of(action, self._shell_tools, host=not self._sandboxed)

    def evaluate(  # noqa: PLR0911, PLR0913 - the decision ladder, one exit per step
        self,
        action: Action,
        *,
        mode: PermissionMode | None = None,
        guardrails: bool = True,
        session: Sequence[SessionRule] = (),
        taint: TaintSource | None = None,
        host_executed: Sequence[str] = (),
        person_for_host: Sequence[str] = (),
    ) -> PolicyDecision:
        """Decide about ``action``; see the module docstring for the order.

        Args:
            action: What the agent wants to do.
            mode: The permission mode; ``None`` uses the configured one.
            guardrails: ``False`` when the master switch is off.
            session: The approvals given for this session so far.
            taint: What tainted the session; ``None`` while it is clean.
            host_executed: Host-executed files added during the session (the
                scripts of hooks approved since it started), on top of the
                ``host_executed_paths`` the policy was built with.
            person_for_host: Why host-executed writes need a person's answer for
                the rest of the session (the integrity check could not verify
                everything); empty when they do not. Like a taint, but for
                ``builtin.host-executed-file`` alone.
        """
        if not guardrails:
            return PolicyDecision(
                Effect.ALLOW,
                RULE_GUARDRAILS_OFF,
                "guardrails are off",
                by="guardrails_off",
                source="guardrails",
            )
        mode = mode if mode is not None else self.default_mode
        subject = self.subject(action)
        is_tool = action.kind == "tool_call"

        denied = first_match(self._deny, subject)
        if denied is not None:
            return PolicyDecision(
                Effect.DENY,
                denied.id,
                f"blocked by the permission rule `{denied.pattern.text}`",
                source=denied.source.value,
            )
        memory = self._memory_write(subject)
        if memory is not None:
            return PolicyDecision(
                Effect.DENY,
                RULE_MEMORY_FILE,
                f"{memory}. Only the memory tools write there: use memory_write",
                source=RuleSource.BUILTIN.value,
            )
        if mode is PermissionMode.PLAN and not (is_tool and action.read_only):
            return PolicyDecision(
                Effect.DENY,
                "mode.plan",
                f"plan mode allows read-only tools only, and `{action.tool}` is not one. "
                "Present your plan instead of acting",
                source="mode",
            )

        if action.hook_ask is not None:
            # A hook the user configured wants a person to decide. Not even an
            # approval given earlier for this exact call stands in for that answer.
            return PolicyDecision(
                Effect.ASK,
                RULE_HOOK_ASK,
                f"a PreToolUse hook asks first: {action.hook_ask}",
                source="hook",
            )

        if taint is not None:
            # Untrusted content is in the context: whatever the model asks for now
            # may be what that content told it to ask for. No earlier approval, no
            # relax entry and no allow rule stands in for a person's answer.
            findings = self._findings(subject, self._with_scripts(host_executed))
            if findings:
                details = "; ".join(dict.fromkeys(finding.detail for finding in findings))
                return PolicyDecision(
                    Effect.ASK,
                    findings[0].rule_id,
                    f"{details} (the session is tainted by {taint.describe()}, so a "
                    "person must decide)",
                    source=RuleSource.BUILTIN.value,
                    findings=findings,
                    taint=taint,
                )

        findings = self._findings(subject, self._with_scripts(host_executed))
        if person_for_host and any(f.rule_id == RULE_HOST_EXECUTED_FILE for f in findings):
            # The integrity check could not verify the host-executed files: no
            # earlier approval, relax entry or allow rule stands in for a person.
            details = "; ".join(dict.fromkeys(finding.detail for finding in findings))
            return PolicyDecision(
                Effect.ASK,
                RULE_HOST_EXECUTED_FILE,
                f"{details} (the host-executed files could not all be verified: "
                f"{'; '.join(person_for_host)}; so a person must decide)",
                source=RuleSource.BUILTIN.value,
                findings=findings,
                person_only=True,
            )
        digest = action_digest(action)
        pin = next((rule for rule in session if rule.digest == digest), None)
        if pin is not None:
            return PolicyDecision(
                Effect.ALLOW,
                pin.id,
                "this exact call was approved for the session",
                source=RuleSource.SESSION.value,
                lifted=findings,
            )
        tool_rule = next(
            (rule for rule in session if rule.digest is None and rule.tool == action.tool), None
        )
        decision = self._after_findings(subject, mode, findings, tool_rule, is_tool=is_tool)
        lifted = tuple(finding for finding in findings if finding not in decision.findings)
        return replace(decision, lifted=lifted) if lifted else decision

    def _after_findings(
        self,
        subject: Subject,
        mode: PermissionMode,
        findings: tuple[Finding, ...],
        tool_rule: SessionRule | None,
        *,
        is_tool: bool,
    ) -> PolicyDecision:
        """Steps 5 to 8 of the decision ladder, once the findings are known."""
        action = subject.action
        open_findings = tuple(
            finding for finding in findings if not self._relaxed(finding, subject, tool_rule)
        )
        if open_findings:
            first = open_findings[0]
            details = "; ".join(dict.fromkeys(finding.detail for finding in open_findings))
            scope: Literal["exact", "tool"] = (
                "tool" if all(f.rule_id == RULE_OUTWARD_TOOL for f in open_findings) else "exact"
            )
            return PolicyDecision(
                Effect.ASK,
                first.rule_id,
                details,
                source=RuleSource.BUILTIN.value,
                findings=open_findings,
                scope=scope,
            )
        if not is_tool:
            return PolicyDecision(
                Effect.ALLOW, "default.relaxed-action", f"{action.kind} needs no approval here"
            )

        asked = first_match(self._ask, subject)
        if asked is not None:
            return PolicyDecision(
                Effect.ASK,
                asked.id,
                f"the permission rule `{asked.pattern.text}` asks first",
                source=asked.source.value,
            )

        allowed = allow_rule_for(self._allow, subject)
        if allowed is not None:
            return PolicyDecision(
                Effect.ALLOW,
                allowed.id,
                f"allowed by the permission rule `{allowed.pattern.text}`",
                source=allowed.source.value,
            )
        if tool_rule is not None:
            return PolicyDecision(
                Effect.ALLOW,
                tool_rule.id,
                f"`{action.tool}` was approved for the session",
                source=RuleSource.SESSION.value,
            )
        return self._default(subject, mode)

    def _default(  # noqa: PLR0911 - one exit per default
        self, subject: Subject, mode: PermissionMode
    ) -> PolicyDecision:
        action = subject.action
        # A shell command is decided as one even when its tool says it only reads
        # (the explore helper's `bash`): on the host it asks.
        if subject.shell is not None:
            if self._sandboxed:
                return PolicyDecision(
                    Effect.ALLOW, "default.shell-in-sandbox", "shell command inside the sandbox"
                )
            return PolicyDecision(
                Effect.ASK, "default.shell-on-host", "shell command on the host (no container)"
            )
        if action.read_only:
            return PolicyDecision(Effect.ALLOW, "default.read-only", "read-only tool")
        if action.tool in self._harness_tools:
            return PolicyDecision(Effect.ALLOW, "default.harness-state", "harness bookkeeping")
        if not action.outward_facing and action.paths:
            if mode is PermissionMode.ACCEPT_EDITS:
                return PolicyDecision(
                    Effect.ALLOW,
                    "mode.accept-edits",
                    "file edit inside the workspace",
                    source="mode",
                )
            return PolicyDecision(
                Effect.ASK,
                "mode.default.edit",
                f"`{action.tool}` changes files in the workspace",
                source="mode",
                scope="tool",
            )
        return PolicyDecision(
            Effect.ASK,
            "default.unlisted-tool",
            f"no rule allows `{action.tool}`",
            scope="tool",
        )

    def _with_scripts(self, extra: Sequence[str]) -> tuple[tuple[str, ...], ...]:
        if not extra:
            return self._scripts
        added = tuple(parts for parts in (path_components(path) for path in extra) if parts)
        return self._scripts + added

    def _findings(
        self, subject: Subject, scripts: tuple[tuple[str, ...], ...]
    ) -> tuple[Finding, ...]:
        """The built-in always-ask findings for ``subject``."""
        action = subject.action
        if action.kind != "tool_call":
            if action.kind == "network_domain" and (
                host_is_loopback(action.tool.lower())
                or host_matches(action.tool, self._trusted_hosts)
            ):
                return ()
            rule = _ACTION_KINDS.get(action.kind, RULE_UNLISTED_ACTION)
            return (Finding(rule, f"{action.kind}: {action.tool}"),)
        if subject.shell is not None:
            reads = tuple(
                Finding(RULE_MEMORY_INBOX_READ, f"{read} (the memory inbox)")
                for read in memory_access(subject.shell).reads
            )
            return (
                classify_shell(subject.shell, trusted_hosts=self._trusted_hosts)
                + _script_findings(subject.shell.invocations, scripts)
                + reads
            )
        found: list[Finding] = []
        if action.tool not in self._memory_tools:
            inbox = next(
                (p for p in subject.all_paths if memory_inbox(p, directories=action.read_only)),
                None,
            )
            if inbox is not None:
                found.append(
                    Finding(
                        RULE_MEMORY_INBOX_READ,
                        f"`{action.tool}` reads {inbox}: the memory inbox holds notes of "
                        "tainted sessions nobody has approved",
                    )
                )
        if not action.read_only:
            named = [
                (path, name)
                for path in subject.all_paths
                if (name := host_executed(path) or _hook_script(path, scripts)) is not None
            ]
            if named:
                path, name = named[0]
                found.append(
                    Finding(
                        RULE_HOST_EXECUTED_FILE,
                        f"`{action.tool}` writes {path}, which the host may run ({name})",
                        paths=tuple(dict.fromkeys(p for p, _ in named)),
                    )
                )
            if subject.location_unknown:
                found.append(
                    Finding(
                        RULE_UNRESOLVED_PATH,
                        f"`{action.tool}`: the real location of a path is outside the "
                        "workspace or could not be checked",
                    )
                )
        if action.outward_facing:
            found.append(Finding(RULE_OUTWARD_TOOL, f"`{action.tool}` can act outside the sandbox"))
        return tuple(found)

    def _memory_write(self, subject: Subject) -> str | None:
        """Why ``subject`` writes a protected memory file, or ``None``.

        The memory tools are exempt; they enforce the memory layer's rules
        themselves (schema, one note per call, the inbox for tainted sessions).
        """
        action = subject.action
        if action.kind != "tool_call" or action.tool in self._memory_tools:
            return None
        if subject.shell is not None:
            writes = memory_access(subject.shell).writes
            return f"`{action.tool}` {writes[0]}" if writes else None
        if action.read_only:
            return None
        for path in subject.all_paths:
            found = memory_file(path, directories=True)
            if found is not None:
                return f"`{action.tool}` writes {path}, a memory file ({found})"
        return None

    def _relaxed(self, finding: Finding, subject: Subject, tool_rule: SessionRule | None) -> bool:
        """Whether the user lifted the built-in rule behind ``finding`` for this action."""
        tool = subject.action.tool
        for relax in self._relax:
            if relax.rule != finding.rule_id:
                continue
            pattern = relax.pattern
            if pattern is None:
                return True
            if pattern.kind == "command" and finding.argv:
                if fnmatch.fnmatchcase(tool, pattern.tool) and invocation_matches(
                    pattern, Invocation(argv=finding.argv), strict=False
                ):
                    return True
            elif pattern.kind != "command" and pattern_matches(pattern, subject, strict=True):
                return True
        builtin = BUILTIN_RULES.get(finding.rule_id)
        if builtin is None or not builtin.relaxed_by_allow:
            return False
        if tool_rule is not None:
            return True
        own = tuple(rule for rule in self._allow if rule.source is RuleSource.USER)
        return allow_rule_for(own, subject) is not None


# --- asking a person ------------------------------------------------------------------


class ApprovalChoice(StrEnum):
    """A person's answer to an approval request."""

    ALLOW_ONCE = "allow_once"
    ALLOW_SESSION = "allow_session"
    """Allow, and do not ask again in this session (see :attr:`ApprovalPrompt.scope`)."""
    DENY = "deny"


@dataclass(frozen=True, slots=True)
class ApprovalPrompt:
    """What a responder is asked to decide.

    Attributes:
        approval_id: Id of the request (the ``approval.requested`` event has it).
        action: The exact action: tool name and unchanged arguments.
        rule_id: The rule that asks.
        reason: Why it asks.
        findings: The always-ask findings, if a built-in rule asks.
        scope: What ``ALLOW_SESSION`` would cover: ``"exact"`` (only a call with
            these very arguments) or ``"tool"`` (later calls of this tool that
            would ask for the same default reason; always-ask classes and ask
            rules keep asking).
        mode: The permission mode in force.
        taint: What tainted the session, when that is why a person must decide.
            Then only a person may answer: an automatic answer is a denial, and
            ``ALLOW_SESSION`` counts as ``ALLOW_ONCE``.
        person_only: Only a person's answer settles this request although the
            session is not tainted (host-executed writes after an unverifiable
            integrity check); an automatic answer is a denial.
    """

    approval_id: str
    action: Action
    rule_id: str
    reason: str
    findings: tuple[Finding, ...] = ()
    scope: Literal["exact", "tool"] = "exact"
    mode: PermissionMode = PermissionMode.DEFAULT
    taint: TaintSource | None = None
    person_only: bool = False


class ApprovalOrigin(Enum):
    """Where an approval answer came from: a person, or something that answered for one.

    Every :class:`ApprovalResponse` must say (the field has no default, so the type
    checker refuses a response that does not). In a tainted session only a
    :attr:`HUMAN` answer can allow an always-ask action; any other origin counts as
    a denial, whatever its choice says.
    """

    HUMAN = "human"
    """A person answered, at the CLI or TUI prompt that showed the request."""
    UNATTENDED = "unattended"
    """The fixed answer of a run where nobody can be asked."""
    HOOK = "hook"
    """A lifecycle hook (a script the user configured) answered."""
    EXTENSION = "extension"
    """An extension, plugin or any other program answered."""


@dataclass(frozen=True, slots=True)
class ApprovalResponse:
    """A responder's answer.

    Attributes:
        choice: Allow once, allow for the session, or deny.
        origin: Who produced the answer: a person or something automatic. Only a
            responder that put the request before a person and got that person's
            answer may say :attr:`ApprovalOrigin.HUMAN`.
        feedback: With a denial: what the person wants the model to know or do
            instead. It becomes the denial's reason, which the model sees.
        approver: Who answered, for the audit log: ``"user"``, a user name, or
            ``"unattended"`` for the automatic answer of a headless run.
    """

    choice: ApprovalChoice
    origin: ApprovalOrigin
    feedback: str | None = None
    approver: str = "user"


class ApprovalResponder(Protocol):
    """Puts an approval request before a person and returns the answer.

    The CLI and the TUI implement this. The call may take as long as the person
    does; the engine bounds it with ``EngineConfig.approval_timeout_s`` and cancels
    it on interrupt, so an implementation must be cancellation-safe.
    """

    async def respond(self, prompt: ApprovalPrompt) -> ApprovalResponse:
        """Return the person's answer to ``prompt``."""
        ...


class UnattendedResponder:
    """Answers at once, for runs where nobody can be asked (headless mode).

    The default answer is a denial that tells the model why, so it can carry on
    another way; ``answer="allow"`` (``permissions.unattended`` in the user config)
    approves instead, except in a tainted session or for a request only a person
    may settle (``ApprovalPrompt.person_only``), where it denies: the gate would
    refuse an automatic approval anyway.
    """

    def __init__(self, answer: Literal["deny", "allow"] = "deny") -> None:
        """Create the responder with its fixed ``answer``."""
        self._answer: Final[Literal["deny", "allow"]] = answer

    async def respond(self, prompt: ApprovalPrompt) -> ApprovalResponse:
        """Answer ``prompt`` without asking anyone."""
        if prompt.taint is not None:
            return ApprovalResponse(
                ApprovalChoice.DENY,
                feedback=(
                    f"this action needs a person's approval ({prompt.reason}; rule "
                    f"{prompt.rule_id}). The session read untrusted content, so it "
                    "cannot be approved automatically, and nobody can be asked in "
                    "this unattended run"
                ),
                approver="unattended",
                origin=ApprovalOrigin.UNATTENDED,
            )
        if self._answer == "allow" and prompt.person_only:
            return ApprovalResponse(
                ApprovalChoice.DENY,
                feedback=(
                    f"this action needs a person's approval ({prompt.reason}; rule "
                    f"{prompt.rule_id}). Only a person's answer counts for it, and "
                    "nobody can be asked in this unattended run"
                ),
                approver="unattended",
                origin=ApprovalOrigin.UNATTENDED,
            )
        if self._answer == "allow":
            return ApprovalResponse(
                ApprovalChoice.ALLOW_ONCE, ApprovalOrigin.UNATTENDED, approver="unattended"
            )
        return ApprovalResponse(
            ApprovalChoice.DENY,
            feedback=(
                f"this action needs a person's approval ({prompt.reason}; rule "
                f"{prompt.rule_id}) and nobody can be asked in this unattended run"
            ),
            approver="unattended",
            origin=ApprovalOrigin.UNATTENDED,
        )


# --- denial limits ---------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DenialLimits:
    """When repeated denials stop a run.

    Attributes:
        consecutive: Denied tool calls in a row that stop it.
        total: Denied tool calls in all that stop it.
    """

    consecutive: int = 3
    total: int = 20


class DenialTracker:
    """Counts denied tool calls and says when a run must stop.

    A model that keeps asking for what it may not do is stuck or hijacked; either
    way more turns of the same help nobody. Always on, in every mode.
    """

    def __init__(self, limits: DenialLimits | None = None) -> None:
        """Create the tracker with nothing counted."""
        self._limits: Final[DenialLimits] = limits if limits is not None else DenialLimits()
        self._streak = 0
        self._total = 0

    @property
    def streak(self) -> int:
        """Denied calls in a row, up to now."""
        return self._streak

    @property
    def total(self) -> int:
        """Denied calls since the last :meth:`reset`."""
        return self._total

    def reset(self) -> None:
        """Start counting afresh (a new run)."""
        self._streak = 0
        self._total = 0

    def record(self, denied: bool) -> str | None:
        """Count one finished tool call.

        Returns:
            The reason to stop the run if a limit is reached, else ``None``.
        """
        if not denied:
            self._streak = 0
            return None
        self._streak += 1
        self._total += 1
        if self._streak >= self._limits.consecutive:
            return (
                f"stopped: {self._streak} tool calls in a row were denied. The agent "
                "keeps asking for actions it is not allowed to take"
            )
        if self._total >= self._limits.total:
            return f"stopped: {self._total} tool calls were denied in this run"
        return None


# --- the gate ----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PolicyStatus:
    """The policy's current state, for a status line.

    Attributes:
        mode: The permission mode.
        guardrails: Whether the guardrails are on.
        indicator: A label a front end must keep on screen, or ``None``:
            ``"GUARDRAILS OFF"`` while the master switch is off.
    """

    mode: PermissionMode
    guardrails: bool

    @property
    def indicator(self) -> str | None:
        """The persistent warning label, if one is due."""
        return None if self.guardrails else GUARDRAILS_OFF_INDICATOR


class PolicyGate:
    """Decides about actions for one session and records every decision.

    The engine reaches it through ``atrox.engine.PolicyApprovalGate``; anything
    else that needs a decision (a plugin install, a secret) calls :meth:`check`
    and :meth:`resolve` itself.
    """

    def __init__(  # noqa: PLR0913 - the collaborators of one session
        self,
        policy: Policy,
        *,
        audit: AuditLog,
        bus: EventBus,
        session_id: str,
        responder: ApprovalResponder | None = None,
        resolver: PathResolver | None = None,
        guardrails: bool = True,
        mode: PermissionMode | None = None,
        taint: TaintTracker | None = None,
    ) -> None:
        """Create the gate.

        Args:
            policy: The session's rules.
            audit: Where every decision is recorded.
            bus: Where mode changes and warnings are published.
            session_id: Stamped on audit records.
            responder: Asks a person; ``None`` denies whatever needs approval
                (:class:`UnattendedResponder`).
            resolver: Finds the real location of touched paths. Without one, path
                rules see paths as written only.
            guardrails: ``False`` when the master switch is off
                (``GuardrailsConfig.enabled``). Only the user's own configuration
                or command line can say so; the config loader drops the key from
                every project file, trusted or not.
            mode: The permission mode to start in; ``None`` uses the policy's.
            taint: The session's taint tracker; ``None`` treats the session as
                clean. The gate tells it whether the guardrails gate the taint.
        """
        self._policy: Final[Policy] = policy
        self._audit: Final[AuditLog] = audit
        self._bus: Final[EventBus] = bus
        self._session_id: Final[str] = session_id
        self._responder: Final[ApprovalResponder] = (
            responder if responder is not None else UnattendedResponder()
        )
        self._resolver: Final[PathResolver | None] = resolver
        self._mode: PermissionMode = mode if mode is not None else policy.default_mode
        self._guardrails: Literal["on", "off"] = "on" if guardrails else "off"
        self._session: Final[list[SessionRule]] = []
        # Host-executed files added during the session (`add_host_executed_paths`).
        self._host_executed: Final[list[str]] = []
        self._asked: Final[dict[str, PolicyDecision]] = {}
        # Tool calls allowed although they write host-executed files (by a person,
        # or by the user's relax entries or session approvals), oldest first.
        self._host_writes: Final[dict[str, tuple[str, ...]]] = {}
        # Why host-executed writes need a person (the integrity check could not
        # verify everything); empty while they do not. Only ever grows.
        self._person_for_host: Final[list[str]] = []
        # The `warn` argument of an announcement still to be made (see
        # `announce_before_first_decision`); empty when none is pending.
        self._pending_announcement: Final[list[bool]] = []
        self._taint: Final[TaintTracker | None] = taint
        if taint is not None:
            taint.set_gating(guardrails)

    # --- state ----------------------------------------------------------------------------

    @property
    def status(self) -> PolicyStatus:
        """The current mode and guardrails state."""
        return PolicyStatus(self._mode, self._guardrails == "on")

    @property
    def taint(self) -> TaintSource | None:
        """What tainted the session, if anything (tracked with guardrails off too)."""
        return self._taint.source if self._taint is not None else None

    @property
    def session_rules(self) -> tuple[SessionRule, ...]:
        """The approvals given for this session so far."""
        return tuple(self._session)

    async def announce(self, *, warn: bool = True) -> None:
        """Publish and audit the starting state; call once when the session starts.

        Args:
            warn: Whether to publish the ``guardrails.off`` warning too when the
                master switch is off. A composition root that publishes its own
                (with more to say, such as the host backend) passes ``False``.
        """
        self._pending_announcement.clear()
        await self._changed(None, None, "config", warn=warn)
        if self._taint is not None:
            self._taint.announce()

    def announce_before_first_decision(self, *, warn: bool = True) -> None:
        """Have the starting state announced just before the first decision or change.

        For a session whose event stream must begin with ``session.started``: the
        announcement then follows it, and still precedes everything this gate decides.
        """
        self._pending_announcement[:] = [warn]

    async def _announce_if_pending(self) -> None:
        if self._pending_announcement:
            await self.announce(warn=self._pending_announcement[0])

    async def set_mode(self, mode: PermissionMode, *, by: str = "user") -> None:
        """Change the permission mode; the change is published and audited."""
        await self._announce_if_pending()
        previous = self._mode
        if mode is previous:
            return
        self._mode = mode
        await self._changed(previous, self._guardrails, by)

    async def set_guardrails(self, enabled: bool, *, by: str = "user") -> None:
        """Turn the master switch; a decision of the user, never of a project or model.

        The change is published and audited. Turning guardrails on again keeps the
        session approvals given before.
        """
        await self._announce_if_pending()
        previous = self._guardrails
        current: Literal["on", "off"] = "on" if enabled else "off"
        if current == previous:
            return
        self._guardrails = current
        if self._taint is not None:
            self._taint.set_gating(enabled)
        await self._changed(self._mode, previous, by)

    async def _changed(
        self,
        previous_mode: PermissionMode | None,
        previous_guardrails: Literal["on", "off"] | None,
        by: str,
        *,
        warn: bool = True,
    ) -> None:
        self._bus.publish(
            PolicyModeChanged(
                mode=self._mode.value,
                guardrails=self._guardrails,
                previous=previous_mode.value if previous_mode is not None else None,
                previous_guardrails=previous_guardrails,
                by=by,
            )
        )
        if warn and self._guardrails == "off" and previous_guardrails != "off":
            self._bus.publish(
                WarningEvent(
                    code="guardrails.off",
                    message=_GUARDRAILS_OFF_MESSAGE,
                    details={"indicator": GUARDRAILS_OFF_INDICATOR, "by": by},
                )
            )
        details: dict[str, Any] = {
            "mode": self._mode.value,
            "guardrails": self._guardrails,
            "previous_mode": previous_mode.value if previous_mode is not None else None,
            "previous_guardrails": previous_guardrails,
        }
        try:
            await asyncio.to_thread(
                self._audit.append,
                actor=Actor.USER,
                action="policy.mode",
                target=f"{self._mode.value}, guardrails {self._guardrails}",
                session_id=self._session_id,
                approver=by,
                details=details,
            )
        except SafetyError as exc:
            self._audit_failed(exc)

    @property
    def host_executed_paths(self) -> tuple[str, ...]:
        """The host-executed files added during this session."""
        return tuple(self._host_executed)

    async def add_host_executed_paths(self, paths: Sequence[str], *, by: str) -> tuple[str, ...]:
        """Treat ``paths`` as host-executed from now on (``builtin.host-executed-file``).

        For files that start running on the host during a session: the scripts of
        a hook the user approved. Paths can only be added, never removed, and each
        addition is written to the audit log (``policy.host_executed``).

        Args:
            paths: Workspace-relative paths.
            by: What added them (``"hooks.approved"``).

        Returns:
            The paths that were not protected yet.
        """
        added = tuple(
            dict.fromkeys(path for path in paths if path and path not in self._host_executed)
        )
        if not added:
            return ()
        self._host_executed.extend(added)
        try:
            await asyncio.to_thread(
                self._audit.append,
                actor=Actor.USER,
                action="policy.host_executed",
                target=", ".join(added),
                session_id=self._session_id,
                approver=by,
                details={"paths": list(added), "by": by},
            )
        except SafetyError as exc:
            self._audit_failed(exc)
        return added

    # --- decisions ------------------------------------------------------------------------

    async def check(self, action: Action) -> PolicyDecision:
        """Decide about ``action`` without involving a person, and record the decision.

        Returns:
            Allow or deny if the policy settles it; ask if a person must decide
            (then call :meth:`resolve`).
        """
        await self._announce_if_pending()
        if self._guardrails == "on":
            action = await self._with_real_paths(action)
        decision = await self._evaluate(action)
        if decision.effect is Effect.ASK:
            self._asked[self._key(action)] = decision
        recorded = await self._record(action, decision, Actor.RULE)
        final = decision if recorded is None else recorded
        self._note_host_write(action, final, human=False)
        return final

    @property
    def host_writes_need_person(self) -> tuple[str, ...]:
        """Why host-executed writes need a person's answer now; empty if they do not."""
        return tuple(self._person_for_host)

    def require_person_for_host_writes(self, reason: str) -> None:
        """From now on, only a person's answer approves a host-executed write.

        For the rest of the session: ``builtin.host-executed-file`` is asked like
        in a tainted session (no session approval, ``relax`` entry, allow rule or
        unattended answer stands in for a person), without tainting the session.
        The integrity check calls it when a scan could not verify everything (a
        cap reached in a large workspace, a pointer it cannot read like git).
        """
        if reason and reason not in self._person_for_host:
            self._person_for_host.append(reason)

    def approved_host_write(self, tool_call_id: str | None) -> tuple[str, ...]:
        """The protected paths the call ``tool_call_id`` was allowed to write.

        Non-empty when the gate allowed the call although ``builtin.host-executed-file``
        applied: a person approved it (or "allow for this session" earlier), or the
        user's own configuration lifted the rule (``relax``, ``permissions.unattended
        = "allow"``). In a tainted session only a person's answer counts (as for
        the always-ask rules themselves). The paths are those the findings named
        (``Finding.paths``: a file, a directory entered, ``.git/config`` for
        ``git config``, or the text that names them); ``atrox.safety.integrity``
        takes the call's changes to those and treats every other change as foreign.

        Each answer is given once. Asking also forgets every older record: calls
        run one after another, so a record left by a call that was allowed but
        never ran cannot be picked up by a later call with the same id.
        """
        if tool_call_id is None:
            return ()
        paths = self._host_writes.pop(tool_call_id, ())
        self._host_writes.clear()
        return paths

    def pending_host_write(self, tool_call_id: str) -> tuple[str, ...]:
        """The protected paths the call ``tool_call_id`` was allowed to write, kept.

        What :meth:`approved_host_write` will give for that call, without using it
        up: ``atrox.safety.integrity`` grants these paths while the call runs, so
        another holder's check does not undo the approved write.
        """
        return self._host_writes.get(tool_call_id, ())

    def _note_host_write(self, action: Action, decision: PolicyDecision, *, human: bool) -> None:
        if decision.effect is not Effect.ALLOW or action.tool_call_id is None:
            return
        strict = decision.taint is not None or self.taint is not None or self._person_for_host
        if strict and not human:
            return  # tainted or unverified: only a person's answer approves a host write
        paths = tuple(
            dict.fromkeys(
                path
                for finding in decision.lifted
                if finding.rule_id == RULE_HOST_EXECUTED_FILE
                for path in finding.paths
            )
        )
        if not paths:
            return
        self._host_writes.pop(action.tool_call_id, None)
        self._host_writes[action.tool_call_id] = paths
        while len(self._host_writes) > _MAX_HOST_WRITES:
            del self._host_writes[next(iter(self._host_writes))]

    async def resolve(self, action: Action, approval_id: str) -> PolicyDecision:
        """Ask a person about an action :meth:`check` said to ask about.

        Returns:
            Allow or deny, with the approver in ``by`` and, for a denial, the
            person's feedback as the reason. Cancelling the call (interrupt,
            timeout) records the request as abandoned and decides nothing.
        """
        asked = self._asked.pop(self._key(action), None)
        if asked is None:
            asked = self._policy.evaluate(
                action,
                mode=self._mode,
                guardrails=self._guardrails == "on",
                session=self._session,
                taint=self.taint,
                host_executed=tuple(self._host_executed),
                person_for_host=tuple(self._person_for_host),
            )
        if asked.effect is not Effect.ASK:
            return asked
        prompt = ApprovalPrompt(
            approval_id=approval_id,
            action=action,
            rule_id=asked.rule_id,
            reason=asked.reason,
            findings=asked.findings,
            scope=asked.scope,
            mode=self._mode,
            taint=asked.taint,
            person_only=asked.person_only,
        )
        try:
            response = await self._responder.respond(prompt)
        except asyncio.CancelledError:
            # No await here: the cancellation must go on. The append is short.
            try:
                self._audit.append(
                    **self._fields(
                        action,
                        Actor.RULE,
                        Decision.DENY,
                        asked.rule_id,
                        None,
                        {
                            "approval_id": approval_id,
                            "outcome": "abandoned",
                            "reason": "interrupted or timed out before anyone answered",
                        },
                    )
                )
            except SafetyError as exc:
                self._audit_failed(exc)
            raise
        extra: dict[str, Any] = {
            "approval_id": approval_id,
            "choice": response.choice.value,
            "origin": response.origin.value,
        }
        person_only = asked.taint is not None or asked.person_only
        if person_only and response.choice is not ApprovalChoice.DENY:
            why = "the session is tainted" if asked.taint is not None else "unverified files"
            if response.origin is not ApprovalOrigin.HUMAN:
                # Only a person may approve here: an answer of any other origin
                # is a denial, whatever it says.
                response = ApprovalResponse(
                    ApprovalChoice.DENY,
                    response.origin,
                    feedback=(
                        f"this action needs a person's approval ({asked.reason}); "
                        f"{why}, so it cannot be approved automatically"
                    ),
                    approver=response.approver,
                )
                extra["refused"] = f"{why}: an automatic approval does not count"
            elif response.choice is ApprovalChoice.ALLOW_SESSION:
                response = replace(response, choice=ApprovalChoice.ALLOW_ONCE)
                extra["session_rule"] = None
                extra["refused"] = f"{why}: approved for this call only"
        if response.choice is ApprovalChoice.DENY:
            feedback = (response.feedback or "").strip()
            extra["feedback"] = feedback or None
            decision = PolicyDecision(
                Effect.DENY,
                asked.rule_id,
                feedback or f"{response.approver} declined this action",
                by=response.approver,
                source=asked.source,
                findings=asked.findings,
                taint=asked.taint,
            )
        else:
            rule_id = asked.rule_id
            if response.choice is ApprovalChoice.ALLOW_SESSION:
                rule = SessionRule(
                    id=f"session.{len(self._session) + 1}",
                    tool=action.tool,
                    digest=action_digest(action) if asked.scope == "exact" else None,
                )
                self._session.append(rule)
                extra["session_rule"] = rule.id
                extra["session_scope"] = asked.scope
            decision = PolicyDecision(
                Effect.ALLOW,
                rule_id,
                f"approved by {response.approver}",
                by=response.approver,
                source=asked.source,
                findings=asked.findings,
                taint=asked.taint,
                lifted=asked.findings + asked.lifted,
            )
        actor = Actor.USER if response.origin is ApprovalOrigin.HUMAN else Actor.RULE
        recorded = await self._record(action, decision, actor, response.approver, extra)
        final = decision if recorded is None else recorded
        self._note_host_write(action, final, human=response.origin is ApprovalOrigin.HUMAN)
        return final

    # --- helpers --------------------------------------------------------------------------

    async def _evaluate(self, action: Action) -> PolicyDecision:
        """Run the pure decision off the event loop; a failure to decide is an ask.

        The analysis is bounded by the size of its input, but it is still work the
        event loop should not wait for: in a thread, the engine's deadline for the
        check can fire. A session rule added meanwhile is seen by the next call.
        """
        mode, guardrails, session = self._mode, self._guardrails == "on", tuple(self._session)
        taint = self.taint
        extra = tuple(self._host_executed)
        person_for_host = tuple(self._person_for_host)
        try:
            return await asyncio.to_thread(
                self._policy.evaluate,
                action,
                mode=mode,
                guardrails=guardrails,
                session=session,
                taint=taint,
                host_executed=extra,
                person_for_host=person_for_host,
            )
        except (AtroxError, RecursionError, ValueError) as exc:
            if not guardrails:
                return self._policy.evaluate(Action(tool=action.tool), guardrails=False)
            return PolicyDecision(
                Effect.ASK,
                RULE_UNPARSEABLE_SHELL,
                f"the policy could not analyse this call ({type(exc).__name__})",
                source=RuleSource.BUILTIN.value,
                taint=taint,
            )

    @staticmethod
    def _key(action: Action) -> str:
        return action.tool_call_id or action_digest(action)

    async def _with_real_paths(self, action: Action) -> Action:
        if (
            self._resolver is None
            or not action.paths
            or action.resolved is not None
            or action.kind != "tool_call"
            or (action.read_only and not self._policy.needs_real_paths)
        ):
            return action
        resolved = await self._resolver.resolve(action.paths)
        return Action(
            tool=action.tool,
            arguments=action.arguments,
            read_only=action.read_only,
            outward_facing=action.outward_facing,
            paths=action.paths,
            resolved=tuple(resolved),
            kind=action.kind,
            tool_call_id=action.tool_call_id,
            hook_ask=action.hook_ask,
        )

    def _fields(  # noqa: PLR0913, PLR0917 - one argument per audit field
        self,
        action: Action,
        actor: Actor,
        decision: Decision,
        rule_id: str,
        approver: str | None,
        extra: Mapping[str, Any],
    ) -> dict[str, Any]:
        details: dict[str, Any] = {
            "kind": action.kind,
            "tool": action.tool,
            "tool_call_id": action.tool_call_id,
            "arguments_sha256": action_digest(action),
            "mode": self._mode.value,
            "guardrails": self._guardrails,
            **({} if self.taint is None else {"taint": self.taint.to_json()}),
            **extra,
        }
        return {
            "actor": actor,
            "action": "policy.decision",
            "target": _target(action),
            "decision": decision,
            "session_id": self._session_id,
            "rule_id": rule_id,
            "approver": approver,
            "details": details,
        }

    async def _record(
        self,
        action: Action,
        decision: PolicyDecision,
        actor: Actor,
        approver: str | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> PolicyDecision | None:
        """Write ``decision`` to the audit log.

        Returns:
            ``None`` when it was written; otherwise the denial that replaces the
            decision, because with guardrails on nothing may run unrecorded.
            With guardrails off a failed write is reported loudly and blocks
            nothing.
        """
        details: dict[str, Any] = {
            "source": decision.source,
            "by": decision.by,
            "reason": decision.reason,
            "findings": [
                {"rule": finding.rule_id, "detail": finding.detail} for finding in decision.findings
            ],
            **({} if decision.taint is None else {"human_required": "tainted session"}),
            **(extra or {}),
        }
        fields = self._fields(
            action, actor, Decision(decision.effect.value), decision.rule_id, approver, details
        )
        try:
            await asyncio.to_thread(lambda: self._audit.append(**fields))
        except SafetyError as exc:
            self._audit_failed(exc)
            if decision.effect is Effect.DENY or self._guardrails == "off":
                return None
            self._asked.pop(self._key(action), None)
            return PolicyDecision(
                Effect.DENY,
                RULE_AUDIT_UNAVAILABLE,
                "the audit log cannot be written, so nothing is allowed to run. "
                "Tell the user; this is not something you can fix",
                source="default",
            )
        return None

    def _audit_failed(self, exc: SafetyError) -> None:
        blocking = self._guardrails == "on"
        consequence = (
            "actions are denied until it can be written"
            if blocking
            else "guardrails are off, so actions go ahead UNRECORDED"
        )
        self._bus.publish(
            ErrorEvent(
                code="policy.audit_failed",
                message=f"the audit log could not be written ({exc}); {consequence}",
                error_type=type(exc).__name__,
                details={"guardrails": self._guardrails, "blocking": blocking},
            )
        )


def _hook_script(path: str, scripts: tuple[tuple[str, ...], ...]) -> str | None:
    found = path_suffix_match(path, scripts)
    return None if found is None else f"{found}, run by a hook"


def _script_findings(
    invocations: Sequence[Invocation], scripts: tuple[tuple[str, ...], ...]
) -> tuple[Finding, ...]:
    """A shell command that names a hook's script asks: it may rewrite it."""
    if not scripts:
        return ()
    for invocation in invocations:
        words = (*invocation.argv, *(redirect.target for redirect in invocation.redirects))
        for word in words:
            for piece in word.split("="):
                name = _hook_script(piece, scripts)
                if name is not None:
                    return (
                        Finding(
                            RULE_HOST_EXECUTED_FILE,
                            f"touches {piece} ({name})",
                            argv=invocation.argv,
                            paths=(piece,),
                        ),
                    )
    return ()


def _target(action: Action) -> str:
    """One bounded line naming what an action is about, for the audit log."""
    command = action.arguments.get("command")
    if isinstance(command, str):
        text = f"{action.tool}: {' '.join(command.split())}"
    elif action.paths:
        text = f"{action.tool}: {', '.join(action.paths)}"
    else:
        text = action.tool
    return text if len(text) <= _TARGET_CHARS else text[: _TARGET_CHARS - 1] + "…"
