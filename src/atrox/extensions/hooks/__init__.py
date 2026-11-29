"""Lifecycle hooks with the Claude Code / Codex contract (``docs/DESIGN.md`` section 8).

* ``model``: the events, hook definitions and outcomes.
* ``matcher``: matcher semantics (exact names, ``|`` lists, regular expressions).
* ``config``: the ``hooks`` settings shape, the files it is read from, and the
  pinned approvals that project hooks need.
* ``output``: exit status and JSON output read by the contract.
* ``programs``: program lookup on ``PATH`` that never picks a file from the project.
* ``redact``: secrets kept out of hook events.
* ``runner``: :class:`HookRunner`, which runs matching hooks on the host.

The engine decides what an outcome means for the session (``atrox.engine.hooks``).
"""

from atrox.extensions.hooks.config import (
    HOOKS_TRUST_FILE,
    PROJECT_HOOK_FILES,
    USER_HOOKS_FILE,
    hook_fingerprint,
    hook_trust_store,
    load_hooks_config,
    parse_hooks,
    referenced_files,
)
from atrox.extensions.hooks.matcher import matcher_error, matches
from atrox.extensions.hooks.model import (
    DEFAULT_TIMEOUT_S,
    MATCHER_EVENTS,
    MAX_TIMEOUT_S,
    HookCommand,
    HookConfigProblem,
    HookEvent,
    HookOutcome,
    HookRunResult,
    HookStatus,
    LoadedHooks,
    PendingHook,
    PermissionDecision,
)
from atrox.extensions.hooks.output import MESSAGE_CHARS, combine, read_run
from atrox.extensions.hooks.programs import ProgramFinder
from atrox.extensions.hooks.redact import REDACTED, Redactor
from atrox.extensions.hooks.runner import DEFAULT_HOOK_OUTPUT_BYTES, HookRunner, default_argv

__all__ = [
    "DEFAULT_HOOK_OUTPUT_BYTES",
    "DEFAULT_TIMEOUT_S",
    "HOOKS_TRUST_FILE",
    "MATCHER_EVENTS",
    "MAX_TIMEOUT_S",
    "MESSAGE_CHARS",
    "PROJECT_HOOK_FILES",
    "REDACTED",
    "USER_HOOKS_FILE",
    "HookCommand",
    "HookConfigProblem",
    "HookEvent",
    "HookOutcome",
    "HookRunResult",
    "HookRunner",
    "HookStatus",
    "LoadedHooks",
    "PendingHook",
    "PermissionDecision",
    "ProgramFinder",
    "Redactor",
    "combine",
    "default_argv",
    "hook_fingerprint",
    "hook_trust_store",
    "load_hooks_config",
    "matcher_error",
    "matches",
    "parse_hooks",
    "read_run",
    "referenced_files",
]
