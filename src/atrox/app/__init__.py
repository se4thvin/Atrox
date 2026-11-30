"""Layer L6: ``atrox.app``.

The composition root: builds a ``Session`` from config and wires the layers
together. The only place that constructs concrete cross-layer dependencies.

* ``session``: :func:`build_session` and :class:`Session` (provider, sandbox, tools,
  output pipeline, event bus, tracer, session store, agent), with its lifecycle
  state machine, startup notices and the extension hook for later layers.
* ``paths``: where ATROX keeps sessions and traces under its home directory.
* ``sessions``: listing, finding and forking stored sessions.
* ``frontend``: how the command line finds and starts the interactive front end.
* ``trust``: the projects the user has trusted (``atrox trust``).
* ``sandboxctl``: Docker checks and the ``atrox sandbox`` operations.
* ``doctor`` and ``checks``: the checks of ``atrox doctor``.
* ``parts``: the extension hook (:class:`SessionParts`, :class:`Contribution`).
* ``standard``: the extensions every session gets: ``memoryctl`` (``.agent/``
  memory), ``skillsctl`` (Agent Skills and ``AGENTS.md``), ``safetyctl``
  (snapshots before write steps, undo, the audit log) and ``mcpctl`` (MCP servers
  behind ``tool_search``/``call_tool``). Each also holds the operations of its
  ``atrox`` subcommands.

Front ends (``cli``, ``tui``) import from here and from ``atrox.core`` /
``atrox.events``; they do not construct providers, backends or agents themselves.
"""

from atrox.app.doctor import CheckResult, CheckStatus, run_doctor
from atrox.app.frontend import (
    FRONTEND_GROUP,
    INTERACTIVE_FRONTEND,
    InteractiveLauncher,
    InteractiveRequest,
    find_interactive_launcher,
)
from atrox.app.mcpctl import TrustOutcome
from atrox.app.memoryctl import MemoryOverview
from atrox.app.parts import McpServerState, SkillsSummary
from atrox.app.paths import LONG_PATHS_HINT, AppPaths, home_path_problem, workspace_key
from atrox.app.safetyctl import RewindOutcome, SnapshotsOverview
from atrox.app.sandboxctl import (
    DockerInfo,
    check_docker,
    image_exists,
    sandbox_down,
    sandbox_status,
    sandbox_up,
)
from atrox.app.session import (
    SESSION_MACHINE_NAME,
    SESSION_TRANSITIONS,
    Contribution,
    Extension,
    Notice,
    ServerProber,
    Session,
    SessionOptions,
    SessionParts,
    SessionState,
    StatusCallback,
    Wiring,
    build_session,
    resume_seq,
)
from atrox.app.sessions import (
    SessionSummary,
    find_session,
    fork_session,
    latest_session,
    list_sessions,
    load_session,
    why_not_resumable,
)
from atrox.app.trust import (
    TrustedProject,
    TrustState,
    TrustStore,
    config_fingerprint,
    fingerprint,
    read_project_config,
)
from atrox.engine import QueuedMessage

__all__ = [
    "FRONTEND_GROUP",
    "INTERACTIVE_FRONTEND",
    "LONG_PATHS_HINT",
    "SESSION_MACHINE_NAME",
    "SESSION_TRANSITIONS",
    "AppPaths",
    "CheckResult",
    "CheckStatus",
    "Contribution",
    "DockerInfo",
    "Extension",
    "InteractiveLauncher",
    "InteractiveRequest",
    "McpServerState",
    "MemoryOverview",
    "Notice",
    "QueuedMessage",
    "RewindOutcome",
    "ServerProber",
    "Session",
    "SessionOptions",
    "SessionParts",
    "SessionState",
    "SessionSummary",
    "SkillsSummary",
    "SnapshotsOverview",
    "StatusCallback",
    "TrustOutcome",
    "TrustState",
    "TrustStore",
    "TrustedProject",
    "Wiring",
    "build_session",
    "check_docker",
    "config_fingerprint",
    "find_interactive_launcher",
    "find_session",
    "fingerprint",
    "fork_session",
    "home_path_problem",
    "image_exists",
    "latest_session",
    "list_sessions",
    "load_session",
    "read_project_config",
    "resume_seq",
    "run_doctor",
    "sandbox_down",
    "sandbox_status",
    "sandbox_up",
    "why_not_resumable",
    "workspace_key",
]
