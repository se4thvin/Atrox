"""Layer L5: ``atrox.goals``.

The goal supervisor: long-horizon objectives that outlive any single session
(``docs/DESIGN.md`` section 12a).

* ``states``: the goal state machine (:class:`GoalState`, :data:`GOAL_TRANSITIONS`).
* ``spec``: the goal file ``.agent/goals/<id>/goal.md`` and its budgets.
* ``record``: the supervisor's state file, persisted after every transition.
* ``store``: where the files live (workspace copy, pristine copy under the home).
* ``keeper``: moves machine, state file, mirror, events and audit together.
* ``prompt``: the deterministic first message of every work session.
* ``tools``: ``goal_complete``, ``goal_blocked``, ``sleep`` and ``wait_for_job``.
* ``jobs``: the goal's own background jobs (host-side registry, watching them).
* ``verify``: running the pristine ``verify.sh`` in the sandbox.
* ``wake``: wake conditions of sleeping and waiting goals (timers, jobs).
* ``ports``: what the supervisor needs from ``app`` (sessions, sandbox, audit).
* ``watchdog``: waiting for the model server with back-off, the optional restart.
* ``supervisor``: :class:`GoalSupervisor`, which runs a goal to its end.
* ``control``: the user's operations (create, approve, start, pause, resume, cancel).
* ``testing``: fakes for tests.

``atrox.app.goalctl`` wires all of it to real sessions, the sandbox and the audit
log; the CLI (``atrox goal ...``) and the TUI (``/goal``) use that.
"""

from atrox.goals.control import BUDGET_FAILURE, GoalControl, Outcome
from atrox.goals.errors import (
    GoalBusyError,
    GoalError,
    GoalFileError,
    GoalNotFoundError,
    WorkspaceBusyError,
)
from atrox.goals.jobs import (
    BackendJobHost,
    GoalJobs,
    JobCheck,
    JobLiveness,
    JobRegistry,
    JobSeen,
    JobsEnded,
    OwnedJob,
)
from atrox.goals.keeper import GoalKeeper
from atrox.goals.ports import (
    GoalAudit,
    HealthCheck,
    Housekeeper,
    JobHost,
    ProgressProbe,
    SandboxOpener,
    SessionControls,
    VerifierHost,
    VerifyRequest,
    WorkOutcome,
    WorkRequest,
    WorkRunner,
)
from atrox.goals.prompt import BudgetLeft, WorkspaceContext, build_prompt, read_context
from atrox.goals.record import (
    Claim,
    GoalRecord,
    SessionEntry,
    VerifierResult,
    VerifierRun,
    WakeRecord,
)
from atrox.goals.spec import (
    DEFAULT_BUDGETS,
    GOAL_FILE,
    GOAL_PERMISSION_MODES,
    VERIFY_FILE,
    Budgets,
    GoalSpec,
    criteria_from_lines,
    definition_digest,
    format_duration,
    parse_duration,
    parse_goal,
    parse_tokens,
    render_goal,
)
from atrox.goals.states import (
    ENDED_STATES,
    GOAL_MACHINE_NAME,
    GOAL_TRANSITIONS,
    RUNNABLE_STATES,
    GoalState,
    new_goal_machine,
)
from atrox.goals.store import GOALS_DIR, GoalStore, known_workspaces
from atrox.goals.supervisor import GoalSupervisor, SupervisorSettings, claims_completion
from atrox.goals.tools import GOAL_TOOL_NAMES, GoalReport, WakeLimits, goal_tools
from atrox.goals.verify import BackendVerifier, run_verifier
from atrox.goals.wake import (
    ClockWakes,
    Wake,
    WakeCondition,
    WakeSettings,
    WakeSource,
    sparing_lines,
    wait_lines,
)
from atrox.goals.watchdog import (
    MODEL_DOWN,
    NoticeKind,
    Restarter,
    RestartOutcome,
    RestartResult,
    Watchdog,
    WatchdogNotice,
    WatchdogSettings,
    is_model_problem,
)

__all__ = [
    "BUDGET_FAILURE",
    "DEFAULT_BUDGETS",
    "ENDED_STATES",
    "GOALS_DIR",
    "GOAL_FILE",
    "GOAL_MACHINE_NAME",
    "GOAL_PERMISSION_MODES",
    "GOAL_TOOL_NAMES",
    "GOAL_TRANSITIONS",
    "MODEL_DOWN",
    "RUNNABLE_STATES",
    "VERIFY_FILE",
    "BackendJobHost",
    "BackendVerifier",
    "BudgetLeft",
    "Budgets",
    "Claim",
    "ClockWakes",
    "GoalAudit",
    "GoalBusyError",
    "GoalControl",
    "GoalError",
    "GoalFileError",
    "GoalJobs",
    "GoalKeeper",
    "GoalNotFoundError",
    "GoalRecord",
    "GoalReport",
    "GoalSpec",
    "GoalState",
    "GoalStore",
    "GoalSupervisor",
    "HealthCheck",
    "Housekeeper",
    "JobCheck",
    "JobHost",
    "JobLiveness",
    "JobRegistry",
    "JobSeen",
    "JobsEnded",
    "NoticeKind",
    "Outcome",
    "OwnedJob",
    "ProgressProbe",
    "RestartOutcome",
    "RestartResult",
    "Restarter",
    "SandboxOpener",
    "SessionControls",
    "SessionEntry",
    "SupervisorSettings",
    "VerifierHost",
    "VerifierResult",
    "VerifierRun",
    "VerifyRequest",
    "Wake",
    "WakeCondition",
    "WakeLimits",
    "WakeRecord",
    "WakeSettings",
    "WakeSource",
    "Watchdog",
    "WatchdogNotice",
    "WatchdogSettings",
    "WorkOutcome",
    "WorkRequest",
    "WorkRunner",
    "WorkspaceBusyError",
    "WorkspaceContext",
    "build_prompt",
    "claims_completion",
    "criteria_from_lines",
    "definition_digest",
    "format_duration",
    "goal_tools",
    "is_model_problem",
    "known_workspaces",
    "new_goal_machine",
    "parse_duration",
    "parse_goal",
    "parse_tokens",
    "read_context",
    "render_goal",
    "run_verifier",
    "sparing_lines",
    "wait_lines",
]
