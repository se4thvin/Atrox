"""Ending a goal's background jobs when the goal stops watching them.

When a goal reaches ``COMPLETED``, ``FAILED``, ``CANCELLED`` or ``BLOCKED``, is
paused (unless the user asks to keep them: ``atrox goal pause --keep-jobs``), or a
wait for a job times out, nobody watches its jobs any more: ``BLOCKED`` and
``PAUSED`` even stop the deadline clock. So **every agent process in the sandbox is
killed, nothing spared** (``DockerBackend.end_agent_processes()``; not job by job,
which would miss a process that only claims to belong to a job), and the goal's job
registry is cleared, so no later session spares anything for it. Whoever makes the
transition does it: the supervisor, or :class:`~atrox.goals.control.GoalControl`
when no supervisor runs.

What was done goes into the audit log (``goal.jobs_stopped``: the processes killed
as the host saw them, and any that survived), onto the goal's event stream (a
``goal.jobs_stopped`` warning) and into the state file (``GoalRecord.jobs_note``,
shown by ``atrox goal status``). When the sandbox cannot be reached, the registry is
cleared anyway: the jobs are no longer spared, so the end of the next session in
the workspace kills them; the note says so.
"""

import asyncio
from typing import Final

from atrox.goals.errors import GoalFileError
from atrox.goals.jobs import JobRegistry, JobStopper
from atrox.goals.keeper import GoalKeeper
from atrox.goals.states import GoalState

__all__ = ["JOB_STOPPING_STATES", "stop_goal_jobs"]

JOB_STOPPING_STATES: Final[frozenset[GoalState]] = frozenset(
    {
        GoalState.COMPLETED,
        GoalState.FAILED,
        GoalState.CANCELLED,
        GoalState.BLOCKED,
        GoalState.PAUSED,
    }
)
"""States whose arrival ends the goal's jobs (``PAUSED`` unless they are kept)."""


async def stop_goal_jobs(
    keeper: GoalKeeper, registry: JobRegistry, host: JobStopper | None, *, why: str | None = None
) -> bool:
    """Kill every agent process in the sandbox, clear ``registry``, record it.

    Nothing is done (and nothing recorded) when the goal owns no running job.

    Args:
        keeper: The goal.
        registry: The goal's job registry.
        host: Ends the sandbox's processes; ``None`` when there is no sandbox to
            reach (the registry is then only cleared).
        why: What happened, for the note; default: the state the goal entered.

    Returns:
        Whether anything was done.
    """
    try:
        owned = await asyncio.to_thread(registry.running)
    except GoalFileError:
        owned = ()
    if not owned:
        return False
    ids = [job.job_id for job in owned]
    ended = await host.end_all() if host is not None else None
    try:
        await asyncio.to_thread(registry.clear)
    except OSError as exc:
        keeper.warn("goal.job_registry", f"could not clear the goal's job registry: {exc}")
    cause = why or f"the goal became {keeper.state.value}"
    if ended is not None and ended.reached:
        note = (
            f"stopped the goal's job(s) {', '.join(ids)} and every other agent process "
            f"({len(ended.killed)} killed) as {cause}"
        )
        if ended.survivors:
            note += f"; {len(ended.survivors)} survived"
    else:
        detail = f" ({ended.detail})" if ended is not None and ended.detail else ""
        note = (
            f"could not reach the sandbox{detail} to stop {', '.join(ids)} as {cause}; no "
            "longer the goal's, they end with the next session in this workspace"
        )
    keeper.record.jobs_note = note
    await keeper.persist()
    keeper.warn("goal.jobs_stopped", note, jobs=ids)
    await keeper.audit(
        "goal.jobs_stopped",
        {
            "state": keeper.state.value,
            "why": cause,
            "jobs": ids,
            "reached": ended.reached if ended is not None else False,
            "killed": list(ended.killed) if ended is not None else [],
            "survivors": list(ended.survivors) if ended is not None else [],
        },
    )
    return True
