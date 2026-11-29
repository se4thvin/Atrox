"""Stopping a goal's background jobs when the goal stops.

When a goal reaches a final state (``COMPLETED``, ``FAILED``, ``CANCELLED``), or is
paused (unless the user asks to keep them: ``atrox goal pause --keep-jobs``), the
jobs it still owns are killed in the sandbox and removed from its registry, so no
later session spares them. Whoever makes the transition does it: the supervisor,
or :class:`~atrox.goals.control.GoalControl` when no supervisor runs.

What was done goes into the audit log (``goal.jobs_stopped``), onto the goal's
event stream (a ``goal.jobs_stopped`` warning) and into the state file
(``GoalRecord.jobs_note``, shown by ``atrox goal status``). A job the sandbox could
not be reached for is still removed from the registry: it is no longer spared, so
the end of the next session in the workspace kills it; the note says so.
"""

import asyncio
from typing import Final

from atrox.core import AtroxError
from atrox.goals.errors import GoalFileError
from atrox.goals.jobs import JobRegistry, JobSeen, JobStopper
from atrox.goals.keeper import GoalKeeper
from atrox.goals.states import GoalState

__all__ = ["JOB_STOPPING_STATES", "stop_goal_jobs"]

JOB_STOPPING_STATES: Final[frozenset[GoalState]] = frozenset(
    {GoalState.COMPLETED, GoalState.FAILED, GoalState.CANCELLED, GoalState.PAUSED}
)
"""States whose arrival stops the goal's jobs (``PAUSED`` unless they are kept)."""


async def stop_goal_jobs(
    keeper: GoalKeeper, registry: JobRegistry, host: JobStopper | None
) -> tuple[str, ...]:
    """Kill the goal's running jobs, drop them from ``registry``, record it.

    Args:
        keeper: The goal (its state names why in the note).
        registry: The goal's job registry.
        host: Kills jobs in the sandbox; ``None`` when there is none to reach
            (the jobs are then only dropped, and end with the next session).

    Returns:
        The ids of the jobs dealt with (empty if there were none).
    """
    try:
        running = [job for job in await asyncio.to_thread(registry.jobs) if job.running]
    except GoalFileError as exc:
        keeper.warn("goal.job_registry", f"the goal's job registry cannot be read: {exc}")
        return ()
    if not running:
        return ()
    stopped: list[str] = []
    unreached: list[str] = []
    for job in running:
        reached = False
        if host is not None:
            try:
                check = await host.kill(job.job_id)
                reached = check.seen is not JobSeen.UNREACHABLE
            except (AtroxError, OSError):
                reached = False
        (stopped if reached else unreached).append(job.job_id)
        try:
            await asyncio.to_thread(registry.remove, job.job_id)
        except (GoalFileError, OSError) as exc:
            keeper.warn("goal.job_registry", f"could not drop {job.job_id}: {exc}")
    why = keeper.state.value
    parts = []
    if stopped:
        parts.append(f"stopped {len(stopped)} background job(s) ({', '.join(stopped)})")
    if unreached:
        parts.append(
            f"could not reach the sandbox to stop {', '.join(unreached)}; no longer the "
            "goal's, they end with the next session in this workspace"
        )
    note = f"{'; '.join(parts)} as the goal became {why}"
    keeper.record.jobs_note = note
    keeper.save()
    keeper.warn("goal.jobs_stopped", note, stopped=stopped, unreached=unreached)
    await keeper.audit(
        "goal.jobs_stopped", {"state": why, "stopped": stopped, "unreached": unreached}
    )
    return (*stopped, *unreached)
