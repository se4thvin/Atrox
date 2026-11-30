"""Goal operations a person makes: create, approve, start, pause, resume, extend ...

Each works whether or not a supervisor is running the goal:

* **no supervisor runs it** (its run lock is free): the operation takes the lock
  itself for the moment of the change, so no supervisor can start in between, and
  makes the transition through a :class:`~atrox.goals.keeper.GoalKeeper` (state
  file, mirror, events, audit) exactly as the supervisor would;
* **a supervisor runs it**: pause, cancel and wake leave a request in
  ``control.json``, which the supervisor picks up within a couple of seconds
  (:class:`Outcome` ``requested``); the other operations refuse, because the goal
  is busy.

Every operation here is recorded in the audit log as done by the user.
"""

import contextlib
from collections.abc import AsyncIterator
from dataclasses import dataclass, replace
from datetime import timedelta
from typing import Final

from atrox.core import Clock, GoalId, IllegalTransition, run_blocking
from atrox.events import format_ts
from atrox.goals.ending import stop_goal_jobs
from atrox.goals.errors import GoalBusyError, GoalError, GoalFileError, GoalNotFoundError
from atrox.goals.keeper import GoalKeeper, parse_ts
from atrox.goals.ports import GoalAudit, JobHost
from atrox.goals.record import GoalRecord, SessionEntry
from atrox.goals.spec import GoalSpec, definition_digest, format_duration
from atrox.goals.states import ENDED_STATES, GoalState
from atrox.goals.store import GoalStore, take_lock
from atrox.goals.supervisor import CANCEL, PAUSE, WAKE

__all__ = [
    "BUDGET_FAILURE",
    "GoalControl",
    "Outcome",
]

BUDGET_FAILURE: Final[str] = "budget"
"""``GoalRecord.failure`` of a goal that ran out of a budget (it may be extended)."""

_PAUSABLE: Final[frozenset[GoalState]] = frozenset(
    {GoalState.ACTIVE, GoalState.WORKING, GoalState.SLEEPING, GoalState.WAITING_ON_JOB}
)
_IDLE: Final[frozenset[GoalState]] = frozenset({GoalState.SLEEPING, GoalState.WAITING_ON_JOB})


@dataclass(frozen=True, slots=True)
class Outcome:
    """What an operation did.

    Attributes:
        goal_id: The goal.
        state: Its state afterwards (for ``requested``: before the request is
            carried out).
        requested: Whether a running supervisor was asked instead (pause, cancel).
        message: One line for the user.
    """

    goal_id: GoalId
    state: GoalState
    requested: bool
    message: str


class GoalControl:
    """The user's operations on the goals of one workspace."""

    def __init__(
        self,
        store: GoalStore,
        *,
        clock: Clock,
        audit: GoalAudit | None = None,
        jobs: JobHost | None = None,
    ) -> None:
        """Create the controls over ``store``.

        Args:
            store: The goals' files.
            clock: Time source.
            audit: Writes the audit records.
            jobs: Stops a goal's background jobs when the goal stops here (no
                supervisor runs it); ``None`` only drops them from its registry.
        """
        self._store: Final[GoalStore] = store
        self._clock: Final[Clock] = clock
        self._audit: Final[GoalAudit | None] = audit
        self._jobs: Final[JobHost | None] = jobs

    @property
    def store(self) -> GoalStore:
        """The goals' files."""
        return self._store

    # --- creating and approving ---------------------------------------------------------

    async def create(self, spec: GoalSpec, script: bytes | None) -> GoalRecord:
        """Write a new goal (workspace copy, pristine copy, state ``DRAFT``).

        The definition counts as approved: the user just gave it.

        Raises:
            GoalError: If a goal with that id exists already.
            GoalFileError: If a goal path runs through a link.
        """
        if (self._store.home(spec.goal_id) / "state.json").exists():
            raise GoalError(f"{spec.goal_id} exists already")
        if spec.has_verifier != (script is not None):
            raise GoalFileError("verify.sh must be given exactly when the goal uses a verifier")
        record = await run_blocking(self._write_new, spec, script)
        digest = record.approved_digest
        keeper = GoalKeeper(self._store, record, spec, clock=self._clock, audit=self._audit)
        await keeper.audit(
            "goal.created",
            {"title": spec.title, "digest": digest, "verifier": spec.has_verifier},
            by_user=True,
        )
        keeper.close()
        return record

    def _write_new(self, spec: GoalSpec, script: bytes | None) -> GoalRecord:
        """Write a new goal's files, durably (blocking; :meth:`create` runs it in a thread)."""
        self._store.write_workspace(spec, script, status=GoalState.DRAFT.value)
        digest = self._store.approve(spec, script)
        record = GoalRecord(goal_id=spec.goal_id, approved_digest=digest)
        record.updated_at = format_ts(self._clock.now())
        self._store.save_record(record)
        self._store.remember_workspace()
        return record

    async def approve(self, goal_id: GoalId) -> tuple[GoalRecord, bool]:
        """Make the workspace copy of the definition the approved one.

        For a goal written by hand into ``.agent/goals/<id>/`` this creates it (as a
        draft). For an existing goal it replaces the pristine copy; call it after
        showing the user what changed (:meth:`changes`).

        Returns:
            The record, and whether anything changed.

        Raises:
            GoalFileError: If the workspace copy is invalid.
            GoalBusyError: If a supervisor runs the goal (pause it first).
            GoalError: If the goal has ended.
        """
        spec, script = self._store.read_workspace(goal_id)
        try:
            record = self._store.load_record(goal_id)
        except GoalNotFoundError:
            return await self.create(spec.with_status(None), script), True
        async with self._locked(goal_id) as keeper:
            reopenable = keeper.record.failure == BUDGET_FAILURE
            if keeper.state in ENDED_STATES and not reopenable:
                raise GoalError(f"{goal_id} has ended ({keeper.state.value})")
            digest = definition_digest(spec, script)
            if digest == record.approved_digest:
                return keeper.record, False
            old = keeper.record.approved_digest
            record = keeper.record
            added = spec.budgets.wall_clock_s - keeper.spec.budgets.wall_clock_s
            if added and record.deadline is not None:
                # The deadline follows a changed wall-clock budget (it may shrink).
                record.deadline = format_ts(parse_ts(record.deadline) + timedelta(seconds=added))
            await run_blocking(self._store.approve, spec.with_status(None), script)
            keeper.spec = spec.with_status(None)
            keeper.record.approved_digest = digest
            keeper.record.tamper_reported = None
            await keeper.persist()
            await run_blocking(self._store.write_status, keeper.spec, keeper.state.value)
            await keeper.audit("goal.approved", {"from": old, "to": digest}, by_user=True)
            keeper.warn("goal.approved", "the changed goal definition was approved")
            return keeper.record, True

    def changes(self, goal_id: GoalId) -> tuple[str, str, bytes | None, bytes | None]:
        """The approved and the workspace ``goal.md`` text, and both scripts (for a diff).

        Raises:
            GoalFileError: If the workspace copy is invalid.
        """
        from atrox.goals.spec import render_goal  # noqa: PLC0415 - only here

        approved, approved_script = self._store.pristine(goal_id)
        current, current_script = self._store.read_workspace(goal_id)
        return (
            render_goal(approved),
            render_goal(current.with_status(None)),
            approved_script,
            current_script,
        )

    # --- lifecycle ----------------------------------------------------------------------

    async def activate(self, goal_id: GoalId) -> Outcome:
        """``DRAFT -> ACTIVE``: the user starts the goal (a supervisor runs it next).

        The workspace copy must still be the approved definition.

        Raises:
            GoalError: If the goal is not a draft, or its files changed since approval.
        """
        async with self._locked(goal_id) as keeper:
            if keeper.state is not GoalState.DRAFT:
                raise GoalError(
                    f"{goal_id} is {keeper.state.value}, not a draft: use `atrox goal resume`"
                )
            digest = await run_blocking(self._store.workspace_digest, goal_id)
            if digest != keeper.record.approved_digest:
                raise GoalError(
                    f"the files of {goal_id} changed since they were approved: review them "
                    "with `atrox goal approve`"
                )
            self._store.clear_request(goal_id)
            await keeper.move(GoalState.ACTIVE, "started by the user", by_user=True)
            return Outcome(goal_id, keeper.state, False, "started")

    async def pause(
        self, goal_id: GoalId, reason: str = "paused by the user", *, keep_jobs: bool = False
    ) -> Outcome:
        """Pause the goal (a running supervisor is asked to).

        Its background jobs are stopped, unless ``keep_jobs``.
        """
        return await self._stop(goal_id, PAUSE, reason, keep_jobs=keep_jobs)

    async def cancel(self, goal_id: GoalId, reason: str = "cancelled by the user") -> Outcome:
        """Cancel the goal for good (a running supervisor is asked to)."""
        return await self._stop(goal_id, CANCEL, reason)

    async def _stop(
        self, goal_id: GoalId, kind: str, reason: str, *, keep_jobs: bool = False
    ) -> Outcome:
        record = self._store.load_record(goal_id)
        if record.state in ENDED_STATES:
            return Outcome(goal_id, record.state, False, f"already {record.state.value}")
        try:
            return await self._stop_here(goal_id, kind, reason, keep_jobs=keep_jobs)
        except GoalBusyError:
            self._store.request(goal_id, kind, reason, keep_jobs=keep_jobs)
        if self._store.running(goal_id):
            return Outcome(
                goal_id, record.state, True, f"asked the running supervisor to {kind} the goal"
            )
        # The supervisor stopped just now: nobody will read the request; act here.
        self._store.clear_request(goal_id)
        return await self._stop_here(goal_id, kind, reason, keep_jobs=keep_jobs)

    async def _stop_here(
        self, goal_id: GoalId, kind: str, reason: str, *, keep_jobs: bool = False
    ) -> Outcome:
        async with self._locked(goal_id) as keeper:
            target = GoalState.CANCELLED if kind == CANCEL else GoalState.PAUSED
            if keeper.state is target or keeper.state in ENDED_STATES:
                return Outcome(goal_id, keeper.state, False, f"already {keeper.state.value}")
            if kind == PAUSE and keeper.state not in _PAUSABLE:
                raise GoalError(f"{goal_id} is {keeper.state.value} and cannot be paused")
            record = keeper.record
            if keeper.state is GoalState.WORKING:
                # The supervisor died mid-session: the session was cut off, as on resume.
                record.add_session(SessionEntry(record.current_session or "?", "crashed"))
                record.current_session = None
                record.no_progress += 1
            await keeper.move(target, reason, by_user=True)
            if not (target is GoalState.PAUSED and keep_jobs):
                await self._end_jobs(keeper)
            return Outcome(goal_id, target, False, target.value)

    async def wake(self, goal_id: GoalId, reason: str = "woken early by the user") -> Outcome:
        """Wake a sleeping or waiting goal early (``atrox goal wake``).

        A running supervisor is asked to (it starts the next session at once).
        Without one, the wake is recorded in the state file and the next
        supervisor (``atrox goal resume``) starts a session at once instead of
        taking up the wait.

        Raises:
            GoalError: If the goal is neither sleeping nor waiting for a job.
        """
        record = self._store.load_record(goal_id)
        if record.state not in _IDLE:
            raise GoalError(f"{goal_id} is {record.state.value}, not sleeping or waiting")
        if self._store.running(goal_id):
            self._store.request(goal_id, WAKE, reason)
            if self._store.running(goal_id):
                return Outcome(
                    goal_id, record.state, True, "asked the running supervisor to wake it"
                )
            # The supervisor stopped just now: nobody will read the request; act here.
            self._store.clear_request(goal_id)
        async with self._locked(goal_id) as keeper:
            wake = keeper.record.wake
            if keeper.state not in _IDLE or wake is None:
                raise GoalError(f"{goal_id} is {keeper.state.value}, not sleeping or waiting")
            keeper.record.wake = replace(wake, forced=reason)
            await keeper.persist()
            await keeper.audit("goal.wake_requested", {"reason": reason}, by_user=True)
            return Outcome(
                goal_id,
                keeper.state,
                False,
                f"it wakes as soon as its supervisor runs (`atrox goal resume {goal_id}`)",
            )

    async def unhold(self, goal_id: GoalId, note: str | None = None) -> Outcome:
        """``PAUSED``/``BLOCKED -> ACTIVE``, with an optional note for the next session.

        Goals in a runnable state are left as they are (a supervisor carries on).

        Raises:
            GoalError: If the goal is a draft or has ended.
            GoalBusyError: If a supervisor runs it.
        """
        async with self._locked(goal_id) as keeper:
            state = keeper.state
            if state is GoalState.DRAFT:
                raise GoalError(f"{goal_id} is a draft: start it with `atrox goal start`")
            if state in ENDED_STATES:
                hint = (
                    " (`atrox goal extend` raises its budget)"
                    if keeper.record.failure == BUDGET_FAILURE
                    else ""
                )
                raise GoalError(f"{goal_id} has ended ({state.value}){hint}")
            # The user wants it to run: a request left from before is stale.
            self._store.clear_request(goal_id)
            if note:
                keeper.record.user_note = note
            if state in (GoalState.PAUSED, GoalState.BLOCKED):
                if state is GoalState.BLOCKED:
                    # The user looked at it: the stall counter starts again.
                    keeper.record.no_progress = 0
                    keeper.record.infra_failures = 0
                    keeper.record.claim = None
                await keeper.move(GoalState.ACTIVE, "resumed by the user", by_user=True)
                return Outcome(goal_id, keeper.state, False, "resumed")
            await keeper.persist()
            return Outcome(goal_id, state, False, f"carrying on ({state.value})")

    async def confirm(self, goal_id: GoalId) -> Outcome:
        """``BLOCKED -> COMPLETED`` for a goal without a verifier whose agent claimed it.

        Raises:
            GoalError: If the goal has a verifier, or is not waiting for confirmation.
        """
        async with self._locked(goal_id) as keeper:
            if keeper.spec.has_verifier:
                raise GoalError(f"{goal_id} has a verifier: only a passing verify.sh completes it")
            if keeper.state is not GoalState.BLOCKED or keeper.record.claim is None:
                raise GoalError(f"{goal_id} is not waiting for a confirmation of completion")
            await keeper.move(GoalState.COMPLETED, "completion confirmed by the user", by_user=True)
            await self._end_jobs(keeper)
            return Outcome(goal_id, keeper.state, False, "completed")

    async def extend(
        self,
        goal_id: GoalId,
        *,
        tokens: int = 0,
        wall_clock_s: int = 0,
        sessions: int = 0,
    ) -> Outcome:
        """``FAILED -> ACTIVE`` for a goal that ran out of a budget: raise the budgets.

        Each amount is *added* to the goal's budget (the wall-clock time also to its
        deadline, counted from now if that has passed). The raised budgets become
        the approved definition. Then a supervisor can run the goal again
        (``atrox goal resume``).

        Raises:
            GoalError: If the goal did not fail on a budget, nothing is added, or
                the budget that ran out is still used up afterwards.
            GoalBusyError: If a supervisor holds the goal.
        """
        if min(tokens, wall_clock_s, sessions) < 0 or not (tokens or wall_clock_s or sessions):
            raise GoalError("extend needs a positive --tokens, --wall-clock or --sessions")
        async with self._locked(goal_id) as keeper:
            record = keeper.record
            if keeper.state is not GoalState.FAILED or record.failure != BUDGET_FAILURE:
                raise GoalError(
                    f"{goal_id} is {keeper.state.value}; only a goal that failed because a "
                    "budget ran out can be extended"
                )
            old = keeper.spec.budgets
            budgets = replace(
                old,
                tokens=old.tokens + tokens,
                wall_clock_s=old.wall_clock_s + wall_clock_s,
                max_sessions=old.max_sessions + sessions,
            )
            now = self._clock.now()
            deadline = parse_ts(record.deadline) if record.deadline else now
            if wall_clock_s:
                deadline = max(deadline, now) + timedelta(seconds=wall_clock_s)
            still = []
            if record.sessions >= budgets.max_sessions:
                still.append(f"sessions ({record.sessions} of {budgets.max_sessions})")
            if record.tokens >= budgets.tokens:
                still.append(f"tokens ({record.tokens} of {budgets.tokens})")
            if deadline <= now:
                still.append("wall-clock time")
            if still:
                raise GoalError(f"{goal_id}: still used up after the extension: {', '.join(still)}")
            _, script = self._store.pristine(goal_id)
            if definition_digest(keeper.spec, script) != record.approved_digest:
                raise GoalError(
                    f"{goal_id}: the approved copy under the ATROX home changed outside ATROX; "
                    "check it and approve the goal again (`atrox goal approve`) first"
                )
            spec = replace(keeper.spec, budgets=budgets)
            digest = await run_blocking(self._store.approve, spec, script)
            keeper.spec = spec
            record.approved_digest = digest
            record.deadline = format_ts(deadline)
            added = {"tokens": tokens, "wall_clock_s": wall_clock_s, "sessions": sessions}
            await keeper.audit(
                "goal.extended",
                {
                    "added": added,
                    "tokens": budgets.tokens,
                    "wall_clock_s": budgets.wall_clock_s,
                    "max_sessions": budgets.max_sessions,
                    "deadline": record.deadline,
                    "digest": digest,
                },
                by_user=True,
            )
            parts = [
                f"+{n} {what}" for n, what in ((tokens, "tokens"), (sessions, "sessions")) if n
            ]
            if wall_clock_s:
                parts.append(f"+{format_duration(wall_clock_s)}")
            await keeper.move(
                GoalState.ACTIVE, f"budget extended by the user: {', '.join(parts)}", by_user=True
            )
            return Outcome(goal_id, keeper.state, False, f"extended ({', '.join(parts)})")

    # --- helpers ------------------------------------------------------------------------

    async def _end_jobs(self, keeper: GoalKeeper) -> None:
        await stop_goal_jobs(keeper, self._store.job_registry(keeper.goal_id), self._jobs)

    @contextlib.asynccontextmanager
    async def _locked(self, goal_id: GoalId) -> AsyncIterator[GoalKeeper]:
        lock = self._store.run_lock(goal_id)
        if not await take_lock(lock):
            raise GoalBusyError(f"{goal_id} is being run by a supervisor right now")
        keeper: GoalKeeper | None = None
        try:
            record = self._store.load_record(goal_id)
            spec, _ = self._store.pristine(goal_id)
            keeper = GoalKeeper(self._store, record, spec, clock=self._clock, audit=self._audit)
            try:
                yield keeper
            except IllegalTransition as exc:
                raise GoalError(f"{goal_id}: {exc}") from exc
        finally:
            if keeper is not None:
                await keeper.flush()
                keeper.close()
            lock.release()
