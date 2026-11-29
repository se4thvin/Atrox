"""Wake conditions of a sleeping or waiting goal.

A goal in ``SLEEPING`` or ``WAITING_ON_JOB`` holds a :class:`~atrox.goals.record.
WakeRecord`, persisted in the state file, so a restart (``atrox goal resume`` after
a crash or a reboot) takes up the same wait. The supervisor asks its
:class:`WakeSource` for the condition of that record and awaits it; **no model
request is made while it waits**. When the condition returns, the goal goes back
to ``WORKING`` and the next session's prompt says why it was woken
(:class:`Wake`, rendered by ``atrox.goals.prompt``).

:class:`ClockWakes` is the source:

``timer`` (``sleep``)
    Sleeps on the :class:`~atrox.core.Clock` until the record's time (which the
    ``sleep`` tool already bounded by the goal's deadline).
``job`` (``wait_for_job``)
    Polls the job through a :class:`~atrox.goals.ports.JobHost` every
    ``WakeSettings.poll_s`` (one or two cheap commands in the sandbox, no model),
    and wakes when it is done (with its exit code and the end of its output), when
    it is **lost** (the container is gone or was restarted, its records were
    removed: the reason says so), or when the wait's timeout comes (the job keeps
    running). While the sandbox does not answer (Docker restarting after a reboot)
    it keeps polling with back-off. Only jobs the goal owns are waited for; the
    record of what was last seen (state, exit code, the last lines) is kept in the
    goal's :class:`~atrox.goals.jobs.JobRegistry` for ``atrox goal status``.

The end of the job's output goes through the tier-0 output pipeline
(``atrox.context``: escape sequences and redraws removed, progress lines collapsed,
head and tail kept within ``WakeSettings.output_tokens``) before it reaches the
prompt, where it is fenced and marked as data.

Without a job host (tests, embedders that run no sandbox), a job wait ends at once
with a reason that says the job could not be watched.
"""

import asyncio
import contextlib
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Final, Protocol

from atrox.context import OutputPipeline
from atrox.core import AtroxError, Clock, ContextConfig
from atrox.events import format_ts
from atrox.goals.errors import GoalFileError
from atrox.goals.jobs import JobCheck, JobRegistry, JobSeen, OwnedJob, observed, tail_lines
from atrox.goals.ports import JobHost
from atrox.goals.record import GoalRecord, WakeRecord
from atrox.goals.spec import format_duration
from atrox.goals.tools import JOB_WAKE, TIMER_WAKE
from atrox.sandbox import JobId

__all__ = [
    "JOB_WAKE",
    "TIMER_WAKE",
    "ClockWakes",
    "Notify",
    "Wake",
    "WakeCondition",
    "WakeSettings",
    "WakeSource",
    "sparing_lines",
    "wait_lines",
]

Notify = Callable[[str, str], None]
"""``notify(code, message)``: a warning on the goal's event stream."""

_OUTPUT_ID: Final[str] = "wake"
_MAX_NAP_S: Final[float] = 60.0
"""The longest single sleep on the clock: a wait re-checks the wall clock at least
this often, so a host that was suspended does not oversleep."""


@dataclass(frozen=True, slots=True)
class Wake:
    """Why a goal was woken, for the next session's prompt.

    Attributes:
        reason: One line.
        job_id: The job waited for, if any.
        command: Its command line.
        ended: What became of the job: ``exited``, ``killed``, ``lost``,
            ``running`` (the wait timed out) or ``unknown`` (the sandbox did not
            answer).
        exit_code: Its exit code, as the sandbox reports it.
        output: The end of its output, through the tier-0 pipeline.
        note: What the agent said when it went to sleep (its own words, shown
            fenced as data).
    """

    reason: str
    job_id: str | None = None
    command: str = ""
    ended: str | None = None
    exit_code: int | None = None
    output: str = ""
    note: str = ""


class WakeCondition(Protocol):
    """Something a sleeping goal waits for."""

    async def wait(self) -> Wake:
        """Return when it is time to wake, with why.

        Must be cancellation-safe: a pause, cancel or early wake cancels it.
        """
        ...


class WakeSource(Protocol):
    """Turns a persisted wake record into a condition to await."""

    def condition(self, wake: WakeRecord, notify: Notify) -> WakeCondition:
        """Return the condition for ``wake``; ``notify`` publishes warnings."""
        ...


@dataclass(frozen=True, slots=True)
class WakeSettings:
    """How a job wait polls.

    Attributes:
        poll_s: Seconds between two looks at the job.
        max_poll_s: The longest pause between looks while the sandbox does not
            answer (the pause doubles from ``poll_s``).
        tail_bytes: How much of the end of the job's output is read on waking.
        output_tokens: The tier-0 cap of that output in the prompt.
    """

    poll_s: float = 15.0
    max_poll_s: float = 300.0
    tail_bytes: int = 16 * 1024
    output_tokens: int = 1500


def _parse(text: str | None) -> datetime | None:
    return datetime.fromisoformat(text.replace("Z", "+00:00")) if text else None


class _Timer:
    def __init__(self, clock: Clock, at: datetime | None, reason: str) -> None:
        self._clock: Final[Clock] = clock
        self._at: Final[datetime | None] = at
        self._reason: Final[str] = reason

    async def wait(self) -> Wake:
        if self._at is not None:
            # Against the wall clock, in short naps: time a suspended host spent
            # asleep counts.
            while (remaining := (self._at - self._clock.now()).total_seconds()) > 0:
                await self._clock.sleep(min(remaining, _MAX_NAP_S))
        return Wake("the sleep you asked for is over", note=self._reason)


class _Immediately:
    def __init__(self, wake: Wake) -> None:
        self._wake: Final[Wake] = wake

    async def wait(self) -> Wake:
        return self._wake


class _JobWait:
    """Polls one of the goal's jobs until it ends, is lost, or the wait times out."""

    def __init__(  # noqa: PLR0913, PLR0917 - the parts of one wait
        self,
        clock: Clock,
        host: JobHost,
        registry: JobRegistry,
        wake: WakeRecord,
        notify: Notify,
        settings: WakeSettings,
    ) -> None:
        self._clock: Final[Clock] = clock
        self._host: Final[JobHost] = host
        self._registry: Final[JobRegistry] = registry
        self._wake: Final[WakeRecord] = wake
        self._job_id: Final[JobId] = JobId(wake.job_id or "")
        self._notify: Final[Notify] = notify
        self._settings: Final[WakeSettings] = settings

    async def wait(self) -> Wake:
        owned = await self._owned()
        if owned is None:
            return Wake(
                f"{self._job_id} is not a job of this goal (the harness has no record of "
                "it), so it was not waited for",
                job_id=self._job_id,
                ended="unknown",
            )
        timeout = _parse(self._wake.at)
        unreachable = 0
        told: set[str] = set()
        while True:
            check = await self._host.check(owned)
            owned = await self._note(owned, check)
            if check.detail and check.seen is JobSeen.RUNNING and check.detail not in told:
                told.add(check.detail)
                self._notify("goal.job_tampered", check.detail)
            if check.seen is JobSeen.DONE:
                await self._forget()
                return await self._ended(owned, check)
            if check.seen is JobSeen.LOST:
                await self._forget()
                return await self._lost(owned, check)
            unreachable = unreachable + 1 if check.seen is JobSeen.UNREACHABLE else 0
            if unreachable == 1:
                self._notify(
                    "goal.job_unreachable",
                    f"cannot look at {self._job_id}: {check.detail}; trying again",
                )
            now = self._clock.now()
            if timeout is not None and now >= timeout:
                return self._timed_out(owned, check)
            pause = min(
                self._settings.poll_s * 2 ** max(0, unreachable - 1),
                self._settings.max_poll_s,
                _MAX_NAP_S,
            )
            if timeout is not None:
                pause = min(pause, max(0.0, (timeout - now).total_seconds()))
            await self._clock.sleep(max(pause, 0.001))

    async def _owned(self) -> OwnedJob | None:
        try:
            return await asyncio.to_thread(self._registry.get, self._job_id)
        except GoalFileError as exc:
            self._notify("goal.job_registry", f"the goal's job registry cannot be read: {exc}")
            return None

    async def _forget(self) -> None:
        """The job ended: the goal no longer owns it (it ages out of the registry)."""
        with contextlib.suppress(GoalFileError, OSError):
            await asyncio.to_thread(self._registry.remove, self._job_id)

    async def _note(self, owned: OwnedJob, check: JobCheck) -> OwnedJob:
        """Keep what was seen in the registry (a new tail only when the output grew)."""
        tail: tuple[str, ...] | None = None
        if check.seen is not JobSeen.UNREACHABLE and check.output_bytes != owned.output_bytes:
            with contextlib.suppress(AtroxError, OSError):
                raw = await self._host.output_tail(self._job_id, 2048)
                tail = tail_lines(raw.decode("utf-8", "replace"))
        updated = observed(owned, check, at=format_ts(self._clock.now()), tail=tail)
        with contextlib.suppress(GoalFileError, OSError):
            await asyncio.to_thread(self._registry.put, updated)
        return updated

    async def _output(self, exit_code: int | None) -> str:
        try:
            raw = await self._host.output_tail(self._job_id, self._settings.tail_bytes)
        except (AtroxError, OSError) as exc:
            return f"(the output could not be read: {exc})"
        if not raw:
            return ""
        pipeline = OutputPipeline(
            ContextConfig(tool_output_cap_tokens=self._settings.output_tokens)
        )
        processed = await asyncio.to_thread(pipeline.process, _OUTPUT_ID, raw, exit_code=exit_code)
        return processed.text

    async def _ended(self, owned: OwnedJob, check: JobCheck) -> Wake:
        how = "was killed" if check.killed else f"exited with code {check.exit_code}"
        return Wake(
            f"background job {self._job_id} {how}",
            job_id=self._job_id,
            command=owned.command,
            ended="killed" if check.killed else "exited",
            exit_code=check.exit_code,
            output=await self._output(check.exit_code if check.exit_code is not None else 1),
        )

    async def _lost(self, owned: OwnedJob, check: JobCheck) -> Wake:
        return Wake(
            f"background job {self._job_id} was lost: {check.detail}. It did not finish; "
            "start it again if it is still needed",
            job_id=self._job_id,
            command=owned.command,
            ended="lost",
            output=await self._output(1),
        )

    def _timed_out(self, owned: OwnedJob, check: JobCheck) -> Wake:
        since = _parse(self._wake.since)
        waited = (
            f" after {format_duration(int((self._clock.now() - since).total_seconds()))}"
            if since is not None
            else ""
        )
        if check.seen is JobSeen.UNREACHABLE:
            return Wake(
                f"stopped waiting for {self._job_id}{waited}: the sandbox did not answer "
                f"({check.detail})",
                job_id=self._job_id,
                command=owned.command,
                ended="unknown",
            )
        return Wake(
            f"stopped waiting for {self._job_id}{waited} (the timeout) while it was still "
            "running; it was stopped, with every other process of the goal. Start it "
            "again if it is still needed",
            job_id=self._job_id,
            command=owned.command,
            ended="running",
        )


class ClockWakes:
    """Timers through the clock; job waits through a job host (see the module docstring)."""

    def __init__(
        self,
        clock: Clock,
        *,
        jobs: JobHost | None = None,
        registry: JobRegistry | None = None,
        settings: WakeSettings | None = None,
    ) -> None:
        """Create the source.

        Args:
            clock: Time and sleep.
            jobs: Looks at jobs in the sandbox; ``None`` ends job waits at once.
            registry: The goal's own jobs (needed with ``jobs``).
            settings: How job waits poll.
        """
        self._clock: Final[Clock] = clock
        self._jobs: Final[JobHost | None] = jobs
        self._registry: Final[JobRegistry | None] = registry
        self._settings: Final[WakeSettings] = settings if settings is not None else WakeSettings()

    def condition(self, wake: WakeRecord, notify: Notify) -> WakeCondition:
        """Return the condition for ``wake``."""
        if wake.kind == TIMER_WAKE:
            return _Timer(self._clock, _parse(wake.at), wake.reason)
        if wake.kind == JOB_WAKE and self._jobs is not None and self._registry is not None:
            return _JobWait(self._clock, self._jobs, self._registry, wake, notify, self._settings)
        return _Immediately(
            Wake(
                f"job {wake.job_id or '?'}: background jobs cannot be watched here; check "
                "on it yourself",
                job_id=wake.job_id,
                ended="unknown",
            )
        )


def sparing_lines(jobs: tuple[OwnedJob, ...]) -> list[str]:
    """Lines for a person about every process group the goal spares at a session's end."""
    lines = []
    for job in jobs:
        if job.group is not None and job.group_started is not None:
            what = f"process session {job.group} (leader started at tick {job.group_started})"
        else:
            what = "no process group (its identity is unknown; it is not spared)"
        lines.append(f"{job.job_id}: {what}: {job.command[:80]}")
    return lines


def wait_lines(record: GoalRecord, job: OwnedJob | None) -> list[str]:
    """Lines for a person about what a sleeping or waiting goal waits for (status)."""
    wake = record.wake
    if wake is None:
        return []
    lines: list[str] = []
    if wake.kind == JOB_WAKE:
        lines.append(f"waiting for {wake.job_id} (at most until {wake.at or '?'})")
        if job is not None:
            lines.append(f"  command   {job.command[:120]}")
            seen = job.state + (f", exit {job.exit_code}" if job.exit_code is not None else "")
            lines.append(f"  seen      {seen} at {job.checked_at or '- (not checked yet)'}")
            lines += [f"          | {line}" for line in job.tail]
    else:
        lines.append(f"sleeping until {wake.at or '?'}")
    if wake.reason:
        lines.append(f"  reason    {wake.reason}")
    if wake.forced:
        lines.append(f"  woken     {wake.forced} (when its supervisor runs)")
    return lines
