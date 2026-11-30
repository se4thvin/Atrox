"""Test helpers for the goal supervisor: scripted sessions, a fake sandbox, a recording audit.

Example::

    runner = ScriptedWorkRunner(
        ScriptedSession(tokens=1000, touch=True),            # works, changes files
        ScriptedSession(claim="tests pass", tokens=500),     # claims completion
    )
    verifier = FakeVerifier(exit_codes=[1, 0])               # fails once, then passes
    supervisor = GoalSupervisor(goal, store=store, runner=runner,
                                verifier=verifier, clock=FakeClock(), probe=runner)

A scripted session can also call the real tools (``bash`` and the goal tools) on a
``FakeBackend``: ``ScriptedSession(calls=(("bash", {"command": "make",
"run_in_background": True}), ("wait_for_job", {"job_id": "$job"})))`` starts a
job the goal owns and waits for it (``$job`` is the id of the latest job started).
When such a session ends, the runner kills the backend's jobs the goal does not own,
as the end of a real session does.
"""

import asyncio
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Final

from atrox.core import Clock, GoalId, SandboxError, SystemClock, ToolResult
from atrox.goals.jobs import OwnedJob
from atrox.goals.ports import SessionControls, VerifyRequest, WorkOutcome, WorkRequest
from atrox.goals.record import VerifierRun, WakeRecord
from atrox.goals.tools import goal_tools
from atrox.goals.verify import BackendVerifier
from atrox.sandbox import DockerBackend, ExecBackend, ExecResult
from atrox.sandbox.fake import FakeBackend, FakeCall
from atrox.tools import BashTool, Tool, ToolContext

__all__ = [
    "FakeLiveness",
    "FakeVerifier",
    "RecordingAudit",
    "ScriptedHealth",
    "ScriptedSession",
    "ScriptedWorkRunner",
]


@dataclass(frozen=True, slots=True)
class ScriptedSession:
    """What one scripted work session does.

    Attributes:
        claim: Calls ``goal_complete`` with this summary.
        blocked: Calls ``goal_blocked`` with this reason.
        wake: Asks to sleep (as issue #30's tools will).
        text: The model's last answer.
        ended: How the turn ends (``completed``, ``step_limit``, ``error`` ...).
        tokens: Tokens it uses.
        steps: Model requests it makes.
        touch: Whether it changes the workspace (moves the fingerprint).
        seconds: How long it runs on the clock (interruptible, like a real turn).
        taint: The taint it ends with.
        error: The error of a session that could not run.
        infrastructure: Whether that error is an outage (model server, sandbox).
        pending_block: With an outage: a request nobody could answer before it
            (``WorkOutcome.pending_block``).
        charge_failure: Whether the session that failed still spent its ``tokens``
            (a request that timed out after the server read the prompt).
        calls: Tool calls it makes, in order, as ``(tool, arguments)``: ``bash``
            or a goal tool, run for real on the runner's backend. ``$job`` in an
            argument stands for the latest job started.
    """

    claim: str | None = None
    blocked: str | None = None
    wake: WakeRecord | None = None
    text: str = "Stopping here; the handoff says what is next."
    ended: str = "completed"
    tokens: int = 1000
    steps: int = 3
    touch: bool = True
    seconds: float = 0.0
    taint: Mapping[str, Any] | None = None
    error: str | None = None
    infrastructure: bool = False
    pending_block: str | None = None
    charge_failure: bool = False
    calls: tuple[tuple[str, Mapping[str, Any]], ...] = ()


@dataclass(slots=True)
class ScriptedWorkRunner:
    """A :class:`~atrox.goals.ports.WorkRunner` that plays scripted sessions.

    It is also the :class:`~atrox.goals.ports.ProgressProbe`: the fingerprint moves
    whenever a session with ``touch`` ran.

    Attributes:
        sessions: The scripts, one per session; after the last, sessions repeat
            the last one.
        clock: Times ``seconds``.
        requests: Every request received, in order.
        backend: Where ``calls`` run (``bash`` jobs); a fresh fake if ``None``.
        results: The result of every scripted tool call, in order.
    """

    sessions: Sequence[ScriptedSession]
    clock: Clock | None = None
    backend: ExecBackend | None = None
    requests: list[WorkRequest] = field(default_factory=list)
    results: list[ToolResult] = field(default_factory=list)
    _changes: int = 0
    _ids: int = 0

    async def run(self, request: WorkRequest, controls: SessionControls) -> WorkOutcome:
        """Play the next script."""
        index = min(len(self.requests), len(self.sessions) - 1)
        script = self.sessions[index]
        self.requests.append(request)
        self._ids += 1
        session_id = f"ses_{self._ids:026d}"
        controls.bind(session_id)
        if script.error is not None:
            ended = "provider_unavailable" if script.infrastructure else "error"
            # A failed request is charged what it cost (a read timeout: the estimate).
            controls.charge(script.tokens if script.charge_failure else 0)
            return WorkOutcome(
                session_id,
                ended,
                tokens=script.tokens if script.charge_failure else 0,
                error=script.error,
                infrastructure=script.infrastructure,
                pending_block=script.pending_block,
            )
        # The model responses complete (and are charged) as the session goes.
        controls.charge(script.tokens)
        if script.seconds and self.clock is not None:
            clock = self.clock

            async def wait_or_stop() -> None:
                deadline = clock.monotonic() + script.seconds
                while controls.pending is None and clock.monotonic() < deadline:
                    await clock.sleep(min(1.0, deadline - clock.monotonic()))

            await wait_or_stop()
        if controls.pending is not None:
            return WorkOutcome(
                session_id, "interrupted", tokens=script.tokens, steps=1, taint=script.taint
            )
        if script.calls:
            await self._calls(script, request)
        if script.touch:
            self._changes += 1
        if script.claim is not None:
            request.report.claim = script.claim
        if script.blocked is not None:
            request.report.blocked = script.blocked
        if script.wake is not None:
            request.report.wake = script.wake
        return WorkOutcome(
            session_id,
            script.ended,
            text=script.text,
            steps=script.steps,
            tokens=script.tokens,
            taint=script.taint,
        )

    def fingerprint(self) -> str:
        """Changes after every session that touched the workspace."""
        return f"changes-{self._changes}"

    async def _calls(self, script: ScriptedSession, request: WorkRequest) -> None:
        if self.backend is None:
            self.backend = FakeBackend(clock=self.clock)
        backend = self.backend
        keeper = request.jobs
        if keeper is not None and isinstance(backend, DockerBackend):
            keeper = keeper.with_identity(backend.job_identity)
        ctx = ToolContext(
            backend=backend,
            clock=self.clock if self.clock is not None else SystemClock(),
            jobs=keeper,
        )
        tools: dict[str, Tool] = {"bash": BashTool()}
        for tool in goal_tools(request.report, limits=request.limits, jobs=request.registry):
            tools[tool.spec.name] = tool
        latest = ""
        for name, arguments in script.calls:
            args = {
                key: value.replace("$job", latest) if isinstance(value, str) else value
                for key, value in arguments.items()
            }
            result = await tools[name].run(args, ctx)
            self.results.append(result)
            job = result.metadata.get("job_id")
            if isinstance(job, str):
                latest = job
        # The end of a real session kills what the goal does not own.
        spared = (
            {identity.job_id for identity in request.jobs.spared()}
            if request.jobs is not None
            else set()
        )
        for status in await backend.list_jobs():
            if not status.done and status.job_id not in spared:
                await backend.kill_job(status.job_id)


class FakeVerifier:
    """A :class:`~atrox.goals.ports.VerifierHost` (and ``SandboxOpener``) over a ``FakeBackend``.

    ``bash /tmp/atrox-goal-*/verify.sh`` answers with the next of ``exit_codes``
    (the last repeats); ``outputs`` likewise. ``unavailable`` makes ``open`` fail
    that many times first.

    Attributes:
        backend: The fake backend; ``backend.calls`` records what ran.
        scripts: The script bytes each verifier run installed.
        opened: How many times the sandbox was opened.
    """

    def __init__(
        self,
        exit_codes: Sequence[int] = (0,),
        *,
        outputs: Sequence[str] = ("ok",),
        unavailable: int = 0,
        clock: Clock | None = None,
        seconds: float = 0.0,
    ) -> None:
        """Create the fake; see the class docstring."""
        self._codes: Final[list[int]] = list(exit_codes)
        self._outputs: Final[list[str]] = list(outputs)
        self._unavailable = unavailable
        self._runs = 0
        self._clock: Final[Clock | None] = clock
        self._seconds: Final[float] = seconds
        self.scripts: Final[list[bytes]] = []
        self.opened = 0
        self.backend: Final[FakeBackend] = FakeBackend(clock=clock, handler=self._answer)

    def _answer(self, call: FakeCall) -> ExecResult:
        command = call.cmd if isinstance(call.cmd, str) else " ".join(call.cmd)
        if command.startswith("mkdir ") and call.stdin is not None:
            self.scripts.append(call.stdin)
            return ExecResult(exit_code=0)
        if "/bin/bash /tmp/atrox-goal-" in command and command.endswith("/verify.sh"):
            index = min(self._runs, len(self._codes) - 1)
            output = self._outputs[min(self._runs, len(self._outputs) - 1)]
            self._runs += 1
            return ExecResult(exit_code=self._codes[index], stdout=output.encode())
        return ExecResult(exit_code=0)

    @property
    def runs(self) -> int:
        """How many times ``verify.sh`` ran."""
        return self._runs

    def open(self) -> AbstractAsyncContextManager[ExecBackend]:
        """Yield the fake backend (or fail, see ``unavailable``)."""
        return self._open()

    async def verify(self, request: VerifyRequest) -> VerifierRun:
        """Run the request through :class:`~atrox.goals.verify.BackendVerifier`."""
        clock = self._clock if self._clock is not None else SystemClock()
        return await BackendVerifier(self, clock).verify(request)

    @asynccontextmanager
    async def _open(self) -> AsyncIterator[ExecBackend]:
        self.opened += 1
        if self._unavailable > 0:
            self._unavailable -= 1
            raise SandboxError("docker is not running")
        if self._seconds and self._clock is not None:
            await self._clock.sleep(self._seconds)
        yield self.backend
        await asyncio.sleep(0)


@dataclass(slots=True)
class ScriptedHealth:
    """A :class:`~atrox.goals.ports.HealthCheck` that answers from a list.

    Attributes:
        problems: The answers in order (``None`` = everything is back); the last
            one repeats.
        checks: How many times it was asked.
    """

    problems: Sequence[str | None] = (None,)
    checks: int = 0

    async def check(self, *, model: bool = True) -> str | None:
        """Return the next answer."""
        del model
        answer = self.problems[min(self.checks, len(self.problems) - 1)]
        self.checks += 1
        return answer


@dataclass(slots=True)
class RecordingAudit:
    """A :class:`~atrox.goals.ports.GoalAudit` that keeps the records in a list.

    Attributes:
        records: ``(action, goal_id, details, by_user, session_id)`` per record.
    """

    records: list[tuple[str, GoalId, dict[str, Any], bool, str | None]] = field(
        default_factory=list
    )

    def record(
        self,
        action: str,
        goal_id: GoalId,
        details: Mapping[str, Any],
        *,
        by_user: bool = False,
        session_id: str | None = None,
    ) -> None:
        """Keep the record."""
        self.records.append((action, goal_id, dict(details), by_user, session_id))

    def actions(self) -> list[str]:
        """The actions recorded, in order."""
        return [record[0] for record in self.records]


@dataclass(slots=True)
class FakeLiveness:
    """A :class:`~atrox.goals.jobs.JobLiveness` that says what a test tells it.

    Attributes:
        alive_ids: The jobs whose processes "still run", whatever their files say.
        checks: How many times it was asked.
    """

    alive_ids: set[str] = field(default_factory=set)
    checks: int = 0

    async def alive(self, job: OwnedJob) -> bool | None:
        """Whether the job is in :attr:`alive_ids`."""
        self.checks += 1
        return job.job_id in self.alive_ids
