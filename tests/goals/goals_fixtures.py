"""Shared helpers for the goal tests: a store in a temp directory, goals, a clock driver."""

import asyncio
import threading
import time
from collections.abc import Awaitable, Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final, TypeVar

from atrox.core import FakeClock, GoalId, IdGenerator
from atrox.goals import (
    Budgets,
    GoalControl,
    GoalSpec,
    GoalState,
    GoalStore,
    GoalSupervisor,
    SupervisorSettings,
)
from atrox.goals.testing import (
    FakeVerifier,
    RecordingAudit,
    ScriptedHealth,
    ScriptedSession,
    ScriptedWorkRunner,
)

T = TypeVar("T")

SCRIPT: Final[bytes] = b"#!/bin/bash\nset -e\npytest -q\n"
CREATED: Final[str] = "2026-01-01T00:00:00Z"


def new_spec(*, has_verifier: bool = True, **budgets: Any) -> GoalSpec:
    """A valid goal with a fresh id; keyword arguments set budgets."""
    return GoalSpec(
        goal_id=IdGenerator().goal_id(),
        title="Make the tests pass",
        created=CREATED,
        objective="The tests in tests/ fail; make them pass.",
        criteria=("pytest passes", "no test is deleted"),
        has_verifier=has_verifier,
        budgets=replace(Budgets(), **budgets),
    )


@dataclass
class Rig:
    """A workspace with a goal and everything a supervisor needs."""

    workspace: Path
    store: GoalStore
    clock: FakeClock
    audit: RecordingAudit
    control: GoalControl
    spec: GoalSpec

    @property
    def goal_id(self) -> GoalId:
        return self.spec.goal_id

    def supervisor(
        self,
        runner: ScriptedWorkRunner,
        verifier: FakeVerifier | None = None,
        health: ScriptedHealth | None = None,
        **settings: Any,
    ) -> GoalSupervisor:
        return GoalSupervisor(
            self.goal_id,
            store=self.store,
            runner=runner,
            verifier=verifier if verifier is not None else FakeVerifier(),
            health=health,
            clock=self.clock,
            audit=self.audit,
            probe=runner,
            settings=SupervisorSettings(**settings),
        )

    def state(self) -> GoalState:
        return self.store.load_record(self.goal_id).state

    def runner(self, *sessions: ScriptedSession) -> ScriptedWorkRunner:
        return ScriptedWorkRunner(list(sessions), clock=self.clock)


async def make_rig(
    tmp_path: Path, *, activate: bool = True, script: bytes | None = SCRIPT, **budgets: Any
) -> Rig:
    """Create a goal (and start it unless ``activate`` is false)."""
    count_threads()
    workspace = tmp_path / "project"
    workspace.mkdir(exist_ok=True)
    store = GoalStore(tmp_path / "home" / "goals" / "ws", workspace)
    clock = FakeClock()
    audit = RecordingAudit()
    control = GoalControl(store, clock=clock, audit=audit)
    spec = new_spec(has_verifier=script is not None, **budgets)
    await control.create(spec, script)
    if activate:
        await control.activate(spec.goal_id)
    return Rig(workspace, store, clock, audit, control, spec)


class CountingExecutor(ThreadPoolExecutor):
    """The loop's default executor, counting the work it has in hand.

    The goal code does its file I/O in worker threads (``atrox.core.run_blocking``).
    A test that moves a fake clock while a thread waits for a slow disk would let
    fake time run ahead of it (the CI runners' ``fsync`` takes up to a second);
    :func:`threads_idle` waits for that work first, so I/O takes no fake time, as
    it did when it blocked the loop.
    """

    def __init__(self) -> None:
        super().__init__()
        self._busy = 0
        self._count_lock = threading.Lock()

    @property
    def busy(self) -> bool:
        with self._count_lock:
            return self._busy > 0

    def submit(self, fn: Callable[..., T], /, *args: Any, **kwargs: Any) -> "Future[T]":
        with self._count_lock:
            self._busy += 1
        try:
            future = super().submit(fn, *args, **kwargs)
        except BaseException:
            self._done(None)
            raise
        future.add_done_callback(self._done)
        return future

    def _done(self, _: object) -> None:
        with self._count_lock:
            self._busy -= 1


def count_threads() -> CountingExecutor:
    """Make the running loop's default executor a :class:`CountingExecutor` (once)."""
    loop = asyncio.get_running_loop()
    current = getattr(loop, "_default_executor", None)
    if isinstance(current, CountingExecutor):
        return current
    executor = CountingExecutor()
    loop.set_default_executor(executor)
    return executor


async def threads_idle(limit_s: float = 60.0) -> None:
    """Wait (in real time) until no worker thread of the loop has work in hand."""
    executor = count_threads()
    deadline = time.monotonic() + limit_s
    while executor.busy:
        if time.monotonic() > deadline:
            raise AssertionError("a worker thread never finished")
        await asyncio.sleep(0.001)


async def drive(clock: FakeClock, coroutine: Awaitable[T], *, step: float = 5.0) -> T:
    """Run ``coroutine`` to its end, moving the fake clock along while it waits."""
    count_threads()
    task = asyncio.ensure_future(coroutine)
    for _ in range(100_000):
        if task.done():
            return task.result()
        await threads_idle()
        await clock.run_for(step)
        # Let threads (state files, fingerprints) finish in real time.
        await asyncio.sleep(0.001)
    task.cancel()
    raise AssertionError("the coroutine did not finish")


async def wait_until(
    clock: FakeClock, condition: Callable[[], bool], *, step: float = 1.0, limit: int = 5000
) -> None:
    """Move the fake clock in small steps (giving threads real time) until ``condition``."""
    count_threads()
    for _ in range(limit):
        if condition():
            return
        await threads_idle()
        await clock.run_for(step)
        await asyncio.sleep(0.002)
    raise AssertionError("the condition never became true")
