"""Shared helpers for the goal tests: a store in a temp directory, goals, a clock driver."""

import asyncio
from collections.abc import Awaitable, Callable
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


async def drive(clock: FakeClock, coroutine: Awaitable[T], *, step: float = 5.0) -> T:
    """Run ``coroutine`` to its end, moving the fake clock along while it waits."""
    task = asyncio.ensure_future(coroutine)
    for _ in range(100_000):
        if task.done():
            return task.result()
        await clock.run_for(step)
        # Let threads (state files, fingerprints) finish in real time.
        await asyncio.sleep(0.001)
    task.cancel()
    raise AssertionError("the coroutine did not finish")


async def wait_until(
    clock: FakeClock, condition: Callable[[], bool], *, step: float = 1.0, limit: int = 5000
) -> None:
    """Move the fake clock in small steps (giving threads real time) until ``condition``."""
    for _ in range(limit):
        if condition():
            return
        await clock.run_for(step)
        await asyncio.sleep(0.002)
    raise AssertionError("the condition never became true")
