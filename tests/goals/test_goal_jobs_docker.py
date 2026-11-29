"""A goal's background jobs in the real sandbox. Opt-in: ``pytest --run-docker``.

A container of its own (``atrox-test-goal30``), removed afterwards. The goal's
sessions are scripted (no model) but run the real ``bash`` tool in the container;
the supervisor watches the job through ``SandboxJobs`` and survives a restart.
"""

import asyncio
import contextlib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from atrox.app.goalctl import SandboxJobs
from atrox.core import AtroxConfig, IdGenerator, SandboxConfig, SystemClock
from atrox.goals import (
    Budgets,
    GoalControl,
    GoalSpec,
    GoalState,
    GoalStore,
    GoalSupervisor,
    JobSeen,
    OwnedJob,
    SupervisorSettings,
)
from atrox.goals.testing import FakeVerifier, ScriptedSession, ScriptedWorkRunner
from atrox.sandbox import DockerBackend, JobId, compose_down, compose_stop, compose_up

pytestmark = pytest.mark.docker

IMAGE = "atrox-sandbox:test"
NAME = "atrox-test-goal30"


@pytest.fixture
def sandbox(tmp_path: Path) -> Iterator[SandboxConfig]:
    workspace = tmp_path / "project"
    workspace.mkdir()
    config = SandboxConfig.model_validate(
        {"container_name": NAME, "image": IMAGE, "workspace": workspace}
    )
    asyncio.run(compose_down(config, remove_volumes=True))
    try:
        asyncio.run(compose_up(config))
        yield config
    finally:
        asyncio.run(compose_down(config, remove_volumes=True))


def ws(sandbox: SandboxConfig) -> Path:
    assert sandbox.workspace is not None
    return Path(sandbox.workspace)


def atrox_config(tmp_path: Path, sandbox: SandboxConfig) -> AtroxConfig:
    return AtroxConfig.model_validate(
        {
            "paths": {"home": str(tmp_path / "home")},
            "sandbox": {"container_name": NAME, "image": IMAGE},
        }
    )


async def new_goal(store: GoalStore, clock: SystemClock) -> GoalSpec:
    spec = GoalSpec(
        goal_id=IdGenerator().goal_id(),
        title="Build in the background",
        created="2026-01-01T00:00:00Z",
        objective="Build, wait for the build, act on it.",
        criteria=("it builds",),
        budgets=Budgets(),
    )
    control = GoalControl(store, clock=clock)
    await control.create(spec, b"#!/bin/bash\ntrue\n")
    await control.activate(spec.goal_id)
    return spec


async def until(condition: Any, seconds: float = 60.0) -> None:
    for _ in range(int(seconds / 0.1)):
        if condition():
            return
        await asyncio.sleep(0.1)
    raise AssertionError("the condition never became true")


def supervisor(
    spec: GoalSpec, store: GoalStore, runner: ScriptedWorkRunner, jobs: SandboxJobs
) -> GoalSupervisor:
    return GoalSupervisor(
        spec.goal_id,
        store=store,
        runner=runner,
        verifier=FakeVerifier(),
        clock=SystemClock(),
        probe=runner,
        settings=SupervisorSettings(job_poll_s=0.5, control_poll_s=0.2),
        jobs=jobs,
    )


async def crash(task: "asyncio.Future[Any]") -> None:
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task


def owned_job(backend: DockerBackend, job: JobId, command: str) -> OwnedJob:
    """The registry record the harness keeps of ``job`` (its identity from the start)."""
    identity = backend.job_identity(job)
    assert identity is not None
    assert identity.known
    return OwnedJob(job, command, "t", group=identity.session, group_started=identity.started)


async def _alive(backend: DockerBackend, pattern: str) -> bool:
    return any(pattern in line for line in await backend.agent_processes())


async def test_the_goals_job_survives_the_session_end_and_the_rest_is_killed(
    sandbox: SandboxConfig,
) -> None:
    backend = DockerBackend(sandbox)
    owned = await backend.start_job("sleep 600")
    other = await backend.start_job("sleep 601")
    stray = await backend.run(
        "env -i setsid sh -c 'sleep 602' </dev/null >/dev/null 2>&1 & echo started"
    )
    assert stray.ok, stray.stderr_text
    identity = backend.job_identity(owned)
    assert identity is not None
    left = await backend.end_agent_processes(spare=[identity])
    assert any("sleep 600" in line for line in left), left
    assert not any("sleep 601" in line or "sleep 602" in line for line in left), left
    assert await backend.job_alive(identity)
    other_identity = backend.job_identity(other)
    assert other_identity is not None
    assert not await backend.job_alive(other_identity)
    await backend.kill_job(owned)
    assert not await backend.job_alive(identity)


async def test_a_process_that_claims_a_spared_jobs_marker_is_killed(
    sandbox: SandboxConfig,
) -> None:
    """The review's probe: the environment marker is the agent's to set."""
    backend = DockerBackend(sandbox)
    owned = await backend.start_job("sleep 603")
    identity = backend.job_identity(owned)
    assert identity is not None
    spoof = await backend.run(
        f"ATROX_JOB_ID={owned} setsid sh -c 'exec sleep 604' </dev/null >/dev/null 2>&1 "
        "& echo started"
    )
    assert spoof.ok, spoof.stderr_text
    assert await _alive(backend, "sleep 604")
    left = await backend.end_agent_processes(spare=[identity])
    assert any("sleep 603" in line for line in left), left
    assert not any("sleep 604" in line for line in left), left
    await backend.end_agent_processes()


async def test_nothing_is_spared_once_the_jobs_leader_is_gone(sandbox: SandboxConfig) -> None:
    backend = DockerBackend(sandbox)
    # The leader exits at once; a child stays behind in the job's session.
    job = await backend.start_job("sleep 605 & exit 0")
    identity = backend.job_identity(job)
    assert identity is not None
    for _ in range(50):
        if not await backend.job_alive(identity):
            break
        await asyncio.sleep(0.1)
    assert not await backend.job_alive(identity)
    assert await _alive(backend, "sleep 605")
    left = await backend.end_agent_processes(spare=[identity])
    assert not any("sleep 605" in line for line in left), left


async def test_job_files_written_by_the_agent_do_not_end_the_wait(
    tmp_path: Path, sandbox: SandboxConfig
) -> None:
    backend = DockerBackend(sandbox)
    job = await backend.start_job("sleep 606")
    record = owned_job(backend, job, "sleep 606")
    # The agent writes an exit code for a job that still runs.
    faked = await backend.run(f"echo 0 > .agent/jobs/{job}/exit_code")
    assert faked.ok, faked.stderr_text
    assert (await backend.job_status(job)).done  # the files are fooled ...
    jobs = SandboxJobs(atrox_config(tmp_path, sandbox), ws(sandbox), SystemClock())
    check = await jobs.check(record)
    assert check.seen is JobSeen.RUNNING  # ... the host's check is not
    assert "still runs" in check.detail
    await backend.kill_job(job)


async def test_ending_the_goals_jobs_kills_every_agent_process(
    tmp_path: Path, sandbox: SandboxConfig
) -> None:
    backend = DockerBackend(sandbox)
    await backend.start_job("sleep 607")
    spoof = await backend.run(
        "setsid sh -c 'exec sleep 608' </dev/null >/dev/null 2>&1 & echo started"
    )
    assert spoof.ok, spoof.stderr_text
    jobs = SandboxJobs(atrox_config(tmp_path, sandbox), ws(sandbox), SystemClock())
    ended = await jobs.end_all()
    assert ended.reached
    assert ended.survivors == ()
    assert any("sleep 607" in line for line in ended.killed), ended.killed
    assert any("sleep 608" in line for line in ended.killed), ended.killed
    assert await backend.agent_processes() == ()


async def test_a_real_job_is_waited_for_across_a_supervisor_restart(
    tmp_path: Path, sandbox: SandboxConfig
) -> None:
    clock = SystemClock()
    config = atrox_config(tmp_path, sandbox)
    store = GoalStore(tmp_path / "home" / "goals" / "ws", ws(sandbox))
    spec = await new_goal(store, clock)
    backend = DockerBackend(sandbox)
    start = (
        "bash",
        {"command": "sleep 6; echo built-30; exit 3", "run_in_background": True},
    )
    wait = ("wait_for_job", {"job_id": "$job", "reason": "the build"})
    runner = ScriptedWorkRunner(
        [ScriptedSession(calls=(start, wait)), ScriptedSession(claim="handled the build")],
        clock=clock,
        backend=backend,
    )
    first = asyncio.ensure_future(
        supervisor(spec, store, runner, SandboxJobs(config, ws(sandbox), clock)).run()
    )
    await until(lambda: store.load_record(spec.goal_id).state is GoalState.WAITING_ON_JOB)
    job = JobId(str(runner.results[0].metadata["job_id"]))
    # The harness recorded the job with its identity, which the next session spares.
    owned = store.job_registry(spec.goal_id).get(job)
    assert owned is not None
    assert owned.identity.known
    assert await backend.job_alive(owned.identity)
    await crash(first)  # the supervisor dies; the container and the job go on
    assert store.load_record(spec.goal_id).state is GoalState.WAITING_ON_JOB
    second = supervisor(spec, store, runner, SandboxJobs(config, ws(sandbox), clock))
    final = await asyncio.wait_for(second.run(), 120)
    assert final is GoalState.COMPLETED
    prompt = runner.requests[1].prompt
    assert f"background job {job} exited with code 3" in prompt
    assert "built-30" in prompt


async def test_a_job_whose_container_stopped_is_lost_after_a_restart(
    tmp_path: Path, sandbox: SandboxConfig
) -> None:
    clock = SystemClock()
    config = atrox_config(tmp_path, sandbox)
    store = GoalStore(tmp_path / "home" / "goals" / "ws", ws(sandbox))
    spec = await new_goal(store, clock)
    backend = DockerBackend(sandbox)
    start = ("bash", {"command": "sleep 600", "run_in_background": True})
    wait = ("wait_for_job", {"job_id": "$job"})
    runner = ScriptedWorkRunner(
        [ScriptedSession(calls=(start, wait)), ScriptedSession(claim="started it again")],
        clock=clock,
        backend=backend,
    )
    first = asyncio.ensure_future(
        supervisor(spec, store, runner, SandboxJobs(config, ws(sandbox), clock)).run()
    )
    await until(lambda: store.load_record(spec.goal_id).state is GoalState.WAITING_ON_JOB)
    await crash(first)
    await compose_stop(sandbox)  # as a reboot would
    second = supervisor(spec, store, runner, SandboxJobs(config, ws(sandbox), clock))
    final = await asyncio.wait_for(second.run(), 120)
    assert final is GoalState.COMPLETED
    prompt = runner.requests[1].prompt
    assert "was lost" in prompt
    assert "container is exited" in prompt
