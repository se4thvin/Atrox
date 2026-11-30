"""A goal's background job outlives the session that started it (#116). Opt-in: ``--run-docker``.

Real work sessions (``SessionRunner``, a scripted model) in the real sandbox, with
guardrails on, watched by the real supervisor and its job checks (``SandboxJobs``).
The job is started in session 1, which then calls ``wait_for_job`` and ends; the
session's end kills every other agent process. What made the job "lost" in the
acceptance run: during session 1 a protected path appeared in the workspace (the
handoff's first ``.agent/progress.md``), so the container's configuration no
longer matched, and the first backend to bring the container up after the session
(the supervisor's job check) recreated it, killing the job. Session 2 must be woken
by the job's exit, not by its loss.
"""

import asyncio
import json
import re
from collections.abc import AsyncGenerator, Iterator, Sequence
from pathlib import Path

import pytest
from app_fixtures import make_config

from atrox.app.goalctl import Goals, SandboxJobs
from atrox.app.session import Wiring
from atrox.core import AtroxConfig, IdGenerator, SandboxConfig, SystemClock
from atrox.core.messages import Message, ToolMessage, ToolSpec, UserMessage
from atrox.goals import GoalSpec, GoalState, JobSeen, OwnedJob, SupervisorSettings
from atrox.providers.base import StreamItem, StreamSettings
from atrox.providers.fake import RawToolCall, ScriptedProvider, ScriptStep, response
from atrox.sandbox import DockerBackend, JobIdentity, StaleKeep, compose_down

pytestmark = pytest.mark.docker

IMAGE = "atrox-sandbox:test"
NAME = "atrox-test-goal116"
JOB = "for i in 1 2 3 4; do echo step $i/4 >> build.log; sleep 5; done; echo built-116"
# The verifier: every step of the build is in the log.
VERIFY = b'#!/bin/bash\ntest "$(grep -c step /workspace/build.log)" = 4\n'
_JOB_ID = re.compile(r"job-[0-9A-Z]{26}")


def call(name: str, **arguments: object) -> RawToolCall:
    return RawToolCall(name, json.dumps(arguments))


class GoalModel(ScriptedProvider):
    """Plays a goal that starts a job, waits for it, and completes once woken.

    Each call's answer depends on the conversation so far, since the job's id is
    only known once ``bash`` started it. As session 1 ends, ``.agent/progress.md``
    appears on the host, as the first handoff writes it.
    """

    def __init__(self, workspace: Path) -> None:
        super().__init__([])
        self.workspace = workspace
        self.prompts: list[str] = []

    def _next(self, messages: Sequence[Message]) -> tuple[ScriptStep, ...]:
        last_user = max(i for i, m in enumerate(messages) if isinstance(m, UserMessage))
        prompt = messages[last_user].text
        answered = [m for m in messages[last_user + 1 :] if isinstance(m, ToolMessage)]
        woken = "You were woken" in prompt
        if not prompt.startswith("Goal:"):
            return response("Nothing to add.")  # the handoff's question
        if not answered:
            self.prompts.append(prompt)
            if woken:
                return response(tool_calls=[call("goal_complete", summary="the build ran")])
            return response(tool_calls=[call("bash", command=JOB, run_in_background=True)])
        if len(answered) == 1 and not woken:
            match = _JOB_ID.search(answered[0].text)
            assert match is not None, answered[0].text
            return response(
                tool_calls=[call("wait_for_job", job_id=match.group(0), reason="the build")]
            )
        return response("Done for this session.")

    async def stream(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        *,
        settings: StreamSettings,
    ) -> AsyncGenerator[StreamItem, None]:
        self._scripts.append(self._next(messages))
        async for item in super().stream(messages, tools, settings=settings):
            yield item


@pytest.fixture
def workspace(tmp_path: Path) -> Iterator[Path]:
    project = tmp_path / "project"
    project.mkdir()
    sandbox = SandboxConfig.model_validate(
        {"container_name": NAME, "image": IMAGE, "workspace": project}
    )
    asyncio.run(compose_down(sandbox, remove_volumes=True))
    try:
        yield project
    finally:
        asyncio.run(compose_down(sandbox, remove_volumes=True))


def config(tmp_path: Path) -> AtroxConfig:
    return make_config(
        tmp_path,
        sandbox={"container_name": NAME, "image": IMAGE},
        # Nobody is there to approve the job; the goal's sessions may run it.
        permissions={"unattended": "allow"},
        # The handoff writes .agent/progress.md as session 1 ends: a protected path
        # that did not exist when the container was created.
        memory={"enabled": True},
    )


async def test_a_goal_job_survives_the_end_of_its_session_and_is_waited_for(
    tmp_path: Path, workspace: Path
) -> None:
    model = GoalModel(workspace)
    goals = Goals(
        config(tmp_path),
        workspace,
        project_trusted=True,
        wiring=Wiring(provider=model),
        settings=SupervisorSettings(job_poll_s=0.5, control_poll_s=0.2),
    )
    spec = GoalSpec(
        goal_id=IdGenerator().goal_id(),
        title="Build in the background",
        created="2026-01-01T00:00:00Z",
        objective="Run the build as a background job, wait for it, then finish.",
        criteria=("the build ran",),
    )
    control = goals.control()
    await control.create(spec, VERIFY)
    await control.activate(spec.goal_id)
    final = await asyncio.wait_for(goals.supervisor(spec.goal_id).run(), 300)

    record = goals.store.load_record(spec.goal_id)
    assert final is GoalState.COMPLETED, (record.blocked_reason, record.last_verify)
    # Woken once, by the job's end: never lost, never started again.
    assert len(model.prompts) == 2, model.prompts
    woken = model.prompts[1]
    assert "exited with code 0" in woken, woken
    assert "lost" not in woken, woken
    log = (workspace / "build.log").read_text(encoding="utf-8")
    assert log.splitlines() == [f"step {i}/4" for i in range(1, 5)], log


async def test_a_job_check_never_recreates_the_container(tmp_path: Path, workspace: Path) -> None:
    """Started, spared by the session's end, then looked at again and again: still running."""
    sandbox = SandboxConfig.model_validate(
        {"container_name": NAME, "image": IMAGE, "workspace": workspace}
    )
    backend = DockerBackend(sandbox, protect_host_paths=True)
    job = await backend.start_job("sleep 600")
    identity = backend.job_identity(job)
    assert identity is not None
    assert identity.known
    await backend.end_agent_processes(spare=[identity])
    (workspace / ".agent" / "progress.md").write_text("handoff\n", encoding="utf-8")
    owned = OwnedJob(job, "sleep 600", "t", group=identity.session, group_started=identity.started)
    for _ in range(3):
        check = await SandboxJobs(config(tmp_path), workspace, SystemClock()).check(owned)
        assert check.seen is JobSeen.RUNNING, check
    assert await backend.job_alive(identity)


# Protected paths that appear one after the other, each changing the configuration.
_NEW_PATHS = (".envrc", ".mcp.json", ".devcontainer.json")


class Keep:
    """A ``StaleKeep`` whose marks and reports the test can see."""

    def __init__(self, waited: JobIdentity | None, max_stale_s: float = 3600.0) -> None:
        self.marks: dict[str, float] = {}
        self.reports: list[tuple[str, str]] = []
        self.policy = StaleKeep(
            waited=waited,
            max_stale_s=max_stale_s,
            first_kept=self.marks.get,
            remember=self.marks.__setitem__,
            report=lambda kind, line: self.reports.append((kind, line)),
        )


def sandbox_of(workspace: Path, **settings: object) -> SandboxConfig:
    return SandboxConfig.model_validate(
        {"container_name": NAME, "image": IMAGE, "workspace": workspace, **settings}
    )


async def started_job(sandbox: SandboxConfig, *, protect: bool = True) -> JobIdentity:
    """A job started and spared by a session's end, as a goal's would be."""
    backend = DockerBackend(sandbox, protect_host_paths=protect)
    job = await backend.start_job("sleep 600")
    identity = backend.job_identity(job)
    assert identity is not None
    assert identity.known
    await backend.end_agent_processes(spare=[identity])
    return identity


async def start(sandbox: SandboxConfig, keep: Keep | None, *, protect: bool = True) -> str:
    """Start a session's backend; return the reason of its transition to running."""
    reasons: list[str] = []
    backend = DockerBackend(
        sandbox, protect_host_paths=protect, stale_keep=keep.policy if keep else None
    )
    backend.subscribe(lambda old, new, reason: reasons.append(reason or ""))
    await backend.ensure_running()
    return reasons[-1]


async def alive(sandbox: SandboxConfig, identity: JobIdentity) -> bool:
    """Look without starting anything: a plain backend would recreate a stale container."""
    return await DockerBackend(sandbox, attach_only=True).job_alive(identity)


async def test_a_waited_job_keeps_the_container_through_new_protected_paths_only(
    workspace: Path,
) -> None:
    sandbox = sandbox_of(workspace)
    for path in _NEW_PATHS:
        identity = await started_job(sandbox)
        # A leftover process that is not the waited job: killed, it keeps nothing.
        stray = await DockerBackend(sandbox, attach_only=True).run(
            "setsid sh -c 'exec sleep 777' </dev/null >/dev/null 2>&1 & echo ok"
        )
        assert stray.ok, stray.stderr_text
        (workspace / path).write_text("{}\n", encoding="utf-8")
        keep = Keep(identity)
        reason = await start(sandbox, keep)
        assert reason.startswith("adopted running container (configuration changed:"), reason
        assert path in reason
        assert [kind for kind, _ in keep.reports] == ["kept"]
        assert await alive(sandbox, identity)
        left = await DockerBackend(sandbox, attach_only=True).agent_processes()
        assert not any("sleep 777" in line for line in left), left
        await DockerBackend(sandbox, attach_only=True).end_agent_processes()
        # Idle now: the next start recreates it with the new path mounted.
        assert await start(sandbox, Keep(None)) == "recreated container (configuration changed)"


async def test_a_job_nobody_waits_for_does_not_keep_the_container(workspace: Path) -> None:
    sandbox = sandbox_of(workspace)
    await start(sandbox, None)
    identity = await started_job(sandbox)
    (workspace / ".envrc").write_text("x\n", encoding="utf-8")
    keep = Keep(None)
    assert await start(sandbox, keep) == "recreated container (configuration changed)"
    assert [kind for kind, _ in keep.reports] == ["rebuilt"]
    assert "no background job the goal waits for" in keep.reports[0][1]
    assert not await alive(sandbox, identity)


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ({"network": "open"}, {"network": "allowlist"}),
        ({"pids_limit": 1024}, {"pids_limit": 512}),
    ],
)
async def test_any_other_change_recreates_the_container_even_for_a_waited_job(
    workspace: Path, before: dict[str, object], after: dict[str, object]
) -> None:
    first = sandbox_of(workspace, **before)
    identity = await started_job(first)
    keep = Keep(identity)
    reason = await start(sandbox_of(workspace, **after), keep)
    assert reason == "recreated container (configuration changed)"
    assert [kind for kind, _ in keep.reports] == ["rebuilt"]
    assert "beyond new protected paths" in keep.reports[0][1]
    assert not await alive(sandbox_of(workspace, **after), identity)


async def test_turning_guardrails_on_recreates_the_container_even_for_a_waited_job(
    workspace: Path,
) -> None:
    sandbox = sandbox_of(workspace)
    identity = await started_job(sandbox, protect=False)
    keep = Keep(identity)
    assert await start(sandbox, keep, protect=True) == (
        "recreated container (configuration changed)"
    )
    assert "beyond new protected paths" in keep.reports[0][1]
    assert not await alive(sandbox, identity)


async def test_a_container_stale_for_too_long_is_recreated(workspace: Path) -> None:
    sandbox = sandbox_of(workspace)
    identity = await started_job(sandbox)
    (workspace / ".envrc").write_text("x\n", encoding="utf-8")
    keep = Keep(identity, max_stale_s=60.0)
    assert (await start(sandbox, keep)).startswith("adopted running container")
    # The same container, first kept long ago.
    (container,) = keep.marks
    keep.marks[container] -= 3600.0
    (workspace / ".mcp.json").write_text("{}\n", encoding="utf-8")
    keep.reports.clear()
    assert await start(sandbox, keep) == "recreated container (configuration changed)"
    assert "kept stale for more than 60s" in keep.reports[0][1]
    assert not await alive(sandbox, identity)
