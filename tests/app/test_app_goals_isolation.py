"""The verifier's isolation, token metering and outage detection of the goal wiring."""

import asyncio
import hashlib
from dataclasses import replace
from pathlib import Path

import pytest
from app_fixtures import make_config, make_workspace

from atrox.app.goalctl import IsolatedVerifier, SessionRunner, _meter
from atrox.app.session import Wiring
from atrox.app.testing import FAKE_IMAGE_ID, FakeDocker, fake_wiring
from atrox.core import FakeClock, GoalId, ProviderUnavailable, SessionId
from atrox.events import EventBus, ModelResponseComplete, SubagentEnded
from atrox.events.testing import sample_events
from atrox.goals import GoalReport, SessionControls, VerifierResult, VerifyRequest, WorkRequest
from atrox.providers.fake import Fail
from atrox.sandbox import ProcessResult, compose_up
from atrox.sandbox.fake import ProcessCall, ScriptedProcessRunner
from atrox.sandbox.isolated import (
    CLEAN_PATH,
    INFRA_MARK,
    READY_MARK,
    RUN_FROM_MEMORY,
    SCRIPT_NAME,
    argv_environment,
)

GOAL = GoalId("goal_01JDV5Q8K0000000000000000D")
SCRIPT = b"#!/bin/bash\npytest -q\n"
READY = READY_MARK.encode() + b"\n"


def request(tmp_path: Path, *, network: bool = False) -> VerifyRequest:
    return VerifyRequest(
        goal_id=GOAL,
        script=SCRIPT,
        sha256=hashlib.sha256(SCRIPT).hexdigest(),
        timeout_s=300.0,
        network=network,
        scratch=tmp_path / "home" / "goals" / "w" / GOAL / "verify",
    )


async def test_the_verifier_runs_in_a_fresh_clean_container(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    workspace = make_workspace(tmp_path)
    docker = FakeDocker()
    stdin: list[bytes | None] = []

    def handler(call: ProcessCall) -> ProcessResult:
        if call.argv[1:3] == ("run", "--rm"):
            stdin.append(call.stdin)
        return docker(call)

    runner = ScriptedProcessRunner(handler)
    sandbox = config.sandbox.model_copy(update={"workspace": workspace})
    await compose_up(sandbox, runner=runner)  # the agent's container is up
    clock = FakeClock()
    verifier = IsolatedVerifier(config, workspace, clock, wiring=Wiring(runner=runner))
    run = await verifier.verify(request(tmp_path))
    assert run.result.passed

    commands = docker.commands
    stop = next(i for i, argv in enumerate(commands) if "compose" in argv and "stop" in argv)
    start = next(i for i, argv in enumerate(commands) if argv[1:3] == ("run", "--rm"))
    remove = next(i for i, argv in enumerate(commands) if argv[1:3] == ("rm", "-f"))
    assert stop < start < remove  # every agent process stopped first, the container removed
    argv = commands[start]
    name = argv[argv.index("--name") + 1]
    assert name.startswith("atrox-verify-")
    assert commands[remove][-1] == name
    assert argv[argv.index("--network") + 1] == "none"
    assert "--read-only" in argv
    assert not any(".local" in part for part in argv)  # no package volume of the agent
    mounts = [argv[i + 1] for i, part in enumerate(argv) if part == "--mount"]
    assert mounts == [f"type=bind,source={workspace},target=/workspace"]  # nothing else
    tmpfs = [argv[i + 1] for i, part in enumerate(argv) if part == "--tmpfs"]
    assert [t.split(":")[0] for t in tmpfs] == ["/tmp", "/home/atrox"]  # no script file
    assert argv[argv.index("--entrypoint") + 1] == "/usr/bin/env"
    # The image by its ID, then env -i: nothing inherited.
    assert argv[argv.index(FAKE_IMAGE_ID) + 1] == "-i"
    assert sandbox.image not in argv
    assert argv[argv.index("--label") + 1].startswith("atrox.verifier=")
    # bash runs the script from memory: no file the script's uid could rewrite.
    assert argv[-4:] == ("/bin/bash", "-c", RUN_FROM_MEMORY, SCRIPT_NAME)
    env = argv_environment(argv)
    assert env["PATH"] == CLEAN_PATH
    assert env["PYTHONNOUSERSITE"] == "1"
    assert env["ATROX_GOAL_ID"] == GOAL
    # The approved script goes in through stdin: no host file is written or mounted.
    assert stdin == [SCRIPT]
    assert not request(tmp_path).scratch.exists()


async def test_the_verifier_network_is_a_goal_option(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    workspace = make_workspace(tmp_path)
    docker = FakeDocker()
    runner = ScriptedProcessRunner(docker)
    verifier = IsolatedVerifier(config, workspace, FakeClock(), wiring=Wiring(runner=runner))
    await verifier.verify(request(tmp_path, network=True))
    argv = next(a for a in docker.commands if a[1:3] == ("run", "--rm"))
    assert argv[argv.index("--network") + 1] == "bridge"


async def verify_with(tmp_path: Path, answer: ProcessResult) -> VerifierResult:
    """Run the isolated verifier with ``docker run`` answering ``answer``."""
    config = make_config(tmp_path)
    workspace = make_workspace(tmp_path)
    docker = FakeDocker()

    def handler(call: ProcessCall) -> ProcessResult:
        if call.argv[1:3] == ("run", "--rm"):
            return answer
        return docker(call)

    runner = ScriptedProcessRunner(handler)
    verifier = IsolatedVerifier(config, workspace, FakeClock(), wiring=Wiring(runner=runner))
    return (await verifier.verify(request(tmp_path))).result


async def test_a_verifier_timeout_is_a_verdict(tmp_path: Path) -> None:
    result = await verify_with(tmp_path, ProcessResult(exit_code=124, stderr=READY))
    assert result.timed_out
    assert not result.passed
    assert not result.infrastructure_error


@pytest.mark.parametrize("code", [1, 125, 126, 127])
async def test_a_script_that_exits_non_zero_is_a_failed_verification(
    tmp_path: Path, code: int
) -> None:
    # Once the wrapper marked the start, any exit status is the script's own.
    result = await verify_with(
        tmp_path, ProcessResult(exit_code=code, stdout=b"1 failed\n", stderr=READY + b"boom\n")
    )
    assert not result.passed
    assert not result.infrastructure_error
    assert result.exit_code == code
    assert "1 failed" in result.output
    assert "boom" in result.output
    assert READY_MARK not in result.output


@pytest.mark.parametrize(
    ("answer", "detail"),
    [
        # Docker could not start the container (the daemon, the image).
        (ProcessResult(exit_code=125, stderr=b"docker: Error response from daemon\n"), "daemon"),
        # A mount that does not work (issue #92: deep host paths on Docker Desktop).
        (
            ProcessResult(
                exit_code=126, stderr=b"/bin/sh: 1: cannot open /workspace: Input/output error\n"
            ),
            "Input/output error",
        ),
        # The wrapper found the workspace unreadable or could not stage the script.
        (
            ProcessResult(
                exit_code=125,
                stderr=INFRA_MARK.encode() + b"the workspace cannot be read: Input/output error\n",
            ),
            "the workspace cannot be read",
        ),
        # `docker run` hung past the script's own limit.
        (ProcessResult(exit_code=-1, timed_out=True, stderr=READY), "Docker did not respond"),
        # Nothing ran, not even the wrapper.
        (ProcessResult(exit_code=0), "no output"),
    ],
)
async def test_what_keeps_the_script_from_running_is_an_infrastructure_error(
    tmp_path: Path, answer: ProcessResult, detail: str
) -> None:
    result = await verify_with(tmp_path, answer)
    assert result.infrastructure_error  # an outage, not a verdict
    assert not result.passed
    assert not result.timed_out
    assert detail in (result.error or "")


async def test_the_meter_charges_every_response_and_the_explore_helper() -> None:
    bus = EventBus(SessionId("ses_01JDV5Q8K0000000000000000A"), FakeClock())
    controls = SessionControls()
    meter = asyncio.ensure_future(_meter(bus.subscribe(name="goal usage"), controls))
    samples = sample_events()
    response = next(e for e in samples if isinstance(e, ModelResponseComplete))
    helper = next(e for e in samples if isinstance(e, SubagentEnded))
    bus.publish(response)
    bus.publish(response.model_copy(update={"purpose": "handoff"}))
    bus.publish(helper)
    bus.close()
    await meter
    usage = response.usage
    assert usage is not None
    per_response = (usage.input_tokens or 0) + (usage.output_tokens or 0)
    assert controls.charged == 2 * per_response + helper.input_tokens + helper.output_tokens


async def test_a_model_server_that_is_away_is_an_outage(tmp_path: Path) -> None:
    config = make_config(tmp_path, engine={"max_steps": 3})
    workspace = make_workspace(tmp_path)
    fakes = fake_wiring((Fail(ProviderUnavailable("connection refused")),))
    runner = SessionRunner(config, workspace, wiring=fakes.wiring, extensions=())
    outcome = await runner.run(
        WorkRequest(
            goal_id=GOAL,
            number=1,
            prompt="work",
            step_cap=3,
            token_cap=1000,
            time_cap_s=60.0,
            report=GoalReport(),
        ),
        SessionControls(),
    )
    assert outcome.infrastructure
    assert outcome.ended == "provider_unavailable"


async def test_leftover_verifier_containers_of_the_workspace_are_removed(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    workspace = make_workspace(tmp_path)
    docker = FakeDocker()

    def handler(call: ProcessCall) -> ProcessResult:
        if call.argv[1:3] == ("ps", "-aq"):
            return ProcessResult(exit_code=0, stdout=b"deadbeef01\n")
        return docker(call)

    runner = ScriptedProcessRunner(handler)
    verifier = IsolatedVerifier(config, workspace, FakeClock(), wiring=Wiring(runner=runner))
    await verifier.verify(request(tmp_path))
    argvs = [call.argv for call in runner.calls]
    listing = next(a for a in argvs if a[1:3] == ("ps", "-aq"))
    assert listing[-1].startswith("label=atrox.verifier=")  # this workspace's only
    assert listing[-1] != "label=atrox.verifier=unknown"
    first_run = next(i for i, a in enumerate(argvs) if a[1:3] == ("run", "--rm"))
    assert ("docker", "rm", "-f", "deadbeef01") in argvs[:first_run]


async def test_a_networked_verifier_goes_through_the_egress_proxy(tmp_path: Path) -> None:
    config = make_config(tmp_path, sandbox={"network": "allowlist"})
    workspace = make_workspace(tmp_path)
    docker = FakeDocker()
    runner = ScriptedProcessRunner(docker)
    sandbox = config.sandbox.model_copy(update={"workspace": workspace})
    await compose_up(sandbox, runner=runner)
    verifier = IsolatedVerifier(config, workspace, FakeClock(), wiring=Wiring(runner=runner))
    await verifier.verify(request(tmp_path, network=True))
    argv = next(a for a in docker.commands if a[1:3] == ("run", "--rm"))
    assert argv[argv.index("--network") + 1].endswith("_isolated")
    env = argv_environment(argv)
    assert env["HTTPS_PROXY"] == "http://egress-proxy:3128"
    # Only the agent's container was stopped: the proxy stays up for the verifier.
    stop = next(a for a in docker.commands if "compose" in a and "stop" in a)
    assert stop[-1] == "sandbox"


async def test_a_script_with_a_nul_byte_is_refused_before_docker_runs(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    workspace = make_workspace(tmp_path)
    docker = FakeDocker()
    runner = ScriptedProcessRunner(docker)
    verifier = IsolatedVerifier(config, workspace, FakeClock(), wiring=Wiring(runner=runner))
    script = SCRIPT + bytes(1)
    result = (
        await verifier.verify(
            VerifyRequest(
                goal_id=GOAL,
                script=script,
                sha256=hashlib.sha256(script).hexdigest(),
                timeout_s=300.0,
                network=False,
                scratch=tmp_path / "scratch",
            )
        )
    ).result
    assert result.infrastructure_error
    assert "NUL" in (result.error or "")
    assert not any(a[1:3] == ("run", "--rm") for a in docker.commands)


def test_a_rebuilt_sandbox_tells_the_session_its_waited_job_was_lost() -> None:
    from atrox.app.goalctl import _with_sandbox_notes  # noqa: PLC0415 - private helper
    from atrox.goals import OwnedJob  # noqa: PLC0415
    from atrox.sandbox import JobId  # noqa: PLC0415

    report = GoalReport()
    report.sandbox.append(("rebuilt", "the sandbox container was recreated because x"))
    job = OwnedJob(JobId("job-01JDV5Q8K0000000000000000A"), "make", "t", group=7, group_started=9)
    request = WorkRequest(
        goal_id=GOAL,
        number=2,
        prompt="Goal: g\n",
        step_cap=1,
        token_cap=1,
        time_cap_s=1.0,
        report=report,
        waited=job,
    )
    prompt = _with_sandbox_notes(request.prompt, request)
    assert prompt.startswith("Goal: g\n")
    assert "the sandbox container was recreated because x" in prompt
    assert f"{job.job_id}, which the goal waited for, was killed" in prompt
    assert "sandbox configuration changed" in prompt
    assert _with_sandbox_notes("Goal: g\n", replace(request, report=GoalReport())) == "Goal: g\n"
