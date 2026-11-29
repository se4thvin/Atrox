"""The verifier's isolation, token metering and outage detection of the goal wiring."""

import asyncio
import hashlib
from pathlib import Path

from app_fixtures import make_config, make_workspace

from atrox.app.goalctl import IsolatedVerifier, SessionRunner, _meter
from atrox.app.session import Wiring
from atrox.app.testing import FAKE_IMAGE_ID, FakeDocker, fake_wiring
from atrox.core import FakeClock, GoalId, ProviderUnavailable, SessionId
from atrox.events import EventBus, ModelResponseComplete, SubagentEnded
from atrox.events.testing import sample_events
from atrox.goals import GoalReport, SessionControls, VerifyRequest, WorkRequest
from atrox.providers.fake import Fail
from atrox.sandbox import ProcessResult, compose_up
from atrox.sandbox.fake import ProcessCall, ScriptedProcessRunner
from atrox.sandbox.isolated import CLEAN_PATH, SCRIPT_TARGET, argv_environment

GOAL = GoalId("goal_01JDV5Q8K0000000000000000D")
SCRIPT = b"#!/bin/bash\npytest -q\n"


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
    runner = ScriptedProcessRunner(docker)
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
    assert any(m.endswith(f"target={SCRIPT_TARGET},readonly") for m in mounts)
    assert any(m.endswith("target=/workspace") for m in mounts)
    assert argv[argv.index("--entrypoint") + 1] == "/usr/bin/env"
    # The image by its ID, then env -i: nothing inherited.
    assert argv[argv.index(FAKE_IMAGE_ID) + 1] == "-i"
    assert sandbox.image not in argv
    assert argv[argv.index("--label") + 1].startswith("atrox.verifier=")
    assert argv[-2:] == ("/bin/bash", SCRIPT_TARGET)
    env = argv_environment(argv)
    assert env["PATH"] == CLEAN_PATH
    assert env["PYTHONNOUSERSITE"] == "1"
    assert env["ATROX_GOAL_ID"] == GOAL
    # The approved script is what was mounted.
    script = Path(next(m for m in mounts if SCRIPT_TARGET in m).split("source=")[1].split(",")[0])
    assert script.read_bytes() == SCRIPT  # noqa: ASYNC240 - a test


async def test_the_verifier_network_is_a_goal_option(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    workspace = make_workspace(tmp_path)
    docker = FakeDocker()
    runner = ScriptedProcessRunner(docker)
    verifier = IsolatedVerifier(config, workspace, FakeClock(), wiring=Wiring(runner=runner))
    await verifier.verify(request(tmp_path, network=True))
    argv = next(a for a in docker.commands if a[1:3] == ("run", "--rm"))
    assert argv[argv.index("--network") + 1] == "bridge"


async def test_a_verifier_timeout_and_a_docker_failure(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    workspace = make_workspace(tmp_path)
    docker = FakeDocker()
    answers = iter([124, 125])

    def handler(call: ProcessCall) -> ProcessResult:
        if call.argv[1:3] == ("run", "--rm"):
            return ProcessResult(exit_code=next(answers), stderr=b"no such image\n")
        return docker(call)

    runner = ScriptedProcessRunner(handler)
    verifier = IsolatedVerifier(config, workspace, FakeClock(), wiring=Wiring(runner=runner))
    timed_out = await verifier.verify(request(tmp_path))
    assert timed_out.result.timed_out
    assert not timed_out.result.passed
    broken = await verifier.verify(request(tmp_path))
    assert broken.result.infrastructure_error  # an outage, not a verdict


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
