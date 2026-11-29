"""One ATROX turn on a Terminal-Bench task: a real session over a fake container and model."""

import asyncio
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from tbench_fakes import Call, FakeContainer, Out

from atrox.app import Wiring
from atrox.core import ConfigError, SystemClock, Usage
from atrox.evals.tbench import (
    TbenchOutcome,
    TbenchResponder,
    agent_overrides,
    fill_context,
    run_instruction,
    system_prompt_for,
    tbench_config,
)
from atrox.providers.fake import Delay, RawToolCall, ScriptedProvider, response
from atrox.safety import Action, ApprovalChoice, ApprovalOrigin, ApprovalPrompt, Finding

USAGE = Usage(input_tokens=1200, output_tokens=30, cached_input_tokens=800)


def config_for(tmp_path: Path, **sections: Any) -> Any:
    return tbench_config(
        tmp_path / "home", overrides={"provider": {"model": "scripted"}, **sections}, env={}
    )


def bash(command: str) -> RawToolCall:
    return RawToolCall("bash", f'{{"command": "{command}"}}')


def test_the_configuration_suits_an_unattended_disposable_container(tmp_path: Path) -> None:
    config = config_for(tmp_path)
    assert config.paths.home == tmp_path / "home"
    assert config.permissions.mode == "accept-edits"
    assert config.permissions.unattended == "deny"  # not used: TbenchResponder answers
    assert config.permissions.workspace == "trusted"
    assert (config.snapshots.enabled, config.tracing.enabled) == (False, True)
    assert config.memory.session_end_handoff == "harness"
    assert config.provider.base_url == "http://localhost:1234/v1"


def test_settings_of_the_home_config_and_the_environment_are_kept(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    (home / "config.toml").write_text(
        '[permissions]\nmode = "default"\n[snapshots]\nenabled = true\n'
    )
    config = tbench_config(home, env={"ATROX_PROVIDER__MODEL": "from-env"})
    assert (config.permissions.mode, config.snapshots.enabled) == ("default", True)
    assert config.provider.model == "from-env"
    with pytest.raises(ConfigError):
        tbench_config(home, overrides={"engine": {"max_steps": -1}}, env={})


def test_the_system_prompt_names_the_task_workdir() -> None:
    prompt = system_prompt_for("/app")
    assert "The project is at /app." in prompt
    assert "/workspace" not in prompt


def test_agent_kwargs_become_overrides() -> None:
    merged = agent_overrides(
        {"provider": {"model": "old", "max_retries": 1}, "engine": {"max_steps": 9}},
        model="qwen",
        provider_url="http://h:1/v1",
        provider_kind="anthropic",
        api_key_env="KEY",
    )
    assert merged == {
        "provider": {
            "model": "qwen",
            "max_retries": 1,
            "base_url": "http://h:1/v1",
            "kind": "anthropic",
            "api_key_env": "KEY",
        },
        "engine": {"max_steps": 9},
    }
    assert agent_overrides(None) == {}


async def test_a_turn_runs_in_the_task_container_and_reports_its_usage(tmp_path: Path) -> None:
    def answer(call: Call) -> Out | None:
        return Out(stdout="hello from /app\n") if "echo hello" in call.command else None

    container = FakeContainer(handler=answer)
    provider = ScriptedProvider(
        [
            response(tool_calls=[bash("echo hello")], usage=USAGE),
            response("Done: printed the greeting.", usage=USAGE),
        ]
    )
    seen: list[TbenchOutcome] = []
    outcome = await run_instruction(
        "Print a greeting.",
        container,
        config=config_for(tmp_path),
        workspace=tmp_path / "trial" / "workspace",
        env={},
        wiring=Wiring(provider=provider),
        on_outcome=seen.append,
    )
    assert seen == [outcome]
    assert (outcome.end_reason, outcome.steps, outcome.workdir) == ("completed", 2, "/app")
    assert outcome.model == "scripted"
    assert outcome.session_id is not None
    assert (outcome.tokens("input_tokens"), outcome.tokens("cached_input_tokens")) == (2400, 1600)
    assert outcome.tokens("output_tokens") == 60
    assert outcome.metrics["tool_calls"] == 1
    command = next(call for call in container.calls if "echo hello" in call.command)
    assert command.command.startswith("timeout -k 5 ")
    assert command.cwd == "/app"
    system = provider.calls[0].messages[0]
    assert "The project is at /app." in str(system)
    assert (tmp_path / "home" / "traces" / f"{outcome.session_id}.jsonl").is_file()


async def test_spilled_output_reaches_the_container_when_asked_for_and_leaves(
    tmp_path: Path,
) -> None:
    long = "".join(f"line {n} of a long output\n" for n in range(3000))

    def answer(call: Call) -> Out | None:
        return Out(stdout=long) if "seq" in call.command else None

    container = FakeContainer(handler=answer)
    provider = ScriptedProvider(
        [
            response(tool_calls=[bash("seq 3000")]),
            response(tool_calls=[bash("true")]),
            response(tool_calls=[bash("tail -n 5 .agent/logs/out/*.log")]),
            response("Done."),
        ]
    )
    outcome = await run_instruction(
        "Count.",
        container,
        config=config_for(tmp_path),
        workspace=tmp_path / "workspace",
        env={},
        wiring=Wiring(provider=provider),
    )
    assert outcome.end_reason == "completed"
    first_upload = next(i for i, call in enumerate(container.calls) if "tail -n 5" in call.command)
    assert not any("mkdir -p /app/.agent" in c.command for c in container.calls[: first_upload - 1])
    spilled = [path for path in container.uploads if path.startswith("/app/.agent/logs/out/")]
    assert spilled  # the directory was named: every output so far
    assert not set(spilled) & container.files.keys()  # removed before the verifier runs
    assert any("rmdir /app/.agent/logs/out" in call.command for call in container.calls)


async def test_a_container_that_cannot_be_probed_is_an_error_outcome(tmp_path: Path) -> None:
    outcome = await run_instruction(
        "Anything.",
        FakeContainer(fail_with=RuntimeError("gone")),
        config=config_for(tmp_path),
        workspace=tmp_path / "workspace",
        env={},
        wiring=Wiring(provider=ScriptedProvider([])),
    )
    assert outcome.end_reason == "error"
    assert outcome.error is not None
    assert "gone" in outcome.error
    assert (outcome.session_id, outcome.steps) == (None, 0)


async def test_a_cancelled_turn_still_reports_what_it_did(tmp_path: Path) -> None:
    # The provider really sleeps (a Delay without a clock would fail the turn at once).
    provider = ScriptedProvider([(Delay(3600.0),)], clock=SystemClock())
    seen: list[TbenchOutcome] = []
    task = asyncio.ensure_future(
        run_instruction(
            "Wait.",
            FakeContainer(),
            config=config_for(tmp_path),
            workspace=tmp_path / "workspace",
            env={},
            wiring=Wiring(provider=provider),
            on_outcome=seen.append,
        )
    )
    while not provider.calls:  # noqa: ASYNC110 - the fake provider has no event to wait on
        await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert [outcome.end_reason for outcome in seen] == ["cancelled"]
    assert seen[0].session_id is not None


class GatedContainer(FakeContainer):
    """Holds the spill clean-up (``rmdir``) until ``gate`` is set."""

    def __init__(self, **fields: Any) -> None:
        super().__init__(**fields)
        self.gate = asyncio.Event()
        self.waiting = asyncio.Event()

    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
    ) -> Out:
        if "rmdir" in command:
            self.waiting.set()
            await self.gate.wait()
        return await super().exec(command, cwd, env, timeout_sec)


async def test_a_cancellation_during_the_clean_up_still_reports_the_outcome(
    tmp_path: Path,
) -> None:
    long = "".join(f"line {n}\n" for n in range(5000))

    def answer(call: Call) -> Out | None:
        return Out(stdout=long) if "seq" in call.command else None

    container = GatedContainer(handler=answer)
    provider = ScriptedProvider(
        [
            response(tool_calls=[bash("seq 5000")]),
            response(tool_calls=[bash("tail .agent/logs/out/*.log")]),
            response("Done."),
        ]
    )
    seen: list[TbenchOutcome] = []
    task = asyncio.ensure_future(
        run_instruction(
            "Count.",
            container,
            config=config_for(tmp_path),
            workspace=tmp_path / "workspace",
            env={},
            wiring=Wiring(provider=provider),
            on_outcome=seen.append,
        )
    )
    await container.waiting.wait()
    task.cancel()
    await asyncio.sleep(0)
    container.gate.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert [outcome.end_reason for outcome in seen] == ["completed"]
    assert not any(path.startswith("/app/.agent") for path in container.files)


def test_the_outcome_fills_harbors_context() -> None:
    context = SimpleNamespace()
    outcome = TbenchOutcome(
        end_reason="completed",
        steps=3,
        session_id="s1",
        metrics={"input_tokens": 10, "cached_input_tokens": 4, "output_tokens": 2, "tool_calls": 1},
    )
    fill_context(context, outcome)
    assert (context.n_input_tokens, context.n_cache_tokens, context.n_output_tokens) == (10, 4, 2)
    assert context.metadata["end_reason"] == "completed"
    assert context.metadata["tool_calls"] == 1
    assert "masks" not in context.metadata


@pytest.mark.skipif(
    importlib.util.find_spec("harbor") is None, reason="needs the tbench extra (Harbor)"
)
def test_the_harbor_agent_takes_its_kwargs(tmp_path: Path) -> None:
    from atrox.evals.tbench.agent import AtroxAgent  # noqa: PLC0415

    agent = AtroxAgent(
        tmp_path / "agent", "qwen", atrox_home=str(tmp_path / "home"), provider_url="http://x/v1"
    )
    assert (AtroxAgent.name(), agent.version()) == ("atrox", agent.version())
    assert agent.model_name == "qwen"


def prompt(rule_id: str, *, findings: tuple[Finding, ...] = ()) -> ApprovalPrompt:
    return ApprovalPrompt(
        approval_id="a1",
        action=Action(tool="bash", arguments={"command": "x"}),
        rule_id=rule_id,
        reason="because",
        findings=findings,
    )


@pytest.mark.parametrize(
    "rule",
    ["builtin.git-remote-write", "builtin.http-write", "builtin.outward-tool",
     "builtin.network-domain", "builtin.secret-use", "builtin.unparseable-shell"],
)  # fmt: skip
async def test_the_responder_denies_every_always_ask_action(rule: str) -> None:
    answer = await TbenchResponder().respond(prompt(rule))
    assert (answer.choice, answer.origin, answer.approver) == (
        ApprovalChoice.DENY,
        ApprovalOrigin.UNATTENDED,
        "tbench",
    )
    assert answer.feedback is not None
    assert rule in answer.feedback
    assert "benchmark runs never approve" in answer.feedback


async def test_the_responder_allows_other_questions_once() -> None:
    answer = await TbenchResponder().respond(prompt("ask.user-rule"))
    assert answer.choice is ApprovalChoice.ALLOW_ONCE
    flagged = Finding(rule_id="builtin.http-write", detail="curl -X POST")
    assert (await TbenchResponder().respond(prompt("x", findings=(flagged,)))).choice is (
        ApprovalChoice.DENY
    )


async def test_in_a_run_outward_actions_are_denied_and_container_work_runs(
    tmp_path: Path,
) -> None:
    container = FakeContainer()
    provider = ScriptedProvider(
        [
            response(tool_calls=[bash("pip install -q requests")]),
            response(tool_calls=[bash("git push origin main")]),
            response("Done."),
        ]
    )
    outcome = await run_instruction(
        "Install and publish.",
        container,
        config=config_for(tmp_path),
        workspace=tmp_path / "workspace",
        env={},
        wiring=Wiring(provider=provider),
    )
    assert outcome.end_reason == "completed"
    commands = container.commands()
    assert any("pip install -q requests" in command for command in commands)
    assert not any("git push" in command for command in commands)
    assert outcome.metrics["tool_denials"] == 1
    denial = str(provider.calls[2].messages[-1])
    assert "benchmark runs never approve" in denial


async def test_a_second_cancellation_during_the_clean_up_keeps_the_outcome(
    tmp_path: Path,
) -> None:
    long = "".join(f"line {n}" + chr(10) for n in range(5000))

    def answer(call: Call) -> Out | None:
        return Out(stdout=long) if "seq" in call.command else None

    container = GatedContainer(handler=answer)
    provider = ScriptedProvider(
        [
            response(tool_calls=[bash("seq 5000")]),
            response(tool_calls=[bash("tail .agent/logs/out/*.log")]),
            response("Done."),
        ]
    )
    seen: list[TbenchOutcome] = []
    task = asyncio.ensure_future(
        run_instruction(
            "Count.",
            container,
            config=config_for(tmp_path),
            workspace=tmp_path / "workspace",
            env={},
            wiring=Wiring(provider=provider),
            on_outcome=seen.append,
        )
    )
    await container.waiting.wait()
    task.cancel()
    await asyncio.sleep(0)
    task.cancel()
    await asyncio.sleep(0)
    container.gate.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert [outcome.end_reason for outcome in seen] == ["completed"]
