"""End-to-end: the agent loop against a real model server, working in a fake sandbox.

Skipped unless enabled with ``--run-llm`` or ``ATROX_RUN_LLM=1``; settings as in
``tests/providers/test_llm_integration.py`` (``ATROX_TEST_BASE_URL``,
``ATROX_TEST_MODEL``). One request at a time: a local server usually has one slot.

The sandbox is ``FakeSandbox``: the file tools work for real on its in-memory
workspace, and ``bash`` is a small emulation (``cat``, ``ls``; anything else is told
that it is not available), which is all a model needs to check a file it wrote.
"""

import asyncio
import os
import re
import shlex
from collections.abc import AsyncIterator
from dataclasses import dataclass

import httpx
import pytest
from engine_fixtures import assert_valid_history, fixed_ids, wait_until

from atrox.context import MemoryOutputSink, OutputPipeline
from atrox.core import (
    AssistantMessage,
    ContextConfig,
    EngineConfig,
    ProviderConfig,
    SessionId,
    SystemClock,
    TimeoutsConfig,
    ToolMessage,
)
from atrox.engine import Agent, AgentDeps, LoopState, SessionHeader, build_prefix
from atrox.events import Envelope, EventBus, ModelResponseComplete, Subscription, ToolCallCompleted
from atrox.providers import ChatCompletionsProvider, select_profile
from atrox.sandbox.backend import ExecResult
from atrox.sandbox.fake import FakeCall, fake_result
from atrox.tools import ToolContext, default_registry
from atrox.tools.testing import FakeSandbox
from llm_artefacts import LlmArtefacts

pytestmark = pytest.mark.llm

BASE_URL = os.environ.get("ATROX_TEST_BASE_URL", "http://localhost:1234/v1")
_CAT = re.compile(r"^\s*cat\s+(?P<path>[^\s|;&<>]+)\s*$")
_LS = re.compile(r"^\s*ls(\s+-[A-Za-z]+)*(\s+(\.|/workspace/?))?\s*$")


async def _model_id() -> str:
    configured = os.environ.get("ATROX_TEST_MODEL")
    if configured:
        return configured
    async with httpx.AsyncClient(timeout=10) as client:
        listing = (await client.get(BASE_URL.rstrip("/") + "/models")).json()
    ids = [str(entry["id"]) for entry in listing["data"]]
    chat = [model for model in ids if "embed" not in model.lower()]
    return (chat or ids)[0]


class EmulatedShell:
    """Answers the handful of shell commands a model uses to check a file."""

    def __init__(self) -> None:
        self.sandbox = FakeSandbox(shell=self.run)
        self.commands: list[str] = []

    def run(self, call: FakeCall) -> ExecResult:
        command = str(call.cmd)
        self.commands.append(command)
        files = self.sandbox.backend.files
        names = sorted(path.removeprefix("/workspace/") for path in files)
        cat = _CAT.match(command)
        if cat is not None:
            path = shlex.split(cat.group("path"))[0]
            key = FakeSandbox.absolute(path)
            if key in files:
                return fake_result(stdout=files[key].decode("utf-8", errors="replace"))
            return fake_result(stderr=f"cat: {path}: No such file or directory\n", exit_code=1)
        if _LS.match(command):
            return fake_result(stdout="".join(f"{name}\n" for name in names))
        return fake_result(
            stderr=(
                "sh: this test sandbox only has `cat <file>` and `ls`. "
                f"Use the read tool to look at files. Files in /workspace: {', '.join(names)}\n"
            ),
            exit_code=127,
        )


@dataclass
class Live:
    agent: Agent
    shell: EmulatedShell
    events: Subscription

    def seen(self) -> list[Envelope]:
        return self.events.drain()


@pytest.fixture
async def live(llm_artefacts: LlmArtefacts) -> AsyncIterator[Live]:
    model = await _model_id()
    clock = SystemClock()
    provider = ChatCompletionsProvider(
        httpx.AsyncClient(),
        ProviderConfig(
            base_url=BASE_URL,
            model=model,
            max_retries=1,
            timeouts=TimeoutsConfig(connect_s=10, read_s=300, total_s=600),
        ),
        select_profile(None, model),
        clock,
    )
    shell = EmulatedShell()
    registry = default_registry()
    session_id = SessionId("ses_llm_e2e")
    bus = EventBus(session_id, clock)
    llm_artefacts.trace(bus)  # printed with the failure, if the test fails
    events = bus.subscribe(name="test", maxsize=100_000)
    context = ContextConfig(window_tokens=32_768, output_reserve=4_000)
    deps = AgentDeps(
        provider=provider,
        registry=registry,
        tool_context=ToolContext(backend=shell.sandbox.backend, clock=clock),
        pipeline=OutputPipeline(context, MemoryOutputSink("/workspace/.agent/logs/out")),
        bus=bus,
        clock=clock,
        ids=fixed_ids(),
        config=EngineConfig(max_steps=12, max_turn_seconds=900, max_output_tokens=4_000),
        context=context,
    )
    header = SessionHeader(
        session_id=session_id,
        created_at="2026-11-28T12:00:00Z",
        model=model,
        prefix=build_prefix(registry.specs()),
        workspace="/workspace",
    )
    agent = Agent(deps, header)
    yield Live(agent=agent, shell=shell, events=events)
    agent.close()
    await provider.close()
    await llm_artefacts.aclose()


async def test_the_model_creates_a_file_and_finishes(
    live: Live, llm_artefacts: LlmArtefacts
) -> None:
    async with llm_artefacts.deadline("the turn"):
        result = await live.agent.run_turn(
            "Create a file named hello.txt in the workspace whose only content is the line "
            "`Hello from ATROX`. Then tell me in one sentence what you did."
        )

    files = live.shell.sandbox.backend.files
    assert "/workspace/hello.txt" in files, f"turn ended with {result.reason}: {result.detail}"
    assert files["/workspace/hello.txt"].decode().strip() == "Hello from ATROX"
    assert (result.reason, result.state) == ("completed", LoopState.DONE)
    assert result.text.strip()
    assert 2 <= result.steps <= 10
    assert_valid_history(live.agent.history)

    envelopes = live.seen()
    assert [env.seq for env in envelopes] == list(range(1, len(envelopes) + 1))
    assert envelopes[0].type == "session.started"
    assert envelopes[-1].type == "turn.ended"
    completed = [e.event for e in envelopes if isinstance(e.event, ToolCallCompleted)]
    assert any(tool.name == "write" and not tool.is_error for tool in completed)
    responses = [e.event for e in envelopes if isinstance(e.event, ModelResponseComplete)]
    assert len(responses) == result.steps
    assert all(response.usage.input_tokens for response in responses)
    assert result.input_tokens == sum(r.usage.input_tokens or 0 for r in responses)
    # Every tool call the model made was answered.
    asked = sum(len(m.tool_calls) for m in live.agent.history if m.role == "assistant")
    assert asked == sum(isinstance(m, ToolMessage) for m in live.agent.history)


async def test_after_an_interrupt_the_model_answers_the_new_message(
    live: Live, llm_artefacts: LlmArtefacts
) -> None:
    """Issue #128: the cancelled request is not done when the user asks something else."""
    files = live.shell.sandbox.backend.files
    files["/workspace/notes.txt"] = b"alpha\n"
    seen: list[Envelope] = []

    def thinking() -> bool:
        seen.extend(live.seen())
        return any(env.type in ("model.reasoning_delta", "model.text_delta") for env in seen)

    task = asyncio.create_task(
        live.agent.run_turn(
            "Write a detailed 1500-word essay about the history of the Rust language into "
            "essay.md, then summarise it."
        )
    )
    await wait_until(thinking, timeout_s=120)
    await asyncio.sleep(3)
    assert live.agent.interrupt("Esc")
    assert (await task).reason == "interrupted"
    before = len(live.agent.history)

    async with llm_artefacts.deadline("the turn"):
        result = await live.agent.run_turn("What does notes.txt contain? Answer in one line.")

    assert result.completed, f"turn ended with {result.reason}: {result.detail}"
    assert "alpha" in result.text.lower()
    assert "/workspace/essay.md" not in files
    called = [
        call.name
        for message in live.agent.history[before:]
        if isinstance(message, AssistantMessage)
        for call in message.tool_calls
    ]
    assert not {"write", "edit"} & set(called), called
    assert_valid_history(live.agent.history)
