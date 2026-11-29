"""End-to-end: the reasoning budget against a real model server (#79).

Skipped unless enabled with ``--run-llm`` or ``ATROX_RUN_LLM=1``; settings as in
``test_engine_llm.py``. The budget is set far below what the model needs, so the
first response is stopped while it reasons and the same request is sent again with
thinking off, which a Qwen3 model on LM Studio answers without reasoning.
"""

import httpx
import pytest
from engine_fixtures import assert_valid_history, fixed_ids
from test_engine_llm import BASE_URL, EmulatedShell, _model_id

from atrox.context import MemoryOutputSink, OutputPipeline
from atrox.core import (
    ContextConfig,
    EngineConfig,
    ProviderConfig,
    SessionId,
    SystemClock,
    TimeoutsConfig,
)
from atrox.engine import Agent, AgentDeps, LoopState, SessionHeader, build_prefix
from atrox.events import EventBus, ModelResponseComplete, WarningEvent
from atrox.providers import ChatCompletionsProvider, select_profile
from atrox.tools import ToolContext, default_registry
from llm_artefacts import LlmArtefacts

pytestmark = pytest.mark.llm


async def test_reasoning_over_budget_is_retried_with_thinking_off(
    llm_artefacts: LlmArtefacts,
) -> None:
    model = await _model_id()
    clock = SystemClock()
    profile = select_profile(None, model)
    provider = ChatCompletionsProvider(
        httpx.AsyncClient(),
        ProviderConfig(
            base_url=BASE_URL,
            model=model,
            max_retries=1,
            timeouts=TimeoutsConfig(connect_s=10, read_s=300, total_s=600),
        ),
        profile,
        clock,
    )
    shell = EmulatedShell()
    registry = default_registry()
    session_id = SessionId("ses_llm_reasoning")
    bus = EventBus(session_id, clock)
    llm_artefacts.trace(bus)
    events = bus.subscribe(name="test", maxsize=100_000)
    context = ContextConfig(window_tokens=32_768, output_reserve=4_000)
    agent = Agent(
        AgentDeps(
            provider=provider,
            registry=registry,
            tool_context=ToolContext(backend=shell.sandbox.backend, clock=clock),
            pipeline=OutputPipeline(context, MemoryOutputSink("/workspace/.agent/logs/out")),
            bus=bus,
            clock=clock,
            ids=fixed_ids(),
            config=EngineConfig(
                max_steps=6,
                max_turn_seconds=600,
                max_output_tokens=4_000,
                thinking="low",
                reasoning_budget_tokens=48,
            ),
            context=context,
            profile=profile,
        ),
        SessionHeader(
            session_id=session_id,
            created_at="2026-11-28T12:00:00Z",
            model=model,
            prefix=build_prefix(registry.specs()),
            workspace="/workspace",
        ),
    )
    try:
        async with llm_artefacts.deadline("the turn"):
            result = await agent.run_turn(
                "Which is the smallest positive whole number that leaves the remainder 1 "
                "when divided by 2, 3, 4, 5 or 6, and is divisible by 7? Work it out, then "
                "reply with the number only. Do not use any tools."
            )
    finally:
        agent.close()
        await provider.close()
        await llm_artefacts.aclose()

    assert (result.reason, result.state) == ("completed", LoopState.DONE), result.detail
    seen = [envelope.event for envelope in events.drain()]
    warnings = [
        e for e in seen if isinstance(e, WarningEvent) and e.code == "engine.reasoning_budget"
    ]
    assert warnings, "the model did not reason past 48 tokens"
    assert (warnings[0].details or {})["retry_effort"] == "off"
    responses = [e for e in seen if isinstance(e, ModelResponseComplete)]
    assert responses[0].finish_reason == "reasoning_budget"
    # The retry ran with thinking off, and the server honoured it.
    retry = responses[1]
    assert retry.finish_reason == "stop"
    assert not retry.usage.reasoning_tokens
    assert "301" in result.text
    # The stopped response left nothing behind: one user message, one answer.
    assert [m.role for m in agent.history] == ["user", "assistant"]
    assert_valid_history(agent.history)
