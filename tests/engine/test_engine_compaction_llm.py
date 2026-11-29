"""End-to-end: a real model works on a task that does not fit its context budget.

Skipped unless enabled::

    uv run pytest tests/engine/test_engine_compaction_llm.py --run-llm -s

(or ``ATROX_RUN_LLM=1``). Settings as in ``tests/engine/test_engine_llm.py``:
``ATROX_TEST_BASE_URL`` (default ``http://localhost:1234/v1``) and
``ATROX_TEST_MODEL``. One request at a time; expect a few minutes on a local model.

The task: read ten files one by one, each holding one code word among filler
text, then write the ten words to ``result.txt``. The context window given to
the harness is deliberately small (:data:`WINDOW`, 14K tokens; the server must
have at least that loaded), so the files cannot all be in the history at once:
the session has to go through masking and at least one compaction, and the
words read early survive only in the handoff summary. So the test checks what
compaction is for, that the model can finish the task from the summary and the
last turns.

What it asserts:

* at least one ``context.compaction_completed``, and no failed compaction;
* no request was larger than the window minus the output reserve, by the
  server's own count, and the turn did not end in ``context_overflow``;
* the history is valid, and its first message is the task followed by a handoff;
* ``result.txt`` holds the ten code words in order.

With ``-s`` the test prints one line of figures (requests, masks, compactions,
largest prompt, cache statistics). A server that reports cached tokens
(llama-server; LM Studio does not) should show no unexpected cache break.
"""

import sys
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Final

import httpx
import pytest
from engine_fixtures import assert_valid_history, fixed_ids
from test_engine_llm import BASE_URL, EmulatedShell, _model_id

from atrox.context import (
    ContextManager,
    MemoryOutputSink,
    OutputPipeline,
    split_handoff,
)
from atrox.core import (
    ContextConfig,
    EngineConfig,
    ProviderConfig,
    SessionId,
    SystemClock,
    TimeoutsConfig,
    UserMessage,
)
from atrox.engine import Agent, AgentDeps, ContextHooks, SessionHeader, build_prefix
from atrox.events import (
    CompactionCompleted,
    CompactionFailed,
    ContextMaskApplied,
    EventBus,
    ModelResponseComplete,
    Subscription,
    WarningEvent,
)
from atrox.providers import ChatCompletionsProvider, select_profile
from atrox.tools import ToolContext, default_registry
from llm_artefacts import LlmArtefacts

pytestmark = pytest.mark.llm

WINDOW: Final[int] = 14_000
OUTPUT_RESERVE: Final[int] = 3_000
WORDS: Final[tuple[str, ...]] = (
    "juniper",
    "cobalt",
    "meadow",
    "lantern",
    "quartz",
    "harbor",
    "saffron",
    "tundra",
    "velvet",
    "ember",
)
_FILLER: Final[str] = (
    "This paragraph is filler about the maintenance schedule of the archive and "
    "carries no information that matters for the task at hand."
)


def part(number: int, word: str) -> str:
    """About 1,000 tokens of filler with one line that matters, in the middle."""
    rows = [f"Section {number}.{row}: {_FILLER}" for row in range(1, 21)]
    rows.insert(11, f"The code word of part {number} is: {word}")
    return "\n".join(rows) + "\n"


@dataclass
class Live:
    agent: Agent
    shell: EmulatedShell
    manager: ContextManager
    events: Subscription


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
            timeouts=TimeoutsConfig(connect_s=10, read_s=300, total_s=900),
        ),
        select_profile(None, model),
        clock,
    )
    shell = EmulatedShell()
    for number, word in enumerate(WORDS, start=1):
        shell.sandbox.write(f"data/part{number:02d}.txt", part(number, word))
    registry = default_registry()
    session_id = SessionId("ses_llm_compaction")
    bus = EventBus(session_id, clock)
    llm_artefacts.trace(bus)  # printed with the failure, if the test fails
    events = bus.subscribe(name="test", maxsize=1_000_000)
    context = ContextConfig(
        window_tokens=WINDOW,
        output_reserve=OUTPUT_RESERVE,
        slack_tokens=800,
        summary_max_tokens=700,
    )
    manager = ContextManager(provider, bus, clock, context)
    hooks = ContextHooks(manager)
    deps = AgentDeps(
        provider=provider,
        registry=registry,
        tool_context=ToolContext(backend=shell.sandbox.backend, clock=clock),
        pipeline=OutputPipeline(context, MemoryOutputSink("/workspace/.agent/logs/out")),
        bus=bus,
        clock=clock,
        ids=fixed_ids(),
        config=EngineConfig(max_steps=60, max_turn_seconds=1_800, max_output_tokens=OUTPUT_RESERVE),
        context=context,
        compactor=hooks,
        masker=hooks,
    )
    header = SessionHeader(
        session_id=session_id,
        created_at="2026-11-28T12:00:00Z",
        model=model,
        prefix=build_prefix(registry.specs()),
        workspace="/workspace",
    )
    agent = Agent(deps, header)
    yield Live(agent=agent, shell=shell, manager=manager, events=events)
    agent.close()
    manager.close()
    await provider.close()
    await llm_artefacts.aclose()


async def test_a_task_larger_than_the_context_is_finished_through_compaction(
    live: Live, llm_artefacts: LlmArtefacts
) -> None:
    task = (
        "The directory data/ holds ten files, data/part01.txt to data/part10.txt. Each "
        "contains exactly one line of the form `The code word of part N is: <word>`. "
        "Read the files one at a time, in order, with the read tool (do not use grep or "
        "bash for this), and note each code word as you find it. When you have all ten, "
        "write them to result.txt, one word per line, in the order of the files, and "
        "then tell me you are done."
    )

    async with llm_artefacts.deadline("the turn"):
        result = await live.agent.run_turn(task)
    live.manager.poll()

    events = [envelope.event for envelope in live.events.drain()]
    compactions = [e for e in events if isinstance(e, CompactionCompleted)]
    masks = [e for e in events if isinstance(e, ContextMaskApplied)]
    failures = [e for e in events if isinstance(e, CompactionFailed)]
    responses = [e for e in events if isinstance(e, ModelResponseComplete)]
    warnings = [e.code for e in events if isinstance(e, WarningEvent)]
    prompts = [r.usage.input_tokens for r in responses if r.usage.input_tokens is not None]
    stats = live.manager.cache.stats
    sys.stdout.write(
        f"\n[compaction llm] reason={result.reason} steps={result.steps} "
        f"masks={len(masks)} compactions={len(compactions)} failed={len(failures)} "
        f"max_prompt={max(prompts, default=0)} calibration={live.manager.calibration.ratio} "
        f"cache={stats} warnings={warnings}\n"
    )

    assert result.reason != "context_overflow", result.detail
    assert compactions, f"no compaction happened; turn ended with {result.reason}"
    assert failures == [], [f.reason for f in failures]
    assert all(c.tokens_after < c.tokens_before for c in compactions)
    # The server never saw a prompt that left no room for the answer.
    assert prompts
    assert max(prompts) <= WINDOW - OUTPUT_RESERVE
    assert_valid_history(live.agent.history)
    opening = live.agent.history[0]
    assert isinstance(opening, UserMessage)
    found_task, handoff = split_handoff(opening.text)
    assert found_task == task
    assert handoff is not None
    assert handoff.number == len(compactions)

    assert result.completed, f"turn ended with {result.reason}: {result.detail}"
    files = live.shell.sandbox.backend.files
    assert "/workspace/result.txt" in files, "the model did not write result.txt"
    written = files["/workspace/result.txt"].decode().split()
    assert [word.strip(".,`").lower() for word in written] == list(WORDS)
