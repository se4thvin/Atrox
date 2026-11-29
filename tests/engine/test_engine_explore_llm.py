"""End-to-end: the main agent answers a question about a small repository with ``explore``.

Skipped unless enabled with ``--run-llm`` or ``ATROX_RUN_LLM=1``; settings as in
``tests/engine/test_engine_llm.py`` (``ATROX_TEST_BASE_URL``, ``ATROX_TEST_MODEL``).
The parent and the helper share one model client and take turns: one request at a
time, as a single-slot local server needs.

The workspace is a ``FakeSandbox``: ``read``, ``grep`` and ``glob`` work on its
in-memory files; ``bash`` is not emulated (its commands give empty output).
"""

import os
from collections.abc import AsyncIterator
from dataclasses import dataclass

import httpx
import pytest
from engine_fixtures import assert_valid_history, fixed_ids

from atrox.context import MemoryOutputSink, OutputPipeline
from atrox.core import (
    ContextConfig,
    EngineConfig,
    ExploreConfig,
    ProviderConfig,
    SessionId,
    SystemClock,
    TimeoutsConfig,
    ToolMessage,
)
from atrox.engine import (
    Agent,
    AgentDeps,
    ExploreDeps,
    ExploreTool,
    LoopState,
    SessionHeader,
    build_prefix,
)
from atrox.events import EventBus, SubagentEnded, Subscription
from atrox.providers import ChatCompletionsProvider, select_profile
from atrox.tools import BashTool, GlobTool, GrepTool, ReadTool, ToolContext, default_registry
from atrox.tools.testing import FakeSandbox
from llm_artefacts import LlmArtefacts

pytestmark = pytest.mark.llm

BASE_URL = os.environ.get("ATROX_TEST_BASE_URL", "http://localhost:1234/v1")
PORT = "8417"
REPO = {
    "README.md": "# shopfront\n\nA tiny web shop. Run `python -m shopfront`.\n",
    "shopfront/__init__.py": "",
    "shopfront/__main__.py": (
        "from shopfront.server import serve\nfrom shopfront.settings import load\n\n"
        "def main():\n    serve(load())\n\nmain()\n"
    ),
    "shopfront/server.py": (
        "import http.server\n\n\ndef serve(settings):\n"
        "    address = (settings.host, settings.port)\n"
        "    http.server.HTTPServer(address, http.server.SimpleHTTPRequestHandler)"
        ".serve_forever()\n"
    ),
    "shopfront/settings.py": (
        "import os\nfrom dataclasses import dataclass\n\n\n@dataclass\nclass Settings:\n"
        "    host: str\n    port: int\n\n\ndef _defaults():\n"
        f'    return {{"host": "127.0.0.1", "port": {PORT}}}\n\n\n'
        "def load():\n    values = _defaults()\n"
        '    if "SHOP_PORT" in os.environ:\n'
        '        values["port"] = int(os.environ["SHOP_PORT"])\n'
        "    return Settings(**values)\n"
    ),
    "shopfront/cart.py": "class Cart:\n    def __init__(self):\n        self.items = []\n",
    "tests/test_cart.py": "from shopfront.cart import Cart\n\ndef test_empty():\n"
    "    assert Cart().items == []\n",
}


async def _model_id() -> str:
    configured = os.environ.get("ATROX_TEST_MODEL")
    if configured:
        return configured
    async with httpx.AsyncClient(timeout=10) as client:
        listing = (await client.get(BASE_URL.rstrip("/") + "/models")).json()
    ids = [str(entry["id"]) for entry in listing["data"]]
    chat = [model for model in ids if "embed" not in model.lower()]
    return (chat or ids)[0]


@dataclass
class Live:
    agent: Agent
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
            timeouts=TimeoutsConfig(connect_s=10, read_s=300, total_s=600),
        ),
        select_profile(None, model),
        clock,
    )
    sandbox = FakeSandbox(REPO)
    session_id = SessionId("ses_llm_explore")
    bus = EventBus(session_id, clock)
    llm_artefacts.trace(bus)  # printed with the failure, if the test fails
    events = bus.subscribe(name="test", maxsize=100_000)
    context = ContextConfig(window_tokens=32_768, output_reserve=4_000)
    pipeline = OutputPipeline(context, MemoryOutputSink("/workspace/.agent/logs/out"))
    engine = EngineConfig(max_steps=8, max_turn_seconds=1200, max_output_tokens=4_000)
    explore = ExploreTool(
        ExploreDeps(
            provider=provider,
            bus=bus,
            clock=clock,
            ids=fixed_ids(),
            pipeline=pipeline,
            tools=(ReadTool(), GrepTool(), GlobTool(), BashTool()),
            parent_session_id=session_id,
            model=model,
            settings=ExploreConfig(max_steps=8, max_seconds=600),
            engine=engine,
            context=context,
        )
    )
    registry = default_registry().extended((explore,))
    deps = AgentDeps(
        provider=provider,
        registry=registry,
        tool_context=ToolContext(backend=sandbox.backend, clock=clock),
        pipeline=pipeline,
        bus=bus,
        clock=clock,
        ids=fixed_ids(),
        config=engine,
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
    yield Live(agent=agent, events=events)
    agent.close()
    await provider.close()
    await llm_artefacts.aclose()


async def test_the_main_agent_answers_through_explore(
    live: Live, llm_artefacts: LlmArtefacts
) -> None:
    async with llm_artefacts.deadline("the turn"):
        result = await live.agent.run_turn(
            "Use the explore tool (not your own read or grep) to find out on which port the "
            "web server listens by default, and in which file and function that default is "
            "set. Then answer in one sentence."
        )

    assert (result.reason, result.state) == ("completed", LoopState.DONE), result.detail
    assert PORT in result.text
    assert "settings" in result.text.lower()
    assert_valid_history(live.agent.history)
    ended = [e.event for e in live.events.drain() if isinstance(e.event, SubagentEnded)]
    assert ended, "the model did not call explore"
    assert all(e.report_tokens <= 1_000 for e in ended)
    reports = [
        m
        for m in live.agent.history
        if isinstance(m, ToolMessage) and "[explore:" in m.text and not m.is_error
    ]
    assert reports
    assert any(PORT in report.text for report in reports)
