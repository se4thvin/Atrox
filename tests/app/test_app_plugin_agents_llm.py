"""End-to-end: a plugin's read-only agent answers a question about a small repository.

Skipped unless enabled with ``--run-llm`` or ``ATROX_RUN_LLM=1`` (``ATROX_TEST_BASE_URL``,
``ATROX_TEST_MODEL`` as in ``tests/engine/test_engine_llm.py``). Only the helper talks
to the model: the ``agent`` tool is called directly, the way ``call_tool`` routes it,
so the test costs a few requests. The workspace is a ``FakeSandbox`` (``read``,
``grep`` and ``glob`` work on its in-memory files).
"""

import os
from pathlib import Path

import httpx
import pytest

from atrox.app.pluginsctl import PluginAgentTool, agent_definitions
from atrox.context import MemoryOutputSink, OutputPipeline
from atrox.core import (
    ContextConfig,
    EngineConfig,
    ExploreConfig,
    IdGenerator,
    ProviderConfig,
    SessionId,
    SystemClock,
    TimeoutsConfig,
    ToolCallId,
)
from atrox.engine import AgentRunner, ExploreDeps
from atrox.events import EventBus, SubagentEnded
from atrox.extensions.plugins import load_plugin
from atrox.providers import ChatCompletionsProvider, select_profile
from atrox.tools import BashTool, GlobTool, GrepTool, ReadTool, ToolContext
from atrox.tools.testing import FakeSandbox
from llm_artefacts import LlmArtefacts

pytestmark = pytest.mark.llm

BASE_URL = os.environ.get("ATROX_TEST_BASE_URL", "http://localhost:1234/v1")
PORT = "8471"
REPO = {
    "README.md": "# shopfront\n\nA tiny web shop.\n",
    "shopfront/server.py": "def serve(settings):\n    bind(settings.host, settings.port)\n",
    "shopfront/settings.py": (
        f'def defaults():\n    return {{"host": "127.0.0.1", "port": {PORT}}}\n'
    ),
}
AGENT = """\
---
name: config-finder
description: Finds where configuration defaults are set. Use for questions about settings.
tools: Read, Grep, Glob
---
You find configuration defaults. Search for the setting by name, open the file
that defines it and report the value with the file and line.
"""


async def _model_id() -> str:
    configured = os.environ.get("ATROX_TEST_MODEL")
    if configured:
        return configured
    async with httpx.AsyncClient(timeout=10) as client:
        listing = (await client.get(BASE_URL.rstrip("/") + "/models")).json()
    ids = [str(entry["id"]) for entry in listing["data"]]
    chat = [model for model in ids if "embed" not in model.lower()]
    return (chat or ids)[0]


async def test_a_plugin_agent_answers_from_the_workspace(
    tmp_path: Path, llm_artefacts: LlmArtefacts
) -> None:
    root = tmp_path / "kit"
    (root / ".claude-plugin").mkdir(parents=True)
    (root / ".claude-plugin" / "plugin.json").write_text('{"name": "kit"}', encoding="utf-8")
    (root / "agents").mkdir()
    (root / "agents" / "config-finder.md").write_text(AGENT, encoding="utf-8")
    agents = load_plugin(root).agents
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
    session_id = SessionId("ses_llm_plugin_agent")
    bus = EventBus(session_id, clock)
    llm_artefacts.trace(bus)
    events = bus.subscribe(name="test", maxsize=100_000)
    context = ContextConfig(window_tokens=32_768, output_reserve=4_000)
    runner = AgentRunner(
        ExploreDeps(
            provider=provider,
            bus=bus,
            clock=clock,
            ids=IdGenerator(),
            pipeline=OutputPipeline(context, MemoryOutputSink("/workspace/.agent/logs/out")),
            tools=(ReadTool(), GrepTool(), GlobTool(), BashTool()),
            parent_session_id=session_id,
            model=model,
            settings=ExploreConfig(max_steps=6, max_seconds=600),
            engine=EngineConfig(max_output_tokens=4_000),
            context=context,
        ),
        agent_definitions(agents),
    )
    sandbox = FakeSandbox(REPO)
    tool = PluginAgentTool(agents)
    try:
        async with llm_artefacts.deadline("the plugin agent"):
            result = await tool.run(
                {"name": "kit:config-finder", "task": "What is the default port of the server?"},
                ToolContext(
                    backend=sandbox.backend,
                    clock=clock,
                    subagents=runner,
                    tool_call_id=ToolCallId("call_llm_1"),
                ),
            )
    finally:
        await provider.close()
        await llm_artefacts.aclose()

    assert not result.is_error, result.content
    assert PORT in result.content
    assert "[kit:config-finder:" in result.content
    ended = [e.event for e in events.drain() if isinstance(e.event, SubagentEnded)]
    assert [e.agent for e in ended] == ["kit:config-finder"]
