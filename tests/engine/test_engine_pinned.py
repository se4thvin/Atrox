"""A tool result marked ``pinned`` keeps its text through tier 0 and tier 1."""

import dataclasses
import json
from pathlib import Path
from typing import Any

from engine_fixtures import make_rig

from atrox.context import (
    PINNED_METADATA_KEY,
    ContextManager,
    MaskPolicy,
    estimate_output_tokens,
    is_stub,
    mask_tool_results,
)
from atrox.core import ToolMessage, ToolResult, ToolSpec
from atrox.engine import Agent, ContextHooks
from atrox.events import ToolCallCompleted
from atrox.extensions.skills import Skill, SkillCatalog, SkillScope, SkillTool
from atrox.extensions.skills import tool as skill_tool
from atrox.providers import estimate_request_tokens
from atrox.providers.fake import RawToolCall, response
from atrox.tools import BaseTool, ToolContext

VERBS = ("check", "build", "tag", "sign", "publish", "announce")
GUIDE: str = "\n".join(
    f"Step {n}: " + " ".join(VERBS[(n * k) % 6] for k in range(1, n % 7 + 12)) for n in range(150)
)


class GuideTool(BaseTool):
    """Returns a long text, pinned or not."""

    def __init__(self) -> None:
        super().__init__(
            ToolSpec(
                name="guide",
                description="Load the guide.",
                parameters={
                    "type": "object",
                    "properties": {"pin": {"type": "boolean"}},
                    "additionalProperties": False,
                },
            ),
            read_only=True,
        )

    async def _run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        if args.get("pin"):
            return ToolResult.ok(GUIDE, **{PINNED_METADATA_KEY: True})
        return ToolResult.ok(GUIDE, **{PINNED_METADATA_KEY: "yes"})  # not the flag: not True


def guide(pin: bool) -> RawToolCall:
    return RawToolCall("guide", json.dumps({"pin": pin}))


def test_the_skill_tool_uses_the_key_the_context_layer_reads() -> None:
    # extensions and context are peers and cannot share the constant by import.
    assert skill_tool.PINNED_METADATA_KEY == PINNED_METADATA_KEY


async def test_a_pinned_result_gets_the_larger_cap_and_is_reported_as_pinned() -> None:
    rig = make_rig(
        [
            response(tool_calls=[guide(True)]),
            response(tool_calls=[guide(False)]),
            response("Done."),
        ],
        extra_tools=[GuideTool()],
    )
    manager = ContextManager(rig.deps.provider, rig.bus, rig.clock, rig.deps.context)
    hooks = ContextHooks(manager)
    rig.deps = dataclasses.replace(rig.deps, compactor=hooks, masker=hooks, sizer=hooks)
    rig.agent = Agent(rig.deps, rig.header)

    result = await rig.agent.run_turn("Load the guide twice.")

    assert result.completed
    pinned, ordinary = rig.tool_messages()
    assert pinned.text == GUIDE
    assert "[output truncated:" in ordinary.text
    assert len(ordinary.text) < len(GUIDE)
    first, second = rig.of(ToolCallCompleted)
    assert (first.pinned, first.capped, first.content) == (True, False, GUIDE)
    assert (second.pinned, second.capped) == (False, True)

    manager.poll()
    known = manager.ledger.lookup(first.tool_call_id, first.content)
    assert known is not None
    assert known.pinned
    other = manager.ledger.lookup(second.tool_call_id, second.content)
    assert other is not None
    assert not other.pinned
    assert not is_stub(pinned.text)


async def test_a_four_thousand_token_skill_body_arrives_whole_and_is_not_masked(
    tmp_path: Path,
) -> None:
    # The standard recommends bodies of up to 5,000 tokens: far over the 2K tier-0 cap.
    body = "# Release procedure\n\n" + GUIDE
    assert 3_500 < estimate_output_tokens(body) < 5_000
    project = tmp_path / "project"
    skill = Skill(
        name="release",
        description="Runs the release procedure.",
        directory=project / ".claude" / "skills" / "release",
        scope=SkillScope.PROJECT,
        source=".claude/skills",
    )
    catalog = SkillCatalog(skills=(skill,), project_dir=project)
    load = RawToolCall("skill", json.dumps({"name": "release"}))
    rig = make_rig(
        [
            response(tool_calls=[load]),
            *[response(tool_calls=[guide(False)]) for _ in range(3)],
            response("Done."),
        ],
        files={
            ".claude/skills/release/SKILL.md": f"---\nname: release\ndescription: d\n---\n{body}\n"
        },
        extra_tools=[GuideTool(), SkillTool(catalog)],
    )
    manager = ContextManager(rig.deps.provider, rig.bus, rig.clock, rig.deps.context)
    hooks = ContextHooks(manager)
    rig.deps = dataclasses.replace(rig.deps, compactor=hooks, masker=hooks, sizer=hooks)
    rig.agent = Agent(rig.deps, rig.header)

    result = await rig.agent.run_turn("Release it.")

    assert result.completed
    loaded = rig.tool_messages()[0]
    assert loaded.text.startswith('<skill_content name="release">\n# Release procedure\n\nStep 0:')
    assert body in loaded.text  # the middle is there: nothing was cut or collapsed
    assert "[output truncated:" not in loaded.text
    assert loaded.text.endswith("Bundled files: none")
    completed = rig.of(ToolCallCompleted)[0]
    assert (completed.name, completed.pinned, completed.capped) == ("skill", True, False)

    # Tier 1, asked to mask everything it may: the instructions stay, the rest goes.
    manager.poll()
    outcome = mask_tool_results(
        rig.agent.history,
        count=estimate_request_tokens,
        policy=MaskPolicy(keep_recent=0, keep_recent_errors=0),
        ledger=manager.ledger,
    )
    masked = [m for m in outcome.messages if isinstance(m, ToolMessage)]
    assert masked[0].text == loaded.text
    assert [is_stub(m.text) for m in masked[1:]] == [True, True, True]
