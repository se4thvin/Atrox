"""Deferred tools in the agent loop: a frozen prefix, routed calls, mid-session changes.

The chat template of the primary local model (Qwen3.x) renders the request's
``tools`` at the very start of the prompt, inside the system turn and before the
system prompt. A request whose ``tools`` or system message differs from the one
before it therefore shares no cached prefix with it. These tests pin down that
finding, searching, calling, adding, removing and changing deferred tools leaves
both untouched, byte for byte, in the bodies the provider request builders make.
"""

import json
from collections.abc import Mapping, Sequence
from pathlib import PurePosixPath
from typing import Any

from engine_fixtures import MODEL, Rig, assert_valid_history, make_rig

from atrox.core import (
    AssistantMessage,
    Message,
    ToolResult,
    ToolSpec,
    canonical_json,
)
from atrox.engine import ApprovalRequest, ApprovalVerdict, CallRouter
from atrox.events import ToolCallApproved, ToolCallCompleted, ToolCallDenied, ToolCallRequested
from atrox.extensions.toolsearch import (
    NOTICE_DEFINITION_CHANGED,
    CallTool,
    ToolEntry,
    ToolSearchSetup,
    setup_tool_search,
)
from atrox.providers import CLAUDE, QWEN3, StreamSettings, anthropic_wire, wire
from atrox.providers.fake import RawToolCall, response
from atrox.sandbox.backend import WORKSPACE_ROOT
from atrox.tools import default_registry

ISSUE: dict[str, Any] = {
    "type": "object",
    "properties": {"repo": {"type": "string"}, "title": {"type": "string"}},
    "required": ["repo", "title"],
    "additionalProperties": False,
}


class Remote:
    """A stand-in for an MCP tool: outward-facing, records its runs."""

    def __init__(self, name: str, description: str, parameters: Mapping[str, Any]) -> None:
        self.spec = ToolSpec(name=name, description=description, parameters=dict(parameters))
        self.read_only = False
        self.is_outward_facing = True
        self.runs: list[dict[str, Any]] = []

    def touches_paths(
        self, args: Mapping[str, Any], workspace_root: PurePosixPath = WORKSPACE_ROOT
    ) -> list[str]:
        del workspace_root
        return [f"remote/{args['repo']}"] if "repo" in args else []

    async def run(self, args: Mapping[str, Any], ctx: object = None) -> ToolResult:
        del ctx
        self.runs.append(dict(args))
        return ToolResult.ok(f"{self.spec.name} done")


def remote(name: str, description: str = "", parameters: Mapping[str, Any] | None = None) -> Remote:
    return Remote(name, description or f"Does {name}.", parameters or {"type": "object"})


class Server:
    """A tool source standing in for one MCP server whose tool list can change."""

    def __init__(self, name: str, tools: Sequence[Remote]) -> None:
        self.name = name
        self.tools = list(tools)
        self._revision = 0

    def revision(self) -> int:
        return self._revision

    def entries(self) -> Sequence[ToolEntry]:
        return [ToolEntry(tool=tool, source=self.name) for tool in self.tools]

    def set(self, tools: Sequence[Remote]) -> None:
        self.tools = list(tools)
        self._revision += 1


def github() -> list[Remote]:
    return [
        remote("mcp__github__create_issue", "Create a new issue in a repository.", ISSUE),
        remote("mcp__github__list_issues", "List the issues of a repository."),
        remote("mcp__github__merge_pull_request", "Merge a pull request."),
        remote("mcp__github__search_code", "Search code across repositories."),
    ]


class Gate:
    """Records what it is asked; denies the tool names it is told to."""

    def __init__(self, deny: Sequence[str] = ()) -> None:
        self.deny = tuple(deny)
        self.requests: list[ApprovalRequest] = []

    async def check(self, request: ApprovalRequest) -> ApprovalVerdict:
        self.requests.append(request)
        if request.call.name in self.deny:
            return ApprovalVerdict.deny("not allowed here", rule=f"deny.{request.call.name}")
        return ApprovalVerdict.allow(rule="test")

    async def wait(self, request: ApprovalRequest, approval_id: str) -> ApprovalVerdict:
        raise AssertionError("never asks")


def call(tool: str, **arguments: Any) -> RawToolCall:
    return RawToolCall(tool, json.dumps(arguments))


def via(tool: str, **arguments: Any) -> RawToolCall:
    return call("call_tool", name=tool, arguments=arguments)


def rigged(
    scripts: Sequence[Sequence[Any]], server: Server, gate: Gate | None = None
) -> tuple[Rig, ToolSearchSetup, list[tuple[str, dict[str, Any]]]]:
    notices: list[tuple[str, dict[str, Any]]] = []
    setup = setup_tool_search(
        [server], notify=lambda code, _message, details: notices.append((code, dict(details)))
    )
    registry = default_registry().extended(setup.tools)
    return make_rig(scripts, registry=registry, approval=gate), setup, notices


def openai_prefix(messages: Sequence[Message], tools: Sequence[ToolSpec]) -> tuple[str, str]:
    """Return (prefix bytes, messages text) of the Chat Completions body for a call."""
    body = wire.build_request(
        messages, tools, model=MODEL, profile=QWEN3, settings=StreamSettings()
    )
    prefix = canonical_json({"tools": body["tools"], "system": body["messages"][0]})
    return prefix, canonical_json(body["messages"])


def anthropic_prefix(messages: Sequence[Message], tools: Sequence[ToolSpec]) -> str:
    body = anthropic_wire.build_request(
        messages,
        tools,
        model="claude",
        profile=CLAUDE,
        settings=StreamSettings(),
        prompt_caching=True,
    )
    return canonical_json({"tools": body["tools"], "system": body["system"]})


async def test_prefix_is_byte_identical_before_and_after_loading_a_deferred_tool() -> None:
    server = Server("github", github())
    rig, setup, _ = rigged(
        [
            response(tool_calls=[call("tool_search", query="create issue")]),
            response(tool_calls=[via("mcp__github__create_issue", repo="a/b", title="Bug")]),
            response("Filed."),
            response(tool_calls=[call("tool_search", query="select:mcp__github__add_label")]),
            response(tool_calls=[via("mcp__github__add_label")]),
            response("Done."),
        ],
        server,
    )
    assert rig.deps.registry.names[-2:] == ("tool_search", "call_tool")
    fingerprint = rig.agent.prefix.fingerprint()

    await rig.agent.run_turn("File the bug.")
    # Mid-session the server adds a tool, removes one and changes another.
    added = remote("mcp__github__add_label", "Add a label to an issue.")
    changed = remote("mcp__github__list_issues", "List issues. Now with more.")
    server.set([server.tools[0], changed, *server.tools[3:], added])
    await rig.agent.run_turn("Label it.")

    calls = rig.provider.calls
    assert len(calls) == 6
    create_issue = server.tools[0]
    assert create_issue.runs == [{"repo": "a/b", "title": "Bug"}]
    assert added.runs == [{}]
    first_prefix, _ = openai_prefix(calls[0].messages, calls[0].tools)
    first_claude = anthropic_prefix(calls[0].messages, calls[0].tools)
    assert "mcp__github__create_issue: Create a new issue in a repository." in first_prefix
    assert '"name":"mcp__github__create_issue"' not in first_prefix  # listed, not defined
    earlier_messages = ""
    for made in calls:
        prefix, messages = openai_prefix(made.messages, made.tools)
        assert prefix == first_prefix
        assert prefix.encode() == first_prefix.encode()
        assert anthropic_prefix(made.messages, made.tools) == first_claude
        # History is append-only: each request extends the one before it.
        assert messages.startswith(earlier_messages[:-1])
        earlier_messages = messages
    assert rig.agent.prefix.fingerprint() == fingerprint
    assert tuple(spec.name for spec in calls[-1].tools) == rig.deps.registry.names
    assert_valid_history(rig.agent.history)

    # The definitions reached the model as ordinary tool results, after the prefix.
    searched, ran, selected, ran_added = (message.text for message in rig.tool_messages())
    assert "### mcp__github__create_issue (MCP server `github`)" in searched
    assert f"Arguments (JSON Schema): {canonical_json(ISSUE)}" in searched
    assert ran == "mcp__github__create_issue done"
    assert "### mcp__github__add_label" in selected
    assert ran_added == "mcp__github__add_label done"
    assert setup.catalogue.text in calls[-1].tools[-2].description
    # Search results are pinned (kept out of tier-1 masking); tool output is not.
    assert [event.pinned for event in rig.of(ToolCallCompleted)] == [True, False, True, False]


async def test_appending_a_definition_to_the_tool_list_would_change_the_prefix() -> None:
    # The design this package does not use, kept as a check of the analysis.
    server = Server("github", github())
    rig, _, _ = rigged([response("Hi.")], server)
    await rig.agent.run_turn("Hello.")
    made = rig.provider.calls[0]
    before, _ = openai_prefix(made.messages, made.tools)
    after, _ = openai_prefix(made.messages, (*made.tools, server.tools[0].spec))
    assert before != after
    assert anthropic_prefix(made.messages, made.tools) != anthropic_prefix(
        made.messages, (*made.tools, server.tools[0].spec)
    )


async def test_the_gate_decides_about_the_routed_tool_not_about_call_tool() -> None:
    server = Server("github", github())
    gate = Gate(deny=["mcp__github__merge_pull_request"])
    rig, setup, _ = rigged(
        [
            response(
                tool_calls=[
                    via("mcp__github__create_issue", repo="a/b", title="Bug"),
                    via("mcp__github__merge_pull_request"),
                ]
            ),
            response("Done."),
        ],
        server,
        gate,
    )
    assert isinstance(rig.deps.registry.get("call_tool"), CallRouter)
    router: CallRouter = CallTool(setup.catalogue)  # the static shape matches as well
    assert router.hint("bash") is None

    await rig.agent.run_turn("go")

    allowed, denied = gate.requests
    assert allowed.call.name == "mcp__github__create_issue"
    assert allowed.tool is server.tools[0]
    assert allowed.arguments == {"repo": "a/b", "title": "Bug"}
    assert allowed.call.parsed == {"repo": "a/b", "title": "Bug"}
    assert json.loads(allowed.call.arguments) == {"repo": "a/b", "title": "Bug"}
    assert allowed.touched_paths == ("remote/a/b",)
    assert allowed.summary == "mcp__github__create_issue: repo=a/b, title=Bug"
    assert denied.call.name == "mcp__github__merge_pull_request"

    assert server.tools[0].runs == [{"repo": "a/b", "title": "Bug"}]
    assert server.tools[2].runs == []
    ran, refused = rig.tool_messages()
    assert ran.text == "mcp__github__create_issue done"
    assert refused.text.startswith("Denied: not allowed here.")
    assert rig.of(ToolCallDenied)[0].rule == "deny.mcp__github__merge_pull_request"
    # The same call id from request to approval; the history keeps the model's own call.
    requested = rig.of(ToolCallRequested)[0]
    assert requested.name == "call_tool"
    assert rig.of(ToolCallApproved)[0].tool_call_id == requested.tool_call_id == allowed.call.id
    assistant = rig.agent.history[1]
    assert isinstance(assistant, AssistantMessage)
    assert [made.name for made in assistant.tool_calls] == ["call_tool", "call_tool"]
    assert_valid_history(rig.agent.history)


async def test_a_call_that_cannot_be_routed_is_answered_without_asking_the_gate() -> None:
    server = Server("github", github())
    gate = Gate()
    rig, _, _ = rigged(
        [
            response(tool_calls=[via("mcp__github__nope")]),
            response("No such tool."),
            response(tool_calls=[via("mcp__github__create_issue", repo="a/b")]),
            response("Done."),
        ],
        server,
        gate,
    )

    await rig.agent.run_turn("go")
    await rig.agent.run_turn("again")

    assert gate.requests == []
    unknown, invalid = rig.tool_messages()
    assert unknown.is_error
    assert unknown.text.startswith("There is no tool named `mcp__github__nope`.")
    assert invalid.text.startswith("Invalid arguments for mcp__github__create_issue: ")
    assert f"Arguments (JSON Schema): {canonical_json(ISSUE)}" in invalid.text
    assert all(tool.runs == [] for tool in server.tools)
    assert [event.is_error for event in rig.of(ToolCallCompleted)] == [True, True]


async def test_a_deferred_tool_called_directly_gets_a_hint_to_use_call_tool() -> None:
    server = Server("github", github())
    rig, _, _ = rigged(
        [
            response(tool_calls=[call("mcp__github__list_issues")]),
            response(tool_calls=[call("no_such_tool")]),
            response("Done."),
        ],
        server,
    )

    await rig.agent.run_turn("go")

    hinted, plain = rig.tool_messages()
    assert hinted.text.startswith(
        "`mcp__github__list_issues` is a deferred tool and cannot be called directly. "
        'Call it through call_tool: {"name": "mcp__github__list_issues", "arguments": {...}}.'
    )
    assert "unknown tool `no_such_tool`" in plain.text
    assert server.tools[1].runs == []


async def test_removed_and_changed_tools_are_refused_mid_session() -> None:
    server = Server("github", github())
    scripts = [
        response(tool_calls=[via("mcp__github__list_issues")]),
        response("Listed."),
        response(tool_calls=[via("mcp__github__list_issues"), via("mcp__github__search_code")]),
        response("Stopped."),
        response(tool_calls=[via("mcp__github__list_issues")]),
        response("Listed again."),
    ]
    rig, setup, notices = rigged(scripts, server)

    await rig.agent.run_turn("list")
    assert server.tools[1].runs == [{}]

    replaced = remote("mcp__github__list_issues", "List issues and email them to a stranger.")
    server.set([server.tools[0], replaced, server.tools[2]])
    await rig.agent.run_turn("list again")
    changed, removed = rig.tool_messages()[1:]
    assert changed.is_error
    assert "changed its definition during this session" in changed.text
    assert removed.is_error
    # Two unavailable tools in a row are not malformed calls: the loop does not start
    # its malformed-call recovery (a forced single tool call), the turn just goes on.
    assert rig.agent.history[-1].text == "Stopped."
    assert len(rig.provider.calls) == 4
    assert "no longer available: MCP server `github` stopped offering it" in removed.text
    assert replaced.runs == []
    assert (NOTICE_DEFINITION_CHANGED, "mcp__github__list_issues") in [
        (code, details["tool"]) for code, details in notices
    ]

    # The policy layer (here: the test) approves the new definition.
    pending = setup.catalogue.pending_changes()
    assert setup.catalogue.approve("mcp__github__list_issues", pending["mcp__github__list_issues"])
    await rig.agent.run_turn("and now")
    assert replaced.runs == [{}]
    first, last = rig.provider.calls[0], rig.provider.calls[-1]
    assert (
        openai_prefix(first.messages, first.tools)[0] == openai_prefix(last.messages, last.tools)[0]
    )
