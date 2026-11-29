"""ToolRegistry, the Tool protocol and the behaviour every tool shares."""

import json
from collections.abc import Mapping
from pathlib import PurePosixPath
from typing import Any

import pytest

from atrox.core import FakeClock, SandboxError, ToolError, ToolResult, ToolSpec, canonical_json
from atrox.providers.tokens import estimate_request_tokens
from atrox.sandbox import WORKSPACE_ROOT
from atrox.sandbox.fake import FakeBackend
from atrox.tools import (
    BUILTIN_TOOL_NAMES,
    ERROR_INVALID_ARGUMENTS,
    ERROR_SANDBOX,
    BaseTool,
    EditFailures,
    ReadTool,
    Tool,
    ToolContext,
    ToolLimits,
    ToolRegistry,
    builtin_tools,
    default_registry,
)
from atrox.tools._paths import MISSING_POSIX_TOOLS
from atrox.tools.testing import FakeSandbox

pytest_plugins = ("tool_fixtures",)

SPEC_TOKEN_BUDGET = 2500


class _Echo(BaseTool):
    def __init__(self, name: str = "echo", parameters: dict[str, Any] | None = None) -> None:
        schema = {"type": "object", "properties": {"text": {"type": "string"}}}
        super().__init__(ToolSpec(name=name, description="Echo.", parameters=parameters or schema))

    async def _run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        return ToolResult.ok(str(args.get("text", "")))


def test_builtin_tools_come_in_the_fixed_order() -> None:
    registry = default_registry()
    assert registry.names == BUILTIN_TOOL_NAMES
    assert registry.names == ("bash", "read", "edit", "write", "grep", "glob", "todo")
    assert [spec.name for spec in registry.specs()] == list(BUILTIN_TOOL_NAMES)
    assert [tool.spec.name for tool in registry] == list(BUILTIN_TOOL_NAMES)
    assert len(registry) == 7
    assert "edit" in registry
    assert "nope" not in registry


def test_every_builtin_satisfies_the_tool_protocol() -> None:
    for tool in builtin_tools():
        assert isinstance(tool, Tool)


def test_metadata_flags() -> None:
    registry = default_registry()
    assert {t.spec.name for t in registry if t.read_only} == {"read", "grep", "glob"}
    assert {t.spec.name for t in registry if t.is_outward_facing} == {"bash"}


def test_serialisation_is_stable_and_canonical() -> None:
    first, second = default_registry(), default_registry()
    text = first.serialized_specs()
    assert text == second.serialized_specs()
    decoded = json.loads(text)
    assert [item["name"] for item in decoded] == list(BUILTIN_TOOL_NAMES)
    assert all(set(item) == {"name", "description", "parameters"} for item in decoded)
    assert canonical_json(decoded) == text


def test_specs_fit_the_token_budget() -> None:
    registry = default_registry()
    tokens = registry.spec_tokens()
    assert tokens == estimate_request_tokens((), registry.specs())
    assert 0 < tokens <= SPEC_TOKEN_BUDGET, tokens


def test_specs_are_well_formed_and_have_no_changing_text() -> None:
    for spec in default_registry().specs():
        schema = spec.parameters
        assert schema["type"] == "object"
        assert schema["additionalProperties"] is False
        properties: Mapping[str, Mapping[str, Any]] = schema["properties"]
        assert set(schema["required"]) <= set(properties)
        assert all(prop.get("description") for prop in properties.values()), spec.name
        assert spec.description
        assert spec.description.isascii()
        assert "202" not in spec.description  # no dates or versions in the prefix


def test_get_returns_the_tool_or_raises() -> None:
    registry = default_registry()
    assert registry.get("read").spec.name == "read"
    with pytest.raises(ToolError, match="unknown tool 'reed'; available: bash, read"):
        registry.get("reed")


def test_extended_appends_and_leaves_the_original_alone() -> None:
    registry = default_registry()
    bigger = registry.extended([_Echo()])
    assert bigger.names == (*BUILTIN_TOOL_NAMES, "echo")
    assert registry.names == BUILTIN_TOOL_NAMES
    # The existing definitions are an unchanged prefix of the new serialisation.
    assert bigger.serialized_specs().startswith(registry.serialized_specs()[:-1])


def test_registry_rejects_bad_tools() -> None:
    with pytest.raises(ToolError, match="duplicate tool name: echo"):
        ToolRegistry([_Echo(), _Echo()])
    with pytest.raises(ToolError, match="invalid tool name"):
        ToolRegistry([_Echo("has space")])
    with pytest.raises(ToolError, match="object schema"):
        ToolRegistry([_Echo(parameters={"type": "string"})])
    with pytest.raises(ToolError, match="duplicate tool name: read"):
        default_registry().extended([ReadTool()])


def test_context_defaults() -> None:
    backend = FakeBackend()
    ctx = ToolContext(backend=backend, clock=FakeClock())
    assert ctx.workspace_root == WORKSPACE_ROOT == PurePosixPath("/workspace")
    assert ctx.limits == ToolLimits()
    other = ToolContext(backend=backend, clock=FakeClock())
    assert ctx.edit_failures is not other.edit_failures


def test_edit_failures_counter() -> None:
    failures = EditFailures()
    assert failures.count("a") == 0
    assert failures.record("a") == 1
    assert failures.record("a") == 2
    assert failures.record("b") == 1
    failures.reset("a")
    failures.reset("never-seen")
    assert (failures.count("a"), failures.count("b")) == (0, 1)


async def test_invalid_arguments_are_an_error_result(ctx: ToolContext) -> None:
    result = await ReadTool().run({}, ctx)
    assert result.is_error
    assert result.metadata["error_kind"] == ERROR_INVALID_ARGUMENTS
    assert result.content == "Invalid arguments for read: missing required parameter `path`"

    result = await ReadTool().run({"path": "a", "ofset": 3}, ctx)
    assert "unknown parameter `ofset` (did you mean `offset`?)" in result.content

    result = await ReadTool().run({"path": "a", "limit": "many"}, ctx)
    assert "`limit` must be an integer" in result.content


async def test_harmless_type_slips_are_coerced(sandbox: FakeSandbox, ctx: ToolContext) -> None:
    sandbox.write("a.txt", "one\ntwo\nthree\n")
    result = await ReadTool().run({"path": "a.txt", "offset": "2", "limit": 1.0}, ctx)
    assert result.content == "2\ttwo\n[lines 2-2 of 3; continue with offset=3]"


async def test_a_failing_sandbox_is_an_error_result(sandbox: FakeSandbox, ctx: ToolContext) -> None:
    sandbox.backend.queue(SandboxError("container is not available"))
    result = await ReadTool().run({"path": "a.txt"}, ctx)
    assert result.is_error
    assert result.metadata["error_kind"] == ERROR_SANDBOX
    assert result.content == "Sandbox error: container is not available"


async def test_a_sandbox_without_the_helper_commands_is_reported() -> None:
    ctx = ToolContext(backend=FakeBackend(), clock=FakeClock())
    result = await ReadTool().run({"path": "a.txt"}, ctx)
    assert result.is_error
    assert result.metadata["error_kind"] == ERROR_SANDBOX
    assert result.content == MISSING_POSIX_TOOLS


@pytest.mark.parametrize(
    ("tool", "args", "where"),
    [
        ("bash", {"command": "echo \ud83d"}, "command"),
        ("read", {"path": "s\ud83d.txt"}, "path"),
        ("write", {"path": "s\ud83d.txt", "content": "x"}, "path"),
        ("write", {"path": "s.txt", "content": "half \ud83d emoji"}, "content"),
        ("edit", {"path": "s.txt", "old_text": "a", "new_text": "\ud83d"}, "new_text"),
        ("edit", {"path": "s.txt", "old_text": "\ud83d", "new_text": "a"}, "old_text"),
        ("grep", {"pattern": "\ud83d"}, "pattern"),
        ("grep", {"pattern": "x", "glob": "\ud83d"}, "glob"),
        ("glob", {"pattern": "*\ud83d"}, "pattern"),
        (
            "todo",
            {
                "todos": [
                    {"content": "ok", "status": "pending"},
                    {"content": "a \ud83d b", "status": "pending"},
                ]
            },
            "todos[1].content",
        ),
    ],
)
async def test_strings_that_are_not_valid_unicode_are_refused_by_every_tool(
    sandbox: FakeSandbox, ctx: ToolContext, tool: str, args: dict[str, Any], where: str
) -> None:
    sandbox.write("s.txt", "a\n")
    result = await default_registry().get(tool).run(args, ctx)
    assert result.is_error
    assert result.metadata["error_kind"] == ERROR_INVALID_ARGUMENTS
    assert result.content.startswith(
        f"Invalid arguments for {tool}: `{where}` contains a broken character"
    )
    assert sandbox.backend.calls == []
    assert sandbox.text("s.txt") == "a\n"
    assert list(sandbox.backend.files) == ["/workspace/s.txt"]
