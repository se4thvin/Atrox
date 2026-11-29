"""The todo tool."""

import json
from datetime import UTC, datetime

from atrox.core import FakeClock
from atrox.tools import (
    ERROR_INVALID_ARGUMENTS,
    ERROR_OUTSIDE_WORKSPACE,
    TODO_FILE,
    TODO_FORMAT_VERSION,
    TodoTool,
    ToolContext,
    ToolLimits,
)
from atrox.tools.testing import FakeSandbox

pytest_plugins = ("tool_fixtures",)


def _item(content: str, status: str = "pending") -> dict[str, str]:
    return {"content": content, "status": status}


async def test_stores_and_renders_the_list(sandbox: FakeSandbox) -> None:
    clock = FakeClock(datetime(2026, 3, 4, 5, 6, 7, 890000, tzinfo=UTC))
    ctx = ToolContext(backend=sandbox.backend, clock=clock)
    result = await TodoTool().run(
        {
            "todos": [
                _item("Read the failing test", "completed"),
                _item("Fix  the\nparser ", "in_progress"),
                _item("Run pytest"),
            ]
        },
        ctx,
    )
    assert not result.is_error
    assert result.content == (
        "Todos (1/3 completed):\n"
        "[x] 1. Read the failing test\n"
        "[>] 2. Fix the parser\n"
        "[ ] 3. Run pytest"
    )
    assert result.metadata == {
        "path": ".agent/tasks/current.json",
        "total": 3,
        "completed": 1,
        "in_progress": 1,
    }
    # Canonical JSON: sorted keys, no spaces, one trailing newline.
    assert sandbox.text(TODO_FILE) == (
        '{"todos":[{"content":"Read the failing test","status":"completed"},'
        '{"content":"Fix the parser","status":"in_progress"},'
        '{"content":"Run pytest","status":"pending"}],'
        '"updated_at":"2026-03-04T05:06:07+00:00","version":1}\n'
    )
    assert TODO_FORMAT_VERSION == 1


async def test_each_call_replaces_the_whole_list(sandbox: FakeSandbox, ctx: ToolContext) -> None:
    await TodoTool().run({"todos": [_item("a"), _item("b")]}, ctx)
    await TodoTool().run({"todos": [_item("c", "completed")]}, ctx)
    stored = json.loads(sandbox.text(TODO_FILE))
    assert stored["todos"] == [{"content": "c", "status": "completed"}]

    cleared = await TodoTool().run({"todos": []}, ctx)
    assert cleared.content == "Todo list cleared."
    assert json.loads(sandbox.text(TODO_FILE))["todos"] == []


async def test_at_most_one_item_in_progress(sandbox: FakeSandbox, ctx: ToolContext) -> None:
    result = await TodoTool().run(
        {"todos": [_item("a", "in_progress"), _item("b"), _item("c", "in_progress")]}, ctx
    )
    assert result.is_error
    assert result.metadata["error_kind"] == ERROR_INVALID_ARGUMENTS
    assert result.content == (
        "only one todo may be in_progress at a time, but items 1, 3 are. Set the others "
        "to pending or completed and send the list again."
    )
    assert sandbox.backend.files == {}
    assert sandbox.backend.calls == []


async def test_content_rules(sandbox: FakeSandbox) -> None:
    limits = ToolLimits(todo_max_items=2, todo_max_chars=10)
    ctx = ToolContext(backend=sandbox.backend, clock=FakeClock(), limits=limits)
    todo = TodoTool()

    blank = await todo.run({"todos": [_item("ok"), _item(" \n ")]}, ctx)
    assert blank.content == "todo 2 has empty content"
    long = await todo.run({"todos": [_item("x" * 11)]}, ctx)
    assert long.content.startswith("todo 1 is too long (11 characters, limit 10)")
    many = await todo.run({"todos": [_item("a"), _item("b"), _item("c")]}, ctx)
    assert many.content.startswith("too many todos (3); keep the list to 2 items")

    assert all(r.is_error for r in (blank, long, many))
    assert sandbox.backend.files == {}


async def test_schema_errors_and_repairs(sandbox: FakeSandbox, ctx: ToolContext) -> None:
    todo = TodoTool()
    status = await todo.run({"todos": [_item("a", "done")]}, ctx)
    assert status.is_error
    assert "`todos[0].status` must be one of" in status.content

    missing = await todo.run({"todos": [{"content": "a"}]}, ctx)
    assert "missing required parameter `todos[0].status`" in missing.content

    extra = await todo.run({"todos": [{**_item("a"), "id": 1}]}, ctx)
    assert "unknown parameter `todos[0].id`" in extra.content

    # A list sent as a JSON string, and a status in capitals, are repaired.
    repaired = await todo.run({"todos": '[{"content": "a", "status": "PENDING"}]'}, ctx)
    assert repaired.content == "Todos (0/1 completed):\n[ ] 1. a"


async def test_refuses_a_task_directory_linked_out_of_the_workspace(
    sandbox: FakeSandbox, ctx: ToolContext
) -> None:
    sandbox.links["/workspace/.agent"] = "/home/atrox"
    result = await TodoTool().run({"todos": [_item("a")]}, ctx)
    assert result.is_error
    assert result.metadata["error_kind"] == ERROR_OUTSIDE_WORKSPACE
    assert sandbox.backend.files == {}


async def test_refuses_a_directory_in_place_of_the_file(
    sandbox: FakeSandbox, ctx: ToolContext
) -> None:
    sandbox.dirs.add("/workspace/.agent/tasks/current.json")
    result = await TodoTool().run({"todos": [_item("a")]}, ctx)
    assert result.content == ".agent/tasks/current.json exists and is not a regular file."
