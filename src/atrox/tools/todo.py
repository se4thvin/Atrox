"""The ``todo`` tool: the model's task list, kept in ``.agent/tasks/current.json``."""

from collections.abc import Mapping
from pathlib import PurePosixPath
from typing import Any, Final

from atrox.core.messages import ToolResult, ToolSpec
from atrox.core.serialization import canonical_json
from atrox.sandbox.backend import WORKSPACE_ROOT
from atrox.tools._files import locked_path, store_file
from atrox.tools.base import BaseTool, ToolContext, ToolFailure

__all__ = ["TODO_FILE", "TODO_FORMAT_VERSION", "TodoTool"]

TODO_FILE: Final[str] = ".agent/tasks/current.json"
"""Where the list is stored, relative to the workspace root."""

TODO_FORMAT_VERSION: Final[int] = 1
"""``version`` field of the stored file."""

_STATUSES: Final[tuple[str, ...]] = ("pending", "in_progress", "completed")
_MARKS: Final[dict[str, str]] = {"pending": "[ ]", "in_progress": "[>]", "completed": "[x]"}

_SPEC: Final[ToolSpec] = ToolSpec(
    name="todo",
    description=(
        "Replace your task list. Always send the complete list, not only the changed "
        "items. Use it for work with 3 or more steps: write the plan first, set one "
        "item to in_progress before starting it, and set it to completed as soon as "
        "it is done. At most one item may be in_progress."
    ),
    parameters={
        "type": "object",
        "properties": {
            "todos": {
                "type": "array",
                "description": "All tasks, in order.",
                "items": {
                    "type": "object",
                    "properties": {
                        "content": {"type": "string", "description": "The task, one line."},
                        "status": {"type": "string", "enum": list(_STATUSES)},
                    },
                    "required": ["content", "status"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["todos"],
        "additionalProperties": False,
    },
)


class TodoTool(BaseTool):
    """Stores the full list and returns it rendered as text.

    The file is canonical JSON, written atomically through the backend::

        {"todos":[{"content":"...","status":"pending"}],"updated_at":"...","version":1}

    An empty list is allowed and clears the plan.
    """

    def __init__(self) -> None:
        """Create the tool."""
        super().__init__(_SPEC, read_only=False)

    def touches_paths(
        self, args: Mapping[str, Any], workspace_root: PurePosixPath = WORKSPACE_ROOT
    ) -> list[str]:
        """Return the todo file."""
        del args, workspace_root
        return [TODO_FILE]

    async def _run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        limits = ctx.limits
        raw: list[dict[str, str]] = args["todos"]
        if len(raw) > limits.todo_max_items:
            raise ToolFailure(
                f"too many todos ({len(raw)}); keep the list to {limits.todo_max_items} "
                "items by merging small steps."
            )
        todos: list[dict[str, str]] = []
        for number, item in enumerate(raw, start=1):
            content = " ".join(item["content"].split())
            if not content:
                raise ToolFailure(f"todo {number} has empty content")
            if len(content) > limits.todo_max_chars:
                raise ToolFailure(
                    f"todo {number} is too long ({len(content)} characters, limit "
                    f"{limits.todo_max_chars}); keep each task to one line."
                )
            todos.append({"content": content, "status": item["status"]})
        active = [n for n, item in enumerate(todos, start=1) if item["status"] == "in_progress"]
        if len(active) > 1:
            listed = ", ".join(str(n) for n in active)
            raise ToolFailure(
                f"only one todo may be in_progress at a time, but items {listed} are. "
                "Set the others to pending or completed and send the list again."
            )

        document = {
            "version": TODO_FORMAT_VERSION,
            "updated_at": ctx.clock.now().isoformat(timespec="seconds"),
            "todos": todos,
        }
        data = (canonical_json(document) + "\n").encode()
        async with locked_path(ctx, TODO_FILE) as target:
            if target.kind not in ("file", "missing"):
                raise ToolFailure(f"{TODO_FILE} exists and is not a regular file.")
            await store_file(ctx, target, data)

        done = sum(1 for item in todos if item["status"] == "completed")
        return ToolResult.ok(
            _render(todos, done),
            path=TODO_FILE,
            total=len(todos),
            completed=done,
            in_progress=len(active),
        )


def _render(todos: list[dict[str, str]], done: int) -> str:
    if not todos:
        return "Todo list cleared."
    rows = [f"Todos ({done}/{len(todos)} completed):"]
    rows += [
        f"{_MARKS[item['status']]} {number}. {item['content']}"
        for number, item in enumerate(todos, start=1)
    ]
    return "\n".join(rows)
