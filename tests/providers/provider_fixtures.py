"""Shared data for the provider tests: a small, realistic tool set."""

from typing import Final

from atrox.core import ToolSpec

TOOLS: Final[tuple[ToolSpec, ...]] = (
    ToolSpec(
        name="bash",
        description="Run a shell command.",
        parameters={
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "timeout": {"type": "integer"},
            },
            "required": ["command"],
            "additionalProperties": False,
        },
    ),
    ToolSpec(
        name="get_weather",
        description="Get the current weather for a city.",
        parameters={
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "unit": {"type": "string", "enum": ["c", "f"]},
            },
            "required": ["city"],
        },
    ),
    ToolSpec(
        name="read_file",
        description="Read a file.",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "offset": {"type": "integer"},
                "limit": {"type": ["integer", "null"]},
                "numbered": {"type": "boolean"},
            },
            "required": ["path"],
        },
    ),
    ToolSpec(
        name="todo",
        description="Replace the todo list.",
        parameters={
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "title": {"type": "string"},
                            "done": {"type": "boolean"},
                        },
                        "required": ["title"],
                    },
                },
            },
            "required": ["items"],
        },
    ),
    ToolSpec(name="ping", description="Ping.", parameters={"type": "object", "properties": {}}),
)
