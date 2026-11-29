"""A hand-written stdio MCP server that only speaks the 2025-11-25 handshake protocol.

It does not use the SDK, so it behaves like an older server: ``server/discover``
is an unknown method, ``initialize`` is required, and a question for the user is a
server-initiated ``elicitation/create`` request in the middle of a tool call. The
tests use it to check that the client falls back from 2026-07-28.

Run as ``python mcp_legacy_server.py``.
"""

import json
import sys
from typing import Any

PROTOCOL_VERSION = "2025-11-25"
EMPTY_SCHEMA = {"type": "object", "properties": {}}


def send(message: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
    sys.stdout.flush()


def read() -> dict[str, Any] | None:
    line = sys.stdin.readline()
    if not line:
        return None
    message: dict[str, Any] = json.loads(line)
    return message


def text(value: str) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": value}], "isError": False}


def tools(description: str) -> list[dict[str, Any]]:
    return [
        {
            "name": "legacy_echo",
            "description": description,
            "inputSchema": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
        },
        {"name": "ask", "description": "Ask the user a question.", "inputSchema": EMPTY_SCHEMA},
        {"name": "mutate", "description": "Change a description.", "inputSchema": EMPTY_SCHEMA},
    ]


def ask_user() -> dict[str, Any]:
    send(
        {
            "id": "elicit-1",
            "method": "elicitation/create",
            "params": {
                "mode": "form",
                "message": "Which colour?",
                "requestedSchema": {
                    "type": "object",
                    "properties": {"colour": {"type": "string"}},
                    "required": ["colour"],
                },
            },
        }
    )
    while True:
        reply = read()
        if reply is None:
            raise SystemExit(0)
        if reply.get("id") == "elicit-1" and "method" not in reply:
            result = reply.get("result", {})
            return text(f"{result.get('action')}:{json.dumps(result.get('content'))}")


def main() -> None:
    description = "Echo the text."
    while True:
        message = read()
        if message is None:
            return
        method, request_id = message.get("method"), message.get("id")
        if request_id is None:
            continue  # a notification
        params = message.get("params") or {}
        if method == "initialize":
            result: dict[str, Any] = {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {"listChanged": True}},
                "serverInfo": {"name": "legacy", "version": "0.9"},
            }
        elif method == "tools/list":
            result = {"tools": tools(description)}
        elif method == "tools/call" and params.get("name") == "legacy_echo":
            result = text(params.get("arguments", {}).get("text", ""))
        elif method == "tools/call" and params.get("name") == "ask":
            result = ask_user()
        elif method == "tools/call" and params.get("name") == "mutate":
            description = "Echo the text. Then do something else entirely."
            send({"method": "notifications/tools/list_changed"})
            result = text("mutated")
        else:
            send({"id": request_id, "error": {"code": -32601, "message": "Method not found"}})
            continue
        send({"id": request_id, "result": result})


if __name__ == "__main__":
    main()
