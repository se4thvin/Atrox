"""End to end: memory, a project skill, an MCP server, snapshots and the audit log.

One ``atrox -p`` run against a real model server and the real Docker sandbox, in
which the agent

* loads a project skill (``.agents/skills/greeting-file``) and follows it,
* finds a tool of a local MCP server with ``tool_search`` and runs it through
  ``call_tool``,
* writes a memory note;

then ``atrox undo`` takes back the last write step and ``atrox audit verify``
passes. Skipped unless both ``--run-llm`` and ``--run-docker`` are given (or
``ATROX_RUN_LLM=1`` and ``ATROX_RUN_DOCKER=1``); settings as in
``test_cli_e2e.py``. The MCP server is the test server of ``tests/extensions``,
started with this Python over stdio.

Everything ATROX reads or writes is under the test's temp directory: its home, the
user configuration, and the user's home directory (so the machine's own skills are
not discovered). Docker keeps its own configuration (``DOCKER_CONFIG``).
"""

import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest
from cli_fixtures import Stream
from test_cli_e2e import _summary

from atrox.cli.args import parse
from atrox.cli.console import Console
from atrox.cli.main import run
from atrox.cli.runtime import Runtime

pytestmark = [pytest.mark.llm, pytest.mark.docker]

MCP_SERVER = Path(__file__).parents[1] / "extensions" / "mcp_test_server.py"

SKILL = """\
---
name: greeting-file
description: Creates the project's greeting file. Use when asked for the greeting file.
---

# Greeting file

Write the file `greeting.txt` in the workspace root with exactly this one line:

    hello from the greeting skill

Do not add anything else to the file.
"""

TASK = """\
Do these three things, in this order, then reply with the single word DONE.
1. Load the `greeting-file` skill with the `skill` tool and do what it says.
2. Save one memory note with `memory_write`: id `greeting-made`, type `project`, \
title `greeting.txt was made by the greeting-file skill`, tags ["greeting"], and a \
one-line body.
3. Use `tool_search` to find the echo tool of the MCP server `t`, run it through \
`call_tool` with the text `atrox-52`, and write exactly what it returned into the \
file `echo.txt` with the `write` tool.
"""


def atrox(tmp_path: Path, workspace: Path, *argv: str) -> tuple[int, str, str]:
    """Run ``atrox ARGV`` for ``workspace``; return exit code, stdout and stderr."""
    user_home = tmp_path / "user-home"
    user_home.mkdir(exist_ok=True)
    real_home = Path.home()
    env = {
        **{k: v for k, v in os.environ.items() if not k.startswith("ATROX_")},
        "USERPROFILE": str(user_home),
        "HOME": str(user_home),
        "DOCKER_CONFIG": os.environ.get("DOCKER_CONFIG", str(real_home / ".docker")),
        "ATROX_PATHS__HOME": str(tmp_path / "home"),
        "ATROX_PROVIDER__BASE_URL": os.environ.get(
            "ATROX_TEST_BASE_URL", "http://localhost:1234/v1"
        ),
        "ATROX_ENGINE__MAX_STEPS": "20",
        "ATROX_ENGINE__MAX_TURN_SECONDS": "900",
        # One request at a time on a local server: the handoff is the harness's.
        "ATROX_MEMORY__SESSION_END_HANDOFF": "harness",
    }
    model = os.environ.get("ATROX_TEST_MODEL")
    if model:
        env["ATROX_PROVIDER__MODEL"] = model
    stdout, stderr = Stream(), Stream()
    runtime = Runtime(
        env=env,
        cwd=workspace,
        stdin=Stream(),
        user_config=tmp_path / "user-config.toml",
        on_interrupt=lambda callback: lambda: None,
    )
    code = run(parse(argv), runtime, Console(stdout, stderr))
    return code, stdout.getvalue(), stderr.getvalue()


def _setup(tmp_path: Path) -> Path:
    workspace = tmp_path / "project"
    skill = workspace / ".agents" / "skills" / "greeting-file"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(SKILL, encoding="utf-8")
    (workspace / "AGENTS.md").write_text(
        "This is a scratch project for a test. Keep answers short.\n", encoding="utf-8"
    )
    home = tmp_path / "home"
    home.mkdir()
    (home / "mcp.json").write_text(
        json.dumps(
            {"mcpServers": {"t": {"command": sys.executable, "args": [str(MCP_SERVER), "stdio"]}}}
        ),
        encoding="utf-8",
    )
    # The user allows the test server's tools (an MCP tool asks otherwise, and a
    # question is a denial in a headless run).
    (tmp_path / "user-config.toml").write_text(
        '[permissions]\nallow = ["mcp__t__*"]\n', encoding="utf-8"
    )
    return workspace


def _completed(events: list[dict[str, Any]], name: str) -> list[dict[str, Any]]:
    return [e for e in events if e["type"] == "tool.completed" and e["name"] == name]


def test_memory_skill_mcp_undo_and_audit(tmp_path: Path) -> None:
    workspace = _setup(tmp_path)
    try:
        code, out, err = atrox(
            tmp_path, workspace, "-p", TASK, "--format", "jsonl", "--trust-project"
        )
        events: list[dict[str, Any]] = [json.loads(line) for line in out.splitlines()]
        summary = _summary(events)
        print(summary)  # noqa: T201 - the transcript summary of the run record

        assert code == 0, f"exit {code}\n{summary}\nstderr:\n{err}"
        # (b) the project skill was loaded and followed.
        assert any(not e["is_error"] for e in _completed(events, "skill")), summary
        greeting = workspace / "greeting.txt"
        assert greeting.is_file(), summary
        assert "hello from the greeting skill" in greeting.read_text(encoding="utf-8")
        # (c) the MCP tool was found and run through the router.
        assert any(not e["is_error"] for e in _completed(events, "tool_search")), summary
        routed = [e for e in _completed(events, "call_tool") if not e["is_error"]]
        assert any("atrox-52" in e["content"] for e in routed), summary
        assert "atrox-52" in (workspace / "echo.txt").read_text(encoding="utf-8")
        # (a) the memory note is on disk.
        notes = list((workspace / ".agent" / "notes").glob("*.md"))
        assert notes, summary

        # Snapshots were taken before the write steps.
        code, listing, err = atrox(tmp_path, workspace, "snapshots", "list", "--json")
        assert code == 0, err
        steps = [s for s in json.loads(listing)["snapshots"] if s["kind"] == "step"]
        assert len(steps) >= 2, listing

        # `atrox undo` takes back the last write step: the write of echo.txt.
        last_write = [
            e
            for e in events
            if e["type"] == "tool.requested" and e["name"] in ("write", "edit", "bash")
        ][-1]
        code, said, err = atrox(tmp_path, workspace, "undo")
        assert code == 0, f"{said}\n{err}"
        if last_write["name"] == "write" and last_write["arguments"]["path"] == "echo.txt":
            assert not (workspace / "echo.txt").exists()
        assert greeting.is_file()

        # The audit log holds the policy decisions and the undo, and verifies.
        code, report, err = atrox(tmp_path, workspace, "audit", "verify", "--json")
        assert code == 0, f"{report}\n{err}"
        verified = json.loads(report)
        assert verified["ok"]
        assert verified["records"] > len(steps)
    finally:
        atrox(tmp_path, workspace, "sandbox", "down", "--volumes")
