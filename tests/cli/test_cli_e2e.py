"""End to end: ``atrox -p`` against a real model server and the real Docker sandbox.

Skipped unless both ``--run-llm`` and ``--run-docker`` are given (or
``ATROX_RUN_LLM=1`` and ``ATROX_RUN_DOCKER=1``). Settings as for the other ``llm``
tests: ``ATROX_TEST_BASE_URL`` (default ``http://localhost:1234/v1``) and, optionally,
``ATROX_TEST_MODEL``; without a model the composition root asks the server what is
loaded. One request at a time: a local server usually has one slot.

The command runs in this process (``atrox.cli.main.run``) with the real wiring. Its
home and its user configuration are in the test's temp directory, so the machine's
own ``~/.atrox`` is neither read nor written. The first run builds the sandbox image,
which takes several minutes; the container the test creates is removed afterwards.
"""

import json
import os
from pathlib import Path
from typing import Any

import pytest
from cli_fixtures import Stream

from atrox.cli.args import parse
from atrox.cli.console import Console
from atrox.cli.main import run
from atrox.cli.runtime import Runtime

pytestmark = [pytest.mark.llm, pytest.mark.docker]

TASK = "create hello.py that prints hello, run it, and tell me the output"


def atrox(tmp_path: Path, workspace: Path, *argv: str) -> tuple[int, str, str]:
    """Run ``atrox ARGV`` for ``workspace``; return exit code, stdout and stderr."""
    env = {
        # Docker and the HTTP client need the real environment (PATH, proxy
        # settings, the Docker context); only ATROX's own settings are replaced.
        **{k: v for k, v in os.environ.items() if not k.startswith("ATROX_")},
        "ATROX_PATHS__HOME": str(tmp_path / "home"),
        "ATROX_PROVIDER__BASE_URL": os.environ.get(
            "ATROX_TEST_BASE_URL", "http://localhost:1234/v1"
        ),
        "ATROX_ENGINE__MAX_STEPS": "15",
        "ATROX_ENGINE__MAX_TURN_SECONDS": "900",
    }
    model = os.environ.get("ATROX_TEST_MODEL")
    if model:
        env["ATROX_PROVIDER__MODEL"] = model
    stdout, stderr = Stream(), Stream()
    runtime = Runtime(
        env=env,
        cwd=workspace,
        stdin=Stream(),
        user_config=tmp_path / "no-user-config.toml",
        on_interrupt=lambda callback: lambda: None,
    )
    code = run(parse(argv), runtime, Console(stdout, stderr))
    return code, stdout.getvalue(), stderr.getvalue()


def test_hello_world_in_the_real_sandbox(tmp_path: Path) -> None:
    workspace = tmp_path / "project"
    workspace.mkdir()
    try:
        code, out, err = atrox(tmp_path, workspace, "-p", TASK, "--format", "jsonl")
        events: list[dict[str, Any]] = [json.loads(line) for line in out.splitlines()]
        summary = _summary(events)

        assert code == 0, f"exit {code}\n{summary}\nstderr:\n{err}"
        script = workspace / "hello.py"
        assert script.is_file(), summary
        assert "hello" in script.read_text(encoding="utf-8").lower()
        # The model really ran it in the sandbox and saw the output.
        ran = [
            e
            for e in events
            if e["type"] == "tool.completed" and e["name"] == "bash" and not e["is_error"]
        ]
        assert any("hello" in e["content"].lower() for e in ran), summary
        ended = next(e for e in events if e["type"] == "turn.ended")
        assert ended["reason"] == "completed", summary
        assert events[-1]["type"] == "session.ended"
        answer = "".join(e["text"] for e in events if e["type"] == "model.text_delta")
        assert "hello" in answer.lower(), summary

        # The session is stored and can be listed and continued.
        code, listing, _ = atrox(tmp_path, workspace, "sessions", "list", "--json")
        assert code == 0
        (session,) = json.loads(listing)
        assert session["session_id"] == events[0]["session_id"]
        code, out, err = atrox(
            tmp_path,
            workspace,
            "--continue",
            "-p",
            "What did the script print? Answer with that one word only; do not use any tool.",
        )
        follow_up = [json.loads(line) for line in out.splitlines()]
        assert code == 0, f"exit {code}\n{_summary(follow_up)}\nstderr:\n{err}"
        assert follow_up[0]["seq"] > events[-1]["seq"]
        text = "".join(e["text"] for e in follow_up if e["type"] == "model.text_delta")
        assert "hello" in text.lower()
    finally:
        atrox(tmp_path, workspace, "sandbox", "down", "--volumes")


def _summary(events: list[dict[str, Any]]) -> str:
    """A short transcript of a run, for assertion messages."""
    lines: list[str] = []
    for event in events:
        kind = event["type"]
        if kind == "tool.requested":
            lines.append(f"> {event['name']} {json.dumps(event.get('arguments'))[:200]}")
        elif kind == "tool.completed":
            status = "error" if event["is_error"] else "ok"
            lines.append(f"  {status}: {event['content'][:200]!r}")
        elif kind in ("warning", "error"):
            lines.append(f"{kind}: {event['message']}")
        elif kind == "turn.ended":
            lines.append(f"turn ended: {event['reason']} after {event['steps']} steps")
    answer = "".join(e["text"] for e in events if e["type"] == "model.text_delta")
    return "\n".join([*lines, f"answer: {answer!r}"])
