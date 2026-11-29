"""Shared helpers for the evals tests: the repository's suites and tasks made in a temp dir."""

import json
from pathlib import Path
from typing import Any

from atrox.core import AtroxConfig
from atrox.evals import RunRecord

TASKS_DIR = Path(__file__).resolve().parents[2] / "evals" / "tasks"
"""The suites that ship with the repository."""


def make_config(tmp_path: Path, **sections: Any) -> AtroxConfig:
    """A configuration whose home is under ``tmp_path``; ``sections`` override."""
    merged: dict[str, Any] = {
        "paths": {"home": str(tmp_path / "home")},
        "provider": {"model": "scripted"},
        # What `eval run` uses (`headless_config`): nobody can approve an edit.
        "permissions": {"mode": "accept-edits"},
    }
    for name, value in sections.items():
        merged[name] = {**merged.get(name, {}), **value}
    return AtroxConfig.model_validate(merged)


def write_task(  # noqa: PLR0913 - one keyword per file of the format
    root: Path,
    name: str = "demo/hello",
    *,
    prompt: str = "Create hello.txt containing hi.",
    verify: str = "test -f hello.txt\n",
    meta: str | None = None,
    replay: dict[str, Any] | None = None,
    fixture: dict[str, str] | None = None,
    verify_files: dict[str, str] | None = None,
) -> Path:
    """Write a task directory under ``root`` and return it."""
    directory = root / name
    directory.mkdir(parents=True)
    (directory / "task.md").write_bytes(prompt.encode())
    (directory / "verify.sh").write_bytes(verify.encode())
    if meta is not None:
        (directory / "meta.toml").write_text(meta, encoding="utf-8")
    if replay is not None:
        (directory / "replay.json").write_text(json.dumps(replay), encoding="utf-8")
    for folder, files in (("fixture", fixture), ("verify", verify_files)):
        for path, text in (files or {}).items():
            target = directory / folder / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(text.encode())
    return directory


def hello_replay(content: str = "hi\n", expect: str = "hi\n") -> dict[str, Any]:
    """A replay that writes ``hello.txt``, looks at it and finishes."""
    return {
        "steps": [
            {
                "tool_calls": [
                    {"name": "write", "arguments": {"path": "hello.txt", "content": content}}
                ]
            },
            {"tool_calls": [{"name": "bash", "arguments": {"command": "cat hello.txt"}}]},
            {"text": "Done."},
        ],
        "expect": [{"path": "hello.txt", "equals": expect}],
    }


def record(task: str = "s/a", repeat: int = 1, status: str = "passed", **fields: Any) -> RunRecord:
    """A run record with the given outcome and metric fields."""
    suite, task_id = task.split("/")
    return RunRecord.model_validate(
        {
            "task": task,
            "suite": suite,
            "task_id": task_id,
            "repeat": repeat,
            "status": status,
            "end_reason": "completed",
            **fields,
        }
    )
