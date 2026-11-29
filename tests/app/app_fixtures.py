"""Shared helpers for the app tests: configurations and traces in a temp home."""

from pathlib import Path
from typing import Any

from atrox.core import AtroxConfig
from atrox.events import Envelope
from atrox.tracing import read_trace

MODEL = "qwen3-test"


def make_config(tmp_path: Path, **sections: Any) -> AtroxConfig:
    """A configuration whose home is under ``tmp_path``; ``sections`` override."""
    merged: dict[str, Any] = {
        "paths": {"home": str(tmp_path / "home")},
        "provider": {"model": MODEL},
        # Tests of other things run in a trusted workspace; the taint tests say so.
        "permissions": {"workspace": "trusted"},
        # The tests that are not about them run without memory and skills: both
        # change the prompt and the tool list, and skills read the user's home.
        "memory": {"enabled": False},
        "skills": {"enabled": False},
    }
    for name, value in sections.items():
        merged[name] = {**merged.get(name, {}), **value}
    return AtroxConfig.model_validate(merged)


def make_workspace(tmp_path: Path) -> Path:
    workspace = tmp_path / "project"
    workspace.mkdir(exist_ok=True)
    return workspace


def trace_events(home: Path, session_id: str) -> list[Envelope]:
    return list(read_trace(home / "traces" / f"{session_id}.jsonl"))


def types(envelopes: list[Envelope]) -> list[str]:
    return [envelope.type for envelope in envelopes]
