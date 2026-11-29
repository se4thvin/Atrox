"""Shared helpers for the memory tests: a store on a temp directory and note drafts."""

import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import pytest

from atrox.core import FakeClock, ToolResult
from atrox.memory import MemoryLimits, MemorySession, MemoryStore, NoteDraft

SESSION: Final[str] = "ses_test"
START: Final[datetime] = datetime(2026, 11, 28, 12, 0, 0, tzinfo=UTC)
STAMP: Final[str] = "2026-11-28T12:00:00Z"


def draft(note_id: str = "dec-db-sqlite", **changes: Any) -> NoteDraft:
    """Return a valid draft; keyword arguments replace fields."""
    fields: dict[str, Any] = {
        "id": note_id,
        "type": "project",
        "title": f"Title of {note_id}",
        "tags": ("cache", "db"),
        "body": f"The body of {note_id}.",
    }
    fields.update(changes)
    return NoteDraft(**fields)


def make_store(root: Path, *, limits: MemoryLimits | None = None) -> tuple[MemoryStore, FakeClock]:
    clock = FakeClock(START)
    store = MemoryStore(root, clock=clock, limits=limits)
    store.ensure_layout()
    return store, clock


def make_session(
    root: Path, *, session_id: str = SESSION, limits: MemoryLimits | None = None, **kwargs: Any
) -> tuple[MemorySession, FakeClock]:
    clock = FakeClock(START)
    store = MemoryStore(root, clock=clock, limits=limits)
    return MemorySession(store, session_id=session_id, clock=clock, **kwargs), clock


def agent_file(root: Path, name: str) -> Path:
    return root / ".agent" / name


def read(root: Path, name: str) -> str:
    return agent_file(root, name).read_bytes().decode("utf-8")


def ok(content: str = "done", **metadata: Any) -> ToolResult:
    return ToolResult.ok(content, **metadata)


def symlink_or_skip(link: Path, target: Path, *, directory: bool) -> None:
    """Create a symbolic link, or skip the test where the platform does not allow it."""
    try:
        os.symlink(target, link, target_is_directory=directory)
    except (OSError, NotImplementedError):
        pytest.skip("symbolic links cannot be created here")
