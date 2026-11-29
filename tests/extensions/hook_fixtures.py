"""Shared helpers for the hook tests: hook definitions that run a small Python script."""

import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

from atrox.core import FakeClock, SessionId
from atrox.events import EventBus
from atrox.extensions.hooks import HookCommand, HookEvent, HookRunner
from atrox.sandbox import AsyncioProcessRunner

SCRIPT: Final[Path] = Path(__file__).resolve().parent / "fixtures" / "hooks" / "hook_script.py"


def hook(
    event: HookEvent,
    *,
    matcher: str = "",
    timeout_s: float = 30.0,
    name: str = "0",
    **spec: Any,
) -> HookCommand:
    """Return an exec-form hook that runs the test script with ``spec`` (see the script)."""
    return HookCommand(
        id=f"user:{event.value}[{name}][0]",
        event=event,
        matcher=matcher,
        command=sys.executable,
        args=("-I", str(SCRIPT), json.dumps(spec)),
        timeout_s=timeout_s,
        source="test",
    )


def runner(hooks: Sequence[HookCommand], bus: EventBus, project: Path) -> HookRunner:
    """A hook runner over real host processes, rooted at ``project``."""
    return HookRunner(
        hooks,
        runner=AsyncioProcessRunner(),
        bus=bus,
        project_dir=project,
        env=dict(os.environ),
    )


def new_bus() -> EventBus:
    return EventBus(SessionId("ses_hooks"), FakeClock())


def records(path: Path) -> list[dict[str, Any]]:
    """The entries the script appended to ``path`` (``record``)."""
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
