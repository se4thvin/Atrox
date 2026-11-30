"""Shared helpers for the terminal UI tests: a started fake session in a running app.

No model, Docker or network: the session is wired over ``ScriptedProvider`` and the
in-memory sandbox (``atrox.app.testing.fake_wiring``), and the app runs headless
under Textual's pilot.

While the app runs, ``os.fsync`` is a no-op. The UI, the goal supervisor it hosts
and their sessions write their files (state, event streams, the integrity manifest
and its blobs, the action log) on the event loop's thread, each flushed to disk: one
goal of ``test_tui_goals`` makes about 150 flushes. On a CI runner with a slow disk
a flush took up to a second, so the same steps took from 2 to more than 38 seconds
and the waits below ran out (main's CI after #98). These tests check what the UI
does, not that a file survives a power cut (``tests/core/test_fsutil.py`` checks the
flush), so they do not wait for the disk.
"""

import asyncio
import os
import time
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from textual.pilot import Pilot

from atrox.app import Extension, build_session
from atrox.app.testing import FakeWiring, fake_wiring
from atrox.core import AtroxConfig, SessionId
from atrox.providers.fake import RawToolCall, ScriptStep
from atrox.sandbox import ExecResult
from atrox.sandbox.fake import FakeCall
from atrox.tui.app import AtroxApp
from atrox.tui.responder import TuiResponder
from atrox.tui.waiting import WatchdogFactory, session_watchdog

MODEL = "qwen3-test"
SIZE = (110, 40)


def make_config(tmp_path: Path, **sections: Any) -> AtroxConfig:
    """A configuration whose home is under ``tmp_path``; ``sections`` override."""
    merged: dict[str, Any] = {
        "paths": {"home": str(tmp_path / "home")},
        "provider": {"model": MODEL},
        # The handoff is written by the harness: no extra model request at close.
        "memory": {"session_end_handoff": "harness"},
        # Tests of other things run in a trusted workspace; the taint tests say so.
        "permissions": {"workspace": "trusted"},
    }
    for name, value in sections.items():
        merged[name] = {**merged.get(name, {}), **value}
    return AtroxConfig.model_validate(merged)


def call(name: str, **arguments: object) -> RawToolCall:
    """A tool call as the scripted model writes it."""
    import json  # noqa: PLC0415 - only here

    return RawToolCall(name, json.dumps(arguments))


@dataclass
class Harness:
    """A running app, its pilot and the fakes behind its session."""

    app: AtroxApp
    pilot: Pilot[int]
    fakes: FakeWiring

    async def settle(self, limit_s: float = 10.0) -> None:
        """Wait until no turn runs and every event of the session is on screen."""
        deadline = time.monotonic() + limit_s
        while time.monotonic() < deadline:
            await self.pilot.pause()
            subscription = self.app.subscription
            pending = subscription.pending if subscription is not None else 0
            if not self.app.busy and pending == 0 and not self.app.approvals:
                await self.pilot.pause()
                return
        raise AssertionError("the app did not settle")

    async def wait_for(self, condition: Callable[[], bool], limit_s: float = 10.0) -> None:
        """Wait until ``condition`` holds."""
        deadline = time.monotonic() + limit_s
        while time.monotonic() < deadline:
            await self.pilot.pause()
            if condition():
                await self.pilot.pause()
                return
            await asyncio.sleep(0.01)
        raise AssertionError("the condition did not come true")

    async def type(self, text: str) -> None:
        """Put ``text`` in the prompt as if typed (a paste: new lines do not send)."""
        prompt = self.app.prompt
        prompt.insert(text)
        await self.pilot.pause()

    async def send(self, text: str) -> None:
        """Type ``text`` and press Enter."""
        await self.type(text)
        await self.pilot.press("enter")

    def screen_text(self) -> str:
        """Everything on screen, as plain text, one line per row."""
        update = self.app.screen._compositor.render_full_update()
        return "\n".join(
            "".join(segment.text for strip in line for segment in strip).rstrip()
            for line in update.strips
        )


def _no_flush(fd: object) -> None:
    del fd


@contextmanager
def _without_disk_flush() -> Iterator[None]:
    """``os.fsync`` does nothing meanwhile (see the module docstring)."""
    flush = os.fsync
    os.fsync = _no_flush
    try:
        yield
    finally:
        os.fsync = flush


@asynccontextmanager
async def running(  # noqa: PLR0913 - keyword options of one fixture
    tmp_path: Path,
    *scripts: Sequence[ScriptStep],
    files: Mapping[str, str | bytes] | None = None,
    shell: Callable[[FakeCall], ExecResult] | None = None,
    size: tuple[int, int] = SIZE,
    env: Mapping[str, str] | None = None,
    resume: SessionId | None = None,
    quiet_s: float = 0.0,
    session_env: Mapping[str, str] | None = None,
    extensions: Sequence[Extension] | None = None,
    project_trusted: bool = True,
    offer_trust: bool = False,
    goal_poll_s: float = 0.05,
    watchdog: WatchdogFactory = session_watchdog,
    watchdog_section: Mapping[str, Any] | None = None,
    **sections: Any,
) -> AsyncIterator[Harness]:
    """Start a fake session for ``scripts`` and run the app over it.

    ``watchdog`` builds the UI's watchdog; ``watchdog_section`` is the ``[watchdog]``
    configuration (the keyword ``watchdog`` is taken).
    """
    with _without_disk_flush():
        if watchdog_section is not None:
            sections["watchdog"] = dict(watchdog_section)
        fakes = fake_wiring(*scripts, files=files, shell=shell)
        workspace = tmp_path / "project"
        workspace.mkdir(exist_ok=True)
        responder = TuiResponder()
        session = build_session(
            make_config(tmp_path, **sections),
            workspace=workspace,
            wiring=fakes.wiring,
            responder=responder,
            resume=resume,
            env=session_env,
            extensions=extensions,
            project_trusted=project_trusted,
        )
        await session.start()
        app = AtroxApp(
            session,
            responder=responder,
            env=env or {},
            frame_s=0.0,
            approval_quiet_s=quiet_s,
            offer_trust=offer_trust,
            goal_poll_s=goal_poll_s,
            watchdog=watchdog,
        )
        try:
            async with app.run_test(size=size) as pilot:
                yield Harness(app, pilot, fakes)
                assert app.render_errors == []
        finally:
            await session.close()
