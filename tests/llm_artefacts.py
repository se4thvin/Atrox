"""Timeouts and failure artefacts for the opt-in ``llm`` tests.

A test against a real model server can fail after many minutes for reasons that are
gone by the next run: a busy shared server, a slow first token, a model that
wandered off. So every ``llm`` test gets an :class:`LlmArtefacts` (the
``llm_artefacts`` fixture, see ``tests/conftest.py``) and, when it fails, the report
lists what it left behind: the event trace, the thread stacks written by the
watchdog if the test hung, and how long it ran. Nothing to reproduce, only to read.

* :meth:`LlmArtefacts.trace` writes a bus's events to ``<dir>/<session>.jsonl`` as
  they happen (flushed per batch), so the trace is there even after a timeout;
* :meth:`LlmArtefacts.deadline` bounds a model-driven step and fails it with a
  clear message instead of letting it run into the job's timeout;
* the watchdog (``faulthandler``) writes every thread's stack to ``stacks.txt``
  when the test is still running at its limit plus a minute.

The limit is ``ATROX_TEST_LLM_TIMEOUT_S`` (default 1800 s). The directory is
``$ATROX_TEST_ARTEFACTS/<test>`` when that is set (to collect them in one place),
else ``artefacts/`` in the test's temp directory, which pytest keeps for the last
three runs.
"""

import asyncio
import os
import re
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Final

from atrox.events import EventBus
from atrox.tracing import Tracer

__all__ = ["LLM_TIMEOUT_ENV", "LlmArtefacts", "llm_timeout_s"]

LLM_TIMEOUT_ENV: Final[str] = "ATROX_TEST_LLM_TIMEOUT_S"
ARTEFACTS_ENV: Final[str] = "ATROX_TEST_ARTEFACTS"
_DEFAULT_TIMEOUT_S: Final[float] = 1800.0
_UNSAFE: Final[re.Pattern[str]] = re.compile(r"[^A-Za-z0-9_.-]+")


def llm_timeout_s() -> float:
    """The time limit of one ``llm`` test, from ``ATROX_TEST_LLM_TIMEOUT_S``."""
    raw = os.environ.get(LLM_TIMEOUT_ENV, "").strip()
    return float(raw) if raw else _DEFAULT_TIMEOUT_S


def artefacts_dir(nodeid: str, tmp_path: Path) -> Path:
    """Where the artefacts of the test ``nodeid`` go (see the module docstring)."""
    root = os.environ.get(ARTEFACTS_ENV, "").strip()
    if not root:
        return tmp_path / "artefacts"
    return Path(root) / _UNSAFE.sub("_", nodeid).strip("_")


class LlmArtefacts:
    """What an ``llm`` test leaves behind for whoever reads a failure."""

    def __init__(self, directory: Path, *, timeout_s: float) -> None:
        self.dir: Final[Path] = directory
        self.timeout_s: Final[float] = timeout_s
        self.started: Final[float] = time.monotonic()
        self._paths: Final[list[Path]] = []
        self._tasks: Final[list[asyncio.Task[None]]] = []
        directory.mkdir(parents=True, exist_ok=True)

    def add(self, path: Path) -> Path:
        """List ``path`` (a file or a directory) in the report if the test fails."""
        if path not in self._paths:
            self._paths.append(path)
        return path

    def paths(self) -> list[Path]:
        """Every non-empty file that was added, is in an added directory or in :attr:`dir`."""
        found: list[Path] = []
        for root in (*self._paths, self.dir):
            files = sorted(root.rglob("*")) if root.is_dir() else [root]
            found += [p for p in files if p.is_file() and p.stat().st_size > 0 and p not in found]
        return found

    def trace(self, bus: EventBus) -> Path:
        """Write every event of ``bus`` from now on to a JSONL trace; return its path.

        Must be called from a coroutine (it starts the tracer task); the trace is
        closed by :meth:`aclose`.
        """
        tracer = Tracer(self.dir, bus.session_id, max_bytes=None)
        subscription = bus.subscribe(name="llm-artefacts", maxsize=1_000_000)
        self._tasks.append(asyncio.create_task(tracer.run(subscription), name="llm-trace"))
        return self.add(tracer.events_path)

    @asynccontextmanager
    async def deadline(self, what: str, seconds: float | None = None) -> AsyncIterator[None]:
        """Fail with a clear message if the block runs longer than ``seconds``.

        Args:
            what: What the block does, for the message (``"the turn"``).
            seconds: The limit; default: what is left of the test's limit.
        """
        left = self.timeout_s - (time.monotonic() - self.started)
        limit = max(1.0, left if seconds is None else seconds)
        try:
            async with asyncio.timeout(limit):
                yield
        except TimeoutError:
            raise AssertionError(
                f"{what} did not finish within {limit:.0f}s "
                f"(the limit is {LLM_TIMEOUT_ENV}); see the failure artefacts below"
            ) from None

    async def aclose(self) -> None:
        """Stop the tracers; what they received is on disk afterwards."""
        for task in self._tasks:
            task.cancel()
        for task in self._tasks:
            try:
                await task
            except (asyncio.CancelledError, Exception):
                continue
        self._tasks.clear()

    def summary(self) -> str:
        """The report section: elapsed time and every artefact path."""
        lines = [f"ran for {time.monotonic() - self.started:.0f}s (limit {self.timeout_s:.0f}s)"]
        lines += [f"  {path}" for path in self.paths()] or ["  (no artefacts were written)"]
        return "\n".join(lines)
