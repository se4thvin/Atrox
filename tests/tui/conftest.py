"""DIAG ONLY: report event-loop stalls with the loop thread's stack."""

import asyncio
import sys
import threading
import time
import traceback

import pytest


@pytest.fixture(autouse=True)
async def _maincircus_lag(request: pytest.FixtureRequest):
    loop = asyncio.get_running_loop()
    main = threading.get_ident()
    beat = [time.monotonic()]
    stop = threading.Event()

    def tick() -> None:
        beat[0] = time.monotonic()
        if not stop.is_set():
            loop.call_later(0.05, tick)

    loop.call_soon(tick)
    t0 = time.monotonic()

    def watch() -> None:
        reported = 0.0
        while not stop.wait(0.25):
            lag = time.monotonic() - beat[0]
            if lag > 1.0 and beat[0] != reported:
                reported = beat[0]
                frame = sys._current_frames().get(main)
                stack = "".join(traceback.format_stack(frame, limit=25)) if frame else "?"
                print(f"\nLAG {request.node.name} at {time.monotonic()-t0:.2f}s blocked {lag:.2f}s\n{stack}", flush=True)
            elif lag > 1.0:
                pass

    th = threading.Thread(target=watch, daemon=True)
    th.start()
    yield
    stop.set()
    th.join()
