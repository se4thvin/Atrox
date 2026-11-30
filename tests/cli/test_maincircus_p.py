"""DIAG ONLY."""
import time
from pathlib import Path

import pytest
from test_cli_reliability import DOWN, busy_cli

from atrox.providers.fake import response


@pytest.mark.parametrize("n", range(300))
def test_dump(tmp_path: Path, n: int) -> None:
    cli = busy_cli(tmp_path, [DOWN], [DOWN], [DOWN], [DOWN], response("Done later."), ATROX_WATCHDOG__INTERACTIVE_WAIT_S="1")
    t0 = time.monotonic()
    code = cli("-p", "do it", "--format", "jsonl")
    if code != 3:
        print(f"\nPDIAG n={n} code={code} elapsed={time.monotonic()-t0:.3f} mono={time.monotonic()!r}")
        for e in cli.events():
            if e["type"] in ("warning", "turn.ended", "turn.started", "error", "message.assistant"):
                print("PDIAG", e["type"], e.get("code"), e.get("reason"), repr(e.get("details", {}).get("wait_s")), e.get("ts"), str(e.get("message", ""))[:120])
        print("PDIAG-ERR", cli.err[:500])
    assert code == 3
