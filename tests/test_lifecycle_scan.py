"""Guard against flag-encoded lifecycles (``docs/ARCHITECTURE.md`` section 3).

``lifecycle_scan`` finds boolean flags, ``None`` sentinels, status strings and enum
attributes that may stand in for a state machine; ``lifecycle_allowlist`` holds the
findings that were reviewed and allowed to stay. A new finding fails here: convert
the lifecycle to ``atrox.core.StateMachine`` or, if it is not one, add a reviewed
entry with a one-line justification.
"""

import textwrap
from pathlib import Path
from typing import Final

import pytest

import atrox
from lifecycle_allowlist import ALLOWLIST, DECISIONS
from lifecycle_scan import Finding, scan_source, scan_tree

ATROX_ROOT: Final[Path] = Path(atrox.__file__).parent


@pytest.fixture(scope="module")
def findings() -> list[Finding]:
    return scan_tree(ATROX_ROOT, "atrox")


def test_every_finding_is_reviewed(findings: list[Finding]) -> None:
    unreviewed = [f for f in findings if f.key not in ALLOWLIST]
    assert not unreviewed, (
        "possible flag-encoded lifecycle (ARCHITECTURE section 3): convert it to "
        "atrox.core.StateMachine, or add a reviewed entry to tests/lifecycle_allowlist.py:\n"
        + "\n".join(f"  {f.module}:{f.line} {f.owner}.{f.attr} [{f.kind}]" for f in unreviewed)
    )


def test_allowlist_has_no_stale_entries(findings: list[Finding]) -> None:
    found = {f.key for f in findings}
    stale = sorted(key for key in ALLOWLIST if key not in found)
    assert not stale, f"allow-list entries that match nothing any more: {stale}"


def test_every_entry_is_justified() -> None:
    for key, why in ALLOWLIST.items():
        decision = next((d for d in DECISIONS if why.startswith(d)), None)
        assert decision is not None, f"{key}: justification must start with one of {DECISIONS}"
        assert why[len(decision) :].strip(), f"{key}: empty justification"


def _scan(source: str) -> set[tuple[str, str, str]]:
    return {(f.owner, f.attr, f.kind) for f in scan_source(textwrap.dedent(source), "m")}


def test_scanner_finds_boolean_lifecycle_flags() -> None:
    found = _scan(
        """
        class Worker:
            def __init__(self):
                self._running = False
            def start(self):
                self._running = True
            def stop(self):
                if self._running:
                    self._running = False
        """
    )
    assert ("Worker", "_running", "lifecycle-name") in found
    assert ("Worker", "_running", "bool-flag") in found


def test_scanner_finds_flags_with_any_name() -> None:
    found = _scan(
        """
        class Card:
            def __init__(self):
                self.waiting = False
            def press(self):
                if self.waiting:
                    self.waiting = False
                else:
                    self.waiting = True
        """
    )
    assert found == {("Card", "waiting", "bool-flag")}


def test_scanner_finds_none_sentinels() -> None:
    found = _scan(
        """
        class Conn:
            def __init__(self):
                self._session = None
            def open(self, session):
                self._session = session
            def close(self):
                if self._session is not None:
                    self._session = None
        """
    )
    assert found == {("Conn", "_session", "none-sentinel")}


def test_scanner_sees_a_reset_by_swap() -> None:
    found = _scan(
        """
        class Log:
            def __init__(self):
                self._handle = None
            def open(self, handle):
                self._handle = handle
            def close(self):
                handle, self._handle = self._handle, None
                if self._handle is None:
                    return handle
        """
    )
    assert found == {("Log", "_handle", "none-sentinel")}


def test_scanner_finds_status_strings_and_enum_states() -> None:
    found = _scan(
        """
        def ready(row):
            return row.status == "ready"

        class Job:
            def __init__(self):
                self.state = Phase.NEW
            def run(self):
                self.state = Phase.RUNNING
        """
    )
    assert ("<module>", "status", "status-string") in found
    assert ("Job", "state", "enum-state") in found


def test_scanner_finds_lifecycle_events() -> None:
    found = _scan(
        """
        class Server:
            def __init__(self):
                self._stopped = asyncio.Event()
        """
    )
    assert found == {("Server", "_stopped", "event-flag")}


def test_scanner_finds_string_and_enum_states_by_shape() -> None:
    found = _scan(
        """
        class Splitter:
            def __init__(self):
                self._mode = "start"
            def feed(self):
                if self._mode == "start":
                    self._mode = "text"
                elif self._mode == "text":
                    pass

        class Holder:
            def __init__(self, kind):
                self._kind = kind
            def step(self):
                if self._kind is _Kind.HOLD:
                    self._kind = _Kind.TEXT
        """
    )
    assert ("Splitter", "_mode", "literal-state") in found
    assert ("Holder", "_kind", "literal-state") in found
    assert ("Holder", "_kind", "enum-state") in found


def test_scanner_finds_events_that_gate_behaviour() -> None:
    found = _scan(
        """
        class Pump:
            def __init__(self):
                self._stop = asyncio.Event()
            def request_stop(self):
                self._stop.set()
            async def run(self):
                while not self._stop.is_set():
                    await step()
        """
    )
    assert ("Pump", "_stop", "event-gate") in found


def test_parallel_and_serial_scans_agree() -> None:
    assert scan_tree(ATROX_ROOT / "core", "atrox.core", workers=1) == scan_tree(
        ATROX_ROOT / "core", "atrox.core", workers=2
    )


def test_scanner_accepts_explicit_machines_and_plain_data() -> None:
    found = _scan(
        """
        class Worker:
            def __init__(self):
                self._machine = new_worker_machine()
                self._cache = None
                self._count = 0
                self.verbose = False
            def run(self):
                self._machine.transition(WorkerState.RUNNING)
                self._count += 1
                if self._cache is None:
                    self._cache = compute()
        """
    )
    assert found == set()
