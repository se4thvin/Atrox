"""The session lease of the integrity manifest (issue #91): an explicit state machine.

``IntegrityManifest.open_session`` takes ``session.lock`` and records a running
session; ``close_session`` records its end and gives the lock back. The phase is the
``session_lease`` machine; these tests pin what each phase means for the record on
disk, for :attr:`IntegrityManifest.unsettled` and for the lock, crash cases included.
"""

import json
from pathlib import Path
from typing import Any

import pytest
from test_safety_integrity import Rig

from atrox.core.testing import assert_transition_table
from atrox.safety import IntegrityManifest
from atrox.safety._lock import FileLock
from atrox.safety.integrity import (
    SESSION_LEASE_TRANSITIONS,
    SessionLeaseState,
    new_session_lease,
)

OTHER = "another ATROX session is using this workspace"
UNCLEAN = "the previous session did not end cleanly"


def test_session_lease_transitions() -> None:
    assert_transition_table(new_session_lease, SESSION_LEASE_TRANSITIONS)


def holds(manifest: IntegrityManifest) -> bool:
    """``holds_session`` read through a call, so the checker does not narrow it."""
    return manifest.holds_session


def reasons(manifest: IntegrityManifest) -> tuple[str, ...]:
    """``unsettled`` read through a call, so the checker does not narrow it."""
    return manifest.unsettled


def session_record(rig: Rig) -> dict[str, Any]:
    document = json.loads((rig.home / "manifest.json").read_text(encoding="utf-8"))
    record = document.get("session")
    assert isinstance(record, dict)
    return record


def lock_is_free(rig: Rig) -> bool:
    probe = FileLock(rig.home / "session.lock")
    if not probe.try_acquire():
        return False
    probe.release()
    return True


def test_the_running_record_is_saved_before_open_session_returns(tmp_path: Path) -> None:
    rig = Rig(tmp_path)
    manifest = IntegrityManifest(rig.home, rig.root)
    manifest.open_session("ses_a")
    assert holds(manifest)
    assert manifest.session_running()
    assert session_record(rig) == {"id": "ses_a", "state": "running", "jobs": False}
    assert not lock_is_free(rig)
    manifest.close_session(jobs_running=True)
    assert not holds(manifest)
    assert session_record(rig) == {"id": "ses_a", "state": "ended", "jobs": True}
    assert lock_is_free(rig)


def test_opening_twice_keeps_the_first_record(tmp_path: Path) -> None:
    rig = Rig(tmp_path)
    manifest = IntegrityManifest(rig.home, rig.root)
    manifest.open_session("ses_a")
    manifest.open_session("ses_b")  # already held: nothing happens
    assert session_record(rig)["id"] == "ses_a"
    manifest.close_session(jobs_running=False)


def test_closing_a_lease_never_taken_writes_nothing(tmp_path: Path) -> None:
    rig = Rig(tmp_path)
    holder = IntegrityManifest(rig.home, rig.root)
    holder.open_session("ses_a")
    refused = IntegrityManifest(rig.home, rig.root)
    refused.open_session("ses_b")
    assert not holds(refused)
    assert refused.session_running()  # the other one holds it
    assert OTHER in refused.unsettled
    refused.close_session(jobs_running=True)  # REFUSED: the record is not this one's
    assert session_record(rig) == {"id": "ses_a", "state": "running", "jobs": False}
    assert not lock_is_free(rig)
    holder.close_session(jobs_running=False)
    idle = IntegrityManifest(rig.home, rig.root)
    idle.close_session(jobs_running=True)  # IDLE: nothing to close
    assert session_record(rig) == {"id": "ses_a", "state": "ended", "jobs": False}


def test_a_refused_holder_takes_the_lease_once_it_is_free(tmp_path: Path) -> None:
    rig = Rig(tmp_path)
    holder = IntegrityManifest(rig.home, rig.root)
    holder.open_session("ses_a")
    waiting = IntegrityManifest(rig.home, rig.root)
    waiting.open_session("ses_b")
    waiting.open_session("ses_b")  # refused again: stays refused
    assert reasons(waiting) == (OTHER,)
    holder.close_session(jobs_running=False)
    waiting.open_session("ses_b")
    assert holds(waiting)
    assert reasons(waiting) == ()
    assert session_record(rig)["id"] == "ses_b"
    waiting.close_session(jobs_running=False)


def test_a_released_holder_may_open_again(tmp_path: Path) -> None:
    rig = Rig(tmp_path)
    manifest = IntegrityManifest(rig.home, rig.root)
    manifest.open_session("ses_a")
    manifest.close_session(jobs_running=False)
    manifest.open_session("ses_b")
    assert holds(manifest)
    assert session_record(rig) == {"id": "ses_b", "state": "running", "jobs": False}
    manifest.close_session(jobs_running=False)


def test_unsettled_before_open_counts_only_the_taint(tmp_path: Path) -> None:
    rig = Rig(tmp_path)
    manifest = IntegrityManifest(rig.home, rig.root)
    assert reasons(manifest) == ()
    manifest.mark_tainted(True)
    assert reasons(manifest) == ("the previous session was tainted",)


def test_a_close_that_cannot_save_still_gives_the_lock_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig = Rig(tmp_path)
    manifest = IntegrityManifest(rig.home, rig.root)
    manifest.open_session("ses_a")

    def broken() -> None:
        raise OSError("disk full")

    monkeypatch.setattr(manifest, "_write", broken)
    with pytest.raises(OSError, match="disk full"):
        manifest.close_session(jobs_running=False)
    assert not holds(manifest)
    assert lock_is_free(rig)
    # The record still says running: the next session knows this one did not end cleanly.
    later = IntegrityManifest(rig.home, rig.root)
    later.open_session("ses_b")
    assert UNCLEAN in later.unsettled
    later.close_session(jobs_running=False)


def test_a_holder_that_dies_leaves_a_running_record(tmp_path: Path) -> None:
    rig = Rig(tmp_path)
    crashed = IntegrityManifest(rig.home, rig.root)
    crashed.open_session("ses_a")
    # The process dies: the operating system drops the lock, the record stays.
    lock = crashed._lease_lock  # private: only the holder's death releases it otherwise
    assert lock is not None
    lock.release()
    later = IntegrityManifest(rig.home, rig.root)
    later.open_session("ses_b")
    assert holds(later)
    assert UNCLEAN in later.unsettled
    later.close_session(jobs_running=False)


class _OverlappingClose:
    """A proxy for the lease machine: the first move to RELEASED runs a second close first.

    This is the interleaving of two overlapping ``close_session`` calls on one object:
    the outer one has swapped the lock out of ``_lease_lock``, then the inner one
    runs to its end (it finds no lock), then the outer one goes on.
    """

    def __init__(self, manifest: IntegrityManifest, machine: Any) -> None:
        self._manifest = manifest
        self._machine = machine
        self.fired = False

    def _maybe_overlap(self, to: SessionLeaseState) -> None:
        if not self.fired and to is SessionLeaseState.RELEASED:
            self.fired = True
            self._manifest.close_session(jobs_running=False)

    def can(self, to: SessionLeaseState) -> bool:
        self._maybe_overlap(to)
        result: bool = self._machine.can(to)
        return result

    def transition(self, to: SessionLeaseState, *, reason: str | None = None) -> None:
        self._maybe_overlap(to)
        self._machine.transition(to, reason=reason)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._machine, name)


def test_overlapping_closes_release_the_lock_and_do_not_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig = Rig(tmp_path)
    manifest = IntegrityManifest(rig.home, rig.root)
    manifest.open_session("ses_a")
    proxy = _OverlappingClose(manifest, manifest._lease)  # private: forcing the interleaving
    monkeypatch.setattr(manifest, "_lease", proxy)
    manifest.close_session(jobs_running=False)
    assert proxy.fired
    assert not holds(manifest)
    assert lock_is_free(rig)
    assert session_record(rig) == {"id": "ses_a", "state": "ended", "jobs": False}
    manifest.close_session(jobs_running=False)  # a third close is harmless too
    assert lock_is_free(rig)
