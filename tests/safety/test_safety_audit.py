"""The hash-chained audit log: appending, rotation, crash recovery and tamper checks."""

import hashlib
import json
import threading
from datetime import timedelta
from pathlib import Path

import pytest
from safety_fixtures import run_python

from atrox.core import FakeClock, canonical_json
from atrox.safety import (
    ARCHIVE_ACTION,
    GENESIS_HASH,
    RECOVERY_ACTION,
    Actor,
    ArchivePolicy,
    ArchiveReport,
    AuditError,
    AuditLog,
    AuditOptions,
    AuditRecord,
    Decision,
    IssueKind,
    LockTimeout,
    VerifyReport,
)
from atrox.safety._lock import FileLock, locked


@pytest.fixture
def log(tmp_path: Path) -> AuditLog:
    return AuditLog(tmp_path / "home" / "audit", clock=FakeClock(), workspace_id="ws_test")


def fill(log: AuditLog, count: int, start: int = 0) -> list[AuditRecord]:
    return [
        log.append(
            actor=Actor.AGENT,
            action="tool.bash",
            target=f"echo {number}",
            decision=Decision.ALLOW,
            session_id="ses_1",
            rule_id="allow-shell-in-sandbox",
            details={"n": number, "argv": ["echo", str(number)]},
        )
        for number in range(start, start + count)
    ]


def segments(log: AuditLog) -> list[Path]:
    return sorted(log.directory.glob("audit-*.jsonl"))


def lines(path: Path) -> list[bytes]:
    return path.read_bytes().splitlines(keepends=True)


def kinds(report: VerifyReport) -> set[IssueKind]:
    return {issue.kind for issue in report.issues}


def notes(report: VerifyReport) -> set[IssueKind]:
    return {issue.kind for issue in report.recovered}


# --- the format ----------------------------------------------------------------------


def test_records_are_chained_canonical_json(log: AuditLog) -> None:
    first = log.append(
        actor=Actor.USER,
        action="approval",
        target="git push origin main",
        decision=Decision.ALLOW,
        session_id="ses_1",
        approver="user",
        details={
            "prompt": "Push to origin?",
            "unicode": "é☃",
            "nested": {"b": 1, "a": [1.5, None]},
        },
    )
    second = log.append(
        actor=Actor.RULE, action="policy.decision", decision=Decision.DENY, rule_id="deny-rm"
    )

    assert (first.seq, first.prev_hash) == (1, GENESIS_HASH)
    assert (second.seq, second.prev_hash) == (2, first.hash)
    assert first.ts == "2026-01-01T00:00:00.000000+00:00"

    raw = lines(segments(log)[0])
    assert len(raw) == 2
    for line, record in zip(raw, (first, second), strict=True):
        data = json.loads(line)
        assert sorted(data) == [
            "action",
            "actor",
            "approver",
            "decision",
            "details",
            "hash",
            "prev_hash",
            "rule_id",
            "seq",
            "session_id",
            "target",
            "ts",
            "workspace_id",
        ]
        assert line == canonical_json(data).encode() + b"\n"
        # The hash is SHA-256 over the canonical JSON of the record without `hash`.
        unsigned = {key: value for key, value in data.items() if key != "hash"}
        assert data["hash"] == hashlib.sha256(canonical_json(unsigned).encode()).hexdigest()
        assert data["hash"] == record.hash

    assert second.actor is Actor.RULE
    assert second.decision is Decision.DENY
    assert (second.rule_id, second.approver, second.session_id, second.details) == (
        "deny-rm",
        None,
        None,
        {},
    )
    assert list(log.records()) == [first, second]
    head = log.head()
    assert head is not None
    assert (head.seq, head.hash, head.file) == (2, second.hash, "audit-000001.jsonl")
    assert head.offset == segments(log)[0].stat().st_size

    report = log.verify()
    assert report == VerifyReport(ok=True, records=2, last_seq=2, last_hash=second.hash)


def test_empty_log_verifies(log: AuditLog) -> None:
    assert log.verify() == VerifyReport(ok=True, records=0, last_seq=0, last_hash=GENESIS_HASH)
    assert log.head() is None
    assert list(log.records()) == []


def test_details_must_be_json(log: AuditLog) -> None:
    with pytest.raises(AuditError, match="serialisable"):
        log.append(actor=Actor.AGENT, action="x", details={"bad": {1, 2}})  # type: ignore[dict-item]
    with pytest.raises(AuditError):
        log.append(actor=Actor.AGENT, action="x", details={"nan": float("nan")})
    assert log.verify().records == 0


def test_a_new_object_continues_the_same_chain(log: AuditLog) -> None:
    fill(log, 2)
    again = AuditLog(log.directory, clock=FakeClock())
    third = again.append(actor=Actor.HOOK, action="hook.pre_tool")
    assert third.seq == 3
    assert again.verify().ok


# --- tampering -----------------------------------------------------------------------


def test_edited_record_is_detected(log: AuditLog) -> None:
    fill(log, 5)
    path = segments(log)[0]
    path.write_bytes(path.read_bytes().replace(b"echo 2", b"rm -rf"))
    report = log.verify()
    assert not report.ok
    assert kinds(report) == {IssueKind.HASH_MISMATCH}
    assert [(issue.line, issue.seq) for issue in report.issues] == [(3, 3)]


def test_edit_with_recomputed_hash_breaks_the_chain(log: AuditLog) -> None:
    fill(log, 5)
    path = segments(log)[0]
    raw = lines(path)
    data = json.loads(raw[2])
    data["decision"] = "deny"
    del data["hash"]
    data["hash"] = hashlib.sha256(canonical_json(data).encode()).hexdigest()
    raw[2] = canonical_json(data).encode() + b"\n"
    path.write_bytes(b"".join(raw))

    report = log.verify()
    assert kinds(report) == {IssueKind.CHAIN_BROKEN}
    assert [issue.seq for issue in report.issues] == [4]


def test_rewriting_the_last_record_disagrees_with_the_head(log: AuditLog) -> None:
    fill(log, 3)
    path = segments(log)[0]
    raw = lines(path)
    data = json.loads(raw[-1])
    data["target"] = "something else"
    del data["hash"]
    data["hash"] = hashlib.sha256(canonical_json(data).encode()).hexdigest()
    raw[-1] = canonical_json(data).encode() + b"\n"
    path.write_bytes(b"".join(raw))
    assert kinds(log.verify()) == {IssueKind.HEAD_MISMATCH}


def test_deleted_record_is_detected(log: AuditLog) -> None:
    fill(log, 5)
    path = segments(log)[0]
    raw = lines(path)
    path.write_bytes(b"".join(raw[:2] + raw[3:]))
    report = log.verify()
    assert kinds(report) == {IssueKind.SEQ_GAP}
    assert report.issues[0].seq == 4


def test_deleted_first_record_is_detected(log: AuditLog) -> None:
    fill(log, 3)
    path = segments(log)[0]
    path.write_bytes(b"".join(lines(path)[1:]))
    assert kinds(log.verify()) == {IssueKind.MISSING_START}


def test_reordered_records_are_detected(log: AuditLog) -> None:
    fill(log, 5)
    path = segments(log)[0]
    raw = lines(path)
    raw[1], raw[2] = raw[2], raw[1]
    path.write_bytes(b"".join(raw))
    report = log.verify()
    assert IssueKind.SEQ_ORDER in kinds(report)
    assert not report.ok


def test_duplicated_record_is_detected(log: AuditLog) -> None:
    fill(log, 3)
    path = segments(log)[0]
    raw = lines(path)
    path.write_bytes(b"".join([raw[0], raw[1], raw[1], raw[2]]))
    assert IssueKind.SEQ_ORDER in kinds(log.verify())


def test_truncation_is_detected_by_the_head_file(log: AuditLog) -> None:
    fill(log, 5)
    path = segments(log)[0]
    path.write_bytes(b"".join(lines(path)[:3]))
    report = log.verify()
    assert kinds(report) == {IssueKind.TRUNCATED}
    assert (report.last_seq, report.records) == (3, 3)

    path.write_bytes(b"")
    assert kinds(log.verify()) == {IssueKind.TRUNCATED}
    path.unlink()
    assert kinds(log.verify()) == {IssueKind.TRUNCATED}


def test_appending_after_truncation_keeps_the_gap_visible_forever(log: AuditLog) -> None:
    fill(log, 5)
    path = segments(log)[0]
    whole = path.read_bytes()
    cut = len(b"".join(lines(path)[:3])) + 10  # in the middle of record 4
    path.write_bytes(whole[:cut])

    after = fill(log, 1, start=99)[0]

    # Seq continues from the head (5): recovery record 6, new record 7.
    assert after.seq == 7
    report = log.verify()
    assert not report.ok
    assert IssueKind.SEQ_GAP in kinds(report)
    assert IssueKind.MALFORMED in kinds(report)
    recovery = [record for record in log.records() if record.action == RECOVERY_ACTION]
    assert [(r.seq, r.actor, r.details["kind"], r.details["head_seq"]) for r in recovery] == [
        (6, Actor.SYSTEM, "truncated", 5)
    ]
    # Still reported after any number of further appends.
    fill(log, 3)
    assert IssueKind.SEQ_GAP in kinds(log.verify())


def test_missing_or_edited_head_is_detected(log: AuditLog) -> None:
    fill(log, 3)
    head = log.directory / "head.json"
    original = head.read_bytes()

    data = json.loads(original)
    data["hash"] = "f" * 64
    head.write_bytes(canonical_json(data).encode())
    assert kinds(log.verify()) == {IssueKind.HEAD_MISMATCH}

    data = json.loads(original)
    data["seq"] = 1
    head.write_bytes(canonical_json(data).encode())
    assert kinds(log.verify()) == {IssueKind.HEAD_MISMATCH}

    head.write_bytes(b"{not json")
    assert kinds(log.verify()) == {IssueKind.HEAD_MISSING}
    head.unlink()
    assert kinds(log.verify()) == {IssueKind.HEAD_MISSING}

    # Appending still works and says in the chain that the head was gone; that
    # record keeps the log from ever verifying clean again.
    record = fill(log, 1)[0]
    assert record.seq == 5
    recovery = next(r for r in log.records() if r.action == RECOVERY_ACTION)
    assert (recovery.seq, recovery.details["kind"]) == (4, "head_missing")
    report = log.verify()
    assert kinds(report) == {IssueKind.HEAD_MISSING}
    assert report.recovered == ()


def test_garbage_line_is_malformed(log: AuditLog) -> None:
    fill(log, 3)
    path = segments(log)[0]
    raw = lines(path)
    path.write_bytes(b"".join([raw[0], b'{"seq": 2}\n', b"\xff\xfe not text\n", raw[1], raw[2]]))
    report = log.verify()
    assert kinds(report) == {IssueKind.MALFORMED}
    assert [issue.line for issue in report.issues] == [2, 3]


# --- rotation ------------------------------------------------------------------------


def test_rotation_continues_the_chain_across_files(tmp_path: Path) -> None:
    log = AuditLog(tmp_path / "audit", clock=FakeClock(), options=AuditOptions(max_file_bytes=1200))
    records = fill(log, 20)
    files = segments(log)
    assert len(files) > 3
    assert [path.name for path in files[:2]] == ["audit-000001.jsonl", "audit-000002.jsonl"]
    assert all(path.stat().st_size <= 1200 for path in files)

    # The first record of each file points at the last record of the file before.
    previous_last = json.loads(lines(files[0])[-1])
    for path in files[1:]:
        first = json.loads(lines(path)[0])
        assert first["prev_hash"] == previous_last["hash"]
        assert first["seq"] == previous_last["seq"] + 1
        previous_last = json.loads(lines(path)[-1])

    report = log.verify()
    assert report.ok
    assert (report.records, report.last_hash) == (20, records[-1].hash)
    assert list(log.records()) == records
    head = log.head()
    assert head is not None
    assert head.file == files[-1].name

    # A missing segment in the middle is a gap; a missing last segment is truncation.
    middle = files[1].read_bytes()
    files[1].unlink()
    assert kinds(log.verify()) == {IssueKind.SEQ_GAP}
    files[1].write_bytes(middle)
    assert log.verify().ok
    files[-1].unlink()
    assert kinds(log.verify()) == {IssueKind.TRUNCATED}


def test_a_record_larger_than_the_limit_gets_its_own_file(tmp_path: Path) -> None:
    log = AuditLog(tmp_path / "audit", clock=FakeClock(), options=AuditOptions(max_file_bytes=300))
    log.append(actor=Actor.AGENT, action="small")
    log.append(actor=Actor.AGENT, action="big", details={"blob": "x" * 2000})
    log.append(actor=Actor.AGENT, action="small")
    assert [len(lines(path)) for path in segments(log)] == [1, 1, 1]
    assert log.verify().ok


# --- crashes -------------------------------------------------------------------------


def test_torn_line_is_reported_then_recovered_and_never_hidden(log: AuditLog) -> None:
    records = fill(log, 3)
    path = segments(log)[0]
    torn = b'{"action":"tool.write","actor":"agent","approver":null,"deci'
    with path.open("ab") as handle:
        handle.write(torn)

    # Before anything else is appended: an error, clearly named.
    report = log.verify()
    assert not report.ok
    assert kinds(report) == {IssueKind.TORN_TAIL}
    assert (report.records, report.last_seq) == (3, 3)
    assert report.issues[0].line == 4

    # The next append closes the torn line, records the damage, then writes.
    after = fill(log, 1, start=7)[0]
    assert after.seq == 5
    recovery = list(log.records())[3]
    assert (recovery.seq, recovery.action, recovery.actor) == (4, RECOVERY_ACTION, Actor.SYSTEM)
    assert recovery.prev_hash == records[-1].hash
    assert recovery.details == {
        "kind": "torn_tail",
        "file": path.name,
        "offset": len(b"".join(lines(path)[:3])),
        "bytes": len(torn),
        "sha256": hashlib.sha256(torn).hexdigest(),
    }
    # The torn bytes are still in the file, on a line of their own.
    assert lines(path)[3] == torn + b"\n"

    report = log.verify()
    assert report.ok
    assert notes(report) == {IssueKind.RECOVERED_TORN_WRITE}
    assert [(note.file, note.line) for note in report.recovered] == [(path.name, 4)]
    assert report.records == 5

    # Garbage that only *claims* to be a recovered torn write is still an error.
    raw = lines(path)
    raw[3] = b'{"action":"something else entirely"\n'
    path.write_bytes(b"".join(raw))
    assert kinds(log.verify()) == {IssueKind.MALFORMED}


def test_complete_record_without_newline_is_adopted(log: AuditLog) -> None:
    fill(log, 2)
    path = segments(log)[0]
    head = (log.directory / "head.json").read_bytes()
    third = fill(log, 1)[0]
    # Simulate: the record's bytes reached the disk except the newline; head not moved.
    path.write_bytes(path.read_bytes()[:-1])
    (log.directory / "head.json").write_bytes(head)

    fourth = fill(log, 1)[0]
    assert (fourth.seq, fourth.prev_hash) == (4, third.hash)
    report = log.verify()
    assert report.ok
    assert report.recovered == ()


def test_crash_between_record_and_head_is_tolerated_and_noted(log: AuditLog) -> None:
    fill(log, 2)
    head = (log.directory / "head.json").read_bytes()
    third = fill(log, 1)[0]
    (log.directory / "head.json").write_bytes(head)  # the head update was lost

    report = log.verify()
    assert report.ok
    assert notes(report) == {IssueKind.HEAD_BEHIND}
    assert report.last_seq == 3

    fourth = fill(log, 1)[0]
    assert (fourth.seq, fourth.prev_hash) == (4, third.hash)
    report = log.verify()
    assert report.ok
    assert report.recovered == ()


def test_crash_during_rotation_is_tolerated(tmp_path: Path) -> None:
    log = AuditLog(tmp_path / "audit", clock=FakeClock(), options=AuditOptions(max_file_bytes=400))
    fill(log, 1)
    head = (log.directory / "head.json").read_bytes()
    second = fill(log, 1)[0]
    assert len(segments(log)) == 2
    (log.directory / "head.json").write_bytes(head)

    assert notes(log.verify()) == {IssueKind.HEAD_BEHIND}
    third = fill(log, 1)[0]
    assert (third.seq, third.prev_hash) == (3, second.hash)
    assert log.verify().ok


def test_head_more_than_one_record_behind_is_an_error(log: AuditLog) -> None:
    fill(log, 1)
    head = (log.directory / "head.json").read_bytes()
    fill(log, 2)
    (log.directory / "head.json").write_bytes(head)
    assert kinds(log.verify()) == {IssueKind.HEAD_MISMATCH}


# --- concurrency ---------------------------------------------------------------------


def test_lock_timeout(tmp_path: Path) -> None:
    log = AuditLog(tmp_path / "audit", clock=FakeClock(), options=AuditOptions(lock_timeout_s=0.1))
    fill(log, 1)
    held = FileLock(log.directory / "lock")
    assert held.try_acquire()
    try:
        with pytest.raises(LockTimeout):
            fill(log, 1)
        with pytest.raises(LockTimeout):
            log.verify()
    finally:
        held.release()
    held.release()  # releasing twice is harmless
    assert fill(log, 1)[0].seq == 2


def test_threads_in_one_process_take_turns(log: AuditLog) -> None:
    workers = [threading.Thread(target=fill, args=(log, 20, base)) for base in (0, 100, 200)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    report = log.verify()
    assert report.ok
    assert report.records == 60


_HOLDER = """
import sys, time
from pathlib import Path
from atrox.safety._lock import FileLock

lock = FileLock(Path(sys.argv[1]))
assert lock.try_acquire()
print("locked", flush=True)
time.sleep(float(sys.argv[2]))
"""

_APPENDER = """
import sys
from pathlib import Path
from atrox.core import SystemClock
from atrox.safety import Actor, AuditLog, AuditOptions

log = AuditLog(Path(sys.argv[1]), clock=SystemClock(), workspace_id=sys.argv[2],
               options=AuditOptions(max_file_bytes=4000))
for number in range(int(sys.argv[3])):
    log.append(actor=Actor.AGENT, action="tool.bash", session_id=sys.argv[2], details={"n": number})
"""


def test_lock_excludes_another_process_and_dies_with_it(tmp_path: Path) -> None:
    path = tmp_path / "store" / "lock"
    holder = run_python(_HOLDER, str(path), "60")
    try:
        assert holder.stdout is not None
        assert holder.stdout.readline().strip() == b"locked"
        mine = FileLock(path)
        assert not mine.try_acquire()
        with pytest.raises(LockTimeout), locked(path, 0.2):
            pytest.fail("the lock was taken twice")
    finally:
        holder.kill()
        holder.communicate()
    # The holder was killed without releasing: the lock is free, nothing is stale.
    with locked(path, 10.0):
        assert not FileLock(path).try_acquire()
    again = FileLock(path)
    assert again.try_acquire()
    assert again.try_acquire()  # already held: still true
    states = [again.held]
    again.release()
    states.append(again.held)
    assert states == [True, False]


def test_two_processes_append_to_one_chain(tmp_path: Path) -> None:
    directory = tmp_path / "audit"
    count = 40
    workers = [run_python(_APPENDER, str(directory), name, str(count)) for name in ("p1", "p2")]
    for worker in workers:
        _, stderr = worker.communicate(timeout=180)
        assert worker.returncode == 0, stderr.decode("utf-8", "replace")

    log = AuditLog(directory, clock=FakeClock())
    report = log.verify()
    assert report.ok, report.issues
    assert report.records == 2 * count
    assert report.recovered == ()
    records = list(log.records())
    assert [record.seq for record in records] == list(range(1, 2 * count + 1))
    for name in ("p1", "p2"):
        mine = [record.details["n"] for record in records if record.session_id == name]
        assert mine == list(range(count))
    assert len(segments(log)) > 1


# --- one chain per home, workspace ids -----------------------------------------------


def test_one_chain_for_all_workspaces_each_record_names_its_own(tmp_path: Path) -> None:
    directory = tmp_path / "home" / "audit"
    clock = FakeClock()
    one = AuditLog(directory, clock=clock, workspace_id="aaaa")
    two = AuditLog(directory, clock=clock, workspace_id="bbbb")
    first = one.append(actor=Actor.AGENT, action="tool.write")
    second = two.append(actor=Actor.AGENT, action="tool.write")
    third = one.append(actor=Actor.AGENT, action="tool.bash")

    assert [r.workspace_id for r in (first, second, third)] == ["aaaa", "bbbb", "aaaa"]
    assert (second.seq, second.prev_hash, third.prev_hash) == (2, first.hash, second.hash)
    assert json.loads(lines(segments(one)[0])[1])["workspace_id"] == "bbbb"
    # The id is covered by the hash like every other field.
    path = segments(one)[0]
    path.write_bytes(path.read_bytes().replace(b'"bbbb"', b'"aaaa"'))
    assert kinds(AuditLog(directory, clock=clock).verify()) == {IssueKind.HASH_MISMATCH}


# --- archiving -----------------------------------------------------------------------


def small_log(tmp_path: Path, clock: FakeClock | None = None) -> AuditLog:
    return AuditLog(
        tmp_path / "audit",
        clock=clock if clock is not None else FakeClock(),
        workspace_id="ws_test",
        options=AuditOptions(max_file_bytes=1200),
    )


def test_nothing_is_archived_unless_asked_and_due(tmp_path: Path) -> None:
    clock = FakeClock()
    log = small_log(tmp_path, clock)
    assert log.archive() == ArchiveReport()  # empty log
    fill(log, 10)
    live = [path.name for path in segments(log)]

    assert log.archive(ArchivePolicy(max_bytes=10**9)) == ArchiveReport()
    assert log.archive(ArchivePolicy(max_age=timedelta(days=30))) == ArchiveReport()
    assert [path.name for path in segments(log)] == live
    assert not (log.directory / "archive").exists()

    clock.advance(31 * 86400)
    report = log.archive(ArchivePolicy(max_age=timedelta(days=30)))
    assert list(report.files) == live
    fill(log, 10)
    assert log.archive(ArchivePolicy(max_bytes=2000)).files != ()
    assert log.verify().ok


def test_archive_moves_segments_and_verify_still_covers_everything(tmp_path: Path) -> None:
    log = small_log(tmp_path)
    before = fill(log, 10)
    old = [path.name for path in segments(log)]

    report = log.archive()

    link = report.link
    assert link is not None
    assert list(report.files) == old
    assert sorted(p.name for p in (log.directory / "archive").iterdir()) == old
    # The live log is one new file that starts with the link to the old chain head.
    (live,) = segments(log)
    assert live.name > old[-1]
    assert json.loads(lines(live)[0])["hash"] == link.hash
    assert (link.seq, link.prev_hash, link.action, link.actor) == (
        11,
        before[-1].hash,
        ARCHIVE_ACTION,
        Actor.SYSTEM,
    )
    assert link.details == {"through_seq": 10, "through_hash": before[-1].hash, "files": old}
    assert link.workspace_id == "ws_test"

    after = fill(log, 5)
    assert (after[0].seq, after[0].prev_hash) == (12, link.hash)
    report2 = log.verify()
    assert report2.ok
    assert (report2.records, report2.recovered) == (16, ())
    assert [record.seq for record in log.records()] == list(range(1, 17))

    # Tampering inside the archive is still caught.
    victim = log.directory / "archive" / old[1]
    victim.write_bytes(victim.read_bytes().replace(b"tool.bash", b"tool.rmrf", 1))
    assert kinds(log.verify()) == {IssueKind.HASH_MISMATCH}


def test_live_log_verifies_when_the_archive_is_stored_elsewhere(tmp_path: Path) -> None:
    log = small_log(tmp_path)
    fill(log, 10)
    log.archive()
    fill(log, 5)
    archive = log.directory / "archive"
    moved = tmp_path / "cold-storage"
    archive.rename(moved)

    report = log.verify()
    assert report.ok
    assert notes(report) == {IssueKind.ARCHIVE_ABSENT}
    assert (report.records, report.last_seq) == (6, 16)

    # Without the archive, tampering with the live part is still caught...
    live = segments(log)[0]
    intact = live.read_bytes()
    live.write_bytes(b"".join(lines(live)[1:]))  # drop the link record
    assert IssueKind.MISSING_START in kinds(log.verify())
    live.write_bytes(intact.replace(b"tool.bash", b"tool.rmrf", 1))
    assert kinds(log.verify()) == {IssueKind.HASH_MISMATCH}
    live.write_bytes(intact)

    # ...and a link record that does not name its predecessor is not accepted.
    data = json.loads(lines(live)[0])
    data["details"]["through_hash"] = "0" * 64
    del data["hash"]
    data["hash"] = hashlib.sha256(canonical_json(data).encode()).hexdigest()
    live.write_bytes(canonical_json(data).encode() + b"\n" + b"".join(lines(live)[1:]))
    assert IssueKind.MISSING_START in kinds(log.verify())

    # Put the archive back: the whole chain verifies again, with no note.
    live.write_bytes(intact)
    moved.rename(archive)
    assert log.verify() == VerifyReport(
        ok=True, records=16, last_seq=16, last_hash=log.verify().last_hash
    )


def test_a_partly_missing_archive_is_a_gap(tmp_path: Path) -> None:
    log = small_log(tmp_path)
    fill(log, 10)
    report = log.archive()
    (log.directory / "archive" / report.files[1]).unlink()
    assert kinds(log.verify()) == {IssueKind.SEQ_GAP}


def test_repeated_archiving_and_a_crash_between_link_and_move(tmp_path: Path) -> None:
    log = small_log(tmp_path)
    fill(log, 6)
    first = log.archive()
    fill(log, 6)
    # Simulate a crash after the link record was written but before any file moved:
    # write the link by archiving, then move the files back.
    second = log.archive()
    for name in second.files:
        (log.directory / "archive" / name).rename(log.directory / name)
    assert log.verify().ok

    fill(log, 2)
    third = log.archive()
    assert set(second.files) < set(third.files)
    report = log.verify()
    assert report.ok
    assert report.records == 6 + 1 + 6 + 1 + 2 + 1
    archived = sorted(p.name for p in (log.directory / "archive").iterdir())
    assert archived == sorted({*first.files, *third.files})
    assert len(segments(log)) == 1


# --- review finding: truncation plus a deleted head must not heal ---------------------


def test_truncating_the_log_and_deleting_the_head_stays_an_error(log: AuditLog) -> None:
    fill(log, 10)
    path = segments(log)[0]
    path.write_bytes(b"".join(lines(path)[:4]))
    (log.directory / "head.json").unlink()
    assert kinds(log.verify()) == {IssueKind.HEAD_MISSING}

    # Appending must keep working (the log is always on) but must not launder the cut.
    after = fill(log, 1)[0]
    assert after.seq == 6
    report = log.verify()
    assert not report.ok
    assert kinds(report) == {IssueKind.HEAD_MISSING}
    assert [issue.seq for issue in report.issues] == [5]

    fill(log, 5)
    log.archive()
    fill(log, 2)
    assert kinds(log.verify()) == {IssueKind.HEAD_MISSING}


def test_truncation_recovery_record_is_an_error_by_itself(log: AuditLog) -> None:
    fill(log, 5)
    path = segments(log)[0]
    path.write_bytes(b"".join(lines(path)[:3]))
    fill(log, 1)
    report = log.verify()
    assert {IssueKind.SEQ_GAP, IssueKind.TRUNCATED} <= kinds(report)


def test_crash_during_the_very_first_append_is_the_only_headless_start(log: AuditLog) -> None:
    first = fill(log, 1)[0]
    (log.directory / "head.json").unlink()  # the first head was never written

    second = fill(log, 1)[0]
    assert (second.seq, list(log.records())[1].details["kind"]) == (3, "head_missing")
    report = log.verify()
    assert report.ok
    assert notes(report) == {IssueKind.RECOVERY_RECORD}
    assert first.seq == 1
