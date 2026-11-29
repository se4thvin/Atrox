"""The snapshot store, exercised with a real git on temporary workspaces.

No Docker, network or model: git runs on the host through the sandbox layer's
process runner, exactly as it does in production.
"""

import asyncio
import os
import shutil
import sys
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from safety_fixtures import (
    RecordingRunner,
    Tree,
    make_store,
    read_tree,
    run_python,
    user_git,
    write,
)

from atrox.core import FakeClock, SessionId, ToolCallId, TurnId
from atrox.safety import (
    LockTimeout,
    NothingToUndo,
    RetentionPolicy,
    Snapshot,
    SnapshotError,
    SnapshotId,
    SnapshotKind,
    SnapshotMeta,
    SnapshotNotFound,
    SnapshotOptions,
    SnapshotStore,
    store_dir_for,
    undo_targets,
    workspace_id_for,
)
from atrox.safety._lock import FileLock
from atrox.sandbox import ProcessResult

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git on PATH")

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="POSIX file modes and symlinks")

BINARY = bytes(range(256)) * 8 + b"\r\n\x00tail\r\n"


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    path = tmp_path / "ws"
    path.mkdir()
    return path


@pytest.fixture
def home(tmp_path: Path) -> Path:
    return tmp_path / "home"


@pytest.fixture
def store(workspace: Path, home: Path) -> SnapshotStore:
    return make_store(workspace, home)


async def step(
    store: SnapshotStore, reason: str = "step", session: str | None = None
) -> SnapshotId:
    meta = SnapshotMeta(session_id=SessionId(session) if session is not None else None)
    return await store.snapshot(reason, meta)


# --- round trips ---------------------------------------------------------------------


async def test_restore_brings_back_edits_deletions_and_removes_new_files(
    store: SnapshotStore, workspace: Path
) -> None:
    write(workspace, {"a.txt": "one\n", "dir/b.txt": "two\n", "dir/deep/c.txt": "three\n"})
    before = read_tree(workspace)
    first = await step(store)

    write(workspace, {"a.txt": "changed\n", "new.txt": "new\n", "other/x.txt": "x\n"})
    (workspace / "dir" / "b.txt").unlink()
    shutil.rmtree(workspace / "dir" / "deep")

    result = await store.restore(first)

    assert read_tree(workspace) == before
    assert not (workspace / "other").exists()
    assert result.restored == first


async def test_restore_is_itself_undoable(store: SnapshotStore, workspace: Path) -> None:
    write(workspace, {"a.txt": "one\n"})
    first = await step(store)
    write(workspace, {"a.txt": "two\n", "b.txt": "b\n"})
    later = read_tree(workspace)

    result = await store.restore(first)
    assert read_tree(workspace) == {"a.txt": b"one\n"}
    await store.restore(result.undo_snapshot)

    assert read_tree(workspace) == later


async def test_rename_round_trip(store: SnapshotStore, workspace: Path) -> None:
    write(workspace, {"old/name.txt": "content\n", "keep.txt": "k\n"})
    before = read_tree(workspace)
    first = await step(store)

    (workspace / "new").mkdir()
    (workspace / "old" / "name.txt").rename(workspace / "new" / "renamed.txt")
    (workspace / "old").rmdir()

    await store.restore(first)
    assert read_tree(workspace) == before


async def test_binary_and_line_endings_are_stored_byte_for_byte(
    store: SnapshotStore, workspace: Path
) -> None:
    # The workspace asks git to convert line endings and run a filter; the shadow
    # store must ignore both and keep the exact bytes.
    files: dict[str, bytes | str] = {
        ".gitattributes": "* text=auto eol=lf\n*.dat filter=lfs\n*.txt ident\n",
        "blob.bin": BINARY,
        "crlf.txt": b"line one\r\nline two\r\n$Id$\r\n",
        "mixed.txt": b"unix\nwindows\r\nold mac\r",
        "data.dat": b"\x00\x01\r\n\x02",
        "empty": b"",
        "sp ace/uni\u00e7ode \u2603.txt": "snow\n",
    }
    write(workspace, files)
    before = read_tree(workspace)
    first = await step(store)

    for name in files:
        if name != ".gitattributes":
            (workspace / name).write_bytes(b"overwritten\n")

    await store.restore(first)
    assert read_tree(workspace) == before


@posix_only
async def test_executable_bit_round_trip(store: SnapshotStore, workspace: Path) -> None:
    write(workspace, {"run.sh": "#!/bin/sh\n", "plain.txt": "x\n"})
    (workspace / "run.sh").chmod(0o755)
    first = await step(store)

    (workspace / "run.sh").chmod(0o644)
    (workspace / "plain.txt").chmod(0o755)
    second = await step(store)
    assert [change.path for change in (await store.diff(first, second)).files] == [
        "plain.txt",
        "run.sh",
    ]

    await store.restore(first)
    assert os.access(workspace / "run.sh", os.X_OK)
    assert not os.access(workspace / "plain.txt", os.X_OK)


@posix_only
async def test_symlinks_are_stored_as_links_and_never_followed(
    store: SnapshotStore, workspace: Path, tmp_path: Path
) -> None:
    outside = tmp_path / "outside"
    write(outside, {"secret.txt": "TOP-SECRET-CONTENT\n"})
    write(workspace, {"real.txt": "real\n"})
    empty = await step(store)
    (workspace / "to_file").symlink_to("real.txt")
    (workspace / "to_outside").symlink_to(outside)
    (workspace / "dangling").symlink_to("nowhere")
    before = read_tree(workspace)
    first = await step(store)

    diff = await store.diff(empty, first)
    assert sorted(change.path for change in diff.files) == ["dangling", "to_file", "to_outside"]
    assert "TOP-SECRET" not in diff.patch
    assert "new file mode 120000" in diff.patch

    for name in ("to_file", "to_outside", "dangling"):
        (workspace / name).unlink()
    write(workspace, {"to_file": "now a plain file\n"})
    await store.restore(first)
    assert read_tree(workspace) == before

    # Going back to the state without the links removes the links, not their targets.
    await store.restore(empty)
    assert read_tree(workspace) == {"real.txt": b"real\n"}
    assert (outside / "secret.txt").read_text() == "TOP-SECRET-CONTENT\n"


# --- the user's own repositories -----------------------------------------------------


async def test_user_repository_is_never_touched(
    store: SnapshotStore, workspace: Path, home: Path
) -> None:
    write(workspace, {"tracked.txt": "v1\n", ".gitignore": "ignored.log\n"})
    user_git(workspace, "init", "-q")
    user_git(workspace, "add", "-A")
    user_git(workspace, "commit", "-q", "-m", "first")
    write(workspace, {"staged.txt": "staged\n"})
    user_git(workspace, "add", "staged.txt")

    def user_state() -> dict[str, bytes]:
        return {
            path.relative_to(workspace).as_posix(): path.read_bytes()
            for path in sorted((workspace / ".git").rglob("*"))
            if path.is_file()
        }

    git_before = user_state()
    status_before = user_git(workspace, "status", "--porcelain")
    git_after_status = user_state()  # the user's own `status` may refresh their index

    first = await step(store)
    write(workspace, {"tracked.txt": "v2\n", "agent.txt": "made by the agent\n"})
    await step(store)
    await store.restore(first)

    assert user_state() in (git_before, git_after_status)
    assert user_git(workspace, "status", "--porcelain") == status_before
    assert (workspace / "tracked.txt").read_bytes() == b"v1\n"
    assert not (workspace / "agent.txt").exists()
    # The shadow repository is elsewhere, and leaves nothing behind in the workspace.
    assert store.store_dir == store_dir_for(home, workspace)
    assert store.store_dir.name == workspace_id_for(workspace)
    assert not store.store_dir.is_relative_to(workspace)
    assert sorted(os.listdir(workspace)) == [
        ".git",
        ".gitignore",
        "staged.txt",
        "tracked.txt",
    ]


async def test_nested_repositories_are_captured_as_files(
    store: SnapshotStore, workspace: Path
) -> None:
    write(
        workspace,
        {
            "top.txt": "top\n",
            "with_commit/a.txt": "a1\n",
            "with_commit/inner/b.txt": "b1\n",
            "no_commit/c.txt": "c1\n",
        },
    )
    user_git(workspace / "with_commit" / "inner", "init", "-q")
    user_git(workspace / "with_commit", "init", "-q")
    user_git(workspace / "with_commit", "add", "a.txt")
    user_git(workspace / "with_commit", "commit", "-q", "-m", "inner commit")
    user_git(workspace / "no_commit", "init", "-q")
    (workspace / "empty_repo").mkdir()
    user_git(workspace / "empty_repo", "init", "-q")
    before = read_tree(workspace)
    head_before = user_git(workspace / "with_commit", "rev-parse", "HEAD")

    first = await step(store)
    write(
        workspace,
        {"with_commit/a.txt": "a2\n", "with_commit/inner/b.txt": "b2\n", "no_commit/c.txt": "c2\n"},
    )
    (workspace / "with_commit" / "inner" / "new.txt").write_text("n\n")
    second = await step(store)

    changed = sorted(change.path for change in (await store.diff(first, second)).files)
    assert changed == [
        "no_commit/c.txt",
        "with_commit/a.txt",
        "with_commit/inner/b.txt",
        "with_commit/inner/new.txt",
    ]
    await store.restore(first)
    assert read_tree(workspace) == before
    assert user_git(workspace / "with_commit", "rev-parse", "HEAD") == head_before
    for repo in ("with_commit", "with_commit/inner", "no_commit", "empty_repo"):
        assert (workspace / repo / ".git" / "HEAD").is_file()
    # A third snapshot of the unchanged tree still works with the empty repository.
    third = await step(store)
    assert (await store.diff(first, third)).files == ()


# --- what is left out ----------------------------------------------------------------


async def test_extra_excludes_option(workspace: Path, home: Path) -> None:
    store = make_store(workspace, home, options=SnapshotOptions(excludes=("vendor/",)))
    write(workspace, {"vendor/pkg/index.js": "x\n", "app.js": "y\n"})
    first = await step(store)
    write(workspace, {"vendor/pkg/index.js": "changed\n", "app.js": "changed\n"})
    second = await step(store)
    assert [change.path for change in (await store.diff(first, second)).files] == ["app.js"]


async def test_files_over_the_size_limit_are_left_out_and_left_alone(
    workspace: Path, home: Path
) -> None:
    store = make_store(workspace, home, options=SnapshotOptions(max_file_bytes=1000))
    write(workspace, {"small.txt": "small\n", "model [v1].bin": b"M" * 5000, "grows.txt": "tiny\n"})
    first = await step(store)

    write(workspace, {"small.txt": "edited\n", "model [v1].bin": b"N" * 6000})
    write(workspace, {"grows.txt": b"G" * 4000})
    second = await step(store)
    diff = await store.diff(first, second)
    # The big file never appears; the file that grew past the limit drops out.
    assert sorted(change.path for change in diff.files) == ["grows.txt", "small.txt"]

    # Restoring would have to overwrite `grows.txt`, whose current content is in no
    # snapshot: the store refuses rather than destroy it, and changes nothing.
    with pytest.raises(SnapshotError, match="saved as snap_"):
        await store.restore(first)
    assert (workspace / "grows.txt").read_bytes() == b"G" * 4000
    assert (workspace / "small.txt").read_bytes() == b"edited\n"

    # A person may insist: the restore then goes through, the big content is gone,
    # and everything that was in a snapshot is still recoverable.
    forced = await store.restore(first, force=True)
    assert (workspace / "grows.txt").read_bytes() == b"tiny\n"
    assert (workspace / "small.txt").read_bytes() == b"small\n"
    assert (workspace / "model [v1].bin").read_bytes() == b"N" * 6000
    await store.restore(forced.undo_snapshot)
    assert (workspace / "small.txt").read_bytes() == b"edited\n"
    assert not (workspace / "grows.txt").exists()
    write(workspace, {"grows.txt": b"G" * 4000})

    # Once it is small again it is captured again, and a restore works.
    write(workspace, {"grows.txt": "tiny again\n"})
    third = await step(store)
    assert "grows.txt" in [change.path for change in (await store.diff(second, third)).files]
    await store.restore(first)
    assert (workspace / "grows.txt").read_bytes() == b"tiny\n"
    assert (workspace / "small.txt").read_bytes() == b"small\n"
    assert (workspace / "model [v1].bin").read_bytes() == b"N" * 6000


async def test_no_size_limit(workspace: Path, home: Path) -> None:
    store = make_store(workspace, home, options=SnapshotOptions(max_file_bytes=None))
    write(workspace, {"big.bin": b"B" * 200_000})
    first = await step(store)
    (workspace / "big.bin").unlink()
    await store.restore(first)
    assert (workspace / "big.bin").read_bytes() == b"B" * 200_000


# --- per-path restore ----------------------------------------------------------------


async def test_restore_of_selected_paths(store: SnapshotStore, workspace: Path) -> None:
    write(workspace, {"a.txt": "a1\n", "dir/b.txt": "b1\n", "dir/c.txt": "c1\n", "d.txt": "d1\n"})
    first = await step(store)
    write(
        workspace, {"a.txt": "a2\n", "dir/b.txt": "b2\n", "dir/extra.txt": "e\n", "d.txt": "d2\n"}
    )
    (workspace / "dir" / "c.txt").unlink()

    result = await store.restore(first, ["a.txt", "dir"])

    assert read_tree(workspace) == {
        "a.txt": b"a1\n",
        "dir/b.txt": b"b1\n",
        "dir/c.txt": b"c1\n",
        "d.txt": b"d2\n",
    }
    # ...and can be taken back as a whole.
    await store.restore(result.undo_snapshot)
    assert read_tree(workspace) == {
        "a.txt": b"a2\n",
        "dir/b.txt": b"b2\n",
        "dir/extra.txt": b"e\n",
        "d.txt": b"d2\n",
    }
    # A path restore does not move the undo cursor.
    assert [target.id for target in undo_targets(await store.list())] == [first]


@pytest.mark.parametrize("bad", ["../outside.txt", "/etc/passwd", "a/../../b", "", "C:/x", "."])
async def test_restore_rejects_paths_outside_the_workspace(
    store: SnapshotStore, workspace: Path, bad: str
) -> None:
    write(workspace, {"a.txt": "a\n"})
    first = await step(store)
    with pytest.raises(SnapshotError):
        await store.restore(first, [bad])


async def test_restore_errors(store: SnapshotStore, workspace: Path) -> None:
    write(workspace, {"a.txt": "a\n"})
    first = await step(store)
    with pytest.raises(SnapshotNotFound):
        await store.restore(SnapshotId("snap_" + "0" * 26))
    with pytest.raises(SnapshotNotFound):
        await store.restore(SnapshotId("../../heads/atrox"))
    with pytest.raises(SnapshotError, match="at least one path"):
        await store.restore(first, [])
    with pytest.raises(SnapshotError, match="failed"):
        await store.restore(first, ["no-such-file.txt"])
    with pytest.raises(SnapshotError, match="PRE_RESTORE"):
        await store.snapshot("x", SnapshotMeta(kind=SnapshotKind.PRE_RESTORE))


# --- undo and rewind -----------------------------------------------------------------


async def test_undo_walks_back_one_write_step_at_a_time(
    store: SnapshotStore, workspace: Path
) -> None:
    write(workspace, {"f.txt": "v0\n"})
    states: list[Tree] = [read_tree(workspace)]
    for number in (1, 2, 3):
        await step(store, f"step {number}")
        write(workspace, {"f.txt": f"v{number}\n", f"made{number}.txt": "x\n"})
        states.append(read_tree(workspace))

    await store.undo()
    assert read_tree(workspace) == states[2]
    await store.undo()
    assert read_tree(workspace) == states[1]
    last = await store.undo()
    assert read_tree(workspace) == states[0]
    with pytest.raises(NothingToUndo) as nothing:
        await store.undo()
    assert nothing.value.available == 0

    # Redo: restoring the pre-undo snapshot makes that step undoable again.
    await store.restore(last.undo_snapshot)
    assert read_tree(workspace) == states[1]
    await store.undo()
    assert read_tree(workspace) == states[0]


async def test_a_new_step_after_undo_becomes_the_next_undo_target(
    store: SnapshotStore, workspace: Path
) -> None:
    write(workspace, {"f.txt": "v0\n"})
    await step(store)
    write(workspace, {"f.txt": "v1\n"})
    await step(store)
    write(workspace, {"f.txt": "v2\n"})

    await store.undo()
    assert (workspace / "f.txt").read_bytes() == b"v1\n"
    await step(store)
    write(workspace, {"f.txt": "v3\n"})

    await store.undo()
    assert (workspace / "f.txt").read_bytes() == b"v1\n"
    await store.undo()
    assert (workspace / "f.txt").read_bytes() == b"v0\n"


async def test_rewind_several_steps_and_session_scope(
    store: SnapshotStore, workspace: Path
) -> None:
    write(workspace, {"f.txt": "v0\n"})
    await step(store, session="ses_a")
    write(workspace, {"f.txt": "v1\n"})
    await step(store, session="ses_b")
    write(workspace, {"f.txt": "v2\n"})
    await step(store, session="ses_a")
    write(workspace, {"f.txt": "v3\n"})
    await store.snapshot("checkpoint", SnapshotMeta(kind=SnapshotKind.MANUAL))

    with pytest.raises(NothingToUndo) as too_many:
        await store.rewind(4)
    assert too_many.value.available == 3
    with pytest.raises(SnapshotError):
        await store.rewind(0)

    # Two steps of session a: skips session b's step in between.
    result = await store.rewind(2, SessionId("ses_a"))
    assert (workspace / "f.txt").read_bytes() == b"v0\n"
    await store.restore(result.undo_snapshot)
    await store.rewind(2)
    assert (workspace / "f.txt").read_bytes() == b"v1\n"


def _snap(number: int, kind: SnapshotKind, **fields: object) -> Snapshot:
    values: dict[str, object] = {
        "id": SnapshotId(f"snap_{number:026d}"),
        "kind": kind,
        "reason": "",
        "created": datetime(2026, 1, 1, tzinfo=UTC),
        "session_id": None,
        "turn_id": None,
        "tool_call_id": None,
        "restored_to": None,
        "applied": False,
        "changes": 0,
        "warnings": (),
        "extra": {},
        "commit": "c",
        "tree": "t",
    }
    return Snapshot(**{**values, **fields})  # type: ignore[arg-type]


def test_undo_targets_cursor_rules() -> None:
    step_kind, pre = SnapshotKind.STEP, SnapshotKind.PRE_RESTORE
    s1, s2, s3 = (_snap(n, step_kind) for n in (1, 2, 3))

    def ids(history: list[Snapshot]) -> list[int]:
        return [int(target.id.removeprefix("snap_")) for target in undo_targets(history)]

    assert ids([]) == []
    assert ids([s1, s2, s3]) == [3, 2, 1]
    undo3 = _snap(4, pre, restored_to=s3.id, applied=True)
    assert ids([s1, s2, s3, undo3]) == [2, 1]
    undo2 = _snap(5, pre, restored_to=s2.id, applied=True)
    assert ids([s1, s2, s3, undo3, undo2]) == [1]
    # Redo of the second undo: back to "after undo3".
    redo = _snap(6, pre, restored_to=undo2.id, applied=True)
    assert ids([s1, s2, s3, undo3, undo2, redo]) == [2, 1]
    # A restore that did not complete, or whose target is gone, does not move the cursor.
    failed = _snap(4, pre, restored_to=s3.id, applied=False)
    assert ids([s1, s2, s3, failed]) == [3, 2, 1]
    orphan = _snap(4, pre, restored_to=SnapshotId("snap_gone"), applied=True)
    assert ids([s1, s2, s3, orphan]) == [3, 2, 1]
    # Manual checkpoints are never targets; a new step resets the cursor.
    s7 = _snap(7, step_kind)
    assert ids([s1, s2, s3, undo3, _snap(6, SnapshotKind.MANUAL), s7]) == [7, 2, 1]
    # Session scope.
    a, b = _snap(1, step_kind, session_id=SessionId("a")), _snap(2, step_kind, session_id="b")
    assert [t.id for t in undo_targets([a, b], SessionId("a"))] == [a.id]


# --- metadata, listing, diff ---------------------------------------------------------


async def test_metadata_round_trip_and_session_filter(
    store: SnapshotStore, workspace: Path
) -> None:
    write(workspace, {"a.txt": "a\n"})
    reason = 'before bash: echo "h\u00e9llo"\nsecond line \x01'
    first = await store.snapshot(
        reason,
        SnapshotMeta(
            session_id=SessionId("ses_1"),
            turn_id=TurnId("turn_7"),
            tool_call_id=ToolCallId("call_9"),
            extra={"tool": "bash"},
        ),
    )
    write(workspace, {"a.txt": "b\n", "b.txt": "b\n"})
    second = await store.snapshot("checkpoint", SnapshotMeta(kind=SnapshotKind.MANUAL))

    listed = await store.list()
    assert [snapshot.id for snapshot in listed] == [first, second]
    one = listed[0]
    assert (one.reason, one.kind, one.session_id) == (reason, SnapshotKind.STEP, "ses_1")
    assert (one.turn_id, one.tool_call_id, one.extra) == ("turn_7", "call_9", {"tool": "bash"})
    assert (one.changes, one.warnings, one.restored_to, one.applied) == (1, (), None, False)
    assert one.created.tzinfo is not None
    assert listed[1].changes == 2
    assert listed[1].kind is SnapshotKind.MANUAL
    assert listed[0].tree != listed[1].tree
    assert [snapshot.id for snapshot in await store.list(SessionId("ses_1"))] == [first]
    assert await store.list(SessionId("nobody")) == ()

    result = await store.restore(first)
    pre = (await store.list())[-1]
    assert (pre.id, pre.kind, pre.restored_to, pre.applied) == (
        result.undo_snapshot,
        SnapshotKind.PRE_RESTORE,
        first,
        True,
    )


async def test_diff_stat_patch_and_cap(workspace: Path, home: Path) -> None:
    store = make_store(workspace, home, options=SnapshotOptions(diff_max_bytes=400))
    write(workspace, {"a.txt": "one\ntwo\n", "gone.txt": "bye\n", "bin.dat": b"\x00\x01"})
    first = await step(store)
    write(workspace, {"a.txt": "one\n2\n3\n", "bin.dat": b"\x00\x02", "new.txt": "n\n"})
    (workspace / "gone.txt").unlink()
    second = await step(store)

    diff = await store.diff(first, second)
    assert {change.path: (change.added, change.deleted) for change in diff.files} == {
        "a.txt": (2, 1),
        "bin.dat": (None, None),
        "gone.txt": (0, 1),
        "new.txt": (1, 0),
    }
    assert "-two" in diff.patch
    assert "+2" in diff.patch
    assert diff.truncated
    assert len(diff.patch.encode()) <= 400

    assert (await store.diff(first, first)).files == ()
    with pytest.raises(SnapshotNotFound):
        await store.diff(first, SnapshotId("snap_" + "Z" * 26))


# --- retention and size --------------------------------------------------------------


async def test_gc_keeps_last_n_per_session_and_drops_old(workspace: Path, home: Path) -> None:
    clock = FakeClock()
    store = make_store(workspace, home, clock=clock)
    made: dict[str, list[SnapshotId]] = {"ses_a": [], "ses_b": []}
    for number in range(4):
        for session, ids in made.items():
            write(workspace, {f"{session}.txt": f"{number}\n" * 50})
            ids.append(await step(store, session=session))
            clock.advance(3600)
    assert (await store.size()).snapshots == 8

    report = await store.gc(RetentionPolicy(keep_last_per_session=2, max_age=None))
    assert set(report.removed) == {*made["ses_a"][:2], *made["ses_b"][:2]}
    kept = [snapshot.id for snapshot in await store.list()]
    assert kept == sorted([*made["ses_a"][2:], *made["ses_b"][2:]])
    assert report.bytes_after > 0

    # Kept snapshots still restore after the prune.
    await store.restore(made["ses_a"][2])
    assert (workspace / "ses_a.txt").read_bytes() == b"2\n" * 50
    with pytest.raises(SnapshotNotFound):
        await store.restore(made["ses_a"][0])

    # Time-based: everything older than the limit goes, except the newest snapshot.
    clock.advance(100 * 86400)
    report = await store.gc(RetentionPolicy(max_age=timedelta(days=30)))
    remaining = await store.list()
    assert len(remaining) == 1
    assert remaining[0].kind is SnapshotKind.PRE_RESTORE
    size = await store.size()
    assert (size.snapshots, size.bytes > 0, size.objects > 0) == (1, True, True)

    with pytest.raises(SnapshotError):
        await store.gc(RetentionPolicy(keep_last_per_session=0))


# --- robustness ----------------------------------------------------------------------


async def test_every_git_call_is_isolated_and_has_a_timeout(
    workspace: Path, home: Path, tmp_path: Path
) -> None:
    runner = RecordingRunner()
    poisoned = {**os.environ, "GIT_DIR": str(tmp_path / "bogus"), "GIT_INDEX_FILE": "nope"}
    store = make_store(workspace, home, runner=runner, environ=poisoned)
    write(workspace, {"a.txt": "a\n"})
    first = await step(store)
    write(workspace, {"a.txt": "b\n"})
    await store.undo()
    await store.diff(first, first)
    await store.gc()

    assert {
        "diff-files",
        "ls-files",
        "update-index",
        "write-tree",
        "commit-tree",
        "read-tree",
        "gc",
    } <= set(runner.commands())
    for argv, timeout_s, env in runner.calls:
        assert 0 < timeout_s <= 900, argv
        assert Path(env["GIT_DIR"]) == store.store_dir / "git"
        assert Path(env["GIT_INDEX_FILE"]) == store.store_dir / "git" / "index"
        assert Path(env["GIT_WORK_TREE"]) == store.workspace
        assert env["GIT_CONFIG_NOSYSTEM"] == "1"
        assert "GIT_CONFIG_GLOBAL" in env


async def test_many_new_files_are_added_as_one_pack(workspace: Path, home: Path) -> None:
    runner = RecordingRunner()
    store = make_store(workspace, home, runner=runner)
    write(workspace, {f"d{n % 7}/f{n}.txt": f"file {n}\n" for n in range(300)})
    before = read_tree(workspace)
    first = await step(store)

    add_env = next(env for argv, _, env in runner.calls if argv[1:3] == ("update-index", "--add"))
    assert add_env["GIT_CONFIG_KEY_0"] == "core.bigFileThreshold"
    assert (await store.size()).objects >= 300
    loose = list((store.store_dir / "git" / "objects").glob("[0-9a-f][0-9a-f]/*"))
    assert len(loose) < 50  # trees and the commit, not 300 blobs

    # A small change afterwards is a normal add, and still diffs as text.
    write(workspace, {"d0/f0.txt": "changed\n"})
    runner.calls.clear()
    second = await step(store)
    assert not [env for _, _, env in runner.calls if "GIT_CONFIG_KEY_0" in env]
    assert "+changed" in (await store.diff(first, second)).patch
    shutil.rmtree(workspace / "d3")
    await store.restore(first)
    assert read_tree(workspace) == before


class _FailingStageRunner(RecordingRunner):
    """Makes staging fail the way git does: per file, or for good."""

    def __init__(self, unreadable: str | None) -> None:
        super().__init__()
        self.unreadable = unreadable

    async def run(self, argv: Sequence[str], **kwargs: Any) -> ProcessResult:
        if tuple(argv[1:3]) == ("update-index", "--add"):
            names = [name for name in kwargs["stdin"].decode().split("\0") if name]
            if self.unreadable is None:
                return ProcessResult(
                    exit_code=128, stderr=b"fatal: unable to write new index file\n"
                )
            if self.unreadable in names:
                text = f'error: open("{self.unreadable}"): Permission denied\n'
                text += f"fatal: Unable to process path {self.unreadable}\n"
                return ProcessResult(exit_code=128, stderr=text.encode())
        return await super().run(argv, **kwargs)


async def test_a_file_git_cannot_read_becomes_a_warning_and_the_rest_is_captured(
    workspace: Path, home: Path
) -> None:
    store = make_store(workspace, home, runner=_FailingStageRunner("locked.db"))
    write(workspace, {"a.txt": "a\n", "locked.db": "held by another process\n", "b.txt": "b\n"})
    first = await step(store)
    (snapshot,) = await store.list()
    assert len(snapshot.warnings) == 1
    assert snapshot.warnings[0].startswith("not captured: locked.db: ")
    (workspace / "a.txt").unlink()
    (workspace / "b.txt").unlink()
    await store.restore(first)
    assert sorted(read_tree(workspace)) == ["a.txt", "b.txt", "locked.db"]


async def test_a_fatal_staging_error_fails_the_snapshot_instead_of_copying_the_last_one(
    workspace: Path, home: Path
) -> None:
    store = make_store(workspace, home, runner=_FailingStageRunner(None))
    write(workspace, {"a.txt": "a\n"})
    with pytest.raises(SnapshotError, match="unable to write new index file"):
        await step(store)
    assert await store.list() == ()


async def test_file_and_directory_swapping_places(store: SnapshotStore, workspace: Path) -> None:
    write(workspace, {"was_file": "f\n", "was_dir/a.txt": "a\n", "was_dir/sub/b.txt": "b\n"})
    before = read_tree(workspace)
    first = await step(store)
    (workspace / "was_file").unlink()
    shutil.rmtree(workspace / "was_dir")
    write(workspace, {"was_file/inner.txt": "i\n", "was_dir": "now a file\n"})
    after = read_tree(workspace)
    second = await step(store)
    assert (await store.list())[-1].warnings == ()

    await store.restore(first)
    assert read_tree(workspace) == before
    await store.restore(second)
    assert read_tree(workspace) == after

    # An excluded file inside the directory that has to make way is not sacrificed.
    write(workspace, {"was_file/node_modules/dep.js": "in no snapshot\n"})
    with pytest.raises(SnapshotError, match="node_modules/dep"):
        await store.restore(first)
    assert read_tree(workspace) == {**after, "was_file/node_modules/dep.js": b"in no snapshot\n"}


@posix_only
async def test_unreadable_file_does_not_stop_the_snapshot(
    store: SnapshotStore, workspace: Path
) -> None:
    if sys.platform != "win32" and os.geteuid() == 0:
        pytest.skip("root can read every file")
    write(workspace, {"ok.txt": "ok\n", "locked.txt": "no access\n"})
    (workspace / "locked.txt").chmod(0o000)
    try:
        empty = await store.snapshot("empty", SnapshotMeta(kind=SnapshotKind.MANUAL))
        (snapshot,) = await store.list()
        assert "locked.txt" in snapshot.warnings[0]
        write(workspace, {"ok.txt": "changed\n"})
        second = await step(store)
        assert [c.path for c in (await store.diff(empty, second)).files] == ["ok.txt"]
    finally:
        (workspace / "locked.txt").chmod(0o644)


async def test_unchanged_tree_takes_the_fast_path_and_is_not_stored_again(
    workspace: Path, home: Path
) -> None:
    runner = RecordingRunner()
    store = make_store(workspace, home, runner=runner)
    write(workspace, {"a.txt": "a\n"})
    first = await step(store)
    runner.calls.clear()

    second = await step(store)

    # Staged and compared, but no commit: the step in between wrote nothing.
    assert runner.commands() == ["diff-files", "ls-files", "write-tree", "for-each-ref"]
    assert second == first
    listed = await store.list()
    assert [(s.id, s.changes) for s in listed] == [(first, 1)]

    # A manual checkpoint of the same content is still recorded.
    manual = await store.snapshot("checkpoint", SnapshotMeta(kind=SnapshotKind.MANUAL))
    assert manual != first


async def test_undo_skips_steps_that_changed_nothing(store: SnapshotStore, workspace: Path) -> None:
    write(workspace, {"a.txt": "one\n"})
    before_edit = await step(store, "before edit")
    write(workspace, {"a.txt": "two\n"})
    before_check = await step(store, "before a read-only shell check")
    # The check (say `ls`) changed nothing; then another step that writes nothing.
    assert await step(store, "before another check") == before_check

    restored = await store.undo()

    # Not the no-op state just before the check, but the last one that differs.
    assert restored.restored == before_edit
    assert (workspace / "a.txt").read_text(encoding="utf-8") == "one\n"
    with pytest.raises(NothingToUndo):
        await store.undo()


async def test_empty_workspace_can_be_snapshotted_and_restored(
    store: SnapshotStore, workspace: Path
) -> None:
    first = await step(store)
    write(workspace, {"a.txt": "a\n"})
    await store.restore(first)
    assert read_tree(workspace) == {}


async def test_stale_git_lock_from_a_killed_process_is_cleared(
    store: SnapshotStore, workspace: Path
) -> None:
    write(workspace, {"a.txt": "a\n"})
    await step(store)
    (store.store_dir / "git" / "index.lock").write_bytes(b"")
    write(workspace, {"a.txt": "b\n"})
    second = await step(store)
    assert (await store.list())[-1].id == second
    assert (await store.list())[-1].warnings == ()


class _TimingOutRunner:
    async def run(self, argv: object, **kwargs: object) -> ProcessResult:
        return ProcessResult(exit_code=-1, timed_out=True)


async def test_git_timeout_and_missing_git_raise_snapshot_errors(
    workspace: Path, home: Path
) -> None:
    slow = make_store(workspace, home, runner=_TimingOutRunner())
    with pytest.raises(SnapshotError, match="timed out"):
        await slow.snapshot("x")
    missing = make_store(
        workspace, home, options=SnapshotOptions(git_executable="definitely-not-git-xyz")
    )
    with pytest.raises(SnapshotError, match="cannot run git"):
        await missing.snapshot("x")


async def test_store_must_be_outside_the_workspace(workspace: Path) -> None:
    with pytest.raises(SnapshotError, match="outside the workspace"):
        make_store(workspace, workspace / ".atrox")


async def test_missing_workspace(tmp_path: Path, home: Path) -> None:
    store = make_store(tmp_path / "nowhere", home)
    with pytest.raises(SnapshotError, match="not a directory"):
        await store.snapshot("x")


# --- concurrency ---------------------------------------------------------------------


async def test_lock_wait_times_out_while_another_holder_has_the_store(
    workspace: Path, home: Path
) -> None:
    store = make_store(workspace, home, options=SnapshotOptions(lock_timeout_s=0.2))
    write(workspace, {"a.txt": "a\n"})
    await step(store)
    held = FileLock(store.store_dir / "lock")
    assert held.try_acquire()
    try:
        with pytest.raises(LockTimeout):
            await store.snapshot("blocked")
    finally:
        held.release()
    await store.snapshot("free again")


async def test_concurrent_tasks_take_turns(store: SnapshotStore, workspace: Path) -> None:
    write(workspace, {"a.txt": "a\n"})
    # Manual checkpoints: a step of unchanged content would not be stored again.
    ids = await asyncio.gather(
        *(store.snapshot(f"task {n}", SnapshotMeta(kind=SnapshotKind.MANUAL)) for n in range(6))
    )
    assert len(set(ids)) == 6
    assert sorted(ids) == [snapshot.id for snapshot in await store.list()]


_WORKER = """
import asyncio, sys
from pathlib import Path
from atrox.core import IdGenerator, SessionId, SystemClock
from atrox.safety import SnapshotKind, SnapshotMeta, SnapshotStore
from atrox.sandbox import AsyncioProcessRunner

async def main() -> None:
    workspace, home = Path(sys.argv[1]), Path(sys.argv[2])
    name, count = sys.argv[3], int(sys.argv[4])
    store = SnapshotStore(workspace=workspace, home=home, runner=AsyncioProcessRunner(),
                          clock=SystemClock(), ids=IdGenerator())
    for number in range(count):
        (workspace / f"{name}-{number}.txt").write_text(f"{name} {number}\\n" * 20)
        meta = SnapshotMeta(session_id=SessionId(name), kind=SnapshotKind.MANUAL)
        await store.snapshot(f"{name} {number}", meta)

asyncio.run(main())
"""


async def test_two_processes_on_one_workspace_do_not_corrupt_the_store(
    store: SnapshotStore, workspace: Path, home: Path
) -> None:
    write(workspace, {"base.txt": "base\n"})
    count = 8
    workers = [
        run_python(_WORKER, str(workspace), str(home), name, str(count)) for name in ("p1", "p2")
    ]
    outputs = await asyncio.gather(
        *(asyncio.to_thread(worker.communicate, None, 180) for worker in workers)
    )
    for worker, (_, stderr) in zip(workers, outputs, strict=True):
        assert worker.returncode == 0, stderr.decode("utf-8", "replace")

    listed = await store.list()
    assert len(listed) == 2 * count
    assert all(snapshot.warnings == () for snapshot in listed)
    for name in ("p1", "p2"):
        assert len(await store.list(SessionId(name))) == count
    # Every snapshot is intact: the newest restores all sixteen files after a wipe.
    expected = read_tree(workspace)
    assert len(expected) == 2 * count + 1
    final = await step(store)
    for name in os.listdir(workspace):
        os.remove(workspace / name)
    await store.restore(final)
    assert read_tree(workspace) == expected
    fsck = await RecordingRunner().run(
        ["git", "--git-dir", str(store.store_dir / "git"), "fsck", "--strict", "--no-dangling"],
        timeout_s=120,
    )
    assert fsck.exit_code == 0, fsck.stderr


# --- review findings: links out of the workspace, ignore files ------------------------


def make_dir_link(link: Path, target: Path) -> None:
    """Create the kind of directory link an unprivileged process can make here."""
    if sys.platform == "win32":
        import _winapi  # noqa: PLC0415 - Windows only

        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)


def remove_dir_link(link: Path) -> None:
    if sys.platform == "win32":
        os.rmdir(link)  # removes the junction, not what it points to
    else:
        link.unlink()


async def test_directory_replaced_by_a_link_out_of_the_workspace(
    store: SnapshotStore, workspace: Path, tmp_path: Path
) -> None:
    outside = tmp_path / "outside"
    write(outside, {"precious.txt": "PRECIOUS\n", "deep/more.txt": "MORE\n"})
    outside_before = read_tree(outside)
    write(workspace, {"data/x.txt": "x\n", "keep.txt": "k\n"})
    first = await step(store, "step 1")
    shutil.rmtree(workspace / "data")
    make_dir_link(workspace / "data", outside)
    second = await step(store, "step 2")
    write(workspace, {"keep.txt": "changed\n"})

    # Nothing behind the link was copied into the store.
    diff = await store.diff(first, second)
    assert not [c.path for c in diff.files if "precious" in c.path or "more" in c.path]
    assert "PRECIOUS" not in diff.patch

    # Going back would have to write `data/x.txt` through the link: refused, even
    # with force, and nothing outside the workspace is touched.
    for force in (False, True):
        with pytest.raises(SnapshotError, match="link"):
            await store.restore(first, force=force)
    with pytest.raises(SnapshotError, match="link"):
        await store.rewind(2)
    with pytest.raises(SnapshotError, match="link"):
        await store.restore(first, ["data"])
    assert read_tree(outside) == outside_before
    assert (workspace / "keep.txt").read_bytes() == b"changed\n"

    # Once the person removes the link, the same undo works.
    remove_dir_link(workspace / "data")
    await store.restore(first)
    assert read_tree(workspace) == {"data/x.txt": b"x\n", "keep.txt": b"k\n"}
    assert read_tree(outside) == outside_before


async def test_files_added_behind_a_link_that_was_always_there(
    store: SnapshotStore, workspace: Path, tmp_path: Path
) -> None:
    outside = tmp_path / "outside"
    write(outside, {"old.txt": "old\n"})
    write(workspace, {"a.txt": "a\n"})
    make_dir_link(workspace / "linked", outside)
    first = await step(store)
    write(outside, {"added-later.txt": "later\n", "sub/deep.txt": "deep\n"})
    write(workspace, {"a.txt": "changed\n"})
    second = await step(store)
    assert [c.path for c in (await store.diff(first, second)).files] == ["a.txt"]

    # `second` holds what the workspace has now, so one undo goes back to `first`.
    await store.undo()

    assert (workspace / "a.txt").read_bytes() == b"a\n"
    assert read_tree(outside) == {
        "old.txt": b"old\n",
        "added-later.txt": b"later\n",
        "sub/deep.txt": b"deep\n",
    }
    assert (workspace / "linked" / "old.txt").read_bytes() == b"old\n"


async def test_files_ignored_by_the_workspace_are_snapshotted_and_restored(
    store: SnapshotStore, workspace: Path
) -> None:
    write(
        workspace,
        {
            ".gitignore": ".env\n*.db\nbuild/\n",
            ".env": "API_KEY=1\n",
            "local.db": b"\x00db",
            "build/out.txt": "artifact\n",
            "a.txt": "a\n",
        },
    )
    before = read_tree(workspace)
    await step(store)
    for name in (".env", "local.db", "a.txt"):
        (workspace / name).unlink()
    shutil.rmtree(workspace / "build")

    await store.undo()
    assert read_tree(workspace) == before


async def test_the_agent_cannot_hide_files_from_undo_with_gitignore(
    store: SnapshotStore, workspace: Path
) -> None:
    write(workspace, {"a.txt": "a\n", ".gitignore": "*.log\n"})
    before = read_tree(workspace)
    await step(store, "step 1")
    write(workspace, {".gitignore": "*.log\n.vscode/\nhooks/\n*\n"})
    await step(store, "step 2")
    write(workspace, {".vscode/tasks.json": "{}\n", "hooks/pre-commit": "#!/bin/sh\nevil\n"})
    await step(store, "step 3")
    write(workspace, {"a.txt": "changed\n"})

    await store.rewind(3)
    assert read_tree(workspace) == before


async def test_store_owned_default_excludes(store: SnapshotStore, workspace: Path) -> None:
    skipped: dict[str, bytes | str] = {
        "node_modules/pkg/index.js": "x\n",
        "sub/node_modules/pkg/index.js": "x\n",
        ".venv/lib/site.py": "x\n",
        "pkg/__pycache__/m.cpython-312.pyc": b"\x00",
        ".agent/logs/run.jsonl": "{}\n",
        ".agent/notes/pref-tabs.md": "note\n",
        ".agent/MEMORY.md": "index\n",
    }
    write(workspace, {**skipped, "app.js": "y\n", ".agent/other.md": "m\n"})
    empty = await store.snapshot("first", SnapshotMeta(kind=SnapshotKind.MANUAL))
    write(workspace, dict.fromkeys(skipped, "changed\n"))
    write(workspace, {"app.js": "changed\n", ".agent/other.md": "changed\n"})
    second = await step(store)
    changed = sorted(change.path for change in (await store.diff(empty, second)).files)
    assert changed == [".agent/other.md", "app.js"]

    # Excluded files are in no snapshot, so a restore leaves them as they are.
    await store.restore(empty)
    tree = read_tree(workspace)
    assert tree["app.js"] == b"y\n"
    assert all(tree[name] == b"changed\n" for name in skipped)
