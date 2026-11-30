import os
import stat
import sys
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from atrox import core
from atrox.core import atomic_write_bytes, atomic_write_text, fsutil


def leftovers(directory: Path) -> list[str]:
    return sorted(p.name for p in directory.iterdir() if p.name.endswith(".tmp"))


def test_writes_new_file_and_creates_parents(tmp_path: Path) -> None:
    target = tmp_path / "a" / "b" / "state.json"
    atomic_write_bytes(target, b"\x00\x01data")
    assert target.read_bytes() == b"\x00\x01data"
    assert leftovers(target.parent) == []


def test_replaces_existing_file(tmp_path: Path) -> None:
    target = tmp_path / "state.json"
    target.write_text("old", encoding="utf-8")
    atomic_write_text(target, "new")
    assert target.read_text(encoding="utf-8") == "new"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["state.json"]


def test_text_is_written_verbatim(tmp_path: Path) -> None:
    target = tmp_path / "notes.md"
    atomic_write_text(target, "line1\nline2\r\nünïcödé 🙂\n")
    assert target.read_bytes() == "line1\nline2\r\nünïcödé 🙂\n".encode()
    atomic_write_text(str(target), "é", encoding="latin-1")
    assert target.read_bytes() == b"\xe9"


def test_empty_content(tmp_path: Path) -> None:
    target = tmp_path / "empty"
    atomic_write_bytes(target, b"")
    assert target.read_bytes() == b""


def test_encoding_failure_writes_nothing(tmp_path: Path) -> None:
    target = tmp_path / "f.txt"
    target.write_text("old", encoding="utf-8")
    with pytest.raises(UnicodeEncodeError):
        atomic_write_text(target, "é", encoding="ascii")
    assert target.read_text(encoding="utf-8") == "old"
    assert leftovers(tmp_path) == []


def test_failed_rename_keeps_old_content_and_removes_temp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "state.json"
    target.write_text("old", encoding="utf-8")

    def fail(src: object, dst: object) -> None:
        raise OSError("disk on fire")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match="disk on fire"):
        atomic_write_text(target, "new")
    assert target.read_text(encoding="utf-8") == "old"
    assert leftovers(tmp_path) == []


def test_data_is_synced_before_the_rename(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "state.json"
    events: list[str] = []
    real_fsync, real_replace = os.fsync, os.replace

    def fsync(fd: int) -> None:
        events.append("fsync")
        real_fsync(fd)

    def replace(src: Path, dst: Path) -> None:
        assert Path(src).parent == Path(dst).parent  # same directory: same filesystem
        assert Path(src).read_bytes() == b"new"  # complete before it becomes visible
        events.append("replace")
        real_replace(src, dst)

    monkeypatch.setattr(os, "fsync", fsync)
    monkeypatch.setattr(os, "replace", replace)
    atomic_write_bytes(target, b"new")
    assert events[:2] == ["fsync", "replace"]
    assert target.read_bytes() == b"new"


def test_rename_is_retried_on_windows_sharing_violations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "state.json"
    target.write_text("old", encoding="utf-8")
    real_replace = os.replace
    attempts: list[int] = []
    sleeps: list[float] = []

    def flaky(src: Path, dst: Path) -> None:
        attempts.append(1)
        if len(attempts) < 3:
            raise PermissionError("in use")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", flaky)
    monkeypatch.setattr(fsutil, "_IS_WINDOWS", True)
    monkeypatch.setattr(time, "sleep", sleeps.append)
    atomic_write_text(target, "new")
    assert target.read_text(encoding="utf-8") == "new"
    assert len(attempts) == 3
    assert sleeps == [0.01, 0.02]


def test_rename_gives_up_after_bounded_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "state.json"
    target.write_text("old", encoding="utf-8")
    attempts: list[int] = []

    def locked(src: object, dst: object) -> None:
        attempts.append(1)
        raise PermissionError("in use")

    monkeypatch.setattr(os, "replace", locked)
    monkeypatch.setattr(fsutil, "_IS_WINDOWS", True)
    monkeypatch.setattr(time, "sleep", lambda _: None)
    with pytest.raises(PermissionError):
        atomic_write_text(target, "new")
    assert len(attempts) == 6
    assert target.read_text(encoding="utf-8") == "old"
    assert leftovers(tmp_path) == []


def test_permission_error_is_not_retried_off_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempts: list[int] = []

    def denied(src: object, dst: object) -> None:
        attempts.append(1)
        raise PermissionError("read-only directory")

    monkeypatch.setattr(os, "replace", denied)
    monkeypatch.setattr(fsutil, "_IS_WINDOWS", False)
    with pytest.raises(PermissionError):
        atomic_write_text(tmp_path / "f", "x")
    assert len(attempts) == 1


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")
def test_existing_permissions_are_kept(tmp_path: Path) -> None:
    target = tmp_path / "script.sh"
    target.write_text("old", encoding="utf-8")
    target.chmod(0o750)
    atomic_write_text(target, "new")
    assert stat.S_IMODE(target.stat().st_mode) == 0o750


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")
def test_new_file_respects_umask(tmp_path: Path) -> None:
    old = os.umask(0o027)
    try:
        atomic_write_text(tmp_path / "new.txt", "x")
    finally:
        os.umask(old)
    assert stat.S_IMODE((tmp_path / "new.txt").stat().st_mode) == 0o640


def test_public_api_is_curated() -> None:
    for name in core.__all__:
        assert hasattr(core, name), name
    assert len(set(core.__all__)) == len(core.__all__)


def test_write_in_place_keeps_the_file(tmp_path: Path) -> None:
    target = tmp_path / "MEMORY.md"
    target.write_bytes(b"a much longer old content\n")
    inode = target.stat().st_ino

    fsutil.write_in_place_text(target, "new\r\n")

    assert target.read_bytes() == b"new\r\n"  # shorter: truncated; no newline translation
    assert target.stat().st_ino == inode
    assert leftovers(tmp_path) == []


def test_write_in_place_creates_a_missing_file(tmp_path: Path) -> None:
    target = tmp_path / "sub" / "progress.md"
    fsutil.write_in_place_text(target, "x")
    assert target.read_text(encoding="utf-8") == "x"
    assert leftovers(target.parent) == []


def test_write_in_place_does_not_write_through_a_symlink(tmp_path: Path) -> None:
    outside = tmp_path / "outside.md"
    outside.write_text("keep", encoding="utf-8")
    link = tmp_path / "MEMORY.md"
    try:
        link.symlink_to(outside)
    except OSError as exc:
        pytest.skip(f"cannot create symbolic links here: {exc}")
    fsutil.write_in_place_text(link, "new")
    assert outside.read_text(encoding="utf-8") == "keep"
    assert not link.is_symlink()
    assert link.read_text(encoding="utf-8") == "new"


def _swap_before_open(monkeypatch: pytest.MonkeyPatch, swap: Callable[[Path], None]) -> None:
    """Run ``swap(target)`` between the ``lstat`` check and the open (the race)."""
    original = fsutil._open_same_file

    def racing(target: Path, before: os.stat_result) -> int | None:
        swap(target)
        return original(target, before)

    monkeypatch.setattr(fsutil, "_open_same_file", racing)


def test_write_in_place_does_not_follow_a_link_swapped_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    victim = tmp_path / "bashrc"
    victim.write_text("user file\n", encoding="utf-8")
    target = tmp_path / "progress.md"
    target.write_text("old", encoding="utf-8")

    def to_link(path: Path) -> None:
        path.unlink()
        try:
            path.symlink_to(victim)
        except OSError as exc:
            pytest.skip(f"cannot create symbolic links here: {exc}")

    _swap_before_open(monkeypatch, to_link)
    fsutil.write_in_place_text(target, "agent text")

    assert victim.read_text(encoding="utf-8") == "user file\n"
    assert not target.is_symlink()
    assert target.read_text(encoding="utf-8") == "agent text"
    assert leftovers(tmp_path) == []


def test_write_in_place_does_not_write_into_a_file_swapped_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Same check without links (works everywhere): another file renamed over the
    # target between lstat and open has another inode, so it is replaced, not written.
    other = tmp_path / "other"
    target = tmp_path / "MEMORY.md"
    target.write_text("old", encoding="utf-8")
    seen: list[int] = []

    def to_other(path: Path) -> None:
        other.write_text("someone else's", encoding="utf-8")
        os.replace(other, path)
        seen.append(path.stat().st_ino)

    _swap_before_open(monkeypatch, to_other)
    fsutil.write_in_place_text(target, "new")

    assert target.read_text(encoding="utf-8") == "new"
    assert target.stat().st_ino != seen[0]  # renamed into place, not written into
    assert leftovers(tmp_path) == []


@pytest.mark.skipif(sys.platform != "win32", reason="junctions are a Windows feature")
def test_write_in_place_refuses_a_reparse_point(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    link = tmp_path / "notes"
    if sys.platform == "win32":  # also narrows the platform for the type checker
        import _winapi  # noqa: PLC0415 - Windows only

        _winapi.CreateJunction(str(outside), str(link))
    # A directory junction cannot be replaced by a file: the write fails, and
    # nothing is written through it.
    with pytest.raises(PermissionError):
        fsutil.write_in_place_text(tmp_path / "notes", "x")
    assert list(outside.iterdir()) == []
    assert leftovers(tmp_path) == []


# --- Windows' 260-character limit (issue #121) ---------------------------------------


def test_long_windows_paths_get_the_extended_length_prefix() -> None:
    short = r"C:\Users\me\.atrox\sessions\a.jsonl"
    assert fsutil.windows_extended(short, 240) == short
    long = "C:\\" + "d" * 250 + r"\blob"
    assert fsutil.windows_extended(long, 240) == r"\\?" + "\\" + long
    # Normalised on the way: forward slashes and ".." are not allowed after the prefix.
    normalised = fsutil.windows_extended("C:/x/../" + "d" * 250, 240)
    assert normalised == r"\\?\C:" + "\\" + "d" * 250
    unc = r"\\server\share" + "\\" + "d" * 250
    assert fsutil.windows_extended(unc, 240) == r"\\?\UNC\server\share" + "\\" + "d" * 250
    extended = r"\\?" + "\\" + long
    assert fsutil.windows_extended(extended, 0) == extended


def test_temporary_names_do_not_repeat_a_long_name(tmp_path: Path) -> None:
    from atrox.app.hygiene import _TEMP  # noqa: PLC0415 - the clean-up's own pattern

    blob = tmp_path / ("e" * 64)
    temp = fsutil.temp_path_for(blob)
    assert temp.parent == tmp_path
    assert len(temp.name) == len(".") + 24 + len(".") + 16 + len(".tmp")
    assert temp.name.startswith("." + "e" * 24 + ".")
    assert _TEMP.match(temp.name)
    assert _TEMP.match(fsutil.temp_path_for(tmp_path / "a.json").name)


def test_files_past_260_characters_are_written_read_and_removed(tmp_path: Path) -> None:
    # A deep home: the directory is short enough to create, its files are not.
    root = tmp_path / "home"
    target = root / ("d" * 100) / ("d" * 100) / ("e" * 64)
    assert len(str(target)) > 260
    atomic_write_bytes(target, b"blob")
    atomic_write_bytes(target, b"blob 2")
    assert fsutil.read_replaced_bytes(target) == b"blob 2"
    assert fsutil.extended_path(target).read_bytes() == b"blob 2"
    fsutil.write_in_place_text(target, "text")
    assert fsutil.extended_path(target).read_bytes() == b"text"
    assert leftovers(fsutil.extended_path(target.parent)) == []
    assert fsutil.remove_tree(root)
    assert not root.exists()


def test_extended_paths_only_on_windows(tmp_path: Path) -> None:
    long = tmp_path / ("d" * 250)
    if os.name == "nt":
        assert str(fsutil.extended_path(long)).startswith("\\\\?\\")
        assert fsutil.extended_path(tmp_path) == tmp_path
    else:
        assert fsutil.extended_path(long) == long
