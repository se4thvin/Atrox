"""``FileLock``, ``truncate_torn_line`` and the ``[engine]`` configuration section."""

import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from atrox.core import (
    ConfigError,
    EngineConfig,
    FileLock,
    FileLockedError,
    load_config,
    truncate_torn_line,
)

# --- FileLock -------------------------------------------------------------------------


def held(lock: FileLock) -> bool:
    """Read the property through a call, so mypy does not narrow it between asserts."""
    return lock.held


def test_a_held_lock_keeps_other_holders_out(tmp_path: Path) -> None:
    path = tmp_path / "deep" / "dir" / "log.jsonl.lock"
    first, second = FileLock(path), FileLock(path)

    first.acquire()
    assert held(first)
    assert path.exists()  # parents are created
    with pytest.raises(FileLockedError) as caught:
        second.acquire()
    assert caught.value.path == str(path)
    assert not held(second)
    with pytest.raises(FileLockedError):
        first.acquire()  # not re-entrant
    assert held(first)

    first.release()
    assert not held(first)
    second.acquire()
    second.release()
    second.release()  # harmless


def test_lock_as_a_context_manager_releases_on_error(tmp_path: Path) -> None:
    path = tmp_path / "x.lock"

    def fail_while_holding() -> None:
        with FileLock(path) as lock:
            assert held(lock)
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        fail_while_holding()

    with FileLock(path) as again:
        assert held(again)
    assert not held(again)


def test_the_lock_excludes_another_process_and_dies_with_its_holder(tmp_path: Path) -> None:
    path = tmp_path / "x.lock"
    script = (
        "import sys\n"
        "from atrox.core import FileLock, FileLockedError\n"
        "try:\n"
        "    FileLock(sys.argv[1]).acquire()\n"
        "except FileLockedError:\n"
        "    sys.exit(3)\n"
        "sys.exit(0)\n"
    )

    def other_process() -> int:
        return subprocess.run(
            [sys.executable, "-c", script, str(path)], check=False, timeout=60
        ).returncode

    with FileLock(path):
        assert other_process() == 3
    # Released here; the child took the lock and exited without releasing it, and
    # the operating system let it go with the process: no stale lock.
    assert other_process() == 0
    with FileLock(path):
        pass


def test_a_lock_file_that_cannot_be_opened_is_an_os_error(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("not a directory")

    with pytest.raises(OSError, match=r".+"):
        FileLock(blocker / "x.lock").acquire()


# --- truncate_torn_line ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("content", "kept"),
    [
        (b"", b""),
        (b"one\n", b"one\n"),
        (b"one\ntwo\n", b"one\ntwo\n"),
        (b"one\ntw", b"one\n"),
        (b"torn from the start", b""),
        (b"one\n\n", b"one\n\n"),
        (b"a" * 200_000 + b"\n" + b"b" * 150_000, b"a" * 200_000 + b"\n"),
        (b"x" * 300_000, b""),
    ],
)
def test_truncate_torn_line(tmp_path: Path, content: bytes, kept: bytes) -> None:
    path = tmp_path / "log.jsonl"
    path.write_bytes(content)

    assert truncate_torn_line(path) == len(kept)
    assert path.read_bytes() == kept
    assert truncate_torn_line(path) == len(kept)  # idempotent


def test_truncate_torn_line_of_a_missing_file(tmp_path: Path) -> None:
    assert truncate_torn_line(tmp_path / "missing.jsonl") == 0
    assert not (tmp_path / "missing.jsonl").exists()


# --- EngineConfig ---------------------------------------------------------------------


def test_engine_defaults() -> None:
    config = EngineConfig()

    assert (config.max_steps, config.max_turn_tokens, config.max_turn_seconds) == (
        100,
        4_000_000,
        3600.0,
    )
    assert (config.loop_guard_nudge_after, config.loop_guard_stop_after) == (3, 5)
    assert (config.thinking, config.constrained_retry) == ("low", "response_format")
    assert config.malformed_calls_before_constrained == 2
    assert config.parallel_read_only_tools
    assert config.verify_nudge
    assert config.max_output_tokens is None


@pytest.mark.parametrize(
    "values",
    [
        {"max_steps": 0},
        {"max_turn_tokens": 0},
        {"max_turn_seconds": 0},
        {"max_turn_seconds": float("inf")},
        {"tool_timeout_s": 10**9},
        {"approval_timeout_s": -1},
        {"loop_guard_nudge_after": 1},
        {"loop_guard_nudge_after": 5, "loop_guard_stop_after": 5},
        {"loop_guard_nudge_after": 4, "loop_guard_stop_after": 3},
        {"max_recovery_nudges": -1},
        {"malformed_calls_before_constrained": 0},
        {"constrained_retry": "grammar_please"},
        {"thinking": "extreme"},
        {"max_output_tokens": 0},
        {"repetition_min_repeats": 2},
        {"unknown_key": 1},
    ],
)
def test_engine_limits_are_validated(values: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match=r".+"):
        EngineConfig(**values)


def test_engine_section_is_loaded_from_files_env_and_overrides(tmp_path: Path) -> None:
    project = tmp_path / "project"
    (project / ".atrox").mkdir(parents=True)
    (project / ".atrox" / "config.toml").write_text(
        "[engine]\nmax_steps = 40\nthinking = 'off'\nverify_nudge = false\n", encoding="utf-8"
    )

    loaded = load_config(
        project_dir=project,
        user_config=tmp_path / "none.toml",
        env={"ATROX_ENGINE__MAX_TURN_SECONDS": "600", "ATROX_ENGINE__LOOP_GUARD_STOP_AFTER": "7"},
        overrides={"engine": {"max_output_tokens": 4096}},
    )

    engine = loaded.config.engine
    assert (engine.max_steps, engine.thinking, engine.verify_nudge) == (40, "off", False)
    assert (engine.max_turn_seconds, engine.loop_guard_stop_after) == (600.0, 7)
    assert engine.max_output_tokens == 4096
    assert loaded.ignored == ()  # the engine section is not security-sensitive
    with pytest.raises(ConfigError, match=r"engine"):
        load_config(
            project_dir=tmp_path,
            user_config=tmp_path / "none.toml",
            env={},
            overrides={"engine": {"loop_guard_nudge_after": 9}},
        )
