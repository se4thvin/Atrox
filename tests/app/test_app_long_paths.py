"""A deep ATROX home and Windows' 260-character path limit (issue #121)."""

from functools import partial
from pathlib import Path

import pytest
from app_fixtures import make_config

from atrox.app import CheckStatus, home_path_problem
from atrox.app import doctor as doctor_module
from atrox.app.paths import HOME_DEPTH, WINDOWS_MAX_PATH
from atrox.safety import IntegrityManifest, check_at_start

ROOM = WINDOWS_MAX_PATH - HOME_DEPTH


def deep(base: Path, length: int) -> Path:
    """A path below ``base`` that is ``length`` characters long."""
    path = base
    while len(str(path)) < length:
        path /= "d" * min(40, max(1, length - len(str(path)) - 1))
    return Path(str(path)[:length])


def off() -> bool:
    return False


def test_a_home_too_deep_for_the_limit_is_named_with_its_length(tmp_path: Path) -> None:
    home = deep(tmp_path, ROOM + 1)
    problem = home_path_problem(home, windows=True, long_paths=off)
    assert problem is not None
    assert f"{ROOM + 1} characters long" in problem
    assert f"at most {ROOM}" in problem


def test_a_home_within_the_limit_or_with_long_paths_on_is_fine(tmp_path: Path) -> None:
    assert home_path_problem(deep(tmp_path, ROOM), windows=True, long_paths=off) is None
    long_home = deep(tmp_path, ROOM + 50)
    assert home_path_problem(long_home, windows=True, long_paths=lambda: True) is None
    # Other systems have no such limit.
    assert home_path_problem(long_home, windows=False, long_paths=off) is None


async def test_doctor_warns_about_a_home_too_deep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        doctor_module, "home_path_problem", partial(home_path_problem, windows=True, long_paths=off)
    )
    config = make_config(tmp_path)
    shallow = doctor_module._check_home_path(config)
    assert shallow is None
    deep_home = deep(tmp_path, ROOM + 1)
    config = config.model_copy(
        update={"paths": config.paths.model_copy(update={"home": deep_home})}
    )
    result = doctor_module._check_home_path(config)
    assert result is not None
    assert result.status is CheckStatus.WARN
    assert result.fix is not None
    assert "LongPathsEnabled" in result.fix
    assert "paths.home" in result.fix


def test_integrity_blobs_survive_a_home_deep_enough_to_pass_the_limit(tmp_path: Path) -> None:
    # The home is as deep as the check allows; the blobs below it (named by a
    # 64-character content hash) and their temporary files pass 260 characters.
    home = deep(tmp_path / "h", ROOM)
    directory = home / "integrity" / ("f" * 20)
    assert len(str(directory / "blobs" / ("e" * 64))) > WINDOWS_MAX_PATH
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "AGENTS.md").write_bytes(b"rules\n")
    check_at_start(IntegrityManifest(directory, workspace))  # first use: saved with blobs
    again = IntegrityManifest(directory, workspace)
    assert again.expected()["AGENTS.md"].data == b"rules\n"
