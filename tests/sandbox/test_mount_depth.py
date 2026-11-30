"""Docker Desktop's bind-mount depth limit (#99): checked before the container exists.

The limit itself is only real on Windows; these tests set it relative to the test's
temporary directory, so they run everywhere. ``test_mount_depth_docker.py`` shows it
against a real Docker Desktop.
"""

import sys
from pathlib import Path, PurePosixPath, PureWindowsPath

import pytest

from atrox.core import SandboxConfig, SandboxError
from atrox.sandbox import compose, compose_project, mount_depth_problem
from atrox.sandbox.compose import DESKTOP_MOUNT_DEPTH, host_path_depth, mount_depth_limit


def _limit_at(monkeypatch: pytest.MonkeyPatch, limit: int) -> None:
    monkeypatch.setattr(compose, "mount_depth_limit", lambda workspace: limit)


def _workspace(tmp_path: Path, *, guarded: bool = False) -> Path:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    if guarded:
        (workspace / ".git" / "hooks").mkdir(parents=True)
    return workspace.resolve()


def test_depth_counts_the_names_below_the_drive() -> None:
    assert host_path_depth(PureWindowsPath("C:/")) == 0
    assert host_path_depth(PureWindowsPath("C:/src/project")) == 2
    assert host_path_depth(PureWindowsPath("C:/src/project/.git/config")) == 4
    assert host_path_depth(PurePosixPath("/home/me/project")) == 3


def test_the_limit_is_docker_desktops_on_windows_drives_only(tmp_path: Path) -> None:
    expected = DESKTOP_MOUNT_DEPTH if sys.platform == "win32" else None
    assert mount_depth_limit(tmp_path.resolve()) == expected
    assert DESKTOP_MOUNT_DEPTH == 16


def test_a_workspace_at_the_limit_starts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    workspace = _workspace(tmp_path)
    _limit_at(monkeypatch, host_path_depth(workspace))
    config = SandboxConfig(workspace=workspace)
    project = compose_project(config, protect_host_paths=False)
    assert project.protected == ()
    assert mount_depth_problem(config, protect_host_paths=False) is None


def test_a_too_deep_workspace_is_refused_before_compose_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = _workspace(tmp_path)
    depth = host_path_depth(workspace)
    _limit_at(monkeypatch, depth - 1)
    config = SandboxConfig(workspace=workspace)
    with pytest.raises(SandboxError) as caught:
        compose_project(config, protect_host_paths=False)
    message = str(caught.value)
    assert "too deep for Docker Desktop" in message
    assert "Input/output error" in message
    assert f"the workspace ({depth})" in message
    assert "shorter path" in message
    assert mount_depth_problem(config, protect_host_paths=False) == message


def test_protected_mounts_below_the_limit_are_refused_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = _workspace(tmp_path, guarded=True)
    depth = host_path_depth(workspace)
    # The workspace itself fits; `.git/hooks` and `.agent/notes` (2 deeper) do not.
    _limit_at(monkeypatch, depth + 1)
    config = SandboxConfig(workspace=workspace)
    assert compose_project(config, protect_host_paths=False).protected == ()
    with pytest.raises(SandboxError) as caught:
        compose_project(config, protect_host_paths=True)
    message = str(caught.value)
    assert f".git/hooks ({depth + 2})" in message
    assert f".agent/notes ({depth + 2})" in message
    assert "the workspace (" not in message
    assert f"may be at most {depth - 1} folders deep" in message


def test_doctor_check_counts_the_memory_dirs_without_creating_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = _workspace(tmp_path)
    _limit_at(monkeypatch, host_path_depth(workspace) + 1)
    config = SandboxConfig(workspace=workspace)
    problem = mount_depth_problem(config, protect_host_paths=True)
    assert problem is not None
    assert ".agent/notes" in problem
    assert not (workspace / ".agent").exists()
    assert mount_depth_problem(config, protect_host_paths=False) is None


def test_stop_down_and_status_never_check_the_depth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = _workspace(tmp_path)
    _limit_at(monkeypatch, 0)
    config = SandboxConfig(workspace=workspace)
    assert compose_project(config).override is None
    assert compose_project(config, require_workspace=False).override is None


def test_no_limit_means_no_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    workspace = _workspace(tmp_path, guarded=True)
    monkeypatch.setattr(compose, "mount_depth_limit", lambda workspace: None)
    config = SandboxConfig(workspace=workspace)
    assert compose_project(config, protect_host_paths=True).protected
    assert mount_depth_problem(config, protect_host_paths=True) is None
