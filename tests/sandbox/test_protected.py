"""Read-only mounts for host-executed files and the host-side write path (no Docker)."""

import json
import os
import sys
from pathlib import Path, PurePosixPath

import pytest

from atrox.core import SandboxConfig, SandboxError
from atrox.sandbox import compose_project
from atrox.sandbox.protected import (
    HOST_EXECUTED_PATHS,
    MEMORY_PATHS,
    PROTECTED_PATHS,
    find_protected_paths,
    is_protected,
    write_host_file,
)


def _repository(root: Path) -> Path:
    (root / ".git" / "hooks").mkdir(parents=True)
    (root / ".git" / "config").write_text("[core]\n", encoding="utf-8")
    (root / ".vscode").mkdir()
    (root / ".envrc").write_text("export X=1\n", encoding="utf-8")
    (root / "src").mkdir()
    return root


def _symlink(link: Path, target: Path, *, is_dir: bool) -> None:
    try:
        link.symlink_to(target, target_is_directory=is_dir)
    except OSError as exc:  # Windows without developer mode
        if sys.platform == "win32":
            if is_dir:
                # A junction needs no privilege and is a reparse point as well.
                import _winapi  # noqa: PLC0415 - Windows only

                target.mkdir(parents=True, exist_ok=True)
                _winapi.CreateJunction(str(target), str(link))
                return
        pytest.skip(f"cannot create symbolic links here: {exc}")


def test_the_list_covers_the_paths_named_in_the_design() -> None:
    for path in (".git/hooks", ".git/config", ".vscode", ".github/workflows", ".envrc"):
        assert path in HOST_EXECUTED_PATHS
    for path in (".atrox", ".mcp.json", ".claude"):
        assert path in HOST_EXECUTED_PATHS
    assert PROTECTED_PATHS == HOST_EXECUTED_PATHS + MEMORY_PATHS
    for path in (".agent/MEMORY.md", ".agent/notes", ".agent/inbox", ".agent/log"):
        assert is_protected(PurePosixPath(path))
    assert is_protected(PurePosixPath(".agent/progress.md"))
    # The job directories and the skill cache must stay writable for the backend.
    assert not is_protected(PurePosixPath(".agent/jobs/job-1/output"))
    assert not is_protected(PurePosixPath(".agent/skills-cache/x/SKILL.md"))


def test_memory_files_are_found_like_the_others(tmp_path: Path) -> None:
    (tmp_path / ".agent" / "notes").mkdir(parents=True)
    (tmp_path / ".agent" / "jobs").mkdir()
    (tmp_path / ".agent" / "MEMORY.md").write_text("# Memory\n", encoding="utf-8")

    found = [(path.relative, path.read_only) for path in find_protected_paths(tmp_path)]
    assert found == [(".agent/MEMORY.md", True), (".agent/notes", True), (".agent", False)]


def test_finds_existing_paths_only(tmp_path: Path) -> None:
    found = find_protected_paths(_repository(tmp_path))

    assert [(path.relative, path.is_dir, path.read_only) for path in found] == [
        (".git/hooks", True, True),
        (".git/config", False, True),
        (".vscode", True, True),
        (".envrc", False, True),
        # The directory holding protected paths: mounted onto itself, writable, so
        # that `mv .git .old` cannot carry the read-only mounts away.
        (".git", True, False),
    ]
    assert found[0].source == tmp_path / ".git" / "hooks"
    assert str(found[0].target) == "/workspace/.git/hooks"


def test_a_git_file_is_mounted_read_only(tmp_path: Path) -> None:
    # A worktree or submodule: `.git` is a file naming the real git directory.
    (tmp_path / ".git").write_text("gitdir: /elsewhere\n", encoding="utf-8")
    found = find_protected_paths(tmp_path)
    assert [(path.relative, path.is_dir, path.read_only) for path in found] == [
        (".git", False, True)
    ]
    assert is_protected(PurePosixPath(".git"))
    write_host_file(tmp_path, PurePosixPath(".git"), b"gitdir: ../repo/.git/worktrees/x\n")
    assert (tmp_path / ".git").read_bytes() == b"gitdir: ../repo/.git/worktrees/x\n"


def test_links_are_never_mounted(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    (outside / "hooks").mkdir(parents=True)
    workspace = tmp_path / "ws"
    workspace.mkdir()
    # `.vscode` pointing at a directory elsewhere on the host, and a `.git` whose
    # hooks directory is reached through a link.
    _symlink(workspace / ".vscode", outside, is_dir=True)
    (workspace / ".git").mkdir()
    _symlink(workspace / ".git" / "hooks", outside / "hooks", is_dir=True)
    (workspace / ".envrc").write_text("", encoding="utf-8")

    # `.git` itself is plain, so it is still anchored against renames.
    found = [(path.relative, path.read_only) for path in find_protected_paths(workspace)]
    assert found == [(".envrc", True), (".git", False)]


def test_is_protected_matches_whole_components() -> None:
    assert is_protected(PurePosixPath(".git/hooks/pre-commit"))
    assert is_protected(PurePosixPath(".git/config"))
    assert is_protected(PurePosixPath(".github/workflows/ci.yml"))
    assert is_protected(PurePosixPath(".vscode"))
    assert not is_protected(PurePosixPath(".git/objects/ab/cd"))
    assert not is_protected(PurePosixPath(".github/CODEOWNERS"))
    assert not is_protected(PurePosixPath(".vscode-old/settings.json"))
    assert not is_protected(PurePosixPath("src/.envrc"))


def test_write_host_file_creates_parents_and_keeps_the_mode(tmp_path: Path) -> None:
    write_host_file(tmp_path, PurePosixPath(".github/workflows/ci.yml"), b"on: push\n")
    target = tmp_path / ".github" / "workflows" / "ci.yml"
    assert target.read_bytes() == b"on: push\n"

    target.chmod(0o755)
    before = target.stat().st_mode
    write_host_file(tmp_path, PurePosixPath(".github/workflows/ci.yml"), b"on: [push]\n")
    assert target.read_bytes() == b"on: [push]\n"
    assert target.stat().st_mode == before
    assert sorted(p.name for p in target.parent.iterdir()) == ["ci.yml"]  # no leftovers


def test_single_file_mounts_are_rewritten_in_place(tmp_path: Path) -> None:
    _repository(tmp_path)
    config = tmp_path / ".git" / "config"
    inode = config.stat().st_ino

    write_host_file(tmp_path, PurePosixPath(".git/config"), b"[core]\n\tbare = false\n")

    assert config.read_bytes() == b"[core]\n\tbare = false\n"
    # Same file, so a container that has it mounted sees the new content.
    assert config.stat().st_ino == inode


def test_write_host_file_refuses_links(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    workspace = tmp_path / "ws"
    workspace.mkdir()
    _symlink(workspace / ".vscode", outside, is_dir=True)
    (workspace / ".git").mkdir()
    _symlink(workspace / ".git" / "config", outside / "config", is_dir=False)

    with pytest.raises(SandboxError):
        write_host_file(workspace, PurePosixPath(".vscode/tasks.json"), b"{}")
    with pytest.raises(SandboxError):
        write_host_file(workspace, PurePosixPath(".git/config"), b"x")
    assert list(outside.iterdir()) == []


def test_write_host_file_refuses_bad_paths_and_non_files(tmp_path: Path) -> None:
    (tmp_path / ".vscode" / "dir").mkdir(parents=True)
    for bad in ("../x", "/abs", ".", ".vscode/../../x"):
        with pytest.raises(SandboxError):
            write_host_file(tmp_path, PurePosixPath(bad), b"")
    with pytest.raises(SandboxError, match="not a regular file"):
        write_host_file(tmp_path, PurePosixPath(".vscode/dir"), b"")
    (tmp_path / ".envrc").write_text("", encoding="utf-8")
    with pytest.raises(SandboxError, match=r"not a plain directory|Not a directory"):
        write_host_file(tmp_path, PurePosixPath(".envrc/x"), b"")


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")
def test_write_host_file_reports_os_errors_as_sandbox_errors(tmp_path: Path) -> None:
    (tmp_path / ".vscode").mkdir(mode=0o500)
    try:
        if os.access(tmp_path / ".vscode", os.W_OK):
            pytest.skip("running as root")
        with pytest.raises(SandboxError, match="cannot write"):
            write_host_file(tmp_path, PurePosixPath(".vscode/a"), b"")
    finally:
        (tmp_path / ".vscode").chmod(0o700)


# --- the generated compose override ----------------------------------------------------


def _override(config: SandboxConfig, *, protect: bool) -> dict[str, object]:
    project = compose_project(config, protect_host_paths=protect)
    assert project.override is not None
    loaded = json.loads(project.override)
    assert isinstance(loaded, dict)
    return loaded


def test_override_mounts_the_protected_paths_read_only(tmp_path: Path) -> None:
    config = SandboxConfig(workspace=_repository(tmp_path))
    project = compose_project(config, protect_host_paths=True)

    service = _override(config, protect=True)["services"]["sandbox"]  # type: ignore[index]
    assert service["labels"] == {
        "atrox.config": project.config_digest,
        # Everything but the protected mounts: what a kept stale container must match.
        "atrox.base": project.base_digest,
        "atrox.protected": (
            ".git/hooks .git/config .vscode .envrc .agent/notes .agent/inbox .agent/log "
            ".agent/goals"
        ),
    }
    assert project.base_digest == compose_project(config, protect_host_paths=True).base_digest
    assert project.base_digest != compose_project(config, protect_host_paths=False).base_digest
    volumes = service["volumes"]
    # Starting a guarded container creates the memory directories first.
    assert [(volume["target"], volume["read_only"]) for volume in volumes] == [
        ("/workspace/.git/hooks", True),
        ("/workspace/.git/config", True),
        ("/workspace/.vscode", True),
        ("/workspace/.envrc", True),
        ("/workspace/.agent/notes", True),
        ("/workspace/.agent/inbox", True),
        ("/workspace/.agent/log", True),
        ("/workspace/.agent/goals", True),
        ("/workspace/.git", False),
        ("/workspace/.agent", False),
    ]
    assert all(volume["type"] == "bind" for volume in volumes)
    assert all(volume["bind"] == {"create_host_path": False} for volume in volumes)
    assert volumes[0]["source"] == (tmp_path / ".git" / "hooks").resolve().as_posix()
    assert project.argv("up")[-3:] == ["-f", "-", "up"]
    assert project.override is not None
    assert project.stdin() == project.override.encode()


def test_without_guardrails_nothing_is_mounted_and_the_digest_differs(tmp_path: Path) -> None:
    config = SandboxConfig(workspace=_repository(tmp_path))
    service = _override(config, protect=False)["services"]["sandbox"]  # type: ignore[index]

    assert "volumes" not in service
    assert service["labels"]["atrox.protected"] == ""
    on = compose_project(config, protect_host_paths=True).config_digest
    off = compose_project(config, protect_host_paths=False).config_digest
    assert on != off
    # A new protected path, a different limit: a different configuration.
    (tmp_path / ".mcp.json").write_text("{}", encoding="utf-8")
    assert compose_project(config, protect_host_paths=True).config_digest != on
    limited = config.model_copy(update={"pids_limit": 99})
    assert compose_project(limited, protect_host_paths=True).config_digest not in {on, off}


def test_commands_that_do_not_create_the_container_get_no_override(tmp_path: Path) -> None:
    project = compose_project(SandboxConfig(workspace=_repository(tmp_path)))
    assert (project.override, project.config_digest, project.stdin()) == (None, "", None)
    assert "-" not in project.argv("down")


def test_dollar_signs_in_paths_are_not_interpolated(tmp_path: Path) -> None:
    workspace = tmp_path / "a$HOME"
    _repository(workspace)
    override = _override(SandboxConfig(workspace=workspace), protect=True)
    service = override["services"]["sandbox"]  # type: ignore[index]
    assert "a$$HOME/.git/hooks" in service["volumes"][0]["source"]
