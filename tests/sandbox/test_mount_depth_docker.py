"""Docker Desktop's bind-mount depth limit, for real (#99). Opt-in: ``pytest --run-docker``.

On Docker Desktop for Windows a process that is not root gets ``Input/output error``
from a bind mount whose host path has more than 16 names below the drive. These tests
show exactly what fails (``docker run`` with plain mounts), and what ATROX does about
each of its mounts: the workspace and the protected sub-mounts are checked before the
container is created, and the egress proxy's configuration works from any depth
because squid reads it as root.

Windows only: elsewhere there is no such limit. Uses the ``atrox-sandbox:test`` image
of the other docker tests (built by them, or by ``docker compose build``); everything
created is called ``atrox-test-99-*`` and removed afterwards. The proxy test needs
network access (PyPI), like the other egress tests.
"""

import asyncio
import os
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Final

import pytest

from atrox.core import SandboxConfig, SandboxError
from atrox.sandbox import (
    DockerBackend,
    assets_dir,
    compose,
    compose_down,
    compose_up,
    inspect_container,
)
from atrox.sandbox.compose import DESKTOP_MOUNT_DEPTH, host_path_depth

pytestmark = [
    pytest.mark.docker,
    pytest.mark.skipif(sys.platform != "win32", reason="Docker Desktop for Windows only"),
]

IMAGE: Final[str] = "atrox-sandbox:test"
NAME: Final[str] = "atrox-test-99"
LIMIT: Final[int] = DESKTOP_MOUNT_DEPTH
EIO: Final[str] = "Input/output error"
_CURL: Final[str] = "env -u NO_PROXY -u no_proxy curl -sS -o /dev/null -m 15 -w '%{http_code}' "


@pytest.fixture(scope="module", autouse=True)
def _image() -> None:
    found = subprocess.run(
        ["docker", "image", "inspect", IMAGE], capture_output=True, check=False, timeout=60
    )
    if found.returncode != 0:
        pytest.skip(f"{IMAGE} is not built (run the other docker tests first)")


def at_depth(base: Path, depth: int) -> Path:
    """A directory ``depth`` folders below the drive, made of one-letter names."""
    path = base.resolve()
    assert host_path_depth(path) < depth, path
    while host_path_depth(path) < depth:
        path /= "d"
    path.mkdir(parents=True)
    return path


def run(source: Path, user: str, script: str) -> subprocess.CompletedProcess[str]:
    """Run ``script`` in a throwaway container with ``source`` mounted at ``/m``."""
    argv = ["docker", "run", "--rm", "--name", f"{NAME}-run-{os.getpid()}", "--user", user]
    # Root without any capability: what matters is the uid.
    argv += ["--cap-drop", "ALL", "--entrypoint", "sh"]
    argv += ["-v", f"{source.as_posix()}:/m", IMAGE, "-c", script]
    return subprocess.run(argv, capture_output=True, text=True, check=False, timeout=120)


# --- what fails ------------------------------------------------------------------------


@pytest.mark.parametrize("user", ["0:0", "1000:1000", "65534:65534"])
@pytest.mark.parametrize("extra", [0, 1, 5])
def test_a_directory_mount_deeper_than_the_limit_fails_for_non_root(
    tmp_path: Path, user: str, extra: int
) -> None:
    source = at_depth(tmp_path, LIMIT + extra)
    (source / "f").write_bytes(b"hi\n")
    result = run(source, user, "cat /m/f && ls /m >/dev/null && touch /m/new && echo ok")
    if user == "0:0" or extra == 0:
        assert result.stdout == "hi\nok\n", result.stderr
    else:
        assert result.returncode != 0
        assert EIO in result.stderr


@pytest.mark.parametrize("user", ["0:0", "1000:1000"])
@pytest.mark.parametrize("extra", [0, 1])
def test_a_file_mount_counts_the_files_name(tmp_path: Path, user: str, extra: int) -> None:
    folder = at_depth(tmp_path, LIMIT - 1 + extra)
    source = folder / "f"
    source.write_bytes(b"hi\n")
    assert host_path_depth(source) == LIMIT + extra
    result = run(source, user, "cat /m")
    if user == "0:0" or extra == 0:
        assert result.stdout == "hi\n", result.stderr
    else:
        assert EIO in result.stderr


def test_depth_inside_the_mount_does_not_matter(tmp_path: Path) -> None:
    source = at_depth(tmp_path, LIMIT - 4)
    inner = at_depth(source, LIMIT + 10)
    (inner / "f").write_bytes(b"hi\n")
    relative = inner.relative_to(source).as_posix()
    result = run(source, "1000:1000", f"cat /m/{relative}/f && echo deep > /m/{relative}/g")
    assert result.stdout == "hi\n", result.stderr
    assert (inner / "g").read_text(encoding="utf-8") == "deep\n"


def test_a_junction_does_not_shorten_the_path(tmp_path: Path) -> None:
    target = at_depth(tmp_path, LIMIT + 2)
    (target / "f").write_bytes(b"hi\n")
    link = tmp_path / "j"
    made = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(link), str(target)],
        capture_output=True,
        check=False,
        timeout=60,
    )
    assert made.returncode == 0, made.stderr
    try:
        result = run(link, "1000:1000", "cat /m/f")
        assert EIO in result.stderr
    finally:
        os.rmdir(link)


# --- the workspace and the protected sub-mounts ----------------------------------------


def _config(workspace: Path, suffix: str, **settings: object) -> SandboxConfig:
    return SandboxConfig.model_validate(
        {"container_name": f"{NAME}-{suffix}", "image": IMAGE, "workspace": workspace, **settings}
    )


@pytest.fixture
def down() -> Iterator[list[SandboxConfig]]:
    configs: list[SandboxConfig] = []
    yield configs
    for config in configs:
        asyncio.run(compose_down(config, remove_volumes=True))


def _guarded_project(workspace: Path) -> None:
    (workspace / ".git" / "hooks").mkdir(parents=True)
    (workspace / ".git" / "config").write_bytes(b"[core]\n")
    (workspace / ".agent").mkdir()
    (workspace / ".agent" / "MEMORY.md").write_bytes(b"# Memory\n")
    (workspace / "README.md").write_bytes(b"hello\n")


async def test_a_too_deep_workspace_is_refused_before_any_container_exists(
    tmp_path: Path, down: list[SandboxConfig]
) -> None:
    workspace = at_depth(tmp_path, LIMIT + 1)
    config = _config(workspace, "ws")
    down.append(config)
    with pytest.raises(SandboxError, match="too deep for Docker Desktop") as caught:
        await compose_up(config, protect_host_paths=False)
    assert f"the workspace ({LIMIT + 1})" in str(caught.value)
    assert not (await inspect_container(f"{NAME}-ws")).exists


async def test_without_the_check_the_agent_only_sees_eio_later(
    tmp_path: Path, down: list[SandboxConfig], monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = at_depth(tmp_path, LIMIT + 1)
    (workspace / "README.md").write_bytes(b"hello\n")
    config = _config(workspace, "unchecked")
    down.append(config)
    monkeypatch.setattr(compose, "mount_depth_limit", lambda workspace: None)
    backend = DockerBackend(config, protect_host_paths=False)
    await backend.ensure_running()
    result = await backend.run("cat /workspace/README.md")
    assert result.exit_code != 0
    assert EIO in result.stderr_text


async def test_protected_sub_mounts_set_a_lower_limit(
    tmp_path: Path, down: list[SandboxConfig], monkeypatch: pytest.MonkeyPatch
) -> None:
    # The workspace itself fits; `.git/hooks` and `.agent/notes` lie 2 folders deeper.
    workspace = at_depth(tmp_path, LIMIT - 1)
    _guarded_project(workspace)
    config = _config(workspace, "protected")
    down.append(config)
    with pytest.raises(SandboxError) as caught:
        await compose_up(config, protect_host_paths=True)
    message = str(caught.value)
    assert f".git/hooks ({LIMIT + 1})" in message
    assert f"may be at most {LIMIT - 2} folders deep" in message
    assert "the workspace (" not in message

    # This is what the check prevents: the workspace works, the protected paths do not.
    monkeypatch.setattr(compose, "mount_depth_limit", lambda workspace: None)
    backend = DockerBackend(config, protect_host_paths=True)
    await backend.ensure_running()
    assert (await backend.run("cat /workspace/README.md")).stdout_text == "hello\n"
    hooks = await backend.run("ls /workspace/.git/hooks")
    assert EIO in hooks.stderr_text
    memory = await backend.run("cat /workspace/.agent/MEMORY.md")
    assert EIO in memory.stderr_text


async def test_a_guarded_workspace_at_its_limit_works(
    tmp_path: Path, down: list[SandboxConfig]
) -> None:
    workspace = at_depth(tmp_path, LIMIT - 2)
    _guarded_project(workspace)
    config = _config(workspace, "fits")
    down.append(config)
    backend = DockerBackend(config, protect_host_paths=True)
    await backend.ensure_running()
    result = await backend.run(
        "cat /workspace/.agent/MEMORY.md /workspace/.git/config && ls /workspace/.agent/notes"
        " && touch /workspace/new"
    )
    assert result.exit_code == 0, result.stderr_text
    assert (workspace / "new").exists()
    refused = await backend.run("touch /workspace/.git/config")
    assert refused.exit_code != 0
    assert "Read-only file system" in refused.stderr_text


# --- the egress proxy's configuration --------------------------------------------------


async def test_the_proxy_reads_its_configuration_from_any_depth(
    tmp_path: Path, down: list[SandboxConfig], monkeypatch: pytest.MonkeyPatch
) -> None:
    """squid.conf and the allowlist are bind mounts too, but squid parses them as root."""
    assets = at_depth(tmp_path / "assets", LIMIT + 6)
    shutil.copytree(assets_dir(), assets, dirs_exist_ok=True)
    assert host_path_depth(assets / "egress" / "squid.conf") == LIMIT + 8
    allowlist = at_depth(tmp_path / "home", LIMIT + 4) / "allowlist.txt"
    allowlist.write_bytes(b".pypi.org\n.pythonhosted.org\n")
    monkeypatch.setenv("ATROX_ALLOWLIST", allowlist.as_posix())
    workspace = tmp_path / "ws"
    workspace.mkdir()
    config = _config(workspace, "egress", network="allowlist")
    down.append(config)
    backend = DockerBackend(config, assets=assets, protect_host_paths=False)
    await backend.ensure_running()
    try:
        allowed = await backend.run(_CURL + "https://pypi.org/simple/pip/", timeout_s=60)
        assert allowed.stdout_text == "200", allowed.stderr_text
        refused = await backend.run(_CURL + "http://example.com/", timeout_s=60)
        assert refused.stdout_text == "403", refused.stderr_text
    finally:
        await compose_down(config, assets=assets, remove_volumes=True)
