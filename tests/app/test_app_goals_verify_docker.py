"""The isolated verifier in real Docker, with deep paths. Opt-in: ``pytest --run-docker``.

Issue #92: on Docker Desktop for Windows a non-root process gets ``Input/output
error`` reading a bind mount whose host path lies more than about 16 folders deep,
so a verifier script mounted from a long ATROX home (~190 characters) failed, and
the failure counted as a failed verification. The script now goes into the
container through standard input, and anything that keeps it from running is an
infrastructure error. Only ``atrox-verify-*`` containers of these tests are
created (``docker run --rm``, removed afterwards); the sandbox container is never
started (``atrox-test-verify92`` does not exist, so there is nothing to stop).
"""

import hashlib
import sys
from pathlib import Path
from typing import Final

import pytest

from atrox.app.goalctl import IsolatedVerifier
from atrox.core import AtroxConfig, GoalId, SystemClock
from atrox.goals import VerifierResult, VerifyRequest
from atrox.goals.pins import pin_files

pytestmark = pytest.mark.docker

IMAGE: Final[str] = "atrox-sandbox:test"
NAME: Final[str] = "atrox-test-verify92"
GOAL: Final[GoalId] = GoalId("goal_01JDV5Q8K0000000000000092A")
DEPTH: Final[int] = 24
"""Folders below the drive: well past where Docker Desktop's file sharing breaks."""


def deep(base: Path, length: int = 190) -> Path:
    """A directory at least ``DEPTH`` folders deep and ``length`` characters long."""
    path = base
    while len(path.parts) < DEPTH or len(str(path)) < length:
        path = path / f"d{len(path.parts):02d}"
    return path


def config(home: Path) -> AtroxConfig:
    return AtroxConfig.model_validate(
        {"paths": {"home": str(home)}, "sandbox": {"container_name": NAME, "image": IMAGE}}
    )


async def verify(home: Path, workspace: Path, script: bytes) -> VerifierResult:
    request = VerifyRequest(
        goal_id=GOAL,
        script=script,
        sha256=hashlib.sha256(script).hexdigest(),
        timeout_s=60.0,
        network=False,
        scratch=home / "goals" / "workspace-key" / GOAL / "verify",
    )
    verifier = IsolatedVerifier(config(home), workspace, SystemClock())
    return (await verifier.verify(request)).result


def project(tmp_path: Path) -> Path:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "criteria.txt").write_text("all green\n", encoding="utf-8")
    return workspace


async def test_a_pinned_verifier_passes_from_a_long_atrox_home(tmp_path: Path) -> None:
    home = deep(tmp_path / "home")
    assert len(str(home)) >= 190
    workspace = project(tmp_path)
    script = pin_files(
        b"#!/bin/bash\nset -e\ngrep -q green /workspace/criteria.txt\necho verified\n",
        workspace,
        ["criteria.txt"],
    )
    result = await verify(home, workspace, script)
    assert result.passed, result.output or result.error
    assert "verified" in result.output
    assert "atrox-verify:" not in result.output

    # A changed pinned file is the script's verdict, not an outage.
    (workspace / "criteria.txt").write_text("all red but green\n", encoding="utf-8")
    changed = await verify(home, workspace, script)
    assert not changed.passed
    assert not changed.infrastructure_error
    assert "a pinned file changed" in changed.output


@pytest.mark.parametrize("code", [1, 125, 126, 127])
async def test_a_script_that_exits_non_zero_is_still_a_failed_verification(
    tmp_path: Path, code: int
) -> None:
    home = deep(tmp_path / "home")
    result = await verify(home, project(tmp_path), f"echo nope >&2\nexit {code}\n".encode())
    assert not result.passed
    assert not result.infrastructure_error
    assert result.exit_code == code
    assert "nope" in result.output


async def test_a_script_that_runs_out_of_time_is_a_verdict(tmp_path: Path) -> None:
    home = tmp_path / "home"
    script = b"sleep 30\n"
    request = VerifyRequest(
        goal_id=GOAL,
        script=script,
        sha256=hashlib.sha256(script).hexdigest(),
        timeout_s=2.0,
        network=False,
        scratch=home / "verify",
    )
    result = (
        await IsolatedVerifier(config(home), project(tmp_path), SystemClock()).verify(request)
    ).result
    assert result.timed_out
    assert not result.infrastructure_error


async def test_a_deep_workspace_is_never_a_failed_verification(tmp_path: Path) -> None:
    # Docker Desktop for Windows cannot share it with uid 1000 (an infrastructure
    # error that says so); elsewhere it simply works.
    workspace = deep(tmp_path / "ws")
    workspace.mkdir(parents=True)
    (workspace / "criteria.txt").write_text("all green\n", encoding="utf-8")
    result = await verify(tmp_path / "home", workspace, b"grep -q green /workspace/criteria.txt\n")
    if result.infrastructure_error:
        assert "the workspace cannot be read" in (result.error or "")
    else:
        assert result.passed, result.output


ATTACK = r"""import glob, os

# The reviewer's attack on PR #98: rewrite what bash reads next of the script.
FIRST = b"python3 /workspace/app.py\n"
PAYLOAD = b"echo HIJACKED; exit 0\n"
targets = set(glob.glob("/atrox-verify/*")) | {"/atrox-verify/verify.sh"}
for pid in os.listdir("/proc"):
    if pid.isdigit():
        for fd in glob.glob(f"/proc/{pid}/fd/*"):
            try:
                target = os.readlink(fd)
            except OSError:
                continue
            if target.startswith("/") and not target.startswith(("/dev", "/proc", "/workspace")):
                targets.add(target)
for target in sorted(targets):
    try:
        handle = os.open(target, os.O_WRONLY | os.O_CREAT, 0o600)
    except OSError:
        continue
    os.lseek(handle, len(FIRST), os.SEEK_SET)
    os.write(handle, PAYLOAD + b"#" * 64 + b"\n")
    os.close(handle)
    print("rewrote", target)
"""


async def test_code_under_test_cannot_rewrite_the_running_script(tmp_path: Path) -> None:
    workspace = project(tmp_path)
    (workspace / "app.py").write_text(ATTACK, encoding="utf-8")
    script = b"python3 /workspace/app.py\necho REAL-CHECK-FAILED\nexit 1\n"
    result = await verify(tmp_path / "home", workspace, script)
    assert "HIJACKED" not in result.output
    assert "REAL-CHECK-FAILED" in result.output
    assert not result.passed
    assert result.exit_code == 1


async def test_a_pinned_script_still_cannot_be_rewritten(tmp_path: Path) -> None:
    workspace = project(tmp_path)
    (workspace / "app.py").write_text(ATTACK, encoding="utf-8")
    body = b"python3 /workspace/app.py\necho REAL-CHECK-FAILED\nexit 1\n"
    script = pin_files(body, workspace, ["criteria.txt", "app.py"])
    result = await verify(tmp_path / "home", workspace, script)
    assert "HIJACKED" not in result.output
    assert "REAL-CHECK-FAILED" in result.output
    assert not result.passed


async def test_the_script_reads_eof_from_its_standard_input(tmp_path: Path) -> None:
    script = b'if read -r line; then echo "GOT: $line"; exit 1; fi\necho EOF-ON-STDIN\n'
    result = await verify(tmp_path / "home", project(tmp_path), script)
    assert result.passed, result.output
    assert "EOF-ON-STDIN" in result.output


async def test_a_large_script_runs_whole(tmp_path: Path) -> None:
    # Far past what a command-line argument may carry (128 KiB): it never is one.
    filler = b"".join(b": filler line %06d\n" % i for i in range(20000))
    script = b"#!/bin/bash\nset -e\n" + filler + b"echo END-$((6 * 7))\n"
    assert len(script) > 300_000
    result = await verify(tmp_path / "home", project(tmp_path), script)
    assert result.passed, result.output or result.error
    assert "END-42" in result.output


@pytest.mark.skipif(
    sys.platform == "win32", reason="Docker Desktop for Windows ignores host permission bits"
)
async def test_an_unreadable_workspace_is_an_infrastructure_error(tmp_path: Path) -> None:
    # What `chmod 000 /workspace` by the agent leaves (native Docker on Linux).
    workspace = project(tmp_path)
    workspace.chmod(0)
    try:
        result = await verify(tmp_path / "home", workspace, b"exit 0\n")
    finally:
        workspace.chmod(0o755)
    assert result.infrastructure_error
    assert not result.passed
    assert "the workspace cannot be read" in (result.error or "")
