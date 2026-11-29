"""Helpers shared by the safety tests: a real store on a temporary workspace."""

import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from atrox.core import Clock, IdGenerator, SystemClock
from atrox.safety import SnapshotOptions, SnapshotStore
from atrox.sandbox import AsyncioProcessRunner, ProcessResult, ProcessRunner
from atrox.sandbox._common import DEFAULT_MAX_OUTPUT_BYTES, ChunkSink

Tree = dict[str, bytes | tuple[str, str]]


@dataclass
class RecordingRunner:
    """Runs git for real and remembers every call (argv, timeout, environment)."""

    inner: ProcessRunner = field(default_factory=AsyncioProcessRunner)
    calls: list[tuple[tuple[str, ...], float, Mapping[str, str]]] = field(default_factory=list)

    async def run(  # noqa: PLR0913 - mirrors ProcessRunner.run
        self,
        argv: Sequence[str],
        *,
        timeout_s: float,
        stdin: bytes | None = None,
        env: Mapping[str, str] | None = None,
        cwd: str | None = None,
        max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
        on_chunk: ChunkSink | None = None,
    ) -> ProcessResult:
        self.calls.append((tuple(argv), timeout_s, dict(env or {})))
        return await self.inner.run(
            argv,
            timeout_s=timeout_s,
            stdin=stdin,
            env=env,
            cwd=cwd,
            max_output_bytes=max_output_bytes,
            on_chunk=on_chunk,
        )

    def commands(self) -> list[str]:
        """The git subcommands run so far, in order."""
        return [argv[1] for argv, _, _ in self.calls]


def make_store(  # noqa: PLR0913 - test wiring
    workspace: Path,
    home: Path,
    *,
    runner: ProcessRunner | None = None,
    clock: Clock | None = None,
    options: SnapshotOptions | None = None,
    environ: Mapping[str, str] | None = None,
) -> SnapshotStore:
    """Build a store on a real git with the system clock unless told otherwise."""
    return SnapshotStore(
        workspace=workspace,
        home=home,
        runner=runner if runner is not None else AsyncioProcessRunner(),
        clock=clock if clock is not None else SystemClock(),
        ids=IdGenerator(),
        options=options,
        environ=environ,
    )


def write(root: Path, files: Mapping[str, bytes | str]) -> None:
    """Create or replace files under ``root`` (text is written without translation)."""
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content.encode("utf-8") if isinstance(content, str) else content)


def read_tree(root: Path) -> Tree:
    """Return every file under ``root`` (``.git`` directories excepted) by relative path.

    Regular files map to their bytes, symbolic links to ``("link", target)``.
    """
    found: Tree = {}
    for directory, names, files in os.walk(root):
        names[:] = [name for name in names if name != ".git"]
        for name in [*files, *(n for n in names if (Path(directory) / n).is_symlink())]:
            path = Path(directory) / name
            key = path.relative_to(root).as_posix()
            if path.is_symlink():
                found[key] = ("link", os.readlink(path))
            elif name != ".git":
                found[key] = path.read_bytes()
    return found


def user_git(cwd: Path, *args: str) -> str:
    """Run the *user's* git in ``cwd`` (a plain repository, not the shadow one)."""
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    env.update(
        GIT_AUTHOR_NAME="t",
        GIT_AUTHOR_EMAIL="t@example.invalid",
        GIT_COMMITTER_NAME="t",
        GIT_COMMITTER_EMAIL="t@example.invalid",
        GIT_CONFIG_NOSYSTEM="1",
    )
    done = subprocess.run(
        ["git", "-c", "core.autocrlf=false", *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        check=True,
        timeout=60,
    )
    return done.stdout.decode("utf-8", "replace")


def run_python(script: str, *args: str) -> "subprocess.Popen[bytes]":
    """Start a second Python process running ``script`` (for two-process tests)."""
    return subprocess.Popen(
        [sys.executable, "-c", script, *args],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
