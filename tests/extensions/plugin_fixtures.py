"""Helpers for the plugin tests: the fixture plugins, a plugin writer and a fake git."""

import json
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from atrox.extensions.plugins import GitFetcher, PluginInstaller, PluginStore
from atrox.sandbox._common import DEFAULT_MAX_OUTPUT_BYTES, ChunkSink
from atrox.sandbox.process import ProcessResult

FIXTURE_PLUGINS: Final[Path] = Path(__file__).parent / "fixtures" / "plugins"
"""Hand-written plugins, one per layout, and a marketplace listing them:

* ``review-kit``: Claude Code layout (commands, agents, skills, hooks, .mcp.json,
  userConfig, network hosts, an unsupported ``outputStyles``);
* ``notes-codex``: Codex layout (skills, an HTTP MCP server, unsupported apps);
* ``lint-ap``: Agent Plugins 1.0 (``$schema``, ``extensions``, mcp.json with types);
* ``bare-tools``: no manifest (inferred from ``commands/`` and ``skills/``).
"""

COMMIT: Final[str] = "0123456789abcdef0123456789abcdef01234567"


def write_plugin(root: Path, files: Mapping[str, str | bytes | Mapping[str, Any]]) -> Path:
    """Write a plugin directory: each value is text, bytes or JSON data."""
    for name, content in files.items():
        path = root.joinpath(*name.split("/"))
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            path.write_bytes(content)
        elif isinstance(content, str):
            path.write_text(content, encoding="utf-8", newline="\n")
        else:
            path.write_text(json.dumps(content), encoding="utf-8", newline="\n")
    root.mkdir(parents=True, exist_ok=True)
    return root


def copy_fixture(name: str, destination: Path) -> Path:
    """Copy the fixture plugin (or marketplace, ``"."``) ``name`` to ``destination``."""
    source = FIXTURE_PLUGINS if name == "." else FIXTURE_PLUGINS / name
    shutil.copytree(source, destination)
    return destination


class FakeGit:
    """A process runner that plays git: ``clone`` copies a registered directory.

    Attributes:
        repositories: URL -> the directory a clone of it copies.
        commit: What ``rev-parse HEAD`` reports (``checkout <sha>`` changes it).
        calls: Every argument vector run.
    """

    def __init__(self, repositories: Mapping[str, Path], *, commit: str = COMMIT) -> None:
        self.repositories = dict(repositories)
        self.commit = commit
        self.calls: list[list[str]] = []
        self.fail: str | None = None

    async def run(  # noqa: PLR0913 - the ProcessRunner signature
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
        del timeout_s, stdin, cwd, max_output_bytes, on_chunk
        args = list(argv)
        self.calls.append(args)
        assert env is not None
        assert env["GIT_TERMINAL_PROMPT"] == "0"
        assert env["GIT_PROTOCOL_FROM_USER"] == "0"
        assert "GIT_DIR" not in env
        if self.fail is not None:
            return ProcessResult(exit_code=128, stderr=self.fail.encode())
        if "clone" in args:
            url, destination = args[-2], Path(args[-1])
            assert args[-3] == "--"
            source = self.repositories.get(url)
            if source is None:
                return ProcessResult(exit_code=128, stderr=b"fatal: repository not found")
            shutil.copytree(source, destination)
            (destination / ".git").mkdir()
            (destination / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
            return ProcessResult(exit_code=0)
        if "checkout" in args:
            self.commit = args[-1]
            return ProcessResult(exit_code=0)
        if "rev-parse" in args:
            return ProcessResult(exit_code=0, stdout=f"{self.commit}\n".encode())
        return ProcessResult(exit_code=1, stderr=b"unexpected git command")


def make_installer(
    home: Path, cwd: Path, repositories: Mapping[str, Path] | None = None
) -> tuple[PluginInstaller, FakeGit]:
    """An installer for ``home`` whose git is a :class:`FakeGit`."""
    git = FakeGit(repositories or {})
    fetcher = GitFetcher(git, env={"PATH": "", "GIT_DIR": "/elsewhere"})
    return PluginInstaller(PluginStore(home), fetcher, cwd=cwd), git
