"""Plugin agents (which run, with what) and the bounds of a plugin's git clone."""

import asyncio
import dataclasses
import os
import shutil
import stat
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest
from plugin_fixtures import COMMIT, FIXTURE_PLUGINS, FakeGit, write_plugin
from toolsearch_fakes import entry

from atrox.core import FakeClock, PluginError, SystemClock
from atrox.extensions.plugins import (
    AgentSupport,
    GitFetcher,
    PluginInstaller,
    PluginStore,
    agent_runs_with,
    load_plugin,
)
from atrox.extensions.plugins.install import tree_usage
from atrox.extensions.plugins.marketplace import GitSource
from atrox.extensions.toolsearch import ToolSearchSettings, plan_loading
from atrox.sandbox import AsyncioProcessRunner
from atrox.sandbox._common import DEFAULT_MAX_OUTPUT_BYTES, ChunkSink
from atrox.sandbox.process import ProcessResult

URL = "https://example.invalid/kit.git"

# --- which agents run --------------------------------------------------------------


@pytest.mark.parametrize(
    ("tools", "runs_with"),
    [
        (("Read", "Grep", "Glob"), ("glob", "grep", "read")),
        (("Read", "Bash(git log:*)"), ("bash", "read")),
        (("LS", "read"), ("glob", "read")),
        (("Read", "Edit"), None),
        (("Read", "WebFetch"), None),
        ((), None),
        (None, None),
    ],
)
def test_an_agent_runs_only_with_read_only_tools(
    tools: tuple[str, ...] | None, runs_with: tuple[str, ...] | None
) -> None:
    assert agent_runs_with(tools) == runs_with


def test_the_loader_marks_runnable_agents_with_their_tools(tmp_path: Path) -> None:
    root = write_plugin(
        tmp_path / "kit",
        {
            ".claude-plugin/plugin.json": {"name": "kit"},
            "agents/reader.md": "---\ndescription: Reads.\ntools: Read, Bash\n---\nRead.",
            "agents/all.md": "---\ndescription: Everything.\n---\nAnything.",
        },
    )

    agents = {agent.name: agent for agent in load_plugin(root).agents}

    assert agents["kit:reader"].support is AgentSupport.READ_ONLY
    assert agents["kit:reader"].runs_with == ("bash", "read")
    assert agents["kit:all"].support is AgentSupport.UNSUPPORTED
    assert agents["kit:all"].runs_with == ()
    fixture = {agent.name: agent for agent in load_plugin(FIXTURE_PLUGINS / "review-kit").agents}
    assert fixture["review-kit:fixer"].support is AgentSupport.UNSUPPORTED


def test_a_deferred_entry_stays_out_of_the_prefix_even_from_a_small_source() -> None:
    agent = dataclasses.replace(entry("agent", "Run a plugin agent.", kind="plugin"), defer=True)
    small = entry("mcp__tiny__ping", "Ping.")

    plan = plan_loading([agent, small], ToolSearchSettings())
    off = plan_loading([agent, small], ToolSearchSettings(enabled=False))

    assert [item.name for item in plan.deferred] == ["agent"]
    assert [item.name for item in plan.loaded] == ["mcp__tiny__ping"]
    assert {item.name for item in off.loaded} == {"agent", "mcp__tiny__ping"}


# --- the clone's bounds --------------------------------------------------------------


class GrowingGit(FakeGit):
    """A git whose clone writes ``size`` bytes (and ``files`` empty files) and then hangs.

    With ``read_only`` the pack file is read-only, as git for Windows writes it.
    """

    def __init__(self, size: int, *, files: int = 0, read_only: bool = False) -> None:
        super().__init__({})
        self.size = size
        self.files = files
        self.read_only = read_only
        self.stopped = False
        self.started = asyncio.Event()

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
        if "clone" not in argv:
            return await super().run(argv, timeout_s=timeout_s, env=env)
        self.calls.append(list(argv))
        destination = Path(argv[-1])
        (destination / ".git").mkdir(parents=True)
        pack = destination / ".git" / "pack"
        pack.write_bytes(b"x" * self.size)
        for index in range(self.files):
            (destination / f"f{index}").write_bytes(b"")
        if self.read_only:
            os.chmod(pack, stat.S_IREAD)
            os.chmod(destination / ".git", stat.S_IREAD | stat.S_IEXEC)
        self.started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.stopped = True
            raise
        raise AssertionError("unreachable")


class SlowGit(FakeGit):
    """A git that reports every command as killed at its time limit."""

    def __init__(self) -> None:
        super().__init__({})
        self.limits: list[float] = []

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
        self.limits.append(timeout_s)
        return ProcessResult(exit_code=-9, timed_out=True)


async def test_a_clone_that_grows_too_large_is_stopped_and_removed(tmp_path: Path) -> None:
    git = GrowingGit(size=4096)
    fetcher = GitFetcher(git, env={}, max_bytes=1024, poll_s=0.01, clock=SystemClock())
    destination = tmp_path / "clone"

    with pytest.raises(PluginError, match=r"plugins\.clone_max_mb"):
        await asyncio.wait_for(fetcher.fetch(GitSource(URL), destination), timeout=10)

    assert git.stopped
    assert not destination.exists()
    left = await asyncio.to_thread(lambda: list(tmp_path.iterdir()))
    assert left == []  # the empty hooks directory is gone too


async def test_a_slow_clone_fails_with_the_time_limit_and_leaves_nothing(tmp_path: Path) -> None:
    git = SlowGit()
    fetcher = GitFetcher(git, env={}, timeout_s=42.0)
    destination = tmp_path / "clone"

    with pytest.raises(PluginError, match=r"within 42 s \(plugins\.clone_timeout_s\)"):
        await fetcher.fetch(GitSource(URL), destination)

    assert 0 < git.limits[0] <= 42.0
    assert not destination.exists()


async def test_the_time_limit_handed_to_git_is_exact_at_any_clock_reading(tmp_path: Path) -> None:
    # At this monotonic reading ``(t + 42.0) - t`` is 42.000000000116415 in floats.
    clock = FakeClock(monotonic_start=1048569.2025532842)
    git = SlowGit()
    fetcher = GitFetcher(git, env={}, timeout_s=42.0, clock=clock)

    with pytest.raises(PluginError, match="within 42 s"):
        await fetcher.fetch(GitSource(URL), tmp_path / "clone")

    assert git.limits == [42.0]


async def test_a_cancelled_fetch_removes_its_clone(tmp_path: Path) -> None:
    git = GrowingGit(size=10)
    fetcher = GitFetcher(git, env={}, poll_s=0.01)
    destination = tmp_path / "clone"
    task = asyncio.ensure_future(fetcher.fetch(GitSource(URL), destination))
    await git.started.wait()

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert git.stopped
    assert not destination.exists()


async def test_an_unpinned_clone_is_shallow_and_a_pinned_one_partial(tmp_path: Path) -> None:
    git = FakeGit({URL: FIXTURE_PLUGINS / "review-kit"})
    fetcher = GitFetcher(git, env={})

    await fetcher.fetch(GitSource(URL, ref="v1"), tmp_path / "a")
    await fetcher.fetch(GitSource(URL, sha=COMMIT), tmp_path / "b")

    shallow, partial = (call for call in git.calls if "clone" in call)
    assert shallow[shallow.index("--depth") : shallow.index("--depth") + 2] == ["--depth", "1"]
    assert "--branch" in shallow
    assert "--filter=blob:none" not in shallow
    assert "--filter=blob:none" in partial
    assert "--no-checkout" in partial
    assert "--depth" not in partial  # a shallow clone may not reach the pinned commit
    assert any("checkout" in call and COMMIT in call for call in git.calls)


async def test_the_installer_cleans_up_after_a_bounded_failure(tmp_path: Path) -> None:
    fetcher = GitFetcher(GrowingGit(size=4096), env={}, max_bytes=1024, poll_s=0.01)
    installer = PluginInstaller(PluginStore(tmp_path / "home"), fetcher, cwd=tmp_path)

    with pytest.raises(PluginError, match="clone_max_mb"):
        await installer.prepare(URL)

    staging = installer.store.root / "staging"
    assert not staging.exists() or not any(staging.iterdir())


def test_tree_usage_counts_bytes_and_entries_and_stops_past_a_bound(tmp_path: Path) -> None:
    (tmp_path / "a").write_bytes(b"x" * 100)
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "b").write_bytes(b"y" * 50)

    assert tree_usage(tmp_path) == (150, 3)
    assert tree_usage(tmp_path, max_bytes=10)[0] > 10
    assert tree_usage(tmp_path, max_entries=1)[1] == 2
    assert tree_usage(tmp_path / "missing") == (0, 0)


async def test_a_clone_with_too_many_files_is_stopped_and_removed(tmp_path: Path) -> None:
    git = GrowingGit(size=10, files=150)
    fetcher = GitFetcher(git, env={}, max_files=100, poll_s=0.01)
    destination = tmp_path / "clone"

    with pytest.raises(PluginError, match=r"plugins\.clone_max_files"):
        await asyncio.wait_for(fetcher.fetch(GitSource(URL), destination), timeout=10)

    assert git.stopped
    assert not destination.exists()


async def test_read_only_git_files_are_removed_after_a_failure(tmp_path: Path) -> None:
    git = GrowingGit(size=4096, read_only=True)
    fetcher = GitFetcher(git, env={}, max_bytes=1024, poll_s=0.01)
    destination = tmp_path / "clone"

    with pytest.raises(PluginError, match="clone_max_mb"):
        await asyncio.wait_for(fetcher.fetch(GitSource(URL), destination), timeout=10)

    assert not destination.exists()


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
async def test_real_git_partial_clone_checks_out_the_pinned_commit(tmp_path: Path) -> None:
    repo = write_plugin(tmp_path / "repo", {".claude-plugin/plugin.json": {"name": "kit"}})
    env = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid"}
    env |= {"GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.invalid"}

    def git(*args: str) -> str:
        done = subprocess.run(
            ["git", "-C", str(repo), *args],
            capture_output=True,
            text=True,
            check=True,
            env={**_base_env(), **env},
        )
        return done.stdout.strip()

    git("init", "--quiet")
    git("add", ".")
    git("commit", "--quiet", "-m", "one")
    first = git("rev-parse", "HEAD")
    (repo / "later.txt").write_text("two", encoding="utf-8")
    git("add", ".")
    git("commit", "--quiet", "-m", "two")
    fetcher = GitFetcher(AsyncioProcessRunner(), env=_base_env(), max_bytes=10 * 1024 * 1024)
    source = GitSource(repo.as_uri(), sha=first, local=True)

    commit = await fetcher.fetch(source, tmp_path / "clone")

    assert commit == first
    assert (tmp_path / "clone" / ".claude-plugin" / "plugin.json").is_file()
    assert not (tmp_path / "clone" / "later.txt").exists()


def _base_env() -> dict[str, str]:
    import os  # noqa: PLC0415 - only for the real-git test

    keep = ("PATH", "SYSTEMROOT", "HOME", "USERPROFILE", "TEMP", "TMP")
    return {key: os.environ[key] for key in keep if key in os.environ}
