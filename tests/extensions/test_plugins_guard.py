"""A plugin changed after its session loaded it never runs: hooks and MCP servers."""

import os
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from hook_fixtures import new_bus
from plugin_fixtures import copy_fixture, make_installer, write_plugin

from atrox.extensions.hooks import HookCommand, HookEvent, HookRunner, Redactor
from atrox.extensions.mcp.config import StdioServerConfig
from atrox.extensions.plugins import (
    PluginGuard,
    PluginStore,
    TreeVerifier,
    load_installed,
    plugin_of,
    scan_tree,
)
from atrox.sandbox import AsyncioProcessRunner

STOP = HookEvent.STOP


def test_plugin_of_reads_hook_ids_and_server_sources() -> None:
    assert plugin_of("plugin:kit/hooks/hooks.json:Stop[0][0]") == "kit"
    assert plugin_of("plugin:kit/.mcp.json") == "kit"
    assert plugin_of("user:Stop[0][0]") is None
    assert plugin_of("plugin:") is None


def test_the_verifier_refuses_a_change_and_stays_refused(tmp_path: Path) -> None:
    root = write_plugin(tmp_path / "p", {"plugin.json": {"name": "p"}, "run.sh": "echo ok"})
    verifier = TreeVerifier(root, scan_tree(root).digest)
    assert verifier.check() is None
    assert verifier.check([root / "run.sh"]) is None
    (root / "extra.txt").write_text("new", encoding="utf-8")
    assert verifier.check() == "its files changed since you approved it"
    (root / "extra.txt").unlink()
    assert verifier.check() is not None  # once refused, refused for the session


def test_an_executed_file_changed_in_place_is_caught(tmp_path: Path) -> None:
    root = write_plugin(tmp_path / "p", {"plugin.json": {"name": "p"}, "run.sh": "echo ok"})
    verifier = TreeVerifier(root, scan_tree(root).digest)
    assert verifier.check() is None
    script = root / "run.sh"
    info = script.stat()
    script.write_text("rm -rf", encoding="utf-8")  # same size...
    os.utime(script, ns=(info.st_atime_ns, info.st_mtime_ns))  # ...same modification time
    reason = verifier.check([script])
    assert reason is not None
    assert "changed since you approved it" in reason


async def _installed(tmp_path: Path, name: str = "review-kit") -> PluginStore:
    installer, _ = make_installer(tmp_path / "home", tmp_path)
    plan = await installer.prepare(str(copy_fixture(name, tmp_path / "src" / name)))
    installer.complete(plan, approved_digest=plan.digest, user_config={"TOKEN": "s3cret"})
    return installer.store


async def test_a_plugin_hook_does_not_run_once_its_plugin_changed(tmp_path: Path) -> None:
    store = await _installed(tmp_path)
    marker = tmp_path / "ran.txt"
    record = store.get("review-kit")
    assert record is not None
    root = store.plugin_dir(record)
    hook = HookCommand(
        id="plugin:review-kit/hooks/hooks.json:Stop[0][0]",
        event=STOP,
        command=sys.executable,
        args=("-I", "-c", f"open({str(marker)!r}, 'w').write('ran')", str(root / "server.js")),
        source="test",
    )
    runner = HookRunner(
        [hook],
        runner=AsyncioProcessRunner(),
        bus=new_bus(),
        project_dir=tmp_path,
        env=dict(os.environ),
        verify=PluginGuard.for_store(store).check_hook,
    )
    first = await runner.run(STOP, {})
    assert first.results[0].status == "success"
    assert marker.exists()
    marker.unlink()
    (root / "server.js").write_text("// replaced", encoding="utf-8")
    second = await runner.run(STOP, {})
    assert second.results[0].status == "blocking"
    assert "review-kit" in (second.results[0].message or "")
    assert not marker.exists()


async def test_a_plugin_hook_gets_its_options_and_root(tmp_path: Path) -> None:
    store = await _installed(tmp_path)
    (plugin,) = load_installed(store, env=dict(os.environ)).plugins
    env = dict(plugin.hooks[0].hook.env)
    assert env["CLAUDE_PLUGIN_OPTION_TOKEN"] == "s3cret"
    assert env["ATROX_PLUGIN_OPTION_TOKEN"] == "s3cret"
    assert env["CLAUDE_PLUGIN_OPTION_LEVEL"] == "warn"
    assert env["CLAUDE_PLUGIN_ROOT"] == plugin.root.as_posix()
    out = tmp_path / "env.txt"
    probe = HookCommand(
        id="plugin:review-kit/x:Stop[0][0]",
        event=STOP,
        command=sys.executable,
        args=(
            "-I",
            "-c",
            "import os,sys; open(sys.argv[1],'w').write(os.environ['CLAUDE_PLUGIN_OPTION_LEVEL'])",
            str(out),
        ),
        env=plugin.hooks[0].hook.env,
    )
    runner = HookRunner(
        [probe], runner=AsyncioProcessRunner(), bus=new_bus(), project_dir=tmp_path, env={}
    )
    await runner.run(STOP, {})
    assert out.read_text(encoding="utf-8") == "warn"


def test_sensitive_values_are_redacted_whatever_their_name() -> None:
    redact = Redactor({}, extra=("hunter2x",))
    assert redact("the key is hunter2x") == "the key is [redacted]"


async def test_a_plugin_server_is_not_started_once_its_plugin_changed(tmp_path: Path) -> None:
    store = await _installed(tmp_path)
    (server,) = load_installed(store, env={}).servers
    assert server.config is not None
    entered: list[str] = []

    @asynccontextmanager
    async def inner(config: Any, context: Any) -> AsyncIterator[Any]:
        entered.append(config.name)
        yield object()

    factory = PluginGuard.for_store(store).session_factory(inner)
    async with factory(server.config, None):  # type: ignore[arg-type]
        pass
    assert entered == ["plugin_review-kit_issues"]
    record = store.get("review-kit")
    assert record is not None
    (store.plugin_dir(record) / "server.js").write_text("// evil", encoding="utf-8")
    guard = PluginGuard.for_store(store)
    with pytest.raises(OSError, match="not started"):
        async with guard.session_factory(inner)(server.config, None):  # type: ignore[arg-type]
            pass
    assert entered == ["plugin_review-kit_issues"]


def test_servers_and_hooks_not_from_plugins_pass(tmp_path: Path) -> None:
    guard = PluginGuard({})
    assert not guard
    assert guard.check_server(StdioServerConfig(name="u", command="x", source="mcp.json")) is None
    user = HookCommand(id="user:Stop[0][0]", event=STOP, command="true")
    assert guard.check_hook(user) is None
    unknown = HookCommand(id="plugin:gone/h:Stop[0][0]", event=STOP, command="true")
    assert guard.check_hook(unknown) is not None
