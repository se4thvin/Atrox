"""Malformed and hostile plugins are refused safely: traversal, links, size, names."""

import os
from pathlib import Path

import pytest
from plugin_fixtures import FIXTURE_PLUGINS, write_plugin

from atrox.core import PluginError
from atrox.extensions.plugins import (
    RESERVED_PLUGIN_NAMES,
    component_path,
    is_plugin_name,
    load_plugin,
    read_manifest,
    scan_tree,
    tree,
)
from atrox.extensions.plugins import loader as loader_module
from atrox.extensions.skills import discover_plugin_skills


def _symlink(link: Path, target: Path, *, directory: bool = False) -> None:
    try:
        os.symlink(target, link, target_is_directory=directory)
    except (OSError, NotImplementedError):
        pytest.skip("this system does not let the test create symbolic links")


@pytest.mark.parametrize(
    "value",
    ["../outside", "./../outside", "a/../../outside", "/etc/passwd", "C:/Windows", "\\\\host\\s"],
)
def test_component_paths_cannot_leave_the_plugin(tmp_path: Path, value: str) -> None:
    root = write_plugin(tmp_path / "p", {".claude-plugin/plugin.json": {"name": "p"}})
    with pytest.raises(PluginError):
        component_path(root, value)


def test_traversal_in_manifest_paths_skips_only_that_component(tmp_path: Path) -> None:
    secret = write_plugin(tmp_path / "secret", {"stolen.md": "Secret prompt", "hooks.json": {}})
    root = write_plugin(
        tmp_path / "evil",
        {
            ".claude-plugin/plugin.json": {
                "name": "evil",
                "commands": ["../secret/stolen.md"],
                "agents": "../secret",
                "skills": ["../secret"],
                "hooks": "../secret/hooks.json",
                "mcpServers": "/etc/mcp.json",
            },
            "skills/ok/SKILL.md": "---\nname: ok\ndescription: Fine. Use it.\n---\nOk.",
        },
    )
    assert secret.is_dir()
    plugin = load_plugin(root, user_config={}, env={})
    assert plugin.commands == ()
    assert plugin.agents == ()
    assert plugin.hooks == ()
    assert plugin.servers == ()
    assert [s.name for s in discover_plugin_skills(plugin.skill_roots).skills] == ["evil:ok"]
    reasons = [problem.reason for problem in plugin.problems]
    assert (
        sum("leads out of the plugin" in reason or "not a path" in reason for reason in reasons)
        == 5
    )


def test_a_link_out_of_the_plugin_fails_the_scan(tmp_path: Path) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    root = write_plugin(tmp_path / "linky", {".claude-plugin/plugin.json": {"name": "linky"}})
    _symlink(root / "data.txt", outside)
    with pytest.raises(PluginError, match="leads out of the plugin"):
        scan_tree(root)


def test_a_component_path_through_a_link_out_is_refused(tmp_path: Path) -> None:
    outside = write_plugin(tmp_path / "outside", {"x.md": "Stolen"})
    root = write_plugin(
        tmp_path / "linky", {".claude-plugin/plugin.json": {"name": "linky", "commands": "./cmds"}}
    )
    _symlink(root / "cmds", outside, directory=True)
    plugin = load_plugin(root)
    assert plugin.commands == ()
    assert any("leads out" in problem.reason for problem in plugin.problems)


def test_a_link_to_a_directory_inside_is_refused_too(tmp_path: Path) -> None:
    root = write_plugin(
        tmp_path / "loop", {".claude-plugin/plugin.json": {"name": "loop"}, "a/x": "1"}
    )
    _symlink(root / "a" / "again", root / "a", directory=True)
    with pytest.raises(PluginError, match="link to a directory"):
        scan_tree(root)


def test_a_link_to_a_file_inside_is_hashed_as_that_file(tmp_path: Path) -> None:
    root = write_plugin(tmp_path / "ok", {"plugin.json": {"name": "ok"}, "real.sh": "echo"})
    _symlink(root / "alias.sh", root / "real.sh")
    entries = {entry.path: entry.sha256 for entry in scan_tree(root).entries}
    assert entries["alias.sh"] == entries["real.sh"]


def test_size_and_count_limits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = write_plugin(tmp_path / "big", {"plugin.json": {"name": "big"}, "blob.bin": b"x" * 2048})
    monkeypatch.setattr(tree, "MAX_FILE_BYTES", 1024)
    with pytest.raises(PluginError, match="larger than"):
        scan_tree(root)
    monkeypatch.setattr(tree, "MAX_FILE_BYTES", 1 << 20)
    monkeypatch.setattr(tree, "MAX_PLUGIN_BYTES", 1024)
    with pytest.raises(PluginError, match="plugin is larger"):
        scan_tree(root)
    monkeypatch.setattr(tree, "MAX_PLUGIN_BYTES", 1 << 20)
    monkeypatch.setattr(tree, "MAX_PLUGIN_FILES", 1)
    with pytest.raises(PluginError, match="more than 1 files"):
        scan_tree(root)


def test_deep_nesting_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = write_plugin(tmp_path / "deep", {"plugin.json": {"name": "deep"}, "a/b/c/d/e.txt": "x"})
    monkeypatch.setattr(tree, "MAX_TREE_DEPTH", 2)
    with pytest.raises(PluginError, match="nested deeper"):
        scan_tree(root)


def test_a_huge_manifest_or_command_is_not_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = write_plugin(
        tmp_path / "huge",
        {".claude-plugin/plugin.json": " " * (1024 * 1024 + 1) + '{"name": "huge"}'},
    )
    with pytest.raises(PluginError, match="larger than"):
        read_manifest(root)
    root = write_plugin(
        tmp_path / "huge2",
        {".claude-plugin/plugin.json": {"name": "huge2"}, "commands/big.md": "x" * 600},
    )
    monkeypatch.setattr(loader_module, "MAX_MARKDOWN_BYTES", 500)
    plugin = load_plugin(root)
    assert plugin.commands == ()
    assert any("larger than" in problem.reason for problem in plugin.problems)


@pytest.mark.parametrize(
    "content",
    [
        "not json",
        "[1, 2]",
        '{"version": "1"}',
        '{"name": 5}',
        '{"name": "Bad Name"}',
        "[" * 100_000,
    ],
)
def test_malformed_manifests_are_errors_not_crashes(tmp_path: Path, content: str) -> None:
    root = write_plugin(tmp_path / "bad", {".claude-plugin/plugin.json": content})
    with pytest.raises(PluginError):
        load_plugin(root)


@pytest.mark.parametrize(
    "name",
    [*sorted(RESERVED_PLUGIN_NAMES), "atrox-tools", "a--b", "a..b", "-a", "A", "a_b", "x" * 65],
)
def test_reserved_and_invalid_names_are_refused(name: str) -> None:
    assert not is_plugin_name(name)


def test_valid_names_pass() -> None:
    assert all(is_plugin_name(name) for name in ("review-kit", "lint.ap", "a", "x1"))


def test_a_non_plugin_directory_is_an_error(tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()
    with pytest.raises(PluginError, match="not a plugin"):
        load_plugin(tmp_path / "empty")


def test_bad_components_are_skipped_and_the_rest_loads(tmp_path: Path) -> None:
    root = write_plugin(
        tmp_path / "mixed",
        {
            ".claude-plugin/plugin.json": {"name": "mixed", "lspServers": "./lsp.json", "weird": 1},
            ".mcp.json": {
                "mcpServers": {
                    "sse": {"type": "sse", "url": "https://x.invalid"},
                    "good": {"command": "srv"},
                    "nourl": {"type": "http"},
                }
            },
            "hooks/hooks.json": "{not json",
            "commands/ok.md": "Fine.",
            "commands/bad name.md": "Bad.",
            "agents/a.md": "---\nname: [unclosed\n---\nx",
        },
    )
    plugin = load_plugin(root, user_config={}, env={})
    assert [server.short for server in plugin.servers] == ["good"]
    assert [command.name for command in plugin.commands] == ["mixed:ok"]
    assert plugin.agents == ()
    assert plugin.hooks == ()
    wheres = " | ".join(problem.where for problem in plugin.problems)
    for expected in (
        "lspServers",
        "weird",
        "sse",
        "nourl",
        "hooks/hooks.json",
        "bad name.md",
        "agents/a.md",
    ):
        assert expected in wheres


def test_the_tree_hash_changes_with_any_file(tmp_path: Path) -> None:
    root = write_plugin(tmp_path / "p", {"plugin.json": {"name": "p"}, "a.txt": "1"})
    first = scan_tree(root).digest
    assert scan_tree(root).digest == first
    (root / "a.txt").write_text("2", encoding="utf-8")
    second = scan_tree(root).digest
    (root / "b.txt").write_text("", encoding="utf-8")
    third = scan_tree(root).digest
    (root / "b.txt").unlink()
    (root / "a.txt").rename(root / "c.txt")
    fourth = scan_tree(root).digest
    assert len({first, second, third, fourth}) == 4


def test_dot_git_is_not_part_of_the_tree(tmp_path: Path) -> None:
    root = write_plugin(tmp_path / "p", {"plugin.json": {"name": "p"}})
    before = scan_tree(root).digest
    write_plugin(root, {".git/HEAD": "ref", ".git/objects/x": "y"})
    assert scan_tree(root).digest == before


def test_the_fixtures_scan_cleanly() -> None:
    for name in ("review-kit", "notes-codex", "lint-ap", "bare-tools"):
        assert scan_tree(FIXTURE_PLUGINS / name).entries
