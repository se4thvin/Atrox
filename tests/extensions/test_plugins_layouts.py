"""Compatibility of the plugin loader with each layout, using the fixture plugins."""

from pathlib import Path

import pytest
from plugin_fixtures import FIXTURE_PLUGINS, write_plugin

from atrox.extensions.hooks import HookEvent
from atrox.extensions.mcp.config import HttpServerConfig, StdioServerConfig
from atrox.extensions.mcp.naming import qualified_names
from atrox.extensions.plugins import (
    AgentSupport,
    PluginLayout,
    detect_layout,
    load_plugin,
    read_marketplace,
    substitute,
    summarize_plugin,
)
from atrox.extensions.plugins.marketplace import GitSource, LocalSource
from atrox.extensions.skills import discover_plugin_skills

ENV = {"HOME": "/home/u"}
REVIEW_CONFIG = {"TOKEN": "s3cret", "LEVEL": "info"}


@pytest.mark.parametrize(
    ("name", "layout"),
    [
        ("review-kit", PluginLayout.CLAUDE),
        ("notes-codex", PluginLayout.CODEX),
        ("lint-ap", PluginLayout.AGENT_PLUGINS),
        ("bare-tools", PluginLayout.INFERRED),
    ],
)
def test_each_fixture_is_read_with_its_layout(name: str, layout: PluginLayout) -> None:
    assert detect_layout(FIXTURE_PLUGINS / name)[0] is layout
    plugin = load_plugin(FIXTURE_PLUGINS / name)
    assert plugin.name == name
    assert plugin.manifest.layout is layout


def test_the_root_manifest_wins_over_the_vendor_ones(tmp_path: Path) -> None:
    root = write_plugin(
        tmp_path / "dual",
        {
            "plugin.json": {
                "$schema": "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json",
                "name": "dual",
            },
            ".claude-plugin/plugin.json": {"name": "dual-claude"},
            ".codex-plugin/plugin.json": {"name": "dual-codex"},
        },
    )
    plugin = load_plugin(root)
    assert (plugin.name, plugin.manifest.layout) == ("dual", PluginLayout.AGENT_PLUGINS)
    notes = [problem.where for problem in plugin.problems]
    assert ".claude-plugin/plugin.json" in notes
    assert ".codex-plugin/plugin.json" in notes
    assert not any(problem.skipped for problem in plugin.problems)


def test_claude_layout_components_are_namespaced() -> None:
    plugin = load_plugin(
        FIXTURE_PLUGINS / "review-kit",
        data_dir=Path("/data/review-kit"),
        user_config=REVIEW_CONFIG,
        env=ENV,
    )
    assert [command.name for command in plugin.commands] == [
        "review-kit:git:log",
        "review-kit:review",
    ]
    review = plugin.commands[1]
    assert review.argument_hint == "[focus]"
    assert review.allowed_tools == ("Bash(git diff:*)", "Read")
    assert review.render("perf").startswith("Review the staged changes with a focus on perf.")
    assert "${CLAUDE_PLUGIN_ROOT}" not in review.body
    assert plugin.commands[0].render("5 extra") == "Summarize the last 5 commits."
    agents = {agent.name: agent for agent in plugin.agents}
    assert agents["review-kit:auditor"].support is AgentSupport.READ_ONLY
    assert agents["review-kit:auditor"].tools == ("Read", "Grep", "Glob")
    assert agents["review-kit:fixer"].support is AgentSupport.UNSUPPORTED
    skills = discover_plugin_skills(plugin.skill_roots)
    assert [skill.name for skill in skills.skills] == ["review-kit:checklist"]
    # The unsupported component is reported, not fatal.
    assert any("outputStyles" in problem.where for problem in plugin.problems)


def test_claude_layout_mcp_server_gets_plugin_variables_and_options() -> None:
    root = (FIXTURE_PLUGINS / "review-kit").absolute()
    plugin = load_plugin(root, data_dir=Path("/data/rk"), user_config=REVIEW_CONFIG, env=ENV)
    (server,) = plugin.servers
    assert (server.name, server.short) == ("plugin_review-kit_issues", "issues")
    assert isinstance(server.config, StdioServerConfig)
    assert server.config.args == (f"{root.as_posix()}/server.js", "--data", "/data/rk")
    assert server.config.env == {"ISSUES_TOKEN": "s3cret"}
    # The written form keeps every reference, and no secret.
    assert isinstance(server.written, StdioServerConfig)
    assert server.written.env == {"ISSUES_TOKEN": "${user_config.TOKEN}"}
    names = qualified_names([(server.name, "search")])
    assert names[(server.name, "search")] == "mcp__plugin_review-kit_issues__search"


def test_claude_layout_hooks_run_from_the_plugin() -> None:
    root = (FIXTURE_PLUGINS / "review-kit").absolute()
    plugin = load_plugin(root, data_dir=Path("/d"), user_config=REVIEW_CONFIG, env=ENV)
    events = [(item.hook.event, item.hook.matcher) for item in plugin.hooks]
    assert events == [(HookEvent.PRE_TOOL_USE, "bash"), (HookEvent.SESSION_START, "")]
    guard, start = plugin.hooks
    assert guard.hook.command == f"{root.as_posix()}/hooks/guard.sh"
    assert guard.hook.id.startswith("plugin:review-kit/hooks/hooks.json:")
    assert guard.scripts == ("hooks/guard.sh",)
    assert start.hook.args == (f"{root.as_posix()}/hooks/start.sh", "--level", "info")
    assert (
        start.hook.display == "sh ${CLAUDE_PLUGIN_ROOT}/hooks/start.sh --level ${user_config.LEVEL}"
    )
    assert not guard.hook.project


def test_codex_layout_reads_its_paths_and_http_server() -> None:
    plugin = load_plugin(
        FIXTURE_PLUGINS / "notes-codex", data_dir=Path("/d"), user_config={}, env=ENV
    )
    (server,) = plugin.servers
    assert isinstance(server.config, HttpServerConfig)
    assert server.config.url == "https://notes.example.invalid/mcp"
    assert server.config.headers == {"Authorization": "Bearer none"}
    assert [s.name for s in discover_plugin_skills(plugin.skill_roots).skills] == [
        "notes-codex:summarize"
    ]
    assert any("apps" in problem.where for problem in plugin.problems)


def test_agent_plugins_layout_uses_plugin_root_and_data() -> None:
    root = (FIXTURE_PLUGINS / "lint-ap").absolute()
    plugin = load_plugin(root, data_dir=Path("/data/lint"), user_config={}, env=ENV)
    assert plugin.manifest.extensions.keys() == {"com.openai", "dev.atrox"}
    (server,) = plugin.servers
    assert isinstance(server.config, StdioServerConfig)
    assert server.config.command == f"{root.as_posix()}/bin/lint"
    assert server.config.args == ("--cache", "/data/lint/cache")
    assert server.config.cwd == root.as_posix()
    assert not [problem for problem in plugin.problems if problem.skipped]


def test_inferred_layout_takes_the_directory_name() -> None:
    plugin = load_plugin(FIXTURE_PLUGINS / "bare-tools")
    (command,) = plugin.commands
    assert command.name == "bare-tools:greet"
    assert command.description == "Say hello"
    assert command.render("Ada").endswith("\n\nAda")


def test_display_load_has_no_runnable_servers_and_keeps_references() -> None:
    plugin = load_plugin(FIXTURE_PLUGINS / "review-kit")
    assert all(server.config is None for server in plugin.servers)
    summary = summarize_plugin(plugin)
    text = "\n".join(summary.lines)
    assert "s3cret" not in text
    assert (
        "mcp-server    plugin_review-kit_issues  stdio: node ${CLAUDE_PLUGIN_ROOT}/server.js"
        in text
    )
    assert "env: ISSUES_TOKEN" in text
    assert "scripts: hooks/guard.sh" in text
    assert "network       issues.example.invalid" in text
    assert "config        TOKEN (sensitive, required)" in text
    assert "agent         review-kit:fixer  tools: Read, Edit, Bash (listed; not run)" in text
    assert summary.runs_programs
    assert summary.lines == summarize_plugin(load_plugin(FIXTURE_PLUGINS / "review-kit")).lines


def test_a_missing_option_leaves_that_server_unusable() -> None:
    plugin = load_plugin(
        FIXTURE_PLUGINS / "review-kit", data_dir=Path("/d"), user_config={}, env=ENV
    )
    assert plugin.servers[0].config is None
    assert any("user_config.TOKEN" in problem.reason for problem in plugin.problems)
    # The exec-form hook that needs LEVEL is left out; the other one stays.
    assert [item.hook.event for item in plugin.hooks] == [HookEvent.PRE_TOOL_USE]


def test_user_config_is_refused_in_a_shell_form_hook(tmp_path: Path) -> None:
    hook = {"type": "command", "command": "echo ${user_config.KEY}"}
    root = write_plugin(
        tmp_path / "shelly",
        {
            ".claude-plugin/plugin.json": {"name": "shelly"},
            "hooks/hooks.json": {"hooks": {"Stop": [{"hooks": [hook]}]}},
        },
    )
    plugin = load_plugin(root, user_config={"KEY": "x; rm -rf ~"}, env=ENV)
    assert plugin.hooks == ()
    assert any("shell-form" in problem.reason for problem in plugin.problems)


def test_manifest_paths_replace_or_add_as_claude_code_does(tmp_path: Path) -> None:
    root = write_plugin(
        tmp_path / "paths",
        {
            ".claude-plugin/plugin.json": {
                "name": "paths",
                "commands": ["./extra/one.md", "./more"],
                "skills": "./extra-skills",
                "mcpServers": {"inline": {"command": "srv"}},
                "hooks": {"Stop": [{"hooks": [{"type": "command", "command": "true"}]}]},
            },
            "commands/default.md": "Not used: `commands` replaces the folder.",
            "extra/one.md": "One.",
            "more/two.md": "Two.",
            "skills/a/SKILL.md": "---\nname: a\ndescription: A skill. Use it.\n---\nA.",
            "extra-skills/b/SKILL.md": "---\nname: b\ndescription: B skill. Use it.\n---\nB.",
            ".mcp.json": {"mcpServers": {"file": {"command": "f"}, "inline": {"command": "old"}}},
        },
    )
    plugin = load_plugin(root, data_dir=tmp_path / "d", user_config={}, env=ENV)
    assert [command.name for command in plugin.commands] == ["paths:one", "paths:two"]
    skills = discover_plugin_skills(plugin.skill_roots)
    assert [skill.name for skill in skills.skills] == ["paths:a", "paths:b"]
    servers = {server.short: server.config for server in plugin.servers}
    assert isinstance(servers["inline"], StdioServerConfig)
    assert servers["inline"].command == "srv"  # the manifest's definition wins
    assert set(servers) == {"file", "inline"}
    assert [item.hook.event for item in plugin.hooks] == [HookEvent.STOP]


def test_inline_commands_of_the_object_form(tmp_path: Path) -> None:
    root = write_plugin(
        tmp_path / "obj",
        {
            ".claude-plugin/plugin.json": {
                "name": "obj",
                "commands": {
                    "hi": {"content": "Say hi to $ARGUMENTS", "description": "Greets"},
                    "file": {"source": "./docs/file.md"},
                },
            },
            "docs/file.md": "---\ndescription: From a file\n---\nBody.",
        },
    )
    commands = {command.name: command for command in load_plugin(root).commands}
    assert commands["obj:hi"].render("Bo") == "Say hi to Bo"
    assert commands["obj:file"].description == "From a file"


def test_substitute_leaves_other_variables_for_the_environment() -> None:
    variables = {"CLAUDE_PLUGIN_ROOT": "/p", "PLUGIN_ROOT": "/p"}
    assert substitute("$CLAUDE_PLUGIN_ROOT/x ${HOME}", variables, None) == "/p/x ${HOME}"
    with pytest.raises(KeyError):
        substitute("${PLUGIN_DATA}", variables, None)
    with pytest.raises(KeyError):
        substitute("${user_config.K}", variables, {})


def test_the_fixture_marketplace_merges_both_catalogues() -> None:
    market = read_marketplace(FIXTURE_PLUGINS)
    assert market.name == "fixture-market"
    assert [entry.name for entry in market.plugins] == [
        "bare-tools",
        "lint-ap",
        "notes-codex",
        "remote-kit",
        "review-kit",
    ]
    assert market.entry("review-kit") is not None
    assert market.entry("review-kit").source == LocalSource("review-kit")  # type: ignore[union-attr]
    assert market.entry("lint-ap").source == LocalSource("lint-ap")  # type: ignore[union-attr]
    remote = market.entry("remote-kit")
    assert remote is not None
    assert remote.source == GitSource(
        "https://github.com/example/remote-kit.git", sha="0123456789abcdef0123456789abcdef01234567"
    )
    problems = "\n".join(market.problems)
    assert "`npm` sources are not supported" in problems
    assert "escape" in problems
    assert "hidden" not in problems  # NOT_AVAILABLE entries are simply left out
    assert market.entry("hidden") is None
    assert "review-kit: listed already" in problems
