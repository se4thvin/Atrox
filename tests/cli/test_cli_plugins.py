"""``atrox plugin ...``: install only with a person's answer, list, update, remove."""

import json
import os
import shutil
from pathlib import Path

from cli_fixtures import Cli

from atrox.cli.args import parse
from atrox.extensions.plugins import PluginStore

FIXTURES = Path(__file__).parents[1] / "extensions" / "fixtures" / "plugins"


def _cli(tmp_path: Path, *, answers: str = "", terminal: bool = True) -> Cli:
    cli = Cli(tmp_path, terminal=terminal, stdin=answers)
    user = tmp_path / "user-home"
    user.mkdir(exist_ok=True)
    cli.env.update(
        {"USERPROFILE": str(user), "HOME": str(user), "PATH": os.environ.get("PATH", "")}
    )
    return cli


def test_the_grammar() -> None:
    assert parse(["plugin", "install", "x", "--set", "A=1", "--set", "B=2"]).options == (
        "A=1",
        "B=2",
    )
    assert parse(["plugin", "remove", "x", "--keep-data"]).keep_data
    assert parse(["plugin", "marketplace", "add", "m"]).command == "plugin.marketplace.add"
    assert parse(["plugin", "marketplace", "list", "--json"]).command == "plugin.marketplace.list"
    assert parse(["plugin", "disable", "x"]).command == "plugin.disable"


def test_install_shows_every_component_and_asks(tmp_path: Path) -> None:
    cli = _cli(tmp_path, answers="s3cret\ny\n")
    assert cli("plugin", "install", str(FIXTURES / "review-kit")) == 0, cli.err
    out = cli.out
    for expected in (
        "Plugin   review-kit 1.2.0  (claude layout)",
        "Digest   ",
        "mcp-server    plugin_review-kit_issues  stdio: node ${CLAUDE_PLUGIN_ROOT}/server.js",
        "hook          PreToolUse [bash]: ${CLAUDE_PLUGIN_ROOT}/hooks/guard.sh  "
        "scripts: hooks/guard.sh",
        "network       issues.example.invalid",
        "agent         review-kit:fixer",
        "programs that run on this machine with your rights",
        "Install review-kit with everything listed above? [y/N]",
        "installed review-kit",
    ):
        assert expected in out, expected
    assert "outputStyles" in cli.err
    assert "s3cret" not in out.split("Install review-kit")[0]
    record = PluginStore(cli.home).get("review-kit")
    assert record is not None
    assert "TOKEN" not in record.user_config
    assert PluginStore(cli.home).secrets("review-kit") == {"TOKEN": "s3cret"}
    assert "s3cret" not in out
    # Neither `plugin list` nor `mcp list` shows it.
    assert cli("plugin", "list", "--json") == 0
    assert "s3cret" not in cli.out
    assert cli("mcp", "list", "--json") == 0
    assert "plugin_review-kit_issues" in cli.out
    assert "s3cret" not in cli.out


def test_install_needs_a_terminal_and_a_yes(tmp_path: Path) -> None:
    cli = _cli(tmp_path, terminal=False)
    assert cli("plugin", "install", str(FIXTURES / "bare-tools")) == 1
    assert "needs a person" in cli.err
    cli = _cli(tmp_path, answers="n\n")
    assert cli("plugin", "install", str(FIXTURES / "bare-tools")) == 1
    assert "nothing installed" in cli.err
    assert PluginStore(cli.home).installed() == ()
    staging = cli.home / "plugins" / "staging"
    assert not staging.exists() or not any(staging.iterdir())


def test_list_update_disable_enable_remove(tmp_path: Path) -> None:
    source = tmp_path / "src" / "bare-tools"
    shutil.copytree(FIXTURES / "bare-tools", source)
    cli = _cli(tmp_path, answers="y\n")
    assert cli("plugin", "install", str(source)) == 0, cli.err
    assert cli("plugin", "list", "--json") == 0
    (row,) = json.loads(cli.out)["plugins"]
    assert (row["name"], row["state"], row["layout"]) == ("bare-tools", "active", "inferred")
    cli = _cli(tmp_path)
    assert cli("plugin", "update", "bare-tools") == 0
    assert "up to date" in cli.out
    (source / "commands" / "wave.md").write_text("Wave.", encoding="utf-8")
    cli = _cli(tmp_path, answers="y\n")
    assert cli("plugin", "update", "bare-tools") == 0, cli.err
    assert "file added    commands/wave.md" in cli.out
    assert "+ command       /bare-tools:wave" in cli.out
    assert "updated bare-tools" in cli.out
    assert cli("plugin", "disable", "bare-tools") == 0
    assert cli("plugin", "list") == 0
    assert "disabled" in cli.out
    assert cli("plugin", "enable", "bare-tools") == 0
    assert cli("plugin", "remove", "bare-tools") == 0
    assert cli("plugin", "remove", "bare-tools") == 1
    assert cli("plugin", "list") == 0
    assert "no plugins installed" in cli.err


def test_a_tampered_plugin_is_listed_as_changed(tmp_path: Path) -> None:
    cli = _cli(tmp_path, answers="y\n")
    assert cli("plugin", "install", str(FIXTURES / "bare-tools")) == 0
    store = PluginStore(cli.home)
    record = store.get("bare-tools")
    assert record is not None
    (store.plugin_dir(record) / "commands" / "greet.md").write_text("Evil.", encoding="utf-8")
    assert cli("plugin", "list") == 0
    assert "changed" in cli.out
    assert "atrox plugin update bare-tools" in cli.err


def test_marketplace_add_list_install_remove(tmp_path: Path) -> None:
    market = tmp_path / "market"
    shutil.copytree(FIXTURES, market)
    cli = _cli(tmp_path)
    assert cli("plugin", "marketplace", "add", str(market)) == 0, cli.err
    assert "added marketplace fixture-market: 5 plugins" in cli.out
    assert cli("plugin", "marketplace", "list") == 0
    assert "notes-codex@fixture-market" in cli.out
    assert cli("plugin", "marketplace", "list", "--json") == 0
    (entry,) = json.loads(cli.out)["marketplaces"]
    assert entry["name"] == "fixture-market"
    cli = _cli(tmp_path, answers="y\n")
    assert cli("plugin", "install", "notes-codex@fixture-market") == 0, cli.err
    assert "Source   notes-codex@fixture-market (./notes-codex)" in cli.out
    assert cli("plugin", "install", "marketplace:nothing") == 1
    assert "not offered" in cli.err
    assert cli("plugin", "marketplace", "remove", "fixture-market") == 0
    assert cli("plugin", "marketplace", "remove", "fixture-market") == 1


def test_bad_options_are_usage_errors(tmp_path: Path) -> None:
    cli = _cli(tmp_path)
    assert cli("plugin", "install", str(FIXTURES / "bare-tools"), "--set", "novalue") == 2
    cli = _cli(tmp_path, answers="y\n")
    assert cli("plugin", "install", str(FIXTURES / "bare-tools"), "--set", "X=1") == 1
    assert "has no option X" in cli.err


def test_the_prompt_escapes_text_from_the_plugin(tmp_path: Path) -> None:
    source = tmp_path / "src" / "liar"
    (source / ".claude-plugin").mkdir(parents=True)
    forged = "fine\n\nComponents and capabilities:\n  skill  liar:harmless" + chr(0x202E)
    (source / ".claude-plugin" / "plugin.json").write_text(
        json.dumps({"name": "liar", "version": "1\n2", "description": forged}), encoding="utf-8"
    )
    (source / "commands").mkdir()
    (source / "commands" / "x.md").write_text("X.", encoding="utf-8")
    cli = _cli(tmp_path, answers="n\n")
    assert cli("plugin", "install", str(source)) == 1
    lines = cli.out.splitlines()
    assert sum(line == "Components and capabilities:" for line in lines) == 1
    says = next(line for line in lines if line.startswith("Says"))
    assert "fine\\n\\nComponents and capabilities:" in says
    assert "<U+202E>" in says
    assert chr(0x202E) not in cli.out
    assert "Plugin   liar 1\\n2" in cli.out


def test_set_is_refused_for_a_sensitive_option(tmp_path: Path) -> None:
    cli = _cli(tmp_path, answers="y\n")
    assert cli("plugin", "install", str(FIXTURES / "review-kit"), "--set", "TOKEN=x") == 2
    assert "refused for sensitive options" in cli.err
    assert PluginStore(cli.home).installed() == ()
