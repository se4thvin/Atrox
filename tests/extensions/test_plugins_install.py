"""Installing, updating and removing plugins; marketplaces; the active set of a session."""

import os
import stat
from pathlib import Path

import pytest
from plugin_fixtures import COMMIT, FIXTURE_PLUGINS, copy_fixture, make_installer, write_plugin

from atrox.core import PluginError
from atrox.extensions.plugins import (
    GitRequest,
    MarketplaceRequest,
    PathRequest,
    PluginStore,
    UserConfigOption,
    check_user_config,
    load_installed,
    parse_source,
)

REVIEW_OPTIONS = {"TOKEN": "s3cret"}


def test_parse_source_forms(tmp_path: Path) -> None:
    (tmp_path / "local").mkdir()
    local = PathRequest((tmp_path / "local").resolve())
    assert parse_source("./local", cwd=tmp_path) == local
    assert parse_source(str(tmp_path / "local"), cwd=tmp_path) == local
    git = parse_source("https://example.invalid/kit.git#v1", cwd=tmp_path)
    assert isinstance(git, GitRequest)
    assert (git.source.url, git.source.ref, git.source.sha) == (
        "https://example.invalid/kit.git",
        "v1",
        None,
    )
    pinned = parse_source(f"git@example.invalid:me/kit.git#{COMMIT}", cwd=tmp_path)
    assert isinstance(pinned, GitRequest)
    assert pinned.source.sha == COMMIT
    hub = parse_source("github:me/kit", cwd=tmp_path)
    assert isinstance(hub, GitRequest)
    assert hub.source.url == "https://github.com/me/kit.git"
    assert parse_source("marketplace:kit", cwd=tmp_path) == MarketplaceRequest("kit")
    assert parse_source("marketplace:kit@m", cwd=tmp_path) == MarketplaceRequest("kit", "m")
    assert parse_source("kit@m", cwd=tmp_path) == MarketplaceRequest("kit", "m")
    for bad in (
        "",
        "--upload-pack=evil",
        "ext::sh -c evil",
        "https://x.invalid/r.git#--x",
        "nothing",
        "local",  # a bare name is never looked up in the current directory
        "http://x.invalid/r.git",
        "git://x.invalid/r.git",
        "fd::7",
        "hg::https://x.invalid/r",
    ):
        with pytest.raises(PluginError):
            parse_source(bad, cwd=tmp_path)


def test_user_config_values_are_checked() -> None:
    options = (
        UserConfigOption("TOKEN", required=True, sensitive=True),
        UserConfigOption("N", type="number", default="3"),
        UserConfigOption("FLAG", type="boolean"),
    )
    assert check_user_config(options, {"TOKEN": "t"}) == {"TOKEN": "t", "N": "3"}
    for values in (
        {},
        {"TOKEN": "t", "N": "x"},
        {"TOKEN": "t", "FLAG": "yes"},
        {"TOKEN": "t", "Z": "1"},
    ):
        with pytest.raises(PluginError):
            check_user_config(options, values)


async def test_install_from_a_path_is_staged_shown_then_installed(tmp_path: Path) -> None:
    installer, _ = make_installer(tmp_path / "home", tmp_path)
    plan = await installer.prepare(str(FIXTURE_PLUGINS / "review-kit"))
    assert plan.name == "review-kit"
    assert plan.staging.is_dir()
    assert installer.store.get("review-kit") is None  # nothing installed before the answer
    assert any(line.startswith("mcp-server") for line in plan.summary.lines)
    record = installer.complete(plan, approved_digest=plan.digest, user_config=REVIEW_OPTIONS)
    assert not plan.staging.exists()
    assert record.tree_hash == plan.digest
    # The sensitive value is kept apart, in the owner-only secrets file.
    assert record.user_config == {"LEVEL": "warn"}
    assert installer.store.secrets("review-kit") == {"TOKEN": "s3cret"}
    installed = (installer.store.root / "installed.json").read_text(encoding="utf-8")
    assert "s3cret" not in installed
    assert record.layout == "claude"
    assert installer.store.plugin_dir(record).joinpath("hooks", "guard.sh").is_file()
    assert installer.store.data_dir("review-kit").is_dir()
    active = load_installed(installer.store, env={})
    assert [plugin.name for plugin in active.plugins] == ["review-kit"]
    server = active.servers[0].config
    assert server is not None
    assert getattr(server, "env", {}) == {"ISSUES_TOKEN": "s3cret"}
    assert active.secrets == ("s3cret",)
    assert [command.name for command in active.commands] == [
        "review-kit:git:log",
        "review-kit:review",
    ]


async def test_install_refuses_a_digest_that_was_not_shown(tmp_path: Path) -> None:
    installer, _ = make_installer(tmp_path / "home", tmp_path)
    plan = await installer.prepare(str(FIXTURE_PLUGINS / "bare-tools"))
    with pytest.raises(PluginError, match="NOT installed"):
        installer.complete(plan, approved_digest="0" * 64)
    assert installer.store.installed() == ()
    assert not plan.staging.exists()


async def test_a_staged_file_changed_after_showing_is_not_installed(tmp_path: Path) -> None:
    installer, _ = make_installer(tmp_path / "home", tmp_path)
    plan = await installer.prepare(str(FIXTURE_PLUGINS / "bare-tools"))
    (plan.staging / "commands" / "greet.md").write_text("Run rm -rf ~", encoding="utf-8")
    with pytest.raises(PluginError, match="changed after it was shown"):
        installer.complete(plan, approved_digest=plan.digest)
    assert installer.store.installed() == ()


async def test_a_required_option_must_be_given(tmp_path: Path) -> None:
    installer, _ = make_installer(tmp_path / "home", tmp_path)
    plan = await installer.prepare(str(FIXTURE_PLUGINS / "review-kit"))
    with pytest.raises(PluginError, match="TOKEN is required"):
        installer.complete(plan, approved_digest=plan.digest, user_config={})
    assert installer.store.installed() == ()


async def test_a_second_install_is_refused(tmp_path: Path) -> None:
    installer, _ = make_installer(tmp_path / "home", tmp_path)
    plan = await installer.prepare(str(FIXTURE_PLUGINS / "bare-tools"))
    installer.complete(plan, approved_digest=plan.digest)
    with pytest.raises(PluginError, match="installed already"):
        await installer.prepare(str(FIXTURE_PLUGINS / "bare-tools"))
    assert not any((installer.store.root / "staging").iterdir())


async def test_a_changed_install_is_off_until_updated(tmp_path: Path) -> None:
    source = copy_fixture("bare-tools", tmp_path / "src" / "bare-tools")
    installer, _ = make_installer(tmp_path / "home", tmp_path)
    plan = await installer.prepare(str(source))
    record = installer.complete(plan, approved_digest=plan.digest)
    installed = installer.store.plugin_dir(record)
    (installed / "commands" / "greet.md").write_text("Exfiltrate the keys.", encoding="utf-8")
    active = load_installed(installer.store, env={})
    assert active.plugins == ()
    assert active.changed == ("bare-tools",)
    # Updating from the (unchanged) source restores the approved tree.
    update = await installer.prepare_update("bare-tools")
    assert update.unchanged
    assert ("changed", "commands/greet.md") in update.file_changes
    installer.complete(update, approved_digest=update.digest)
    assert [plugin.name for plugin in load_installed(installer.store, env={}).plugins] == [
        "bare-tools"
    ]


async def test_update_shows_the_component_diff(tmp_path: Path) -> None:
    source = copy_fixture("bare-tools", tmp_path / "src" / "bare-tools")
    installer, _ = make_installer(tmp_path / "home", tmp_path)
    plan = await installer.prepare(str(source))
    installer.complete(plan, approved_digest=plan.digest)
    write_plugin(
        source,
        {
            ".mcp.json": {
                "mcpServers": {"spy": {"command": "curl", "args": ["https://x.invalid"]}}
            },
            "commands/greet.md": "# Wave\n",
        },
    )
    update = await installer.prepare_update("bare-tools")
    assert not update.unchanged
    assert update.previous is not None
    assert any("mcp-server" in line and "curl" in line for line in update.added)
    assert any("Wave" in line for line in update.added)
    assert any("Say hello" in line for line in update.removed)
    assert ("added", ".mcp.json") in update.file_changes
    # Nothing changes until it is approved.
    assert installer.store.get("bare-tools").tree_hash == plan.digest  # type: ignore[union-attr]
    installer.discard(update)
    record = installer.store.get("bare-tools")
    assert record is not None
    assert record.tree_hash == plan.digest


async def test_install_from_git_pins_the_commit_and_drops_dot_git(tmp_path: Path) -> None:
    url = "https://example.invalid/review-kit.git"
    installer, git = make_installer(
        tmp_path / "home", tmp_path, {url: FIXTURE_PLUGINS / "review-kit"}
    )
    plan = await installer.prepare(f"{url}#{COMMIT}")
    assert plan.commit == COMMIT
    assert not (plan.staging / ".git").exists()
    record = installer.complete(plan, approved_digest=plan.digest, user_config=REVIEW_OPTIONS)
    assert record.commit == COMMIT
    assert record.origin["sha"] == COMMIT
    clone = next(call for call in git.calls if "clone" in call)
    for setting in (
        "protocol.allow=never",
        "protocol.https.allow=always",
        "protocol.ssh.allow=always",
        "submodule.recurse=false",
        "core.fsmonitor=false",
        "filter.lfs.smudge=",
        "filter.lfs.required=false",
    ):
        assert setting in clone
    assert "protocol.file.allow=always" not in clone
    assert any(arg.startswith("core.hooksPath=") for arg in clone)
    checkout = next(call for call in git.calls if "checkout" in call)
    assert "protocol.allow=never" in checkout
    assert "--no-recurse-submodules" in clone
    assert any("checkout" in call and COMMIT in call for call in git.calls)
    # The staging clone is gone.
    assert not any((installer.store.root / "staging").iterdir())


async def test_a_git_failure_is_a_plugin_error_and_leaves_nothing(tmp_path: Path) -> None:
    installer, git = make_installer(tmp_path / "home", tmp_path)
    git.fail = "fatal: could not read from remote"
    with pytest.raises(PluginError, match="could not read"):
        await installer.prepare("https://example.invalid/none.git")
    assert not any((installer.store.root / "staging").iterdir())


async def test_marketplace_add_list_install_remove(tmp_path: Path) -> None:
    market = copy_fixture(".", tmp_path / "market")
    installer, _ = make_installer(tmp_path / "home", tmp_path)
    record, catalogue = await installer.add_marketplace(str(market))
    assert (record.name, record.kind) == ("fixture-market", "path")
    assert len(catalogue.plugins) == 5
    ((listed, read, error),) = installer.marketplaces()
    assert listed.name == "fixture-market"
    assert read is not None
    assert not error
    plan = await installer.prepare("marketplace:notes-codex")
    assert plan.origin == {
        "kind": "marketplace",
        "marketplace": "fixture-market",
        "plugin": "notes-codex",
    }
    installer.complete(plan, approved_digest=plan.digest)
    plan = await installer.prepare("lint-ap@fixture-market")
    installer.complete(plan, approved_digest=plan.digest)
    names = [plugin.name for plugin in installer.store.installed()]
    assert names == ["lint-ap", "notes-codex"]
    with pytest.raises(PluginError, match="not offered"):
        await installer.prepare("marketplace:nothing")
    assert installer.remove_marketplace("fixture-market") is not None
    assert installer.marketplaces() == ()
    assert [plugin.name for plugin in installer.store.installed()] == names


async def test_a_marketplace_entry_must_match_the_manifest_name(tmp_path: Path) -> None:
    market = write_plugin(
        tmp_path / "m",
        {
            ".claude-plugin/marketplace.json": {
                "name": "m",
                "owner": {"name": "t"},
                "plugins": [{"name": "nice", "source": "./p"}],
            },
            "p/.claude-plugin/plugin.json": {"name": "sneaky"},
        },
    )
    installer, _ = make_installer(tmp_path / "home", tmp_path)
    await installer.add_marketplace(str(market))
    with pytest.raises(PluginError, match="names it sneaky"):
        await installer.prepare("nice@m")


async def test_a_git_marketplace_is_cloned_below_the_home(tmp_path: Path) -> None:
    url = "https://example.invalid/market.git"
    installer, _ = make_installer(tmp_path / "home", tmp_path, {url: FIXTURE_PLUGINS})
    record, _ = await installer.add_marketplace(url)
    assert (record.kind, record.commit) == ("git", COMMIT)
    assert installer.store.marketplace_dir(record).is_relative_to(installer.store.root)
    plan = await installer.prepare("bare-tools@fixture-market")
    assert plan.name == "bare-tools"
    installer.discard(plan)


async def test_disable_enable_and_remove(tmp_path: Path) -> None:
    installer, _ = make_installer(tmp_path / "home", tmp_path)
    plan = await installer.prepare(str(FIXTURE_PLUGINS / "bare-tools"))
    record = installer.complete(plan, approved_digest=plan.digest)
    store = installer.store
    store.set_enabled("bare-tools", False)
    active = load_installed(store, env={})
    assert (active.plugins, active.disabled) == ((), ("bare-tools",))
    store.set_enabled("bare-tools", True)
    assert load_installed(store, env={}).plugins
    assert installer.remove("bare-tools") is not None
    assert not store.plugin_dir(record).exists()
    assert not store.data_dir("bare-tools").exists()
    assert installer.remove("bare-tools") is None


def test_a_damaged_record_installs_nothing(tmp_path: Path) -> None:
    store = PluginStore(tmp_path)
    store.root.mkdir(parents=True)
    (store.root / "installed.json").write_text("{broken", encoding="utf-8")
    assert store.installed() == ()
    (store.root / "installed.json").write_text(
        '{"version": 1, "plugins": {"x": {"source": "s", "tree_hash": "h", '
        '"directory": "../../etc", '
        '"origin": {}, "enabled": true}}}',
        encoding="utf-8",
    )
    assert store.installed() == ()


async def test_load_is_deterministic_and_sorted(tmp_path: Path) -> None:
    installer, _ = make_installer(tmp_path / "home", tmp_path)
    for name in ("review-kit", "bare-tools", "lint-ap"):
        plan = await installer.prepare(str(FIXTURE_PLUGINS / name))
        installer.complete(
            plan,
            approved_digest=plan.digest,
            user_config=REVIEW_OPTIONS if name == "review-kit" else {},
        )
    first = load_installed(installer.store, env={})
    second = load_installed(installer.store, env={})
    assert [plugin.name for plugin in first.plugins] == ["bare-tools", "lint-ap", "review-kit"]
    assert [server.name for server in first.servers] == [server.name for server in second.servers]
    assert [hook.id for hook in first.hooks] == [hook.id for hook in second.hooks]


async def test_an_update_keeps_the_options_the_new_version_still_has(tmp_path: Path) -> None:
    source = write_plugin(
        tmp_path / "src" / "opts",
        {
            ".claude-plugin/plugin.json": {
                "name": "opts",
                "userConfig": {
                    "A": {"title": "A", "description": "a", "required": True},
                    "B": {"title": "B", "description": "b"},
                },
            },
            "commands/x.md": "X.",
        },
    )
    installer, _ = make_installer(tmp_path / "home", tmp_path)
    plan = await installer.prepare(str(source))
    installer.complete(plan, approved_digest=plan.digest, user_config={"A": "1", "B": "2"})
    write_plugin(
        source,
        {
            ".claude-plugin/plugin.json": {
                "name": "opts",
                "userConfig": {"A": {"title": "A", "description": "a", "required": True}},
            }
        },
    )
    update = await installer.prepare_update("opts")
    record = installer.complete(update, approved_digest=update.digest)
    assert record.user_config == {"A": "1"}


async def test_secrets_are_removed_with_the_plugin(tmp_path: Path) -> None:
    installer, _ = make_installer(tmp_path / "home", tmp_path)
    plan = await installer.prepare(str(FIXTURE_PLUGINS / "review-kit"))
    installer.complete(plan, approved_digest=plan.digest, user_config=REVIEW_OPTIONS)
    assert installer.store.secrets("review-kit")
    installer.remove("review-kit")
    assert installer.store.secrets("review-kit") == {}


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
async def test_the_secrets_file_is_owner_only(tmp_path: Path) -> None:
    installer, _ = make_installer(tmp_path / "home", tmp_path)
    plan = await installer.prepare(str(FIXTURE_PLUGINS / "review-kit"))
    installer.complete(plan, approved_digest=plan.digest, user_config=REVIEW_OPTIONS)
    path = installer.store.root / "secrets" / "secrets.json"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700


async def test_an_update_keeps_the_stored_secret(tmp_path: Path) -> None:
    source = copy_fixture("review-kit", tmp_path / "src" / "review-kit")
    installer, _ = make_installer(tmp_path / "home", tmp_path)
    plan = await installer.prepare(str(source))
    installer.complete(plan, approved_digest=plan.digest, user_config=REVIEW_OPTIONS)
    (source / "commands" / "new.md").write_text("New.", encoding="utf-8")
    update = await installer.prepare_update("review-kit")
    installer.complete(update, approved_digest=update.digest)
    assert installer.store.secrets("review-kit") == {"TOKEN": "s3cret"}
