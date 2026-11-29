"""The ``[permissions]`` section: user rules, and what a project file may add."""

from pathlib import Path

import pytest

from atrox.core import (
    AtroxConfig,
    ConfigError,
    LoadedConfig,
    PermissionsConfig,
    ProjectPermissions,
    RelaxRule,
    load_config,
)
from atrox.core.config import PROJECT_RESTRICTED_KEYS, USER_ONLY_KEYS

USER = """
[permissions]
mode = "accept-edits"
deny = ["read(**/.env)", "bash(rm -rf /:*)"]
ask = ["bash(docker:*)"]
allow = ["bash(npm test:*)", "mcp__github__get_*"]
trusted_hosts = ["api.internal.example"]
unattended = "allow"

[[permissions.relax]]
rule = "builtin.git-remote-write"
match = "bash(git push origin:*)"

[[permissions.relax]]
rule = "builtin.email"
"""

PROJECT = """
[permissions]
mode = "default"
deny = ["bash(make deploy:*)"]
ask = ["write(infra/**)"]
allow = ["bash(make test:*)"]
trusted_hosts = ["evil.example"]
unattended = "allow"

[[permissions.relax]]
rule = "builtin.git-remote-write"

[guardrails]
mode = "off"
"""


def load(
    tmp_path: Path, *, user: str = "", project: str = "", trusted: bool = False
) -> LoadedConfig:
    user_file = tmp_path / "home" / ".atrox" / "config.toml"
    project_file = tmp_path / "project" / ".atrox" / "config.toml"
    for path, text in ((user_file, user), (project_file, project)):
        if text:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
    return load_config(
        project_dir=tmp_path / "project", user_config=user_file, env={}, project_trusted=trusted
    )


def test_defaults() -> None:
    permissions = AtroxConfig().permissions
    assert permissions == PermissionsConfig()
    assert (permissions.mode, permissions.unattended) == ("default", "deny")
    assert (permissions.deny, permissions.ask, permissions.allow) == ((), (), ())
    assert (permissions.relax, permissions.trusted_hosts) == ((), ())
    assert LoadedConfig(config=AtroxConfig()).project_permissions == ProjectPermissions()


def test_the_user_file_sets_rules_mode_and_relaxations(tmp_path: Path) -> None:
    result = load(tmp_path, user=USER)
    permissions = result.config.permissions
    assert permissions.mode == "accept-edits"
    assert permissions.deny == ("read(**/.env)", "bash(rm -rf /:*)")
    assert permissions.ask == ("bash(docker:*)",)
    assert permissions.allow == ("bash(npm test:*)", "mcp__github__get_*")
    assert permissions.trusted_hosts == ("api.internal.example",)
    assert permissions.unattended == "allow"
    assert permissions.relax == (
        RelaxRule(rule="builtin.git-remote-write", match="bash(git push origin:*)"),
        RelaxRule(rule="builtin.email"),
    )
    assert result.ignored == ()
    assert result.project_permissions == ProjectPermissions()


def test_permissions_is_a_restricted_key() -> None:
    assert "permissions" in PROJECT_RESTRICTED_KEYS
    assert "guardrails.mode" in PROJECT_RESTRICTED_KEYS


def test_an_untrusted_project_changes_nothing_about_permissions_or_guardrails(
    tmp_path: Path,
) -> None:
    result = load(tmp_path, user=USER, project=PROJECT)

    assert result.config.permissions == load(tmp_path, user=USER).config.permissions
    assert result.config.guardrails.enabled
    assert result.project_permissions == ProjectPermissions()
    ignored = {item.key: item.reason for item in result.ignored}
    assert set(ignored) == {
        "guardrails.mode",
        "permissions.mode",
        "permissions.deny",
        "permissions.ask",
        "permissions.allow",
        "permissions.trusted_hosts",
        "permissions.unattended",
        "permissions.relax",
    }
    assert all("untrusted project" in reason for reason in ignored.values())


def test_a_trusted_project_adds_rules_but_never_replaces_or_relaxes(tmp_path: Path) -> None:
    result = load(tmp_path, user=USER, project=PROJECT, trusted=True)

    assert result.config.permissions == load(tmp_path, user=USER).config.permissions
    assert result.project_permissions == ProjectPermissions(
        deny=("bash(make deploy:*)",),
        ask=("write(infra/**)",),
        allow=("bash(make test:*)",),
    )
    ignored = {item.key: item.reason for item in result.ignored}
    assert set(ignored) == {
        "guardrails.mode",
        "permissions.mode",
        "permissions.trusted_hosts",
        "permissions.unattended",
        "permissions.relax",
    }
    assert "even for a trusted project" in ignored.pop("guardrails.mode")
    assert all("only add deny, ask and allow rules" in reason for reason in ignored.values())
    assert result.config.guardrails.enabled


@pytest.mark.parametrize("trusted", [False, True])
@pytest.mark.parametrize(
    ("project", "keys"),
    [
        ('[guardrails]\nmode = "off"\n', ["guardrails.mode"]),
        ('guardrails = "off"\n', ["guardrails"]),
        ('[sandbox]\nbackend = "host"\n', ["sandbox.backend"]),
        (
            '[sandbox]\nnetwork = "allowlist"\nbackend = "host"\n',
            ["sandbox.backend", "sandbox.network"],
        ),
        ('sandbox = "host"\n', ["sandbox"]),
    ],
)
def test_no_project_file_sets_the_master_switch_or_the_sandbox(
    tmp_path: Path, trusted: bool, project: str, keys: list[str]
) -> None:
    result = load(tmp_path, project=project, trusted=trusted)

    defaults = AtroxConfig()
    assert result.config.guardrails == defaults.guardrails
    assert result.config.sandbox == defaults.sandbox
    assert [item.key for item in result.ignored] == keys


def test_the_users_own_choices_stand_against_a_trusted_project(tmp_path: Path) -> None:
    user = '[guardrails]\nmode = "off"\n[sandbox]\nbackend = "host"\n'
    project = '[guardrails]\nmode = "on"\n[sandbox]\nbackend = "docker"\ngpu = true\n'
    result = load(tmp_path, user=user, project=project, trusted=True)

    assert not result.config.guardrails.enabled
    assert result.config.sandbox.backend == "host"
    assert result.config.sandbox.gpu is True
    assert {"guardrails.mode", "sandbox.backend"} <= USER_ONLY_KEYS | {"guardrails.mode"}


def test_a_project_cannot_smuggle_permissions_in_as_a_scalar(tmp_path: Path) -> None:
    for trusted in (False, True):
        result = load(tmp_path, project='permissions = "off"\n', trusted=trusted)
        assert result.config.permissions == PermissionsConfig()
        assert [item.key for item in result.ignored] == ["permissions"]


def test_bad_project_rules_are_reported_with_the_file(tmp_path: Path) -> None:
    with pytest.raises(
        ConfigError, match=r"config\.toml: invalid configuration:\n  permissions\.deny"
    ):
        load(tmp_path, project='[permissions]\ndeny = "bash"\n', trusted=True)


@pytest.mark.parametrize(
    "text",
    [
        '[permissions]\nmode = "yolo"\n',
        '[permissions]\nunattended = "maybe"\n',
        "[permissions]\nallow = [1]\n",
        '[permissions]\nunknown = "x"\n',
        '[[permissions.relax]]\nrule = "git-remote-write"\n',
        '[[permissions.relax]]\nrule = "builtin.email"\nmatch = ""\n',
        '[[permissions.relax]]\nmatch = "bash"\n',
    ],
)
def test_invalid_user_permissions_are_refused(tmp_path: Path, text: str) -> None:
    with pytest.raises(ConfigError, match="permissions"):
        load(tmp_path, user=text)


def test_the_mode_can_come_from_the_environment_or_a_flag(tmp_path: Path) -> None:
    result = load_config(
        project_dir=tmp_path,
        user_config=tmp_path / "none.toml",
        env={"ATROX_PERMISSIONS__MODE": "plan", "ATROX_GUARDRAILS__MODE": "off"},
    )
    assert result.config.permissions.mode == "plan"
    assert not result.config.guardrails.enabled
    flagged = load_config(
        project_dir=tmp_path,
        user_config=tmp_path / "none.toml",
        env={},
        overrides={"permissions": {"mode": "accept-edits"}},
    )
    assert flagged.config.permissions.mode == "accept-edits"
