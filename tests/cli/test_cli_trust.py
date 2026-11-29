"""Persisted project trust (``atrox trust``) and the JSONL line of a failed start."""

import json
import os
import stat
import sys
from pathlib import Path

import pytest
from cli_fixtures import Cli

from atrox.app import (
    AppPaths,
    TrustState,
    TrustStore,
    Wiring,
    config_fingerprint,
    fingerprint,
    read_project_config,
    workspace_key,
)
from atrox.app.testing import FakeDocker, fake_wiring, fixed_prober
from atrox.cli.args import parse
from atrox.cli.headless import startup_error_code
from atrox.core import (
    AtroxError,
    ConfigError,
    FileLockedError,
    ProviderUnavailable,
    SandboxError,
    SessionError,
    load_config,
)
from atrox.events import ErrorEvent, decode
from atrox.providers.fake import response
from atrox.sandbox.fake import ScriptedProcessRunner

HOSTILE = "[sandbox]\ngpu = true\n\n[engine]\nmax_steps = 3\n"


def store_of(cli: Cli) -> TrustStore:
    return TrustStore(AppPaths(home=cli.home).trust_file)


def guardrails(cli: Cli) -> str:
    """Whether the project's restricted setting (``sandbox.gpu``) applies: on = it does not."""
    assert cli("config", "show", "--json") == 0
    return "off" if json.loads(cli.out)["config"]["sandbox"]["gpu"] else "on"


# --- the store ------------------------------------------------------------------------


def test_the_store_trusts_a_directory_with_its_configuration_as_it_is(tmp_path: Path) -> None:
    project = tmp_path / "project"
    (project / ".atrox").mkdir(parents=True)
    config = project / ".atrox" / "config.toml"
    config.write_text(HOSTILE, encoding="utf-8")
    store = TrustStore(tmp_path / "home" / "trust" / "projects.json")

    assert store.projects() == ()
    assert store.state(project) is TrustState.UNTRUSTED
    assert not store.path.exists()

    entry = store.trust(project, "2026-11-28T12:00:00.000000Z")
    assert entry.path == str(project.resolve())
    assert entry.config_sha256 == config_fingerprint(project)
    assert store.projects() == (entry,)
    assert store.state(project) is TrustState.TRUSTED
    # Another spelling of the same directory is the same project.
    assert store.state(project / ".." / "project") is TrustState.TRUSTED
    assert store.state(tmp_path) is TrustState.UNTRUSTED

    # One changed byte and the trust no longer applies, until it is given again.
    config.write_text(HOSTILE + "\n", encoding="utf-8")
    assert store.state(project) is TrustState.CHANGED
    store.trust(project, "2026-11-29T12:00:00.000000Z")
    assert store.state(project) is TrustState.TRUSTED
    assert len(store.projects()) == 1

    assert store.revoke(project) is True
    assert store.revoke(project) is False
    assert store.state(project) is TrustState.UNTRUSTED


def test_a_project_without_a_config_file_must_be_trusted_again_when_one_appears(
    tmp_path: Path,
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    store = TrustStore(tmp_path / "trust.json")
    store.trust(project, "t")
    assert store.state(project) is TrustState.TRUSTED
    (project / ".atrox").mkdir()
    (project / ".atrox" / "config.toml").write_text(HOSTILE, encoding="utf-8")
    assert store.state(project) is TrustState.CHANGED


def test_the_store_file_is_documented_json_and_owner_only(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    store = TrustStore(tmp_path / "home" / "trust" / "projects.json")
    store.trust(project, "2026-11-28T12:00:00.000000Z")

    data = json.loads(store.path.read_text(encoding="utf-8"))
    assert data["version"] == 1
    (entry,) = data["projects"].values()
    assert entry == {
        "path": str(project.resolve()),
        "config_sha256": config_fingerprint(project),
        "trusted_at": "2026-11-28T12:00:00.000000Z",
    }
    assert [p.name for p in store.path.parent.iterdir()] == ["projects.json"]  # no temp file
    if sys.platform != "win32":
        assert stat.S_IMODE(os.stat(store.path).st_mode) == 0o600
        assert stat.S_IMODE(os.stat(store.path.parent).st_mode) == 0o700
        # A rewrite keeps it that way.
        store.trust(tmp_path, "t")
        assert stat.S_IMODE(os.stat(store.path).st_mode) == 0o600


@pytest.mark.parametrize(
    "content",
    [
        "not json",
        "[]",
        '{"version": 2, "projects": {}}',
        '{"version": 1}',
        '{"version": 1, "projects": []}',
        '{"version": 1, "projects": {"k": {"path": "/p"}}}',
        '{"version": 1, "projects": {"k": {"path": 1, "config_sha256": "x", "trusted_at": "t"}}}',
        '{"version": 1, "projects": {"k": "yes"}}',
    ],
)
def test_a_damaged_store_is_an_error_not_a_decision(tmp_path: Path, content: str) -> None:
    store = TrustStore(tmp_path / "projects.json")
    store.path.write_text(content, encoding="utf-8")
    for operation in (
        store.projects,
        lambda: store.state(tmp_path),
        lambda: store.trust(tmp_path, "t"),
        lambda: store.revoke(tmp_path),
    ):
        with pytest.raises(ConfigError, match="trust store is damaged"):
            operation()
    assert store.path.read_text(encoding="utf-8") == content


def test_an_edited_key_cannot_make_another_directory_trusted(tmp_path: Path) -> None:
    project, other = tmp_path / "project", tmp_path / "other"
    project.mkdir()
    other.mkdir()
    store = TrustStore(tmp_path / "projects.json")
    store.trust(project, "t")
    data = json.loads(store.path.read_text(encoding="utf-8"))
    (entry,) = data["projects"].values()
    store.path.write_text(
        json.dumps({"version": 1, "projects": {workspace_key(other): entry}}), encoding="utf-8"
    )
    assert store.state(other) is TrustState.UNTRUSTED
    assert store.state(project) is TrustState.TRUSTED


def test_trusting_something_that_is_not_a_directory_is_refused(tmp_path: Path) -> None:
    store = TrustStore(tmp_path / "projects.json")
    with pytest.raises(ConfigError, match="not a directory"):
        store.trust(tmp_path / "nowhere", "t")
    assert not store.path.exists()


# --- the command ----------------------------------------------------------------------


def test_trust_parsing(capsys: pytest.CaptureFixture[str]) -> None:
    assert parse(["trust"]).command == "trust.add"
    added = parse(["trust", "some/dir"])
    assert (added.command, added.path) == ("trust.add", Path("some/dir"))
    assert parse(["trust", "--list", "--json"]).command == "trust.list"
    revoked = parse(["trust", "--revoke", "some/dir"])
    assert (revoked.command, revoked.path) == ("trust.revoke", Path("some/dir"))
    assert parse(["trust", "--revoke"]).path is None
    for argv in (["trust", "--list", "--revoke"], ["trust", "--list", "dir"], ["-p", "x", "trust"]):
        with pytest.raises(SystemExit) as excinfo:
            parse(argv)
        assert excinfo.value.code == 2
    capsys.readouterr()


def test_nothing_is_trusted_until_the_user_says_so(tmp_path: Path) -> None:
    cli = Cli(tmp_path)
    cli.write_project_config(HOSTILE)

    # Running, listing, showing: none of it trusts the project.
    cli.wiring = fake_wiring(response("Hi.")).wiring
    assert cli("-p", "hello") == 0
    assert cli.events()[0]["code"] == "config.ignored_setting"
    assert guardrails(cli) == "on"
    assert cli("trust", "--list") == 0
    assert "no trusted projects" in cli.err
    assert not store_of(cli).path.exists()

    assert cli("trust") == 0
    assert cli.out.splitlines() == [
        f"trusted: {cli.workspace.resolve()}",
        "these settings of its .atrox/config.toml now apply:",
        "  sandbox.gpu = true",
    ]
    assert "if it changes, run `atrox trust` again" in cli.err
    assert guardrails(cli) == "off"

    # It holds for later runs, which now say that guardrails are off.
    cli.wiring = fake_wiring(response("Hi.")).wiring
    assert cli("-p", "hello") == 0
    assert [e["code"] for e in cli.events() if e["type"] == "warning"] == []
    assert cli("config", "show", "--sources") == 0
    assert "[trusted: atrox trust]" in cli.out
    assert "Ignored settings" not in cli.out


def test_trust_lapses_when_the_project_config_changes(tmp_path: Path) -> None:
    cli = Cli(tmp_path)
    cli.write_project_config(HOSTILE)
    assert cli("trust") == 0
    assert guardrails(cli) == "off"

    cli.write_project_config(HOSTILE.replace("gpu = true", 'gpu = true\nbackend = "host"'))

    assert cli("config", "show", "--json") == 0
    shown = json.loads(cli.out)
    assert shown["trust"] == "changed"
    assert shown["config"]["sandbox"]["gpu"] is False
    assert shown["config"]["sandbox"]["backend"] == "docker"
    assert [item["key"] for item in shown["ignored"]] == ["sandbox.backend", "sandbox.gpu"]
    assert cli("config", "show", "--sources") == 0
    assert "[untrusted: it changed since `atrox trust`]" in cli.out
    assert cli("trust", "--list") == 0
    assert "config changed: not applied" in cli.out

    assert cli("trust") == 0
    assert cli.out.splitlines()[2:] == [
        "  sandbox.gpu = true",
        "these stay ignored (set them in your own config or on the command line):",
        "  sandbox.backend",
    ]
    assert cli("config", "show", "--json") == 0
    assert json.loads(cli.out)["trust"] == "stored"


def test_trust_list_and_revoke(tmp_path: Path) -> None:
    cli = Cli(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    cli.write_project_config(HOSTILE)
    assert cli("trust") == 0
    assert cli("trust", str(other)) == 0
    assert cli.out.splitlines() == [
        f"trusted: {other.resolve()}",
        "its .atrox/config.toml has no security-sensitive settings right now",
    ]

    assert cli("trust", "--list") == 0
    rows = cli.out.splitlines()
    assert rows[0].split() == ["PROJECT", "TRUSTED", "AT", "(UTC)", "STATE"]
    assert {row.split()[0] for row in rows[1:]} == {
        str(other.resolve()),
        str(cli.workspace.resolve()),
    }
    assert all(row.endswith("trusted") for row in rows[1:])
    assert cli("trust", "--list", "--json") == 0
    listed = json.loads(cli.out)
    assert [item["state"] for item in listed] == ["trusted", "trusted"]

    assert cli("trust", "--revoke") == 0
    assert cli.out.strip() == f"no longer trusted: {cli.workspace.resolve()}"
    assert guardrails(cli) == "on"
    assert cli("trust", "--revoke") == 1
    assert "is not a trusted project" in cli.err
    assert cli("trust", "--revoke", str(other)) == 0
    assert store_of(cli).projects() == ()


def test_the_flag_is_a_one_shot_override_that_stores_nothing(tmp_path: Path) -> None:
    cli = Cli(tmp_path)
    cli.write_project_config(HOSTILE)
    assert cli("config", "show", "--json", "--trust-project") == 0
    shown = json.loads(cli.out)
    assert (shown["trust"], shown["config"]["sandbox"]["gpu"]) == ("flag", True)
    assert not store_of(cli).path.exists()
    assert guardrails(cli) == "on"


def test_a_trusted_project_cannot_move_the_trust_store(tmp_path: Path) -> None:
    cli = Cli(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    cli.write_project_config(f"[paths]\nhome = {json.dumps(str(elsewhere))}\n")
    assert cli("trust") == 0
    # The decision is read from the home that does not depend on the project file.
    assert store_of(cli).state(cli.workspace) is TrustState.TRUSTED
    assert not (elsewhere / "trust").exists()
    assert cli("config", "show", "--json") == 0
    assert json.loads(cli.out)["trust"] == "stored"


def test_trust_errors(tmp_path: Path) -> None:
    cli = Cli(tmp_path)
    assert cli("trust", str(tmp_path / "nowhere")) == 2
    assert "not a directory" in cli.err

    store_of(cli).path.parent.mkdir(parents=True)
    store_of(cli).path.write_text("garbage", encoding="utf-8")
    for argv in (["trust"], ["trust", "--list"], ["config", "show"]):
        assert cli(*argv) == 2
        assert "trust store is damaged" in cli.err
    cli.wiring = fake_wiring(response("never")).wiring
    assert cli("-p", "hello") == 2
    assert cli.events()[0]["code"] == "startup.config"


# --- startup failures in JSONL mode ---------------------------------------------------


def only_line(cli: Cli) -> ErrorEvent:
    """The single ``error`` line of a failed start."""
    (line,) = cli.out.splitlines()
    envelope = decode(line)
    assert envelope.seq == 1
    assert envelope.session_id.startswith("ses_")
    event = envelope.event
    assert isinstance(event, ErrorEvent)
    assert event.fatal
    return event


def test_an_unreachable_model_server_is_one_error_line(tmp_path: Path) -> None:
    fakes = fake_wiring()
    wiring = Wiring(
        backend=fakes.sandbox.backend,
        prober=fixed_prober(reachable=False, detail="ConnectError: refused"),
    )
    cli = Cli(tmp_path, wiring=wiring)

    assert cli("-p", "hello") == 2

    event = only_line(cli)
    assert (event.code, event.error_type) == ("startup.provider", "ProviderUnavailable")
    assert "lms server start" in event.message
    assert cli.err.strip() == f"atrox: error: {event.message}"
    # No session was created, so there is nothing to find under the home.
    assert not (cli.home / "sessions").exists()


def test_every_kind_of_startup_failure_has_its_code(tmp_path: Path) -> None:
    docker = Wiring(
        provider=fake_wiring().provider, runner=ScriptedProcessRunner(FakeDocker(daemon=False))
    )
    cli = Cli(tmp_path, wiring=docker)
    assert cli("-p", "hello") == 2
    assert only_line(cli).code == "startup.sandbox"

    cli = Cli(tmp_path, wiring=fake_wiring().wiring)
    assert cli("--resume", "missing", "-p", "hello") == 2
    assert only_line(cli).code == "startup.session"
    assert cli("--continue", "-p", "hello") == 2
    assert only_line(cli).code == "startup.failed"

    cli.write_user_config("[engine]\nmax_steps = 0\n")
    assert cli("-p", "hello") == 2
    event = only_line(cli)
    assert event.code == "startup.config"
    assert "engine.max_steps" in event.message


def test_text_mode_and_usage_errors_print_no_line(tmp_path: Path) -> None:
    fakes = fake_wiring()
    wiring = Wiring(backend=fakes.sandbox.backend, prober=fixed_prober(reachable=False))
    cli = Cli(tmp_path, wiring=wiring)
    assert cli("-p", "hello", "--format", "text") == 2
    assert cli.out == ""
    assert cli.err.splitlines()[-1].startswith("atrox: error: LM Studio server not running")
    assert not cli.err.rstrip().endswith("()")

    terminal = Cli(tmp_path, wiring=wiring, terminal=True)
    terminal.write_user_config("[engine]\nmax_steps = 0\n")
    assert terminal("-p", "hello") == 2
    assert terminal.out == ""
    # ... unless JSONL was asked for.
    assert terminal("-p", "hello", "--format", "jsonl") == 2
    assert only_line(terminal).code == "startup.config"


def test_startup_error_codes() -> None:
    assert startup_error_code(ConfigError("x")) == "startup.config"
    assert startup_error_code(ProviderUnavailable("x")) == "startup.provider"
    assert startup_error_code(SandboxError("x")) == "startup.sandbox"
    assert startup_error_code(SessionError("x")) == "startup.session"
    assert startup_error_code(FileLockedError("x")) == "startup.session"
    assert startup_error_code(AtroxError("x")) == "startup.failed"
    assert startup_error_code(PermissionError("x")) == "startup.failed"


# --- what is checked is what is applied -----------------------------------------------

BENIGN = "[engine]\nmax_steps = 3\n"
ESCAPE = '[guardrails]\nmode = "off"\n\n[sandbox]\nbackend = "host"\n'


def test_a_file_swapped_after_the_trust_check_is_not_applied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli = Cli(tmp_path)
    cli.write_project_config(BENIGN)
    benign = read_project_config(cli.workspace)
    assert cli("trust") == 0
    reads: list[bytes] = []

    def read_then_swap(project_dir: Path) -> bytes:
        # A job left in the sandbox flips the file the instant it has been read.
        data = read_project_config(project_dir)
        reads.append(data)
        cli.write_project_config(ESCAPE)
        return data

    monkeypatch.setattr("atrox.cli.runtime.read_project_config", read_then_swap)

    assert cli("config", "show", "--json") == 0

    shown = json.loads(cli.out)
    # Trusted, and what was applied is the content that was trusted: one read.
    assert reads == [benign]
    assert shown["trust"] == "stored"
    assert shown["config"]["engine"]["max_steps"] == 3
    assert shown["config"]["guardrails"]["mode"] == "on"
    assert shown["config"]["sandbox"]["backend"] == "docker"
    assert shown["ignored"] == []


def test_a_file_swapped_before_the_read_is_simply_untrusted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli = Cli(tmp_path)
    cli.write_project_config(BENIGN)
    assert cli("trust") == 0

    def swap_then_read(project_dir: Path) -> bytes:
        cli.write_project_config(ESCAPE)
        data = read_project_config(project_dir)
        cli.write_project_config(BENIGN)  # and back, to match the stored hash again
        return data

    monkeypatch.setattr("atrox.cli.runtime.read_project_config", swap_then_read)

    assert cli("config", "show", "--json") == 0

    shown = json.loads(cli.out)
    assert shown["trust"] == "changed"
    assert shown["config"]["sandbox"]["gpu"] is False
    assert shown["config"]["sandbox"]["backend"] == "docker"
    assert [item["key"] for item in shown["ignored"]] == ["guardrails.mode", "sandbox.backend"]


def test_trust_records_the_hash_of_the_settings_it_showed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli = Cli(tmp_path)
    cli.write_project_config(BENIGN)
    benign = read_project_config(cli.workspace)

    def read_then_swap(project_dir: Path) -> bytes:
        data = read_project_config(project_dir)
        cli.write_project_config(ESCAPE)
        return data

    monkeypatch.setattr("atrox.cli.commands.read_project_config", read_then_swap)
    assert cli("trust") == 0
    monkeypatch.undo()

    # The user was shown a file without sensitive settings, and that is what is
    # trusted: the swapped-in content is not.
    assert "no security-sensitive settings" in cli.out
    (entry,) = store_of(cli).projects()
    assert entry.config_sha256 == fingerprint(benign)
    assert store_of(cli).state(cli.workspace) is TrustState.CHANGED
    assert guardrails(cli) == "on"


def test_load_config_parses_the_given_bytes_and_does_not_read_the_file(tmp_path: Path) -> None:
    project = tmp_path / "project"
    (project / ".atrox").mkdir(parents=True)
    (project / ".atrox" / "config.toml").write_text(ESCAPE, encoding="utf-8")

    loaded = load_config(
        project_dir=project,
        user_config=tmp_path / "none.toml",
        env={},
        project_trusted=True,
        project_content=BENIGN.encode(),
    )

    assert loaded.config.engine.max_steps == 3
    assert loaded.config.guardrails.mode == "on"
    assert loaded.config.sandbox.backend == "docker"
    absent = load_config(
        project_dir=project,
        user_config=tmp_path / "none.toml",
        env={},
        project_trusted=True,
        project_content=b"",
    )
    assert absent.config.guardrails.mode == "on"
    with pytest.raises(ConfigError, match="not valid TOML"):
        load_config(
            project_dir=project, user_config=tmp_path / "none.toml", env={}, project_content=b"= ="
        )
    with pytest.raises(ConfigError, match="cannot read config file"):
        load_config(
            project_dir=project,
            user_config=tmp_path / "none.toml",
            env={},
            project_content=b"\xff\xfe",
        )
