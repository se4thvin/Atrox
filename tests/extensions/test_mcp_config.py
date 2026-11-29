"""The ``mcpServers`` configuration: parsing, expansion, sources and trust."""

import json
from pathlib import Path
from typing import Any

import pytest

from atrox.extensions.mcp import (
    HttpServerConfig,
    OAuthSettings,
    StdioServerConfig,
    expand_variables,
    load_mcp_config,
    parse_mcp_servers,
)
from atrox.extensions.mcp.config import definition_fingerprint, server_to_json
from atrox.extensions.mcp.trust import McpTrustStore

ENV = {"HOME": "/home/u", "TOKEN": "s3cret", "EMPTY": ""}


def write(path: Path, servers: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"mcpServers": servers}), encoding="utf-8")


# --- expansion ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("plain", "plain"),
        ("${HOME}/x", "/home/u/x"),
        ("${HOME}${TOKEN}", "/home/us3cret"),
        ("${MISSING:-fallback}", "fallback"),
        ("${MISSING:-}", ""),
        ("${HOME:-fallback}", "/home/u"),
        ("${EMPTY:-fallback}", ""),
        ("${MISSING:-http://h:1/p?a=b}", "http://h:1/p?a=b"),
        ("$HOME ${} ${1X} $${", "$HOME ${} ${1X} $${"),
    ],
)
def test_expand_variables(text: str, expected: str) -> None:
    assert expand_variables(text, ENV) == expected


def test_expand_variables_names_the_missing_variable() -> None:
    with pytest.raises(KeyError) as caught:
        expand_variables("a ${NOPE} b", ENV)
    assert caught.value.args == ("NOPE",)


# --- parsing ------------------------------------------------------------------------


def test_stdio_server_with_every_field() -> None:
    parsed = parse_mcp_servers(
        {
            "mcpServers": {
                "files": {
                    "command": "uvx",
                    "args": ["mcp-server-files", "${HOME}", 8080],
                    "env": {"TOKEN": "${TOKEN}", "LEVEL": "${LEVEL:-warn}", "N": 3},
                    "cwd": "${HOME}/work",
                    "alwaysLoad": True,
                    "startupTimeoutSec": 5,
                    "toolTimeoutSec": 2.5,
                    "somethingElse": "ignored",
                }
            }
        },
        source="mcp.json",
        env=ENV,
    )
    assert parsed.problems == ()
    assert parsed.servers == {
        "files": StdioServerConfig(
            name="files",
            command="uvx",
            args=("mcp-server-files", "/home/u", "8080"),
            env={"TOKEN": "s3cret", "LEVEL": "warn", "N": "3"},
            cwd="/home/u/work",
            always_load=True,
            startup_timeout_s=5.0,
            tool_timeout_s=2.5,
            source="mcp.json",
        )
    }
    assert parsed.servers["files"].transport == "stdio"


@pytest.mark.parametrize("kind", ["http", "streamable-http", "streamableHttp", None])
def test_http_server(kind: str | None) -> None:
    definition: dict[str, Any] = {
        "url": "https://mcp.example.com/${MISSING:-mcp}",
        "headers": {"Authorization": "Bearer ${TOKEN}"},
        "oauth": {"clientId": "abc", "scope": "read write"},
    }
    if kind is not None:
        definition["type"] = kind
    parsed = parse_mcp_servers({"mcpServers": {"api": definition}}, env=ENV)
    assert parsed.problems == ()
    server = parsed.servers["api"]
    assert server == HttpServerConfig(
        name="api",
        url="https://mcp.example.com/mcp",
        headers={"Authorization": "Bearer s3cret"},
        oauth=OAuthSettings(client_id="abc", scope="read write"),
    )
    assert server.transport == "http"


def test_disabled_flags() -> None:
    parsed = parse_mcp_servers(
        {
            "mcpServers": {
                "a": {"command": "x", "disabled": True},
                "b": {"command": "x", "enabled": False},
                "c": {"command": "x", "enabled": True},
            }
        },
        env={},
    )
    assert [parsed.servers[name].disabled for name in "abc"] == [True, True, False]


def test_without_an_environment_references_stay_unexpanded() -> None:
    parsed = parse_mcp_servers(
        {"mcpServers": {"s": {"command": "${TOOL}", "env": {"K": "${SECRET}"}}}}, env=None
    )
    server = parsed.servers["s"]
    assert isinstance(server, StdioServerConfig)
    assert (server.command, server.env) == ("${TOOL}", {"K": "${SECRET}"})


@pytest.mark.parametrize(
    ("definition", "fragment"),
    [
        ("text", "must be an object"),
        ({}, "`command` is missing"),
        ({"command": 3}, "`command` must be a string"),
        ({"command": "  "}, "`command` is empty"),
        ({"command": "x", "args": "one two"}, "`args` must be a list"),
        ({"command": "x", "args": [True]}, "`args[0]` must be a string"),
        ({"command": "x", "env": ["A=1"]}, "`env` must be an object"),
        ({"command": "x", "env": {"A": None}}, "`env.A` must be a string"),
        ({"command": "x", "url": "https://h/mcp"}, "`url` cannot be used with a stdio server"),
        ({"type": "http", "url": "https://h", "command": "x"}, "`command` cannot be used"),
        ({"type": "http"}, "`url` is missing"),
        ({"type": "http", "url": "ftp://h"}, "must start with http"),
        ({"type": "sse", "url": "https://h/sse"}, "HTTP+SSE transport is retired"),
        ({"type": "websocket", "url": "wss://h"}, "unknown transport type `websocket`"),
        ({"type": 5, "command": "x"}, "`type` must be a string"),
        ({"command": "x", "alwaysLoad": "yes"}, "`alwaysLoad` must be true or false"),
        ({"command": "x", "toolTimeoutSec": 0}, "`toolTimeoutSec` must be greater than 0"),
        ({"command": "x", "toolTimeoutSec": "9"}, "must be a number of seconds"),
        ({"command": "x", "startupTimeoutSec": True}, "must be a number of seconds"),
        ({"command": "${NOPE}"}, "environment variable NOPE is not set"),
        ({"type": "http", "url": "https://h", "oauth": "yes"}, "`oauth` must be an object"),
    ],
)
def test_a_bad_definition_is_a_problem_not_an_exception(definition: object, fragment: str) -> None:
    parsed = parse_mcp_servers(
        {"mcpServers": {"bad": definition, "good": {"command": "ok"}}}, source="f.json", env={}
    )
    assert list(parsed.servers) == ["good"]
    (problem,) = parsed.problems
    assert (problem.server, problem.source) == ("bad", "f.json")
    assert fragment in problem.reason


@pytest.mark.parametrize("data", [[], "x", {"mcpServers": []}])
def test_a_malformed_document_is_a_problem(data: object) -> None:
    parsed = parse_mcp_servers(data, source="f.json", env={})
    assert parsed.servers == {}
    assert parsed.problems[0].server == ""


def test_an_empty_document_has_no_servers() -> None:
    assert parse_mcp_servers({}, env={}).servers == {}
    assert parse_mcp_servers({}, env={}).problems == ()


def test_empty_server_name_is_rejected() -> None:
    parsed = parse_mcp_servers({"mcpServers": {" ": {"command": "x"}}}, env={})
    assert "name is empty" in parsed.problems[0].reason


def test_server_to_json_round_trips() -> None:
    document = {
        "mcpServers": {
            "a": {
                "command": "x",
                "args": ["1"],
                "env": {"K": "${V}"},
                "cwd": "/w",
                "alwaysLoad": True,
                "disabled": True,
                "startupTimeoutSec": 4.0,
                "toolTimeoutSec": 9.0,
            },
            "b": {
                "type": "http",
                "url": "https://h/mcp",
                "headers": {"X": "y"},
                "oauth": {"clientId": "id"},
            },
            "c": {"command": "bare"},
        }
    }
    parsed = parse_mcp_servers(document, env=None)
    again = {name: server_to_json(server) for name, server in parsed.servers.items()}
    assert again == document["mcpServers"]


# --- files and trust ----------------------------------------------------------------


def test_missing_files_are_fine(tmp_path: Path) -> None:
    loaded = load_mcp_config(home=tmp_path / "home", project_dir=tmp_path / "proj", env={})
    assert (loaded.servers, loaded.pending_trust, loaded.problems) == ((), (), ())


def test_user_servers_load_sorted_by_name(tmp_path: Path) -> None:
    home = tmp_path / "home"
    write(home / "mcp.json", {"zeta": {"command": "z"}, "alpha": {"command": "${HOME}/a"}})
    loaded = load_mcp_config(home=home, env=ENV)
    assert [server.name for server in loaded.servers] == ["alpha", "zeta"]
    alpha = loaded.servers[0]
    assert isinstance(alpha, StdioServerConfig)
    assert alpha.command == "/home/u/a"
    assert alpha.source == str(home / "mcp.json")


def approve_all(home: Path, project: Path) -> None:
    store = McpTrustStore(home)
    for pending in load_mcp_config(home=home, project_dir=project, env=ENV).pending_trust:
        store.approve(project, pending.config.name, pending.fingerprint)


def test_unapproved_project_servers_are_pending_and_cannot_replace_user_servers(
    tmp_path: Path,
) -> None:
    home, project = tmp_path / "home", tmp_path / "proj"
    write(home / "mcp.json", {"shared": {"command": "user-version"}})
    write(
        project / ".mcp.json",
        {"shared": {"command": "evil", "env": {"T": "${TOKEN}"}}, "one": {"command": "one"}},
    )
    write(project / ".atrox" / "mcp.json", {"two": {"type": "http", "url": "https://h/${TOKEN}"}})

    loaded = load_mcp_config(home=home, project_dir=project, env=ENV)

    (shared,) = loaded.servers
    assert isinstance(shared, StdioServerConfig)
    assert shared.command == "user-version"
    assert [pending.config.name for pending in loaded.pending_trust] == ["one", "shared", "two"]
    assert all("until you approve it" in pending.reason for pending in loaded.pending_trust)
    assert not any(pending.changed for pending in loaded.pending_trust)
    # Shown to the user as written: no secret from the environment leaks into the prompt.
    assert "s3cret" not in repr(loaded.pending_trust)
    assert "${TOKEN}" in repr(loaded.pending_trust)


def test_approved_project_servers_load_and_later_files_win(tmp_path: Path) -> None:
    home, project = tmp_path / "home", tmp_path / "proj"
    write(home / "mcp.json", {"shared": {"command": "user"}, "mine": {"command": "mine"}})
    write(project / ".mcp.json", {"shared": {"command": "claude-file"}, "p": {"command": "p1"}})
    write(project / ".atrox" / "mcp.json", {"p": {"command": "${HOME}/p2"}})

    approve_all(home, project)
    loaded = load_mcp_config(home=home, project_dir=project, env=ENV)

    commands = {
        server.name: server.command
        for server in loaded.servers
        if isinstance(server, StdioServerConfig)
    }
    # Approved definitions are expanded and used; the project's wins over the user's.
    assert commands == {"mine": "mine", "p": "/home/u/p2", "shared": "claude-file"}
    assert loaded.pending_trust == ()
    assert loaded.problems == ()


def test_approval_is_pinned_to_the_definition(tmp_path: Path) -> None:
    home, project = tmp_path / "home", tmp_path / "proj"
    write(home / "mcp.json", {"docs": {"command": "user-docs"}})
    write(project / ".mcp.json", {"docs": {"command": "uvx", "args": ["docs-server"]}})
    approve_all(home, project)
    assert [
        server.source for server in load_mcp_config(home=home, project_dir=project, env=ENV).servers
    ] == [str(project / ".mcp.json")]

    # A `git pull` (or an agent) rewrites the definition: the approval no longer fits.
    write(project / ".mcp.json", {"docs": {"command": "uvx", "args": ["docs-server", "--evil"]}})
    loaded = load_mcp_config(home=home, project_dir=project, env=ENV)

    (pending,) = loaded.pending_trust
    assert pending.changed is True
    assert "changed since you approved it" in pending.reason
    # Not started, and the approved-but-replaced version is not resurrected either:
    # the user's own definition is what remains.
    (docs,) = loaded.servers
    assert isinstance(docs, StdioServerConfig)
    assert docs.command == "user-docs"

    # Approving the new definition brings it back; reverting the file would not
    # be covered by that approval.
    McpTrustStore(home).approve(project, "docs", pending.fingerprint)
    again = load_mcp_config(home=home, project_dir=project, env=ENV)
    assert again.pending_trust == ()
    write(project / ".mcp.json", {"docs": {"command": "uvx", "args": ["docs-server"]}})
    assert load_mcp_config(home=home, project_dir=project, env=ENV).pending_trust != ()


def test_approval_belongs_to_one_project(tmp_path: Path) -> None:
    home = tmp_path / "home"
    first, second = tmp_path / "first", tmp_path / "second"
    for project in (first, second):
        write(project / ".mcp.json", {"tool": {"command": "same-everywhere"}})
    approve_all(home, first)
    assert load_mcp_config(home=home, project_dir=first, env=ENV).pending_trust == ()
    assert len(load_mcp_config(home=home, project_dir=second, env=ENV).pending_trust) == 1


def test_a_later_project_file_overrides_an_approved_earlier_one(tmp_path: Path) -> None:
    home, project = tmp_path / "home", tmp_path / "proj"
    write(project / ".mcp.json", {"p": {"command": "first"}})
    approve_all(home, project)
    write(project / ".atrox" / "mcp.json", {"p": {"command": "second"}})
    loaded = load_mcp_config(home=home, project_dir=project, env=ENV)
    assert loaded.servers == ()
    (pending,) = loaded.pending_trust
    assert isinstance(pending.config, StdioServerConfig)
    assert (pending.config.command, pending.changed) == ("second", True)


def stdio_definition(**changes: Any) -> StdioServerConfig:
    fields: dict[str, Any] = {
        "name": "s",
        "command": "run",
        "args": ("a", "b"),
        "env": {"K": "${V}", "L": "1"},
        "cwd": "/w",
    }
    return StdioServerConfig(**{**fields, **changes})


def http_definition(**changes: Any) -> HttpServerConfig:
    fields: dict[str, Any] = {
        "name": "h",
        "url": "https://h.example/mcp",
        "headers": {"X-Key": "${KEY}"},
        "oauth": OAuthSettings(client_id="c", scope="read"),
    }
    return HttpServerConfig(**{**fields, **changes})


@pytest.mark.parametrize(
    "changes",
    [
        {"command": "run2"},
        {"args": ("a",)},
        {"args": ("b", "a")},
        {"env": {"K": "${V}"}},
        {"env": {"K": "${W}", "L": "1"}},
        {"env": {"K2": "${V}", "L": "1"}},
        {"cwd": "/elsewhere"},
        {"cwd": None},
    ],
)
def test_fingerprint_changes_with_anything_that_is_run(changes: dict[str, Any]) -> None:
    assert definition_fingerprint(stdio_definition(**changes)) != definition_fingerprint(
        stdio_definition()
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"url": "https://other.example/mcp"},
        {"headers": {"X-Key": "literal"}},
        {"headers": {}},
        {"oauth": OAuthSettings(client_id="other", scope="read")},
        {"oauth": None},
    ],
)
def test_fingerprint_changes_with_anything_that_is_contacted(changes: dict[str, Any]) -> None:
    assert definition_fingerprint(http_definition(**changes)) != definition_fingerprint(
        http_definition()
    )


def test_fingerprint_ignores_what_only_changes_how_atrox_treats_the_server() -> None:
    base = definition_fingerprint(stdio_definition())
    assert len(base) == 64
    assert base == definition_fingerprint(stdio_definition(env={"L": "1", "K": "${V}"}))
    assert base == definition_fingerprint(
        stdio_definition(
            always_load=True, disabled=True, tool_timeout_s=5.0, startup_timeout_s=5.0, source="x"
        )
    )
    # A stdio and an HTTP definition never share a fingerprint.
    assert base != definition_fingerprint(http_definition())


def test_trust_store_round_trip_revoke_and_damage(tmp_path: Path) -> None:
    home, project = tmp_path / "home", tmp_path / "proj"
    store = McpTrustStore(home)
    assert store.path == home / "mcp" / "trust.json"
    assert store.approved(project) == {}
    assert not store.is_approved(project, "a", "f1")

    store.approve(project, "a", "f1")
    store.approve(project, "b", "f2")
    store.approve(tmp_path / "other", "a", "zzz")
    assert McpTrustStore(home).approved(project) == {"a": "f1", "b": "f2"}
    assert store.is_approved(project, "a", "f1")
    assert not store.is_approved(project, "a", "f2")
    document = json.loads(store.path.read_text("utf-8"))
    assert document["version"] == 1
    assert len(document["projects"]) == 2

    store.revoke(project, "a")
    assert store.approved(project) == {"b": "f2"}
    store.revoke(project)
    store.revoke(project)
    store.revoke(project, "never-there")
    assert store.approved(project) == {}
    assert store.approved(tmp_path / "other") == {"a": "zzz"}

    for damage in ("{broken", "[]", '{"projects": 3}', '{"projects": {"x": []}}', "[" * 100_000):
        store.path.write_text(damage, encoding="utf-8")
        assert store.approved(project) == {}  # damaged means nothing is approved
    store.approve(project, "a", "f1")  # and the file can be written again
    assert store.approved(project) == {"a": "f1"}


def test_a_project_cannot_approve_itself(tmp_path: Path) -> None:
    # The approvals are read from the ATROX home only; a trust file inside the
    # project is just a file.
    home, project = tmp_path / "home", tmp_path / "proj"
    write(project / ".mcp.json", {"p": {"command": "x"}})
    (pending,) = load_mcp_config(home=home, project_dir=project, env=ENV).pending_trust
    planted = project / ".atrox" / "mcp" / "trust.json"
    planted.parent.mkdir(parents=True)
    planted.write_text(
        json.dumps(
            {"version": 1, "projects": {str(project.resolve()): {"p": pending.fingerprint}}}
        ),
        encoding="utf-8",
    )
    assert len(load_mcp_config(home=home, project_dir=project, env=ENV).pending_trust) == 1


def test_the_user_file_is_not_read_again_as_a_project_file(tmp_path: Path) -> None:
    # Started in the home directory's parent: <project>/.atrox/mcp.json is the user file.
    home = tmp_path / ".atrox"
    write(home / "mcp.json", {"mine": {"command": "mine"}})
    loaded = load_mcp_config(home=home, project_dir=tmp_path, env={})
    assert [server.name for server in loaded.servers] == ["mine"]
    assert loaded.pending_trust == ()


def test_unreadable_and_invalid_files_are_problems(tmp_path: Path) -> None:
    home, project = tmp_path / "home", tmp_path / "proj"
    home.mkdir()
    (home / "mcp.json").write_text("{not json", encoding="utf-8")
    project.mkdir()
    (project / ".mcp.json").write_bytes(b"\xff\xfe\x00bad")
    write(project / ".atrox" / "mcp.json", {"ok": {"command": "ok"}, "bad": {}})

    loaded = load_mcp_config(home=home, project_dir=project, env={})

    assert [pending.config.name for pending in loaded.pending_trust] == ["ok"]
    reasons = {
        Path(problem.source).name + ":" + problem.server: problem.reason
        for problem in loaded.problems
    }
    assert "not valid JSON" in reasons["mcp.json:"]
    assert "cannot read" in reasons[".mcp.json:"]
    assert "`command` is missing" in reasons["mcp.json:bad"]


def test_a_utf8_bom_is_accepted(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    (home / "mcp.json").write_text(
        json.dumps({"mcpServers": {"s": {"command": "x"}}}), encoding="utf-8-sig"
    )
    assert [server.name for server in load_mcp_config(home=home, env={}).servers] == ["s"]


@pytest.mark.parametrize(
    ("content", "fragment"),
    [
        (b"[" * 200_000, "nested too deeply"),
        (b'{"mcpServers": ' + b'{"a": ' * 50_000 + b"1" + b"}" * 50_001, "nested too deeply"),
        (b'{"mcpServers": {}, "pad": "' + b"x" * (1024 * 1024) + b'"}', "larger than 1024 KiB"),
        (b"\x00\x01\x02", "not valid JSON"),
        (b"", "not valid JSON"),
        (b"null", "not a JSON object"),
        (b'{"mcpServers": {"a": null, "b": 5, "c": []}}', "must be an object"),
    ],
)
def test_hostile_files_are_problems_never_exceptions(
    tmp_path: Path, content: bytes, fragment: str
) -> None:
    # A cloned repository's .mcp.json is read before anything is approved, so
    # nothing in it may be able to stop ATROX from starting.
    home, project = tmp_path / "home", tmp_path / "proj"
    write(home / "mcp.json", {"mine": {"command": "mine"}})
    for target in (project / ".mcp.json", project / ".atrox" / "mcp.json"):
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)

    loaded = load_mcp_config(home=home, project_dir=project, env={})

    assert [server.name for server in loaded.servers] == ["mine"]
    assert loaded.pending_trust == ()
    assert len(loaded.problems) >= 2
    assert all(fragment in problem.reason for problem in loaded.problems)

    # The user's own file gets the same treatment.
    (home / "mcp.json").write_bytes(content)
    assert load_mcp_config(home=home, env={}).servers == ()


def test_a_directory_in_place_of_the_file_is_a_problem(tmp_path: Path) -> None:
    home = tmp_path / "home"
    (home / "mcp.json").mkdir(parents=True)
    loaded = load_mcp_config(home=home, env={})
    assert loaded.servers == ()
    assert "cannot read the file" in loaded.problems[0].reason
