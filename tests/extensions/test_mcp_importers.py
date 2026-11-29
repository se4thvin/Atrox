"""Importers for other tools' MCP configuration, run on fixture files only."""

import json
import shutil
from pathlib import Path
from typing import Any, get_args

import pytest

from atrox.extensions.mcp import IMPORT_SOURCES, ImportSource, import_servers, parse_mcp_servers
from atrox.extensions.mcp.importers import (
    default_import_paths,
    from_claude,
    from_codex,
    from_cursor,
    from_goose,
    from_lmstudio,
)

FIXTURES = Path(__file__).parent / "fixtures"


def fixture(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


def test_sources_match_the_cli_choices() -> None:
    assert IMPORT_SOURCES == ("claude", "codex", "cursor", "goose", "lmstudio")
    assert get_args(ImportSource) == IMPORT_SOURCES


# --- Claude Code --------------------------------------------------------------------


def test_claude_user_scope() -> None:
    result = from_claude(fixture("claude.json"))
    assert result.servers == {
        "files": {
            "command": "npx",
            "args": ["-y", "@example/server-filesystem", "${HOME:-/tmp}"],
            "env": {"LOG_LEVEL": "warn"},
        },
        "github": {
            "type": "http",
            "url": "https://api.example.com/mcp/",
            "headers": {"Authorization": "Bearer ${GITHUB_TOKEN}"},
        },
    }
    (skipped,) = result.skipped
    assert skipped.name == "legacy"
    assert "SSE" in skipped.reason


@pytest.mark.parametrize("project", ["/work/demo", "/work/demo/", "\\work\\demo", "/WORK/Demo"])
def test_claude_local_scope_of_the_project_wins(project: str) -> None:
    result = from_claude(fixture("claude.json"), project_dir=Path(project))
    assert list(result.servers) == ["db", "files", "github"]
    assert result.servers["files"] == {"command": "local-files"}
    assert result.servers["db"]["args"] == ["mcp-server-sqlite", "--db", "demo.db"]
    assert "unrelated" not in result.servers


def test_claude_project_file() -> None:
    result = from_claude(fixture("claude_project.mcp.json"))
    assert result.servers == {
        "docs": {"command": "uvx", "args": ["mcp-server-docs"], "alwaysLoad": True}
    }
    assert [(skip.name, skip.reason) for skip in result.skipped] == [
        ("broken", "`command` is missing")
    ]


# --- Codex --------------------------------------------------------------------------


def test_codex() -> None:
    result = from_codex(fixture("codex.toml"))
    assert result.servers == {
        "context7": {
            "command": "npx",
            "args": ["-y", "@upstash/context7-mcp"],
            "env": {
                "MY_VAR": "value",
                "LOCAL_TOKEN": "${LOCAL_TOKEN}",
                "REMOTE_TOKEN": "${REMOTE_TOKEN}",
            },
            "cwd": "/srv",
            "startupTimeoutSec": 20.0,
            "toolTimeoutSec": 45.5,
        },
        "figma": {
            "type": "http",
            "url": "https://mcp.example.com/mcp",
            "headers": {
                "X-Region": "us-east-1",
                "X-Team": "${FIGMA_TEAM}",
                "Authorization": "Bearer ${FIGMA_OAUTH_TOKEN}",
            },
            "disabled": True,
        },
        "linear": {
            "type": "http",
            "url": "https://linear.example.com/mcp",
            "oauth": {"clientId": "codex-client", "scope": "read write"},
        },
    }
    assert [skip.name for skip in result.skipped] == ["nothing"]


def test_codex_without_servers_or_with_bad_toml() -> None:
    assert from_codex('model = "x"\n').servers == {}
    bad = from_codex("[mcp_servers.x\ncommand=")
    assert bad.servers == {}
    assert "not valid TOML" in bad.skipped[0].reason


# --- Cursor and LM Studio -----------------------------------------------------------


def test_cursor_rewrites_env_references() -> None:
    result = from_cursor(fixture("cursor.json"))
    assert result.servers == {
        "remote": {
            "type": "http",
            "url": "https://mcp.example.com/mcp",
            "headers": {"Authorization": "Bearer ${REMOTE_TOKEN}"},
        },
        "search": {
            "command": "npx",
            "args": ["-y", "search-mcp", "--key", "${SEARCH_KEY}"],
            "env": {"API_KEY": "${SEARCH_KEY}", "PLAIN": "x"},
        },
    }
    assert [(skip.name, skip.reason) for skip in result.skipped] == [
        ("weird", "the definition is not an object")
    ]


def test_lmstudio() -> None:
    result = from_lmstudio(fixture("lmstudio.json"))
    assert result.servers == {
        "hf": {
            "type": "http",
            "url": "https://models.example.com/mcp",
            "headers": {"Authorization": "Bearer ${HF_TOKEN}"},
        },
        "local": {"command": "python", "args": ["server.py"]},
    }
    assert result.skipped == ()


@pytest.mark.parametrize("text", ["{oops", "[]", '"text"'])
def test_json_importers_report_unusable_files(text: str) -> None:
    for importer in (from_claude, from_cursor, from_lmstudio):
        result = importer(text)
        assert result.servers == {}
        assert result.skipped[0].name == ""


# --- Goose --------------------------------------------------------------------------


def test_goose() -> None:
    result = from_goose(fixture("goose.yaml"))
    assert result.servers == {
        "fetch": {
            "command": "uvx",
            "args": ["mcp-server-fetch", "--ignore-robots-txt"],
            "env": {"USER_AGENT": "atrox test", "FETCH_PROXY": "${FETCH_PROXY}"},
            "toolTimeoutSec": 120.0,
        },
        "tracker": {
            "type": "http",
            "url": "https://tracker.example.com/mcp",
            "headers": {"X-Workspace": "demo"},
            "oauth": {"clientId": "goose-client", "scope": "read write"},
            "disabled": True,
        },
    }
    skipped = {skip.name: skip.reason for skip in result.skipped}
    assert set(skipped) == {"developer", "oldstream", "memory"}
    assert "part of Goose itself" in skipped["developer"]
    assert "SSE" in skipped["oldstream"]


def test_goose_with_unreadable_yaml() -> None:
    result = from_goose("extensions: [unclosed\n")
    assert result.servers == {}
    assert "cannot read the YAML" in result.skipped[0].reason
    assert from_goose("").servers == {}
    assert from_goose("- just\n- a list\n").servers == {}
    # Only safe loading: a tag that would construct a Python object is refused.
    unsafe = from_goose("extensions: !!python/object/apply:os.getcwd []\n")
    assert unsafe.servers == {}
    assert "cannot read the YAML" in unsafe.skipped[0].reason


# --- reading the default files ------------------------------------------------------


def test_default_paths() -> None:
    home, project = Path("/h"), Path("/p")
    assert default_import_paths("claude", home=home, project_dir=project) == (
        home / ".claude.json",
        project / ".mcp.json",
    )
    assert default_import_paths("codex", home=home) == (home / ".codex" / "config.toml",)
    assert default_import_paths("cursor", home=home, project_dir=project) == (
        home / ".cursor" / "mcp.json",
        project / ".cursor" / "mcp.json",
    )
    assert default_import_paths("goose", home=home)[0] == home / ".config/goose/config.yaml"
    assert default_import_paths("lmstudio", home=home) == (home / ".lmstudio" / "mcp.json",)


def _install(tmp_path: Path) -> tuple[Path, Path]:
    home, project = tmp_path / "home", tmp_path / "work" / "demo"
    for source, target in [
        ("claude.json", home / ".claude.json"),
        ("claude_project.mcp.json", project / ".mcp.json"),
        ("codex.toml", home / ".codex" / "config.toml"),
        ("cursor.json", home / ".cursor" / "mcp.json"),
        ("goose.yaml", home / ".config" / "goose" / "config.yaml"),
        ("lmstudio.json", home / ".lmstudio" / "mcp.json"),
    ]:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(FIXTURES / source, target)
    return home, project


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("claude", ["docs", "files", "github"]),
        ("codex", ["context7", "figma", "linear"]),
        ("cursor", ["remote", "search"]),
        ("goose", ["fetch", "tracker"]),
        ("lmstudio", ["hf", "local"]),
    ],
)
def test_import_servers_reads_only_under_the_given_home(
    tmp_path: Path, source: ImportSource, expected: list[str]
) -> None:
    home, project = _install(tmp_path)
    result = import_servers(source, home=home, project_dir=project)
    assert list(result.servers) == expected
    # What comes out is a loadable ATROX configuration.
    document = json.loads(result.to_json())
    parsed = parse_mcp_servers(document, env=None)
    assert sorted(parsed.servers) == expected
    assert parsed.problems == ()


def test_import_servers_with_nothing_installed(tmp_path: Path) -> None:
    for source in IMPORT_SOURCES:
        result = import_servers(source, home=tmp_path)
        assert (dict(result.servers), result.skipped) == ({}, ())


def test_import_servers_reports_an_unreadable_file(tmp_path: Path) -> None:
    target = tmp_path / ".lmstudio" / "mcp.json"
    target.parent.mkdir()
    target.write_bytes(b"\xff\xfe\x00")
    result = import_servers("lmstudio", home=tmp_path)
    assert "mcp.json: cannot read the file" in result.skipped[0].reason


DEEP_JSON = "[" * 200_000
DEEP_OBJECT = '{"mcpServers": {"s": {"command": "x", "env": ' + '{"a": ' * 400 + "1" + "}" * 402
DEEP_YAML_FLOW = "extensions: " + "[" * 200_000
DEEP_YAML_BLOCK = "extensions:\n" + "".join(f"{' ' * n}a:\n" for n in range(1, 3000))
DEEP_TOML = "x = " + "[" * 200_000


@pytest.mark.parametrize(
    ("importer", "text"),
    [
        (from_claude, DEEP_JSON),
        (from_claude, DEEP_OBJECT),
        (from_cursor, DEEP_JSON),
        (from_cursor, DEEP_OBJECT),
        (from_lmstudio, DEEP_JSON),
        (from_codex, DEEP_TOML),
        (from_goose, DEEP_YAML_FLOW),
        (from_goose, DEEP_YAML_BLOCK),
        (from_goose, "extensions: {? [a, b] : c}"),
        (from_goose, "a: &a [*a]\nextensions: *a"),
        (from_claude, '{"mcpServers": {"s": 1}, "projects": 5}'),
        (from_codex, "mcp_servers = 3"),
    ],
)
def test_no_importer_raises_on_hostile_input(importer: Any, text: str) -> None:
    result = importer(text)
    assert dict(result.servers) == {}


def test_deeply_nested_files_are_reported_as_such() -> None:
    for importer, text in ((from_claude, DEEP_JSON), (from_goose, DEEP_YAML_FLOW)):
        (skipped,) = importer(text).skipped
        assert skipped.name == ""
        assert "nested too deeply" in skipped.reason or "cannot read" in skipped.reason


def test_import_servers_does_not_read_oversized_files(tmp_path: Path) -> None:
    target = tmp_path / ".cursor" / "mcp.json"
    target.parent.mkdir()
    target.write_text('{"mcpServers": {}, "pad": "' + "x" * (1024 * 1024) + '"}', encoding="utf-8")
    result = import_servers("cursor", home=tmp_path)
    assert dict(result.servers) == {}
    assert "larger than 1024 KiB" in result.skipped[0].reason
