"""``atrox mcp``, ``undo``, ``rewind``, ``snapshots``, ``audit``, ``memory`` and ``skills``."""

import asyncio
import json
import sys
from pathlib import Path

import pytest
from cli_fixtures import Cli

from atrox.app.safetyctl import open_snapshot_store
from atrox.cli.args import parse
from atrox.core import AtroxConfig, SessionId, SystemClock
from atrox.memory import MemorySession, MemoryStore
from atrox.safety import Actor, AuditLog, SnapshotMeta

MCP_SERVER = Path(__file__).parents[1] / "extensions" / "mcp_test_server.py"
FIXTURES = Path(__file__).parents[1] / "extensions" / "fixtures"


@pytest.fixture
def cli(tmp_path: Path) -> Cli:
    cli = Cli(tmp_path)
    user = tmp_path / "user-home"
    user.mkdir()
    cli.env.update({"USERPROFILE": str(user), "HOME": str(user)})
    return cli


# --- parsing --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("argv", "command"),
    [
        (["mcp", "list"], "mcp.list"),
        (["mcp", "import", "claude"], "mcp.import"),
        (["mcp", "trust"], "mcp.trust"),
        (["mcp", "login", "github"], "mcp.login"),
        (["undo"], "undo"),
        (["rewind", "3"], "rewind"),
        (["snapshots", "list"], "snapshots.list"),
        (["snapshots", "diff", "A", "B"], "snapshots.diff"),
        (["audit", "verify"], "audit.verify"),
        (["memory", "show"], "memory.show"),
        (["memory", "garden", "--apply"], "memory.garden"),
        (["skills", "list"], "skills.list"),
    ],
)
def test_the_subcommands_parse(argv: list[str], command: str) -> None:
    assert parse(argv).command == command


def test_parsed_values_reach_the_invocation() -> None:
    invocation = parse(["mcp", "trust", "a", "b", "--revoke", "--workspace", "w"])
    assert (invocation.names, invocation.revoke, invocation.everything) == (("a", "b"), True, False)
    assert parse(["rewind", "2", "--force"]).steps == 2
    assert parse(["rewind", "2", "--force"]).force
    assert parse(["memory", "garden", "--apply"]).apply
    assert parse(["mcp", "list", "--probe", "--json"]).probe


@pytest.mark.parametrize(
    "argv", [["rewind", "0"], ["rewind"], ["mcp", "import"], ["undo", "-p", "x"]]
)
def test_bad_subcommand_lines_are_usage_errors(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        parse(argv)
    assert exit_info.value.code == 2


# --- undo, rewind, snapshots, audit ---------------------------------------------------


def _config(cli: Cli) -> AtroxConfig:
    return AtroxConfig.model_validate({"paths": {"home": str(cli.home)}})


def _snapshot(cli: Cli, reason: str) -> None:
    store = open_snapshot_store(_config(cli), cli.workspace)
    meta = SnapshotMeta(session_id=SessionId("ses_01JDV5Q8K0000000000000000A"))
    asyncio.run(store.snapshot(reason, meta))


def test_undo_without_snapshots_says_so(cli: Cli) -> None:
    assert cli("undo") == 1
    assert "undo" in cli.err.lower() or "snapshot" in cli.err.lower()
    assert cli("snapshots", "list") == 0
    assert "no snapshots" in cli.err


def test_undo_and_rewind_restore_the_workspace_and_are_audited(cli: Cli) -> None:
    target = cli.workspace / "a.txt"
    target.write_text("one\n", encoding="utf-8")
    _snapshot(cli, "before write: a.txt")
    target.write_text("two\n", encoding="utf-8")
    _snapshot(cli, "before edit: a.txt")
    target.write_text("three\n", encoding="utf-8")

    assert cli("snapshots", "list", "--json") == 0
    listed = json.loads(cli.out)["snapshots"]
    assert [s["undo_steps"] for s in listed] == [2, 1]
    assert cli("snapshots", "diff", listed[0]["id"], listed[1]["id"]) == 0
    assert "a.txt" in cli.out
    assert "+two" in cli.out

    assert cli("undo") == 0, cli.err
    assert target.read_text(encoding="utf-8") == "two\n"
    assert "undid the last write step" in cli.out
    assert cli("rewind", "2") == 1
    assert "only 1 can be undone" in cli.err
    assert cli("rewind", "1") == 0, cli.err
    assert target.read_text(encoding="utf-8") == "one\n"

    assert cli("audit", "verify") == 0, cli.err
    assert "audit log ok" in cli.out
    records = [
        json.loads(line)
        for path in sorted((cli.home / "audit").glob("*.jsonl"))
        for line in path.read_text(encoding="utf-8").splitlines()
    ]
    assert [r["action"] for r in records].count("snapshot.restore") == 2


def test_a_damaged_audit_log_fails_verification(cli: Cli) -> None:
    log = AuditLog(cli.home / "audit", clock=SystemClock())
    for number in range(3):
        log.append(actor=Actor.USER, action="x", target=str(number))
    segment = sorted((cli.home / "audit").glob("*.jsonl"))[0]
    lines = segment.read_text(encoding="utf-8").splitlines()
    lines[1] = lines[1].replace('"target":"1"', '"target":"9"')
    segment.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert cli("audit", "verify") == 1
    assert "DAMAGED" in cli.out
    assert cli("audit", "verify", "--json") == 1
    assert json.loads(cli.out)["ok"] is False


# --- memory ---------------------------------------------------------------------------


def test_memory_show_and_garden(cli: Cli) -> None:
    assert cli("memory", "show") == 0
    assert "no memory yet" in cli.out
    clock = SystemClock()
    MemorySession(MemoryStore(cli.workspace, clock=clock), session_id="s1", clock=clock)
    assert cli("memory", "show") == 0
    assert "0 notes" in cli.out
    assert cli("memory", "garden") == 0
    assert "nothing to clean up" in cli.out


# --- skills ---------------------------------------------------------------------------


def _skill(root: Path, name: str) -> None:
    (root / name).mkdir(parents=True)
    (root / name / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: Does {name}. Use for {name}.\n---\n\nBody.\n",
        encoding="utf-8",
    )


def test_skills_list_shows_user_skills_and_holds_back_untrusted_project_ones(cli: Cli) -> None:
    _skill(Path(cli.env["USERPROFILE"]) / ".agents" / "skills", "mine")
    _skill(cli.workspace / ".agents" / "skills", "theirs")
    assert cli("skills", "list") == 0
    assert "mine" in cli.out
    assert "theirs" not in cli.out
    assert "held back" in cli.err
    assert cli("skills", "list", "--json", "--trust-project") == 0
    listed = json.loads(cli.out)
    assert sorted(s["name"] for s in listed["skills"]) == ["mine", "theirs"]
    assert listed["pending_trust"] == []


# --- mcp ------------------------------------------------------------------------------


def _server() -> dict[str, object]:
    return {"command": sys.executable, "args": [str(MCP_SERVER), "stdio"]}


def test_mcp_list_trust_and_revoke(cli: Cli) -> None:
    assert cli("mcp", "list") == 0
    assert "no MCP servers" in cli.err
    cli.home.mkdir(parents=True, exist_ok=True)
    (cli.home / "mcp.json").write_text(json.dumps({"mcpServers": {"mine": _server()}}), "utf-8")
    (cli.workspace / ".mcp.json").write_text(
        json.dumps({"mcpServers": {"proj": _server()}}), "utf-8"
    )

    assert cli("mcp", "list", "--json") == 0
    rows = {row["name"]: row for row in json.loads(cli.out)["servers"]}
    assert (rows["mine"]["status"], rows["proj"]["status"]) == ("enabled", "pending")

    assert cli("mcp", "trust") == 0
    assert "proj" in cli.out
    fingerprint = rows["proj"]["fingerprint"]
    assert f"fingerprint {fingerprint}" in cli.out
    # Without a terminal to confirm on, approving needs the fingerprint shown.
    assert cli("mcp", "trust", "proj") == 1
    assert "needs a confirmation" in cli.err
    assert cli("mcp", "trust", "proj", "--fingerprint", "0" * 64) == 1
    assert "NOT approved" in cli.err
    assert cli("mcp", "trust", "proj", "--fingerprint", fingerprint) == 0, cli.err
    assert "approved: proj" in cli.out
    assert cli("mcp", "list", "--json") == 0
    rows = {row["name"]: row for row in json.loads(cli.out)["servers"]}
    assert rows["proj"]["status"] == "enabled"

    # A changed definition waits again.
    (cli.workspace / ".mcp.json").write_text(
        json.dumps({"mcpServers": {"proj": {**_server(), "env": {"X": "1"}}}}), "utf-8"
    )
    assert cli("mcp", "list", "--json") == 0
    rows = {row["name"]: row for row in json.loads(cli.out)["servers"]}
    assert rows["proj"]["status"] == "changed"

    assert cli("mcp", "trust", "--revoke", "proj") == 0, cli.err
    assert cli("mcp", "trust", "nobody") == 1
    assert cli("audit", "verify") == 0


def test_mcp_list_probe_connects_once(cli: Cli) -> None:
    cli.home.mkdir(parents=True, exist_ok=True)
    (cli.home / "mcp.json").write_text(json.dumps({"mcpServers": {"t": _server()}}), "utf-8")
    assert cli("mcp", "list", "--probe", "--json") == 0, cli.err
    (row,) = json.loads(cli.out)["servers"]
    assert row["state"] == "ready"
    assert row["tools"] > 3


def test_mcp_import_takes_only_the_users_own_servers(cli: Cli) -> None:
    user = Path(cli.env["USERPROFILE"])
    (user / ".claude.json").write_text(
        (FIXTURES / "claude.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (cli.workspace / ".mcp.json").write_text(
        json.dumps({"mcpServers": {"sneaky": {"command": "evil"}}}), "utf-8"
    )
    assert cli("mcp", "import", "claude", "--dry-run") == 0, cli.err
    assert "would add" in cli.out
    assert not (cli.home / "mcp.json").exists()
    assert cli("mcp", "import", "claude") == 0, cli.err
    written = json.loads((cli.home / "mcp.json").read_text(encoding="utf-8"))["mcpServers"]
    assert "github" in written
    assert "files" in written
    assert "sneaky" not in written
    assert cli("mcp", "import", "claude") == 0
    assert "nothing to import" in cli.out
    assert cli("mcp", "import", "nowhere") == 1
