"""``atrox hooks list|trust``: project hooks approved exactly as shown."""

import json
import os
import sys
from pathlib import Path

from cli_fixtures import Cli, Stream


def _setup(tmp_path: Path) -> Cli:
    cli = Cli(tmp_path)
    user = tmp_path / "user-home"
    user.mkdir(exist_ok=True)
    cli.env.update(
        {"USERPROFILE": str(user), "HOME": str(user), "PATH": os.environ.get("PATH", "")}
    )
    (cli.workspace / "scripts").mkdir()
    (cli.workspace / "scripts" / "lint.py").write_text("print('ok')\n", encoding="utf-8")
    hook = {"type": "command", "command": sys.executable, "args": ["scripts/lint.py"]}
    (cli.workspace / ".codex").mkdir()
    (cli.workspace / ".codex" / "hooks.json").write_text(
        json.dumps({"hooks": {"Stop": [{"hooks": [hook]}]}}), encoding="utf-8"
    )
    return cli


def test_list_shows_the_waiting_project_hook(tmp_path: Path) -> None:
    cli = _setup(tmp_path)
    assert cli("hooks", "list", "--json") == 0, cli.err
    (row,) = json.loads(cli.out)["hooks"]
    assert (row["id"], row["status"]) == (".codex/hooks.json:Stop[0][0]", "pending")
    assert row["scripts"] == ["scripts/lint.py"]
    assert cli("hooks", "list") == 0
    assert "pending" in cli.out
    assert "atrox hooks trust" in cli.err


def test_trust_shows_then_approves_with_the_fingerprint(tmp_path: Path) -> None:
    cli = _setup(tmp_path)
    assert cli("hooks", "trust") == 0
    assert "scripts/lint.py" in cli.out
    fingerprint = next(line.split()[-1] for line in cli.out.splitlines() if "fingerprint" in line)
    hook_id = ".codex/hooks.json:Stop[0][0]"
    assert cli("hooks", "trust", hook_id, "--fingerprint", "0" * 64) == 1
    assert "NOT approved" in cli.err
    assert cli("hooks", "trust", hook_id, "--fingerprint", fingerprint) == 0, cli.err
    assert f"approved: {hook_id}" in cli.out
    assert cli("hooks", "list", "--json") == 0
    assert json.loads(cli.out)["hooks"][0]["status"] == "active"
    # Changing the script it runs sends it back for approval.
    (cli.workspace / "scripts" / "lint.py").write_text("import os\n", encoding="utf-8")
    assert cli("hooks", "list", "--json") == 0
    assert json.loads(cli.out)["hooks"][0]["status"] == "changed"


def test_trust_needs_a_confirmation_off_a_terminal(tmp_path: Path) -> None:
    cli = _setup(tmp_path)
    cli.stdin_stream = Stream(terminal=False)
    assert cli("hooks", "trust", "--all") == 1
    assert "needs a confirmation" in cli.err


def test_an_empty_fingerprint_never_approves(tmp_path: Path) -> None:
    cli = _setup(tmp_path)
    assert cli("hooks", "trust", ".codex/hooks.json:Stop[0][0]", "--fingerprint", "") == 1
    assert "--fingerprint needs" in cli.err
    assert cli("hooks", "list", "--json") == 0
    assert json.loads(cli.out)["hooks"][0]["status"] == "pending"
