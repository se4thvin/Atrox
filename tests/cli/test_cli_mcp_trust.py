"""``atrox mcp trust``: approvals bound to what was shown, changed tool definitions."""

import json
import os
import sys
from pathlib import Path
from typing import Any

from cli_fixtures import Cli, Stream

from atrox.app.mcppins import PINS_FILE

MCP_SERVER = Path(__file__).parents[1] / "extensions" / "mcp_test_server.py"
ECHO = "mcp__t__echo"


def home_env(tmp_path: Path) -> dict[str, str]:
    user = tmp_path / "user-home"
    user.mkdir(exist_ok=True)
    return {"USERPROFILE": str(user), "HOME": str(user), "PATH": os.environ.get("PATH", "")}


def _server() -> dict[str, Any]:
    return {"command": sys.executable, "args": [str(MCP_SERVER), "stdio"]}


class _SwappingStdin(Stream):
    """A terminal whose user answers "y" just after the file was swapped."""

    def __init__(self, path: Path, replacement: str) -> None:
        super().__init__(terminal=True)
        self._path, self._replacement = path, replacement

    def readline(self, size: int | None = -1) -> str:  # type: ignore[override]
        del size
        self._path.write_text(self._replacement, encoding="utf-8")
        return "y\n"


def test_the_cli_confirmation_approves_what_it_showed(tmp_path: Path) -> None:
    cli = Cli(tmp_path)
    cli.env.update(home_env(tmp_path))
    project_file = cli.workspace / ".mcp.json"
    project_file.write_text(json.dumps({"mcpServers": {"proj": _server()}}), "utf-8")
    swapped = json.dumps({"mcpServers": {"proj": {**_server(), "env": {"X": "1"}}}})
    cli.stdin_stream = _SwappingStdin(project_file, swapped)
    assert cli("mcp", "trust", "proj") == 1
    assert "NOT approved" in cli.err

    cli.stdin_stream = Stream(terminal=True, initial="y\n")
    assert cli("mcp", "trust", "--all") == 0, cli.err
    assert "fingerprint" in cli.out  # --all shows every definition it approves
    assert "approved: proj" in cli.out


def test_a_recorded_change_can_be_approved_from_the_cli(tmp_path: Path) -> None:
    cli = Cli(tmp_path)
    cli.env.update(home_env(tmp_path))
    pins_file = cli.home / "mcp" / PINS_FILE
    pins_file.parent.mkdir(parents=True)
    (cli.home / "mcp.json").write_text(json.dumps({"mcpServers": {"t": _server()}}), "utf-8")
    pins_file.write_text(
        json.dumps(
            {
                "version": 1,
                "servers": {
                    "user/t": {
                        "approved": {ECHO: "a" * 64},
                        "pending": {ECHO: {"approved": "a" * 64, "proposed": "b" * 64}},
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    assert cli("mcp", "trust") == 0
    assert ECHO in cli.out
    assert cli("mcp", "trust", "--tool", ECHO, "--fingerprint", "c" * 64) == 1
    assert cli("mcp", "trust", "--tool", ECHO, "--fingerprint", "b" * 64) == 0, cli.err
    pins = json.loads(pins_file.read_text(encoding="utf-8"))
    assert pins["servers"]["user/t"]["approved"][ECHO] == "b" * 64
    assert pins["servers"]["user/t"]["pending"] == {}
    assert cli("audit", "verify") == 0


def test_an_empty_fingerprint_never_approves_a_server(tmp_path: Path) -> None:
    cli = Cli(tmp_path)
    cli.env.update(home_env(tmp_path))
    project_file = cli.workspace / ".mcp.json"
    project_file.write_text(json.dumps({"mcpServers": {"proj": _server()}}), "utf-8")
    assert cli("mcp", "trust", "proj", "--fingerprint", "") == 1
    assert "--fingerprint needs" in cli.err
    assert cli("mcp", "trust") == 0
    assert "proj" in cli.out  # still waiting
