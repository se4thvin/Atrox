"""The subcommands: ``sessions``, ``config show``, ``sandbox`` and ``doctor``."""

import json
import tomllib
from pathlib import Path

from cli_fixtures import Cli, Stream, call

from atrox.app import Wiring
from atrox.app.testing import FakeDocker, fake_wiring, fixed_prober
from atrox.cli.args import parse
from atrox.cli.commands import format_config
from atrox.cli.console import Console
from atrox.cli.main import run
from atrox.core import AtroxConfig, load_config
from atrox.providers.fake import response
from atrox.providers.health import ModelInfo
from atrox.sandbox import ProcessResult
from atrox.sandbox.fake import ProcessCall, ScriptedProcessRunner

MODEL = ModelInfo(id="qwen3.8-27b", kind="llm", loaded=True, context_length=65_536)


def run_task(cli: Cli, task: str = "first question", answer: str = "An answer.") -> str:
    """Run one headless turn and return the id of its session."""
    before = set(_ids(cli))
    cli.wiring = fake_wiring(response(answer)).wiring
    assert cli("-p", task) == 0
    (new,) = set(_ids(cli)) - before
    return new


def _ids(cli: Cli) -> list[str]:
    sessions = cli.home / "sessions"
    return sorted(p.stem for p in sessions.glob("*.jsonl")) if sessions.is_dir() else []


# --- sessions -------------------------------------------------------------------------


def test_sessions_list(tmp_path: Path) -> None:
    cli = Cli(tmp_path)
    assert cli("sessions", "list") == 0
    assert cli.out == ""
    assert "no sessions for" in cli.err
    assert cli("sessions", "list", "--json") == 0
    assert json.loads(cli.out) == []

    first = run_task(cli)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    cli.wiring = fake_wiring(response("Other.")).wiring
    assert cli("-p", "other project", "--workspace", str(elsewhere)) == 0
    (other,) = set(_ids(cli)) - {first}

    assert cli("sessions", "list") == 0
    rows = cli.out.splitlines()
    assert rows[0].split() == ["SESSION", "LAST", "USED", "(UTC)", "MODEL", "SIZE"]
    assert [row.split()[0] for row in rows[1:]] == [first]
    assert "qwen3-test" in rows[1]

    assert cli("sessions", "list", "--all") == 0
    assert rows[0] != cli.out.splitlines()[0]
    assert "WORKSPACE" in cli.out.splitlines()[0]
    assert {row.split()[0] for row in cli.out.splitlines()[1:]} == {first, other}

    assert cli("sessions", "list", "--workspace", str(elsewhere), "--json") == 0
    (listed,) = json.loads(cli.out)
    assert listed["session_id"] == other
    assert listed["workspace"] == str(elsewhere.resolve())
    assert listed["parent_session_id"] is None


def test_sessions_show(tmp_path: Path) -> None:
    cli = Cli(tmp_path)
    cli.wiring = fake_wiring(
        response("Looking.", tool_calls=[call("bash", command="ls")]),
        response("Two files.\nNothing else."),
    ).wiring
    assert cli("-p", "what is here?") == 0
    (session_id,) = _ids(cli)

    assert cli("sessions", "show", session_id[-8:]) == 0
    shown = cli.out.splitlines()
    assert shown[0] == f"session   {session_id}"
    assert f"workspace {cli.workspace.resolve()}" in shown
    assert "tools     bash, read, edit, write, grep, glob, todo, explore" in shown
    assert "turns     1" in shown
    assert any(line.startswith("  1. completed: 2 steps, ") for line in shown)
    assert "messages  4" in shown
    assert shown[-4:] == [
        "    0 user      what is here?",
        "    1 assistant Looking. [calls: bash]",
        "    2 tool      [no output]",
        "    3 assistant Two files. ...",
    ]

    assert cli("sessions", "show", session_id, "--json") == 0
    data = json.loads(cli.out)
    assert data["session_id"] == session_id
    assert [turn["reason"] for turn in data["turns"]] == ["completed"]
    assert [m["role"] for m in data["messages"]] == ["user", "assistant", "tool", "assistant"]

    assert cli("sessions", "show", "missing") == 2
    assert "no session matches 'missing'" in cli.err


def test_sessions_show_points_at_an_interrupted_turn(tmp_path: Path) -> None:
    cli = Cli(tmp_path)
    cli.wiring = fake_wiring(
        response(tool_calls=[call("bash", command="true")]), response("unreachable")
    ).wiring
    assert cli("-p", "loop", "--max-steps", "1") == 3
    (session_id,) = _ids(cli)
    assert cli("sessions", "show", session_id) == 0
    assert f"atrox --resume {session_id}" in cli.err


def test_sessions_fork(tmp_path: Path) -> None:
    cli = Cli(tmp_path)
    source = run_task(cli)

    assert cli("sessions", "fork", source, "--at", "1") == 0
    fork = cli.out.strip()
    assert fork.startswith("ses_")
    assert fork != source
    assert f"forked {source} with 1 messages" in cli.err
    assert cli("sessions", "list") == 0
    assert f"{fork} (fork)" in cli.out

    # The fork continues from the copied message; the original is untouched.
    continued = fake_wiring(response("A different answer."))
    cli.wiring = continued.wiring
    assert cli("--resume", fork, "-p", "another question") == 0
    started = cli.events()[0]
    assert (started["parent_session_id"], started["parent_relation"]) == (source, "fork")
    assert started["resumed"] is False
    assert [m.role for m in continued.provider.calls[0].messages] == ["system", "user", "user"]
    assert cli("sessions", "show", source, "--json") == 0
    assert len(json.loads(cli.out)["messages"]) == 2

    assert cli("sessions", "fork", source, "--at", "99") == 2
    assert "cannot fork" in cli.err
    assert cli("sessions", "fork", "missing") == 2


# --- config ---------------------------------------------------------------------------


def test_config_show_prints_valid_toml_of_the_effective_configuration(tmp_path: Path) -> None:
    cli = Cli(tmp_path)
    cli.write_user_config(
        '[provider]\nbase_url = "http://localhost:8080/v1"\n'
        '[tool_search]\nalways_load = ["mcp__github__get_*", "mcp__docs__*"]\n'
    )

    assert cli("config", "show", "--model", "from-flag", "--max-steps", "7") == 0

    shown = tomllib.loads(cli.out)
    assert shown["tool_search"]["always_load"] == ["mcp__github__get_*", "mcp__docs__*"]
    assert shown["provider"]["base_url"] == "http://localhost:8080/v1"
    assert shown["provider"]["model"] == "from-flag"
    assert shown["provider"]["timeouts"]["read_s"] == 300.0
    assert shown["engine"]["max_steps"] == 7
    assert shown["guardrails"] == {"mode": "on"}
    assert shown["paths"]["home"] == str(cli.home)
    # Feeding the output back in as a user file gives the same configuration.
    again = tmp_path / "again.toml"
    again.write_text(cli.out, encoding="utf-8")
    reloaded = load_config(project_dir=tmp_path / "nowhere", user_config=again, env={})
    assert reloaded.config == AtroxConfig.model_validate(shown)
    assert reloaded.config.engine.max_steps == 7
    assert cli.err == ""


def test_config_show_sources_names_where_each_value_comes_from(tmp_path: Path) -> None:
    cli = Cli(tmp_path)
    cli.write_user_config('[provider]\nbase_url = "http://localhost:8080/v1"\n')
    cli.write_project_config(
        '[context]\nwindow_tokens = 32000\n\n[sandbox]\nbackend = "host"\n\n'
        '[guardrails]\nmode = "off"\n'
    )
    user = tmp_path / "user" / "config.toml"
    project = cli.workspace / ".atrox" / "config.toml"

    assert cli("config", "show", "--sources", "--max-steps", "7") == 0

    text = cli.out
    assert tomllib.loads(text)["sandbox"]["backend"] == "docker"
    by_key: dict[str, str] = {}
    for line in text.splitlines():
        if "=" in line and "#" in line and not line.startswith("#"):
            # The first section with a key of that name (`engine.max_steps`
            # before `explore.max_steps`).
            by_key.setdefault(line.split("=")[0].strip(), line.split("#", 1)[1].strip())
    assert by_key["base_url"] == str(user)
    assert by_key["window_tokens"] == str(project)
    assert by_key["max_steps"] == "command line"
    assert by_key["home"] == "env ATROX_PATHS__HOME"
    assert by_key["model"] == "env ATROX_PROVIDER__MODEL"
    assert by_key["backend"] == "default"
    assert by_key["mode"] == "default"
    assert f"# user config:    {user}\n" in text
    assert f"# project config: {project} [untrusted]\n" in text
    ignored = text[text.index("# Ignored settings (not applied):") :].splitlines()
    assert ignored[1].startswith(f"#   guardrails.mode  from {project}: security-sensitive")
    assert ignored[2].startswith(f"#   sandbox.backend  from {project}: ")
    assert ignored[3] == "# Set them in the user config, or trust the project: atrox trust"

    # Trusted or not, a project file sets neither the master switch nor the sandbox.
    assert cli("config", "show", "--sources", "--trust-project") == 0
    assert "[trusted for this run: --trust-project]" in cli.out
    assert "even for a trusted project" in cli.out
    assert tomllib.loads(cli.out)["guardrails"] == {"mode": "on"}
    assert tomllib.loads(cli.out)["sandbox"]["backend"] == "docker"


def test_config_show_warns_about_ignored_settings_and_missing_files(tmp_path: Path) -> None:
    cli = Cli(tmp_path)
    cli.write_project_config('[guardrails]\nmode = "off"\n')
    assert cli("config", "show") == 0
    assert "ignored from the untrusted project config: guardrails.mode" in cli.err
    assert (
        "#" not in cli.out.replace("# api_key_env", "").replace("# model", "").split("[sandbox]")[0]
    )

    assert cli("config", "show", "--sources") == 0
    assert "config.toml (not found)" in cli.out


def test_config_show_json(tmp_path: Path) -> None:
    cli = Cli(tmp_path)
    cli.write_project_config('[guardrails]\nmode = "off"\n')
    assert cli("config", "show", "--json", "--sandbox", "host") == 0
    data = json.loads(cli.out)
    assert data["config"]["sandbox"]["backend"] == "host"
    assert data["config"]["guardrails"]["mode"] == "on"
    assert data["sources"]["sandbox.backend"] == "command line"
    assert data["sources"]["provider.kind"] == "default"
    assert [item["key"] for item in data["ignored"]] == ["guardrails.mode"]
    assert data["project_trusted"] is False
    assert data["project_config"].endswith("config.toml")


def test_format_config_marks_unset_keys(tmp_path: Path) -> None:
    loaded = load_config(project_dir=tmp_path, user_config=tmp_path / "none.toml", env={})
    text = format_config(loaded, sources=False)
    assert "# api_key_env is not set\n" in text
    assert "prompt_caching = true\n" in text
    assert "[provider.timeouts]\nconnect_s = 10.0\n" in text
    assert text.endswith("\n")
    assert not text.endswith("\n\n")


def test_an_invalid_configuration_is_reported(tmp_path: Path) -> None:
    cli = Cli(tmp_path)
    cli.write_user_config("[engine]\nmax_steps = 0\n")
    for argv in (["config", "show"], ["sessions", "list"], ["sandbox", "status"]):
        assert cli(*argv) == 2
        assert "engine.max_steps" in cli.err
        assert cli.out == ""


# --- sandbox --------------------------------------------------------------------------


def test_sandbox_up_status_down(tmp_path: Path) -> None:
    docker = FakeDocker()
    cli = Cli(tmp_path, wiring=Wiring(runner=ScriptedProcessRunner(docker)))

    assert cli("sandbox", "status") == 1
    assert cli.out.strip().endswith(": absent")
    assert cli("sandbox", "shell") == 1
    assert "start it with `atrox sandbox up`" in cli.err

    assert cli("sandbox", "up", "--build") == 0
    name = cli.out.split(":")[0]
    assert name.startswith("atrox-sandbox-")
    assert cli.out.strip() == f"{name}: running (atrox-sandbox:latest)"
    assert "--build" in next(argv for argv in docker.commands if "up" in argv)
    assert docker.container is not None
    assert docker.container["workspace"] == cli.workspace.resolve().as_posix()

    assert cli("sandbox", "status") == 0
    assert cli.out.strip() == (
        f"{name}: running, atrox-sandbox:latest, workspace {cli.workspace.resolve().as_posix()}"
    )
    assert cli("sandbox", "down", "--volumes") == 0
    assert cli.out.strip() == f"{name}: removed"
    assert docker.container is None


def test_sandbox_commands_explain_a_missing_docker_and_the_host_backend(tmp_path: Path) -> None:
    cli = Cli(tmp_path, wiring=Wiring(runner=ScriptedProcessRunner(FakeDocker(installed=False))))
    assert cli("sandbox", "up") == 1
    assert "Docker is not installed or not on PATH" in cli.err
    assert cli("sandbox", "status", "--sandbox", "host") == 2
    assert "there is no container to manage" in cli.err


# --- doctor ---------------------------------------------------------------------------


def test_doctor_ready(tmp_path: Path) -> None:
    wiring = Wiring(runner=ScriptedProcessRunner(FakeDocker()), prober=fixed_prober(MODEL))
    cli = Cli(tmp_path, wiring=wiring)
    cli.env.pop("ATROX_PROVIDER__MODEL", None)

    assert cli("doctor", "--model", "qwen3.8-27b") == 0

    report = cli.out.splitlines()
    assert report[0].startswith("[ ok ] config")
    assert any(line.startswith("[ ok ] docker") and "29.9.3" in line for line in report)
    assert any("qwen3.8-27b (profile qwen3, loaded, context 65536)" in line for line in report)
    assert report[-1] == "Ready."
    assert not any(line.strip().startswith("fix:") for line in report)


def test_doctor_lists_problems_with_fixes_and_exits_one(tmp_path: Path) -> None:
    wiring = Wiring(
        runner=ScriptedProcessRunner(FakeDocker(daemon=False)),
        prober=fixed_prober(reachable=False, detail="ConnectError: refused"),
    )
    cli = Cli(tmp_path, wiring=wiring)

    assert cli("doctor") == 1

    report = cli.out
    assert "[FAIL] docker" in report
    assert "[FAIL] model server" in report
    assert "fix: LM Studio server not running on :1234 - start it with `lms server start`" in report
    assert report.splitlines()[-1] == "2 problems to fix before atrox can run."


def test_doctor_still_runs_with_a_broken_configuration(tmp_path: Path) -> None:
    wiring = Wiring(runner=ScriptedProcessRunner(FakeDocker()), prober=fixed_prober(MODEL))
    cli = Cli(tmp_path, wiring=wiring)
    cli.write_user_config("[engine]\nmax_steps = 0\n")

    assert cli("doctor") == 1

    assert "[FAIL] config" in cli.out
    assert "engine.max_steps" in cli.out
    assert "[ ok ] docker" in cli.out
    assert cli.out.splitlines()[-1] == "1 problem to fix before atrox can run."


def test_doctor_warnings_do_not_fail(tmp_path: Path) -> None:
    wiring = Wiring(
        runner=ScriptedProcessRunner(FakeDocker(image=False)), prober=fixed_prober(MODEL)
    )
    cli = Cli(tmp_path, wiring=wiring, terminal=True)
    cli.env.pop("ATROX_PROVIDER__MODEL", None)
    cli.env["ATROX_PROVIDER__MODEL"] = "qwen3.8-27b"

    assert cli("doctor") == 0

    assert "\x1b[33m[warn]\x1b[0m sandbox image" in cli.out
    assert "fix: `atrox sandbox up` builds it" in cli.out
    assert cli.out.splitlines()[-1] == "Ready, with 1 warning."


# --- the entry point ------------------------------------------------------------------


def test_keyboard_interrupt_outside_a_run_exits_130(tmp_path: Path) -> None:
    def interrupting(process: ProcessCall) -> ProcessResult:
        raise KeyboardInterrupt

    out, err = Stream(), Stream()
    cli = Cli(tmp_path, wiring=Wiring(runner=ScriptedProcessRunner(interrupting)))
    code = run(parse(["sandbox", "status"]), cli.runtime(), Console(out, err))
    assert code == 130
    assert err.getvalue() == "atrox: interrupted\n"
