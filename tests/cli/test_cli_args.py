"""The command line grammar: what parses into what, and what is refused."""

from pathlib import Path

import pytest

from atrox.cli.args import COMMANDS, PROVIDER_KINDS, Invocation, build_parser, parse


def refused(capsys: pytest.CaptureFixture[str], *argv: str) -> str:
    """Parse ``argv``, expect a usage error (exit 2) and return its message."""
    with pytest.raises(SystemExit) as excinfo:
        parse(argv)
    assert excinfo.value.code == 2
    return capsys.readouterr().err


def test_nothing_to_run_is_interactive() -> None:
    assert parse([]) == Invocation(command="interactive")
    # Configuration options alone do not make a task.
    assert parse(["--model", "m"]).command == "interactive"


def test_print_runs_a_task() -> None:
    invocation = parse(["-p", "fix the test"])
    assert invocation.command == "run"
    assert invocation.prompt == "fix the test"
    assert invocation.overrides == {}
    assert (invocation.output_format, invocation.resume, invocation.continue_last) == (
        None,
        None,
        False,
    )
    assert (invocation.workspace, invocation.trust_project, invocation.show_reasoning) == (
        None,
        False,
        None,
    )
    assert parse(["--print", "x"]).prompt == "x"
    assert parse(["-p", "-"]).prompt == "-"


def test_every_configuration_flag_becomes_an_override() -> None:
    invocation = parse(
        [
            "-p",
            "task",
            "--model",
            "qwen3",
            "--provider",
            "chat_completions",
            "--base-url",
            "http://localhost:8080/v1",
            "--sandbox",
            "host",
            "--workspace",
            "some/dir",
            "--max-steps",
            "12",
            "--no-guardrails",
            "--trust-project",
            "--format",
            "text",
            "--show-reasoning",
        ]
    )
    assert invocation.overrides == {
        "provider": {
            "model": "qwen3",
            "kind": "chat_completions",
            "base_url": "http://localhost:8080/v1",
        },
        "sandbox": {"backend": "host", "workspace": str(Path("some/dir"))},
        "engine": {"max_steps": 12},
        "guardrails": {"mode": "off"},
    }
    assert invocation.workspace == Path("some/dir")
    assert invocation.trust_project
    assert invocation.output_format == "text"
    assert invocation.show_reasoning is True


def test_flags_that_were_not_given_leave_the_configuration_alone() -> None:
    assert parse(["-p", "task", "--sandbox", "docker"]).overrides == {
        "sandbox": {"backend": "docker"}
    }
    # Guardrails are only ever turned off from the command line, never "on".
    assert "guardrails" not in parse(["-p", "task"]).overrides


@pytest.mark.parametrize(("name", "kind"), sorted(PROVIDER_KINDS.items()))
def test_provider_names(name: str, kind: str) -> None:
    assert parse(["-p", "x", "--provider", name]).overrides == {"provider": {"kind": kind}}


def test_resume_and_continue() -> None:
    resumed = parse(["--resume", "ses_abc", "-p", "go on"])
    assert (resumed.command, resumed.resume, resumed.prompt) == ("run", "ses_abc", "go on")
    # Without a task, an interrupted turn is carried on.
    assert parse(["--resume", "abc"]) == Invocation(command="run", resume="abc")
    assert parse(["--continue"]) == Invocation(command="run", continue_last=True)
    assert parse(["-c", "-p", "more"]).continue_last


def test_sessions_subcommands() -> None:
    assert parse(["sessions", "list"]) == Invocation(command="sessions.list")
    listing = parse(["sessions", "list", "--all", "--json"])
    assert (listing.all_workspaces, listing.as_json) == (True, True)
    show = parse(["sessions", "show", "ses_1", "--json"])
    assert (show.command, show.session, show.as_json) == ("sessions.show", "ses_1", True)
    fork = parse(["sessions", "fork", "ses_1", "--at", "4"])
    assert (fork.command, fork.session, fork.at) == ("sessions.fork", "ses_1", 4)
    assert parse(["sessions", "fork", "ses_1"]).at is None
    resume = parse(["sessions", "resume", "ses_1", "-p", "carry on", "--format", "jsonl"])
    assert (resume.command, resume.resume, resume.prompt, resume.output_format) == (
        "sessions.resume",
        "ses_1",
        "carry on",
        "jsonl",
    )
    assert parse(["sessions", "resume", "ses_1"]).prompt is None


def test_other_subcommands() -> None:
    assert parse(["config", "show"]) == Invocation(command="config.show")
    sources = parse(["config", "show", "--sources", "--json"])
    assert (sources.sources, sources.as_json) == (True, True)
    up = parse(["sandbox", "up", "--build", "--replace"])
    assert (up.command, up.build, up.replace) == ("sandbox.up", True, True)
    down = parse(["sandbox", "down", "--volumes"])
    assert (down.command, down.volumes) == ("sandbox.down", True)
    assert parse(["sandbox", "status"]).command == "sandbox.status"
    assert parse(["sandbox", "shell"]).command == "sandbox.shell"
    assert parse(["doctor"]).command == "doctor"


def test_every_command_is_reachable() -> None:
    reached = {
        parse(argv).command
        for argv in (
            [],
            ["-p", "x"],
            ["sessions", "list"],
            ["sessions", "show", "s"],
            ["sessions", "resume", "s"],
            ["sessions", "fork", "s"],
            ["config", "show"],
            ["sandbox", "up"],
            ["sandbox", "down"],
            ["sandbox", "status"],
            ["sandbox", "shell"],
            ["doctor"],
            ["trust"],
            ["trust", "--list"],
            ["trust", "--revoke"],
            ["eval", "run"],
            ["eval", "report", "results.json"],
            ["eval", "compare", "a.json", "b.json"],
            ["eval", "tbench"],
            ["mcp", "list"],
            ["mcp", "import", "claude"],
            ["mcp", "trust"],
            ["mcp", "login", "x"],
            ["hooks", "list"],
            ["hooks", "trust"],
            ["plugin", "install", "x"],
            ["plugin", "list"],
            ["plugin", "update", "x"],
            ["plugin", "remove", "x"],
            ["plugin", "enable", "x"],
            ["plugin", "disable", "x"],
            ["plugin", "marketplace", "add", "x"],
            ["plugin", "marketplace", "list"],
            ["plugin", "marketplace", "remove", "x"],
            ["undo"],
            ["rewind", "2"],
            ["snapshots", "list"],
            ["snapshots", "diff", "a"],
            ["audit", "verify"],
            ["integrity", "list"],
            ["integrity", "show", "q0001"],
            ["integrity", "restore", "q0001"],
            ["memory", "show"],
            ["memory", "garden"],
            ["skills", "list"],
            ["gc"],
            ["goal", "new"],
            ["goal", "list"],
            ["goal", "status"],
            ["goal", "start", "g"],
            ["goal", "resume", "g"],
            ["goal", "pause", "g"],
            ["goal", "cancel", "g"],
            ["goal", "wake", "g"],
            ["goal", "watch", "g"],
            ["goal", "approve", "g"],
            ["goal", "confirm", "g"],
            ["goal", "extend", "g", "--tokens", "1M"],
        )
    }
    assert reached == COMMANDS


def test_configuration_options_work_before_and_after_a_subcommand() -> None:
    before = parse(["--model", "m", "--workspace", "w", "doctor"])
    after = parse(["doctor", "--model", "m", "--workspace", "w"])
    assert before == after
    assert before.overrides["provider"] == {"model": "m"}
    # An option after the subcommand wins over the same option before it.
    both = parse(["--model", "first", "config", "show", "--model", "second"])
    assert both.overrides == {"provider": {"model": "second"}}
    mixed = parse(["--sandbox", "host", "sessions", "list", "--no-guardrails"])
    assert mixed.overrides == {"sandbox": {"backend": "host"}, "guardrails": {"mode": "off"}}


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--no-such-option"], "unrecognized arguments"),
        (["-p"], "expected one argument"),
        (["-p", "   "], "-p needs a task"),
        (["--format", "yaml", "-p", "x"], "invalid choice"),
        (["--provider", "gemini", "-p", "x"], "invalid choice"),
        (["--sandbox", "vm", "-p", "x"], "invalid choice"),
        (["--max-steps", "0", "-p", "x"], "must be at least 1"),
        (["--max-steps", "many", "-p", "x"], "not a whole number"),
        (["--resume", "a", "--continue"], "cannot be combined"),
        (["sessions"], "required"),
        (["sessions", "show"], "required"),
        (["sessions", "fork", "s", "--at", "-1"], "must not be negative"),
        (["sessions", "frobnicate"], "invalid choice"),
        (["-p", "x", "sessions", "list"], "cannot be used with `sessions list`"),
        (["--continue", "doctor"], "cannot be used"),
        (["config"], "required"),
        (["sandbox", "restart"], "invalid choice"),
        # No abbreviations: a typo must not silently become another option.
        (["--mod=x", "-p", "y"], "unrecognized arguments"),
    ],
)
def test_usage_errors(capsys: pytest.CaptureFixture[str], argv: list[str], message: str) -> None:
    assert message in refused(capsys, *argv)


def test_help_lists_commands_examples_and_exit_codes(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        parse(["--help"])
    assert excinfo.value.code == 0
    text = capsys.readouterr().out
    for expected in ("sessions", "config", "sandbox", "doctor", "--no-guardrails", "exit codes"):
        assert expected in text
    assert build_parser().prog == "atrox"


def test_subcommand_help(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        parse(["sandbox", "up", "--help"])
    text = capsys.readouterr().out
    assert "--build" in text
    assert "--workspace" in text
