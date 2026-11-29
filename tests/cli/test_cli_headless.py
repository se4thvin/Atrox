"""Headless mode end to end over fakes: output, exit codes, resume, Ctrl+C."""

import asyncio
import io
import json
import signal
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
from cli_fixtures import Cli, Stream, call

from atrox.app import AppPaths, Wiring, load_session, why_not_resumable
from atrox.app.testing import FakeDocker, fake_wiring, fixed_prober
from atrox.cli.args import parse
from atrox.cli.console import Console, system_console
from atrox.cli.headless import (
    EXIT_FAILED,
    EXIT_INTERRUPTED,
    EXIT_OK,
    EXIT_STOPPED,
    EXIT_USAGE,
    exit_code_for,
    resolve_format,
)
from atrox.cli.main import run
from atrox.cli.runtime import install_sigint
from atrox.core import ProviderError, SessionId, TurnId, UserMessage
from atrox.engine import LoopState, TurnResult
from atrox.events import SessionEnded, decode
from atrox.providers.fake import Fail, response
from atrox.sandbox import ExecResult
from atrox.sandbox.fake import FakeCall, ScriptedProcessRunner, fake_result
from atrox.tracing import read_trace

HELLO = (
    response(
        "I'll create the file.",
        tool_calls=[call("write", path="hello.py", content='print("hello")\n')],
    ),
    response(tool_calls=[call("bash", command="python hello.py")]),
    response("The script prints hello."),
)


def hello_shell(shell_call: FakeCall) -> ExecResult:
    return fake_result(stdout="hello\n" if "hello.py" in str(shell_call.cmd) else "")


def session_ids(cli: Cli) -> list[SessionId]:
    sessions = cli.home / "sessions"
    return sorted(SessionId(p.stem) for p in sessions.glob("*.jsonl")) if sessions.is_dir() else []


# --- output ---------------------------------------------------------------------------


def test_text_mode_prints_a_transcript_and_exits_zero(tmp_path: Path) -> None:
    fakes = fake_wiring(*HELLO, shell=hello_shell)
    cli = Cli(tmp_path, wiring=fakes.wiring)

    # In a headless run a question is a denial, so the edit needs its mode.
    code = cli(
        "-p",
        "create hello.py, run it and tell me the output",
        "--format",
        "text",
        "--permission-mode",
        "accept-edits",
    )

    assert code == EXIT_OK
    assert fakes.sandbox.text("hello.py") == 'print("hello")\n'
    transcript = cli.out.splitlines()
    assert transcript[0] == "I'll create the file."
    assert transcript[1] == "> write hello.py"
    assert transcript[2].startswith("  ok (")
    assert "> bash python hello.py" in transcript
    assert "  | hello" in transcript
    assert transcript[-2] == "The script prints hello."
    assert transcript[-1].startswith("-- done: 3 steps, ")
    (session_id,) = session_ids(cli)
    assert cli.err.splitlines() == [f"session {session_id} | qwen3-test"]


def test_jsonl_is_the_default_when_the_output_is_piped(tmp_path: Path) -> None:
    fakes = fake_wiring(*HELLO, shell=hello_shell)
    cli = Cli(tmp_path, wiring=fakes.wiring)

    assert cli("-p", "create hello.py and run it") == EXIT_OK

    events = cli.events()
    assert cli.err == ""
    assert events[0]["type"] == "session.started"
    assert events[-1]["type"] == "session.ended"
    assert events[-1]["reason"] == "completed"
    assert [e["seq"] for e in events] == list(range(1, len(events) + 1))
    # Standard output is exactly the session's event stream, as traced.
    (session_id,) = session_ids(cli)
    traced = list(read_trace(cli.home / "traces" / f"{session_id}.jsonl"))
    assert [decode(line) for line in cli.out.splitlines()] == traced
    ended = next(e for e in events if e["type"] == "turn.ended")
    assert (ended["reason"], ended["steps"]) == ("completed", 3)


def test_a_terminal_gets_text_and_the_flag_or_config_can_say_otherwise(tmp_path: Path) -> None:
    cli = Cli(tmp_path, wiring=fake_wiring(response("Hi.")).wiring, terminal=True)
    assert cli("-p", "hello") == EXIT_OK
    assert cli.out.splitlines()[0] == "Hi."

    cli.wiring = fake_wiring(response("Hi.")).wiring
    assert cli("-p", "hello", "--format", "jsonl") == EXIT_OK
    assert cli.event_types()[0] == "session.started"

    cli.wiring = fake_wiring(response("Hi.")).wiring
    cli.env["ATROX_CLI__FORMAT"] = "jsonl"
    assert cli("-p", "hello") == EXIT_OK
    assert cli.event_types()[0] == "session.started"


def test_resolve_format() -> None:
    assert resolve_format(None, "auto", True) == "text"
    assert resolve_format(None, "auto", False) == "jsonl"
    assert resolve_format(None, "text", False) == "text"
    assert resolve_format(None, "jsonl", True) == "jsonl"
    assert resolve_format("jsonl", "text", True) == "jsonl"
    assert resolve_format("text", "jsonl", False) == "text"


def test_show_reasoning_from_flag_or_configuration(tmp_path: Path) -> None:
    script = response("Four.", reasoning="Two plus two.")
    cli = Cli(tmp_path, wiring=fake_wiring(script).wiring, terminal=True)
    cli.env["NO_COLOR"] = "1"
    cli("-p", "2+2?")
    assert "thinking" not in cli.out

    cli.wiring = fake_wiring(script).wiring
    cli("-p", "2+2?", "--show-reasoning")
    assert cli.out.splitlines()[:2] == ["thinking: Two plus two.", "Four."]

    cli.wiring = fake_wiring(script).wiring
    cli.env["ATROX_CLI__SHOW_REASONING"] = "true"
    cli("-p", "2+2?")
    assert cli.out.splitlines()[0] == "thinking: Two plus two."


def test_the_task_can_come_from_standard_input(tmp_path: Path) -> None:
    fakes = fake_wiring(response("Read it."))
    cli = Cli(tmp_path, wiring=fakes.wiring, stdin="summarise the repo\n")
    assert cli("-p", "-") == EXIT_OK
    assert fakes.provider.calls[0].messages[-1].text == "summarise the repo"

    empty = Cli(tmp_path / "other", wiring=fake_wiring().wiring, stdin="  \n")
    (tmp_path / "other").mkdir()
    assert empty("-p", "-") == EXIT_USAGE
    assert "standard input is empty" in empty.err


# --- configuration reaches the session ------------------------------------------------


def test_flags_override_the_configuration(tmp_path: Path) -> None:
    fakes = fake_wiring(
        response(tool_calls=[call("bash", command="true")]), response("unreachable")
    )
    cli = Cli(tmp_path, wiring=fakes.wiring)
    cli.write_user_config("[engine]\nmax_steps = 50\n")

    code = cli("-p", "loop", "--max-steps", "1", "--model", "from-the-flag")

    assert code == EXIT_STOPPED
    events = cli.events()
    assert events[0]["model"] == "from-the-flag"
    ended = next(e for e in events if e["type"] == "turn.ended")
    assert ended["reason"] == "step_limit"
    (session_id,) = session_ids(cli)
    assert cli.err.splitlines() == [
        f"atrox: session saved; continue it with: atrox --resume {session_id}"
    ]


def test_no_guardrails_is_plumbed_and_loudly_announced(tmp_path: Path) -> None:
    cli = Cli(tmp_path, wiring=fake_wiring(response("Hi.")).wiring)
    assert cli("-p", "hello", "--no-guardrails") == EXIT_OK
    warning = cli.events()[0]
    assert (warning["type"], warning["code"]) == ("warning", "guardrails.off")
    assert warning["message"].startswith("GUARDRAILS OFF")
    assert cli.err.splitlines() == [
        "atrox: GUARDRAILS OFF: no approval prompts and no policy checks."
    ]

    cli.wiring = fake_wiring(response("Hi.")).wiring
    assert cli("-p", "hello", "--no-guardrails", "--format", "text") == EXIT_OK
    assert cli.err.splitlines()[0].startswith("warning: GUARDRAILS OFF")
    assert "GUARDRAILS" not in cli.out


def test_settings_ignored_from_an_untrusted_project_are_warned_about(tmp_path: Path) -> None:
    cli = Cli(tmp_path, wiring=fake_wiring(response("Hi.")).wiring)
    cli.write_project_config('[guardrails]\nmode = "off"\n\n[engine]\nmax_steps = 3\n')

    assert cli("-p", "hello", "--format", "text") == EXIT_OK
    warnings = [line for line in cli.err.splitlines() if line.startswith("warning:")]
    assert len(warnings) == 1
    assert "ignored guardrails.mode" in warnings[0]
    assert "untrusted project" in warnings[0]

    # Trusting the project does not hand over the master switch.
    cli.wiring = fake_wiring(response("Hi.")).wiring
    assert cli("-p", "hello", "--format", "text", "--trust-project") == EXIT_OK
    assert "ignored guardrails.mode" in cli.err
    assert "even for a trusted project" in cli.err
    assert "GUARDRAILS OFF" not in cli.err


def test_the_workspace_flag_selects_the_project(tmp_path: Path) -> None:
    other = tmp_path / "other-project"
    other.mkdir()
    cli = Cli(tmp_path, wiring=fake_wiring(response("Hi.")).wiring)
    assert cli("-p", "hello", "--workspace", str(other)) == EXIT_OK
    assert cli.events()[0]["workspace"] == str(other.resolve())


# --- exit codes -----------------------------------------------------------------------


def _result(reason: str, state: LoopState) -> TurnResult:
    return TurnResult(turn_id=TurnId("turn_1"), reason=reason, state=state, steps=1)  # type: ignore[arg-type]


def test_exit_code_for() -> None:
    done = _result("completed", LoopState.DONE)
    failed = _result("loop_guard", LoopState.FAILED)
    limit = _result("step_limit", LoopState.INTERRUPTED)
    stopped = _result("interrupted", LoopState.INTERRUPTED)
    assert exit_code_for(done, interrupted_by_user=False) == EXIT_OK == 0
    # A turn that completed is a success even if Ctrl+C came too late to matter.
    assert exit_code_for(done, interrupted_by_user=True) == EXIT_OK
    assert exit_code_for(failed, interrupted_by_user=False) == EXIT_FAILED == 1
    assert exit_code_for(limit, interrupted_by_user=False) == EXIT_STOPPED == 3
    assert exit_code_for(stopped, interrupted_by_user=True) == EXIT_INTERRUPTED == 130
    assert exit_code_for(None, interrupted_by_user=True) == EXIT_INTERRUPTED
    assert EXIT_USAGE == 2


def test_a_failed_turn_exits_one(tmp_path: Path) -> None:
    fakes = fake_wiring((Fail(ProviderError("the model server said no", status_code=400)),))
    cli = Cli(tmp_path, wiring=fakes.wiring)

    assert cli("-p", "hello", "--format", "text") == EXIT_FAILED
    assert cli.out.splitlines()[-1].startswith("-- stopped (error)")
    # A failed turn is not offered for resuming.
    assert "--resume" not in cli.err


def test_startup_failures_exit_two_with_advice_and_no_output(tmp_path: Path) -> None:
    fakes = fake_wiring()
    wiring = Wiring(
        backend=fakes.sandbox.backend,
        prober=fixed_prober(reachable=False, detail="ConnectError: refused"),
    )
    cli = Cli(tmp_path, wiring=wiring)
    assert cli("-p", "hello", "--format", "text") == EXIT_USAGE
    assert cli.out == ""
    assert "LM Studio server not running on :1234" in cli.err
    assert "lms server start" in cli.err
    assert session_ids(cli) == []

    docker = Wiring(
        provider=fakes.provider, runner=ScriptedProcessRunner(FakeDocker(installed=False))
    )
    cli = Cli(tmp_path, wiring=docker)
    assert cli("-p", "hello", "--format", "text") == EXIT_USAGE
    assert cli.err.splitlines()[-1].startswith("atrox: error: Docker is not installed")


def test_text_mode_shows_startup_progress(tmp_path: Path) -> None:
    docker = FakeDocker()
    wiring = Wiring(
        provider=fake_wiring(response("Hi.")).provider, runner=ScriptedProcessRunner(docker)
    )
    cli = Cli(tmp_path, wiring=wiring)
    assert cli("-p", "hello", "--format", "text") == EXIT_OK
    assert cli.err.splitlines()[0].startswith(
        "atrox: starting the sandbox container atrox-sandbox-"
    )
    assert docker.container is not None


def test_configuration_errors_exit_two(tmp_path: Path) -> None:
    cli = Cli(tmp_path, wiring=fake_wiring().wiring)
    cli.write_user_config("[provider]\nkind = 'telepathy'\n")
    assert cli("-p", "hello") == EXIT_USAGE
    assert "invalid configuration" in cli.err
    assert "provider.kind" in cli.err
    # In JSONL mode a program gets one line to parse (tests/cli/test_cli_trust.py).
    assert cli.event_types() == ["error"]


def test_an_unwritable_home_is_an_error_message_not_a_traceback(tmp_path: Path) -> None:
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("in the way", encoding="utf-8")
    cli = Cli(tmp_path, wiring=fake_wiring(response("Hi.")).wiring)
    cli.env["ATROX_PATHS__HOME"] = str(blocker)
    assert cli("-p", "hello") == EXIT_USAGE
    assert cli.err.startswith("atrox: error: ")
    assert "internal error" not in cli.err
    assert [event["code"] for event in cli.events()] == ["startup.failed"]


# --- resume ---------------------------------------------------------------------------


def test_continue_and_resume_carry_the_conversation_on(tmp_path: Path) -> None:
    cli = Cli(tmp_path, wiring=fake_wiring(response("First.")).wiring)
    assert cli("--continue", "-p", "anything") == EXIT_USAGE
    assert "no session to continue" in cli.err
    assert cli("-p", "first question") == EXIT_OK
    (session_id,) = session_ids(cli)
    last_seq = cli.events()[-1]["seq"]

    second = fake_wiring(response("Second."))
    cli.wiring = second.wiring
    assert cli("--continue", "-p", "second question") == EXIT_OK
    events = cli.events()
    assert (events[0]["type"], events[0]["resumed"]) == ("session.started", True)
    assert events[0]["seq"] == last_seq + 1
    assert [m.role for m in second.provider.calls[0].messages] == [
        "system",
        "user",
        "assistant",
        "user",
    ]

    third = fake_wiring(response("Third."))
    cli.wiring = third.wiring
    assert cli("sessions", "resume", session_id[-6:], "-p", "third question") == EXIT_OK
    assert len(third.provider.calls[0].messages) == 6
    assert session_ids(cli) == [session_id]

    assert cli("--resume", "nope", "-p", "x") == EXIT_USAGE
    assert "no session matches 'nope'" in cli.err


def test_resume_without_a_task_carries_an_interrupted_turn_on(tmp_path: Path) -> None:
    fakes = fake_wiring(
        response(tool_calls=[call("bash", command="true")]), response("unreachable")
    )
    cli = Cli(tmp_path, wiring=fakes.wiring)
    assert cli("-p", "do two things", "--max-steps", "1") == EXIT_STOPPED
    (session_id,) = session_ids(cli)

    carried = fake_wiring(response("Both done."))
    cli.wiring = carried.wiring
    assert cli("--resume", session_id) == EXIT_OK
    # No new user message: the model sees the task and the first tool result.
    assert [m.role for m in carried.provider.calls[0].messages] == [
        "system",
        "user",
        "assistant",
        "tool",
    ]


def test_nothing_to_run_exits_two(tmp_path: Path) -> None:
    piped = Cli(tmp_path)
    assert piped() == EXIT_USAGE
    assert "give a task with -p" in piped.err
    terminal = Cli(tmp_path, terminal=True)
    assert terminal() == EXIT_OK
    assert "terminal UI arrives with milestone M5" in terminal.out
    assert 'atrox -p "' in terminal.out


# --- ctrl+c ---------------------------------------------------------------------------


class Presses:
    """Stands in for the SIGINT handler: tests press Ctrl+C by calling ``press``."""

    def __init__(self) -> None:
        self.callback: Callable[[], None] | None = None
        self.restored = 0

    def install(self, callback: Callable[[], None]) -> Callable[[], None]:
        self.callback = callback
        return self._restore

    def _restore(self) -> None:
        self.restored += 1

    def press(self) -> None:
        assert self.callback is not None
        self.callback()


def _interruptible(tmp_path: Path, presses: Presses, times: int) -> tuple[Cli, Callable[[], int]]:
    """A run whose ``bash`` command gets Ctrl+C pressed ``times`` times while it runs."""
    commands: list[str] = []

    def shell(shell_call: FakeCall) -> ExecResult:
        commands.append(str(shell_call.cmd))
        for _ in range(times):
            presses.press()
        return fake_result(stdout="still going\n")

    fakes = fake_wiring(
        response(tool_calls=[call("bash", command="make everything")]),
        response("never reached"),
        shell=shell,
    )
    cli = Cli(tmp_path, wiring=fakes.wiring, interrupt_installer=presses.install)
    return cli, lambda: len(fakes.provider.calls)


def test_one_ctrl_c_interrupts_the_turn_and_leaves_the_session_resumable(tmp_path: Path) -> None:
    presses = Presses()
    cli, requests = _interruptible(tmp_path, presses, times=1)

    code = cli("-p", "build it")

    assert code == EXIT_INTERRUPTED
    assert requests() == 1  # the model was not asked again
    assert presses.restored == 1
    types = cli.event_types()
    assert "interrupt.requested" in types
    ended = next(e for e in cli.events() if e["type"] == "turn.ended")
    assert ended["reason"] == "interrupted"
    assert cli.events()[-1] == {
        **cli.events()[-1],
        "type": "session.ended",
        "reason": "interrupted",
    }
    (session_id,) = session_ids(cli)
    assert f"atrox --resume {session_id}" in cli.err
    # The stored session is whole: the call has its result, and it can be continued.
    stored = load_session(AppPaths(home=cli.home), session_id)
    assert [m.role for m in stored.messages] == ["user", "assistant", "tool"]
    assert stored.turns[-1].state == "interrupted"
    cli.wiring = fake_wiring(response("Finished after all.")).wiring
    cli.interrupt_installer = None
    assert cli("--resume", session_id) == EXIT_OK


def test_a_second_ctrl_c_quits_at_once_and_the_session_is_still_resumable(
    tmp_path: Path,
) -> None:
    presses = Presses()
    cli, requests = _interruptible(tmp_path, presses, times=2)

    code = cli("-p", "build it", "--format", "text")

    assert code == EXIT_INTERRUPTED
    assert requests() == 1
    assert presses.restored == 1
    (session_id,) = session_ids(cli)
    stored = load_session(AppPaths(home=cli.home), session_id)
    assert stored.messages[0].role == "user"
    # What the trace and the session file say agrees with exit code 130.
    traced = list(read_trace(cli.home / "traces" / f"{session_id}.jsonl"))
    assert [e.type for e in traced][-1] == "session.ended"
    ended = traced[-1].event
    assert isinstance(ended, SessionEnded)
    assert ended.reason == "interrupted"
    session_file = cli.home / "sessions" / f"{session_id}.jsonl"
    last_record = json.loads(session_file.read_text(encoding="utf-8").splitlines()[-1])
    assert (last_record["record"], last_record["reason"]) == ("end", "interrupted")
    cli.wiring = fake_wiring(response("Back again.")).wiring
    cli.interrupt_installer = None
    assert cli("--resume", session_id, "-p", "carry on") == EXIT_OK


def test_ctrl_c_before_the_session_is_up_quits(tmp_path: Path) -> None:
    presses = Presses()

    def press_at_once(callback: Callable[[], None]) -> Callable[[], None]:
        restore = presses.install(callback)
        presses.press()
        return restore

    fakes = fake_wiring(response("never reached"))
    cli = Cli(tmp_path, wiring=fakes.wiring, interrupt_installer=press_at_once)

    assert cli("-p", "hello") == EXIT_INTERRUPTED
    assert fakes.provider.calls == []
    assert cli.out == ""
    assert presses.restored == 1
    assert session_ids(cli) == []


def test_install_sigint_calls_back_until_restored() -> None:
    seen: list[str] = []
    previous = signal.getsignal(signal.SIGINT)
    restore = install_sigint(lambda: seen.append("pressed"))
    try:
        signal.raise_signal(signal.SIGINT)
        signal.raise_signal(signal.SIGINT)
    finally:
        restore()
    assert seen == ["pressed", "pressed"]
    assert signal.getsignal(signal.SIGINT) is previous


async def test_sigint_reaches_a_running_event_loop() -> None:
    loop = asyncio.get_running_loop()
    pressed = asyncio.Event()

    def hand_over() -> None:
        loop.call_soon_threadsafe(pressed.set)

    restore = install_sigint(hand_over)
    try:
        loop.call_later(0.05, signal.raise_signal, signal.SIGINT)
        await asyncio.wait_for(pressed.wait(), timeout=10)
    finally:
        restore()


# --- the process boundary --------------------------------------------------------------


def test_internal_errors_are_reported_in_one_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def explode(*args: object, **kwargs: object) -> int:
        raise RuntimeError("a bug")

    monkeypatch.setattr("atrox.cli.commands.sessions_list", explode)
    cli = Cli(tmp_path)
    assert cli("sessions", "list") == 1
    assert cli.err.splitlines() == [
        "atrox: error: internal error: RuntimeError: a bug (set ATROX_DEBUG=1 for the traceback)"
    ]
    cli.env["ATROX_DEBUG"] = "1"
    with pytest.raises(RuntimeError, match="a bug"):
        cli("sessions", "list")


# --- output streams -------------------------------------------------------------------


class ClosedPipe(Stream):
    """Standard output whose reader went away (``atrox -p ... | head``)."""

    def write(self, text: str) -> int:
        raise BrokenPipeError(32, "Broken pipe")


def test_a_reader_that_goes_away_stops_the_turn_without_a_traceback(tmp_path: Path) -> None:
    fakes = fake_wiring(*HELLO, shell=hello_shell)
    cli = Cli(tmp_path, wiring=fakes.wiring)
    stderr = Stream()

    code = run(
        parse(["-p", "create hello.py and run it"]), cli.runtime(), Console(ClosedPipe(), stderr)
    )

    # Nobody is reading: the turn is interrupted, the session is kept.
    assert code == EXIT_STOPPED
    assert len(fakes.provider.calls) < len(HELLO)
    (session_id,) = session_ids(cli)
    assert stderr.getvalue().splitlines() == [
        f"atrox: session saved; continue it with: atrox --resume {session_id}"
    ]


def test_system_console_writes_utf8_with_unix_line_ends(monkeypatch: pytest.MonkeyPatch) -> None:
    raw_out, raw_err = io.BytesIO(), io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw_out, encoding="cp1252"))
    monkeypatch.setattr(sys, "stderr", io.TextIOWrapper(raw_err, encoding="ascii"))

    console = system_console()
    console.line("naïve → ✓")
    console.err("ünïcode")

    assert raw_out.getvalue() == "naïve → ✓\n".encode()
    assert raw_err.getvalue() == "ünïcode\n".encode()
    assert not console.stdout_is_terminal


# --- carrying on needs something unfinished -------------------------------------------


def test_resume_without_a_task_refuses_a_session_whose_last_turn_completed(
    tmp_path: Path,
) -> None:
    cli = Cli(tmp_path, wiring=fake_wiring(response("All done.")).wiring)
    assert cli("-p", "do it") == EXIT_OK
    (session_id,) = session_ids(cli)
    session_file = cli.home / "sessions" / f"{session_id}.jsonl"
    before = session_file.read_bytes()

    for argv in (["--continue"], ["--resume", session_id], ["sessions", "resume", session_id]):
        untouched = fake_wiring(response("must not be asked"))
        cli.wiring = untouched.wiring
        assert cli(*argv) == EXIT_USAGE
        assert "nothing to carry on" in cli.err
        assert f"the last turn of {session_id} completed; give a task with -p" in cli.err
        (event,) = cli.events()
        assert (event["type"], event["code"], event["fatal"]) == ("error", "startup.session", True)
        # The model was not asked and nothing was appended to the history.
        assert untouched.provider.calls == []
        assert session_file.read_bytes() == before

    # With a task the same session continues as before.
    cli.wiring = fake_wiring(response("More.")).wiring
    assert cli("--continue", "-p", "one more thing") == EXIT_OK


def test_resume_without_a_task_refuses_a_failed_turn_and_a_fresh_fork(tmp_path: Path) -> None:
    failing = fake_wiring((Fail(ProviderError("the model server said no", status_code=400)),))
    cli = Cli(tmp_path, wiring=failing.wiring)
    assert cli("-p", "hello") == EXIT_FAILED
    (failed,) = session_ids(cli)
    cli.wiring = fake_wiring().wiring
    assert cli("--resume", failed) == EXIT_USAGE
    assert f"the last turn of {failed} failed (error); give a task with -p" in cli.err

    assert cli("sessions", "fork", failed) == 0
    fork = cli.out.strip()
    assert cli("--resume", fork) == EXIT_USAGE
    assert f"{fork} has no turn to carry on yet" in cli.err


def test_a_turn_cut_short_by_a_crash_can_be_carried_on(tmp_path: Path) -> None:
    cli = Cli(tmp_path, wiring=fake_wiring(response("First.")).wiring)
    assert cli("-p", "first") == EXIT_OK
    (session_id,) = session_ids(cli)
    paths = AppPaths(home=cli.home)
    assert why_not_resumable(load_session(paths, session_id)) is not None
    # The process died in a second turn: its user message reached the file, no
    # turn record and no end record did.
    session_file = cli.home / "sessions" / f"{session_id}.jsonl"
    lines = [
        line
        for line in session_file.read_text(encoding="utf-8").splitlines()
        if json.loads(line)["record"] != "end"
    ]
    message = {
        "record": "message",
        "index": 2,
        "message": UserMessage.from_text("second, never answered").model_dump(mode="json"),
    }
    lines.append(json.dumps(message))
    session_file.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    assert why_not_resumable(load_session(paths, session_id)) is None

    carried = fake_wiring(response("Second."))
    cli.wiring = carried.wiring
    assert cli("--resume", session_id) == EXIT_OK
    assert carried.provider.calls[0].messages[-1].text == "second, never answered"


# --- standard input is UTF-8 everywhere -----------------------------------------------


@pytest.mark.parametrize("bom", [b"", b"\xef\xbb\xbf"])
def test_a_task_from_standard_input_is_read_as_utf8_whatever_the_code_page(
    tmp_path: Path, bom: bytes
) -> None:
    task = "résumé naïve ✓ 日本語"
    # What a redirected stdin is on Windows: bytes behind a cp1252 text layer.
    piped = io.TextIOWrapper(io.BytesIO(bom + task.encode("utf-8") + b"\r\n"), encoding="cp1252")
    assert piped.encoding == "cp1252"
    fakes = fake_wiring(response("Read."))
    cli = Cli(tmp_path, wiring=fakes.wiring, stdin_stream=piped)

    assert cli("-p", "-") == EXIT_OK

    assert fakes.provider.calls[0].messages[-1].text == task
    started = next(e for e in cli.events() if e["type"] == "session.started")
    stored = load_session(AppPaths(home=cli.home), SessionId(started["session_id"]))
    assert stored.messages[0].text == task


def test_system_console_reads_standard_input_as_utf8_with_or_without_a_bom(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = b"\xef\xbb\xbfh\xc3\xa9llo \xe2\x9c\x93\n"
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(data), encoding="cp1252"))
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(io.BytesIO(), encoding="cp1252"))
    monkeypatch.setattr(sys, "stderr", io.TextIOWrapper(io.BytesIO(), encoding="cp1252"))

    system_console()

    assert sys.stdin.read() == "héllo ✓\n"
    assert (sys.stdout.encoding, sys.stderr.encoding) == ("utf-8", "utf-8")
