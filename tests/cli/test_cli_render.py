"""The JSONL and the text renderer, fed hand-made event streams."""

import json
from datetime import UTC, datetime, timedelta

from cli_fixtures import Stream

from atrox.cli.console import Console, Style
from atrox.cli.render import (
    OUTAGE_LINE_TRANSITIONS,
    STREAM_BLOCK_TRANSITIONS,
    JsonlRenderer,
    TextRenderer,
    clean_text,
    new_outage_line,
    new_stream_block,
    summarize_arguments,
)
from atrox.core import SessionId, ToolCallId, ToolCallPart, TurnId, Usage
from atrox.core.testing import assert_transition_table
from atrox.events import (
    ApprovalRequested,
    CompactionCompleted,
    CompactionStarted,
    Envelope,
    ErrorEvent,
    Event,
    InterruptRequested,
    LoopGuardTriggered,
    ModelReasoningDelta,
    ModelResponseComplete,
    ModelTextDelta,
    ModelTimings,
    ModelToolCallComplete,
    SessionEnded,
    SessionStarted,
    StateChanged,
    SubagentEvent,
    SubagentStarted,
    ToolCallCompleted,
    ToolCallDenied,
    ToolCallRequested,
    ToolCallStarted,
    TurnEnded,
    TurnStarted,
    WarningEvent,
    decode,
    encode,
)
from atrox.events.testing import sample_envelopes

SESSION = SessionId("ses_render")
TURN = TurnId("turn_1")
START = datetime(2026, 11, 28, 12, 0, 0, tzinfo=UTC)


def envelopes(*events: Event, step_s: float = 1.0) -> list[Envelope]:
    return [
        Envelope(
            session_id=SESSION,
            seq=number,
            ts=START + timedelta(seconds=step_s * (number - 1)),
            event=event,
        )
        for number, event in enumerate(events, start=1)
    ]


def render(*events: Event, **options: object) -> tuple[str, list[str]]:
    """Render ``events`` as text; return the transcript and the notes."""
    out: list[str] = []
    notes: list[str] = []
    renderer = TextRenderer(out.append, notes.append, **options)  # type: ignore[arg-type]
    for envelope in envelopes(*events):
        renderer.handle(envelope)
    renderer.finish()
    return "".join(out), notes


def response(step: int, *, input_tokens: int, output_tokens: int) -> ModelResponseComplete:
    return ModelResponseComplete(
        turn_id=TURN,
        step=step,
        finish_reason="stop",
        usage=Usage(input_tokens=input_tokens, output_tokens=output_tokens),
        timings=ModelTimings(total_ms=900),
    )


def requested(call_id: str, name: str, **arguments: object) -> ToolCallRequested:
    return ToolCallRequested(
        turn_id=TURN, tool_call_id=ToolCallId(call_id), name=name, arguments=dict(arguments)
    )


def started(call_id: str, name: str) -> ToolCallStarted:
    return ToolCallStarted(turn_id=TURN, tool_call_id=ToolCallId(call_id), name=name)


def completed(call_id: str, name: str, content: str, **fields: object) -> ToolCallCompleted:
    values: dict[str, object] = {"is_error": False, "duration_ms": 420, **fields}
    return ToolCallCompleted(
        turn_id=TURN,
        tool_call_id=ToolCallId(call_id),
        name=name,
        content=content,
        **values,  # type: ignore[arg-type]
    )


# --- jsonl ----------------------------------------------------------------------------


def test_jsonl_writes_one_protocol_line_per_event() -> None:
    written: list[str] = []
    renderer = JsonlRenderer(written.append)
    samples = sample_envelopes()
    for envelope in samples:
        renderer.handle(envelope)
    renderer.finish()

    assert len(written) == len(samples)
    assert all(line.endswith("\n") and line.count("\n") == 1 for line in written)
    assert [decode(line) for line in written] == list(samples)


# --- text -----------------------------------------------------------------------------


def test_a_whole_turn_as_text() -> None:
    transcript, notes = render(
        SessionStarted(model="qwen3.8-27b", profile="qwen3", workspace="/w"),
        StateChanged(machine="agent_loop", old="idle", new="awaiting_model"),
        TurnStarted(turn_id=TURN),
        ModelReasoningDelta(turn_id=TURN, step=1, text="I should write the file."),
        ModelTextDelta(turn_id=TURN, step=1, text="I'll create "),
        ModelTextDelta(turn_id=TURN, step=1, text="the file."),
        response(1, input_tokens=2200, output_tokens=40),
        requested("c1", "write", path="hello.py", content='print("hello")\n'),
        started("c1", "write"),
        completed("c1", "write", "Created hello.py: 1 lines, 15 bytes.", duration_ms=120),
        response(2, input_tokens=2300, output_tokens=30),
        requested("c2", "bash", command="python hello.py"),
        started("c2", "bash"),
        completed("c2", "bash", "hello\n", exit_code=0),
        ModelTextDelta(turn_id=TURN, step=3, text="\n\nIt prints `hello`.\n"),
        response(3, input_tokens=2400, output_tokens=12),
        TurnEnded(turn_id=TURN, reason="completed", steps=3),
        SessionEnded(reason="completed"),
    )

    assert transcript == (
        "I'll create the file.\n"
        "> write hello.py\n"
        "  ok (0.1 s)\n"
        "  | Created hello.py: 1 lines, 15 bytes.\n"
        "> bash python hello.py\n"
        "  ok (0.4 s, exit 0)\n"
        "  | hello\n"
        "It prints `hello`.\n"
        "-- done: 3 steps, 6,900 in / 82 out tokens, 14.0 s\n"
    )
    assert notes == ["session ses_render | qwen3.8-27b | profile qwen3"]


def test_reasoning_is_shown_only_when_asked_for() -> None:
    events = (
        TurnStarted(turn_id=TURN),
        ModelReasoningDelta(turn_id=TURN, step=1, text="Let me think."),
        ModelReasoningDelta(turn_id=TURN, step=1, text=" Done thinking."),
        ModelTextDelta(turn_id=TURN, step=1, text="The answer is 4."),
    )
    hidden, _ = render(*events)
    shown, _ = render(*events, show_reasoning=True)
    assert hidden == "The answer is 4.\n"
    assert shown == "thinking: Let me think. Done thinking.\nThe answer is 4.\n"


def test_stream_block_transitions() -> None:
    assert_transition_table(new_stream_block, STREAM_BLOCK_TRANSITIONS)


def test_each_switch_between_reasoning_and_text_closes_the_open_line() -> None:
    transcript, notes = render(
        ModelTextDelta(turn_id=TURN, step=1, text="\n\nFirst"),
        ModelReasoningDelta(turn_id=TURN, step=1, text="hmm\n"),
        ModelReasoningDelta(turn_id=TURN, step=1, text="\n"),
        ModelTextDelta(turn_id=TURN, step=1, text="Second\n"),
        WarningEvent(code="test.careful", message="careful"),
        ModelTextDelta(turn_id=TURN, step=1, text="   "),
        ModelTextDelta(turn_id=TURN, step=1, text="Third"),
        show_reasoning=True,
    )
    assert transcript == "First\nthinking: hmm\n\nSecond\nThird\n"
    assert notes == ["warning: careful"]


def test_a_long_result_is_previewed_and_points_to_the_full_output() -> None:
    content = "".join(f"line {n}\n" for n in range(1, 31))
    transcript, _ = render(
        requested("c1", "bash", command="seq 30"),
        started("c1", "bash"),
        completed(
            "c1",
            "bash",
            content,
            exit_code=0,
            capped=True,
            raw_output_path="/workspace/.agent/logs/out/o1.log",
        ),
        preview_lines=3,
    )
    assert transcript == (
        "> bash seq 30\n"
        "  ok (0.4 s, exit 0)\n"
        "  | line 1\n"
        "  | line 2\n"
        "  | line 3\n"
        "  | ... +27 more lines; full output: /workspace/.agent/logs/out/o1.log\n"
    )


def test_preview_can_be_switched_off_and_long_lines_are_cut() -> None:
    events = (
        requested("c1", "read", path="wide.txt"),
        started("c1", "read"),
        completed("c1", "read", "x" * 500 + "\n\tindented\n"),
    )
    none, _ = render(*events, preview_lines=0)
    assert none == "> read wide.txt\n  ok (0.4 s)\n  | ... +2 more lines\n"
    cut, _ = render(*events, width=20)
    assert cut.splitlines()[2] == "  | " + "x" * 17 + "..."
    assert cut.splitlines()[3] == "  |     indented"


def test_an_empty_result_has_no_preview() -> None:
    transcript, _ = render(
        requested("c1", "bash", command="true"),
        started("c1", "bash"),
        completed("c1", "bash", "", exit_code=0),
    )
    assert transcript == "> bash true\n  ok (0.4 s, exit 0)\n"


def test_errors_denials_and_unusable_calls() -> None:
    transcript, _ = render(
        requested("c1", "bash", command="false"),
        started("c1", "bash"),
        completed("c1", "bash", "exit code 1", is_error=True, exit_code=1),
        requested("c2", "bash", command="git push"),
        ToolCallDenied(
            turn_id=TURN, tool_call_id=ToolCallId("c2"), by="policy", reason="outward-facing"
        ),
        ModelToolCallComplete(
            turn_id=TURN,
            step=2,
            index=0,
            call=ToolCallPart(id=ToolCallId("c3"), name="edit", arguments="{broken"),
            parse_status="failed",
        ),
        ModelToolCallComplete(
            turn_id=TURN,
            step=2,
            index=1,
            call=ToolCallPart(id=ToolCallId("c4"), name="edit", arguments="{}", parsed={}),
            parse_status="repaired",
        ),
    )
    assert transcript == (
        "> bash false\n"
        "  error (0.4 s, exit 1)\n"
        "  | exit code 1\n"
        "  denied by policy: outward-facing\n"
        "  (unusable edit call; the model was told)\n"
    )


def test_results_of_parallel_calls_say_which_call_they_belong_to() -> None:
    transcript, _ = render(
        requested("c1", "read", path="a.py"),
        requested("c2", "read", path="b.py"),
        started("c1", "read"),
        started("c2", "read"),
        completed("c1", "read", "A"),
        completed("c2", "read", "B"),
    )
    assert transcript == (
        "> read a.py\n> read b.py\n  read a.py: ok (0.4 s)\n  | A\n  ok (0.4 s)\n  | B\n"
    )


def test_a_turn_that_did_not_complete_says_why() -> None:
    transcript, _ = render(
        TurnStarted(turn_id=TURN),
        ModelTextDelta(turn_id=TURN, step=1, text="Working"),
        response(1, input_tokens=10, output_tokens=5),
        TurnEnded(
            turn_id=TURN, reason="step_limit", steps=1, detail="stopped after 1 model requests"
        ),
    )
    assert transcript == (
        "Working\n"
        "-- stopped (step_limit): stopped after 1 model requests: "
        "1 step, 10 in / 5 out tokens, 3.0 s\n"
    )


def test_notes_about_the_run_go_to_standard_error_on_their_own_lines() -> None:
    transcript, notes = render(
        SessionStarted(
            model="m", parent_session_id=SessionId("ses_parent"), parent_relation="fork"
        ),
        ModelTextDelta(turn_id=TURN, step=1, text="Half a line"),
        WarningEvent(code="guardrails.off", message="GUARDRAILS OFF: nothing asks."),
        ErrorEvent(code="trace.failed", message="disk full"),
        LoopGuardTriggered(turn_id=TURN, kind="identical_call", count=3, action="nudge"),
        InterruptRequested(turn_id=TURN, during="model"),
        CompactionStarted(trigger="threshold", tokens_before=30_000),
        CompactionCompleted(
            tokens_before=30_000, tokens_after=4_000, summary_tokens=900, duration_ms=5000
        ),
        ApprovalRequested(approval_id="a1", kind="tool", summary="bash: git push"),
        ModelTextDelta(turn_id=TURN, step=1, text="and more."),
    )
    # The line that was streaming is ended before a note, so the two never mix.
    assert transcript == "Half a line\nand more.\n"
    assert notes == [
        "session ses_render | m | fork of ses_parent",
        "warning: GUARDRAILS OFF: nothing asks.",
        "error: disk full",
        "loop guard: identical_call x3 -> nudge",
        "interrupting (press Ctrl+C again to quit now)",
        "compacting the context (30,000 tokens)",
        "compacted: 30,000 -> 4,000 tokens",
        "approval needed: bash: git push (nobody can answer in headless mode)",
    ]


def test_a_resumed_session_says_so() -> None:
    _, notes = render(SessionStarted(model="m", resumed=True))
    assert notes == ["session ses_render | m | resumed"]


def test_control_characters_from_the_model_never_reach_the_terminal() -> None:
    hostile = "\x1b]0;owned\x07\x1b[2Jclean\rtext\x9b31m\ttab\n"
    transcript, notes = render(
        ModelTextDelta(turn_id=TURN, step=1, text=hostile),
        requested("c1", "bash", command="printf '\x1b[31mred'\nsecond line"),
        started("c1", "bash"),
        completed("c1", "bash", "\x1b[31mred\x1b[0m\r\n", exit_code=0),
        WarningEvent(code="w", message="bell\x07"),
    )
    assert "\x1b" not in transcript
    assert "\x07" not in transcript
    assert "\r" not in transcript
    assert transcript.splitlines() == [
        "]0;owned[2Jcleantext31m\ttab",
        "> bash printf '[31mred' ...",
        "  ok (0.4 s, exit 0)",
        "  | [31mred[0m",
    ]
    assert notes == ["warning: bell"]
    assert clean_text("a\x00b\x7fc\u0085d\te\nf") == "abcd\te\nf"


def test_leading_blank_lines_of_a_block_are_dropped() -> None:
    transcript, _ = render(
        ModelTextDelta(turn_id=TURN, step=1, text="\n\n"),
        ModelTextDelta(turn_id=TURN, step=1, text="\nHello"),
        ModelTextDelta(turn_id=TURN, step=1, text=""),
    )
    assert transcript == "Hello\n"


def test_colour_is_used_only_when_enabled() -> None:
    events = (
        requested("c1", "bash", command="true"),
        started("c1", "bash"),
        completed("c1", "bash", "", exit_code=0),
        TurnStarted(turn_id=TURN),
        TurnEnded(turn_id=TURN, reason="completed", steps=1),
    )
    plain, _ = render(*events)
    coloured, _ = render(*events, style=Style(enabled=True))
    assert "\x1b[" not in plain
    assert "\x1b[32mok\x1b[0m" in coloured
    assert "\x1b[1mbash\x1b[0m" in coloured
    assert "\x1b[32mdone\x1b[0m" in coloured


def test_summarize_arguments() -> None:
    assert summarize_arguments({"command": "pytest -q", "timeout": 60}) == "pytest -q"
    assert summarize_arguments({"path": "src/a.py", "old_text": "x"}) == "src/a.py"
    assert summarize_arguments({"pattern": "TODO", "glob": "*.py"}) == "TODO"
    assert summarize_arguments({"items": [{"title": "a", "done": False}]}) == (
        '{"items": [{"done": false, "title": "a"}]}'
    )
    assert summarize_arguments({"command": "x" * 200}, width=20) == "x" * 17 + "..."
    assert summarize_arguments({"command": "first\nsecond"}) == "first ..."
    assert summarize_arguments({"command": "   "}) == '{"command": "   "}'
    assert summarize_arguments({}) == ""
    assert summarize_arguments(None) == ""


# --- console --------------------------------------------------------------------------


def test_console_style_follows_setting_environment_and_terminal() -> None:
    terminal = Console(Stream(terminal=True), Stream(terminal=True))
    piped = Console(Stream(), Stream())
    assert terminal.stdout_is_terminal
    assert terminal.stderr_is_terminal
    assert not piped.stdout_is_terminal
    assert terminal.style("auto", {}).enabled
    assert not piped.style("auto", {}).enabled
    assert not terminal.style("auto", {"NO_COLOR": "1"}).enabled
    assert not terminal.style("auto", {"TERM": "dumb"}).enabled
    assert not terminal.style("never", {}).enabled
    assert piped.style("always", {"NO_COLOR": "1"}).enabled


def test_console_writes_results_and_reports_errors_separately() -> None:
    out, err = Stream(), Stream()
    console = Console(out, err)
    console.out("partial")
    console.line(" line")
    console.err("a note")
    console.error("it broke")
    assert out.getvalue() == "partial line\n"
    assert err.getvalue() == "a note\natrox: error: it broke\n"
    # A closed standard error is not worth failing for.
    err.close()
    console.err("nobody hears this")


def test_style_wraps_text_in_escape_sequences() -> None:
    on, off = Style(enabled=True), Style()
    assert on.red("x") == "\x1b[31mx\x1b[0m"
    assert on.yellow("x") == "\x1b[33mx\x1b[0m"
    assert on.cyan("x") == "\x1b[36mx\x1b[0m"
    assert on.dim("x") == "\x1b[2mx\x1b[0m"
    assert on.dim("") == ""
    assert off.bold("x") == off.green("x") == "x"


def test_a_subagents_tool_calls_are_shown_under_its_call() -> None:
    child = SessionId("ses_child")

    def nested(event: Event, seq: int) -> SubagentEvent:
        line = Envelope(session_id=child, seq=seq, ts=START, event=event)
        return SubagentEvent(
            tool_call_id=ToolCallId("c1"),
            child_session_id=child,
            envelope=json.loads(encode(line)),
        )

    text, _ = render(
        requested("c1", "explore", task="Where is retry?"),
        ToolCallStarted(turn_id=TURN, tool_call_id=ToolCallId("c1"), name="explore"),
        SubagentStarted(
            tool_call_id=ToolCallId("c1"), child_session_id=child, agent="explore", task="x"
        ),
        nested(requested("k1", "grep", pattern="retry"), 3),
        nested(
            ToolCallDenied(
                turn_id=TURN, tool_call_id=ToolCallId("k2"), by="policy", reason="read-only only"
            ),
            4,
        ),
        SubagentEvent(tool_call_id=None, child_session_id=child, envelope={"type": 3}),
        ToolCallCompleted(
            turn_id=TURN,
            tool_call_id=ToolCallId("c1"),
            name="explore",
            is_error=False,
            content="## Answer",
            duration_ms=21000,
        ),
    )

    lines = text.splitlines()
    assert lines[:4] == [
        "> explore Where is retry?",
        "    . grep retry",
        "      denied: read-only only",
        "  ok (21.0 s)",
    ]


# --- a turn carried on after an outage (#120) ------------------------------------------

LOST = "model server unreachable or connection lost (ReadError: )"
TURN_2 = TurnId("turn_2")


def outage(*after: Event) -> list[Event]:
    """A turn that made one request, then lost the model server; then ``after``."""
    return [
        TurnStarted(turn_id=TURN),
        response(1, input_tokens=1_000, output_tokens=100),
        TurnEnded(turn_id=TURN, reason="provider_unavailable", steps=1, detail=LOST),
        *after,
    ]


def waiting(code: str = "model.waiting") -> WarningEvent:
    return WarningEvent(code=code, message="the model server is not there; checking again in 30 s")


def test_a_turn_carried_on_after_an_outage_ends_with_one_done_line() -> None:
    transcript, notes = render(
        *outage(
            waiting(),
            WarningEvent(code="model.back", message="the model server answers again"),
            TurnStarted(turn_id=TURN_2, continues=TURN),
            response(1, input_tokens=2_000, output_tokens=200),
            response(2, input_tokens=3_000, output_tokens=300),
            TurnEnded(turn_id=TURN_2, reason="completed", steps=2),
            SessionEnded(reason="completed"),
        )
    )

    assert "stopped" not in transcript
    lines = transcript.splitlines()
    assert lines[0] == (
        f"-- waiting for the model server ({LOST}): 1 step, 1,000 in / 100 out tokens, 2.0 s so far"
    )
    # One end line for the whole task: its steps, tokens and time (waits included).
    assert lines[-1] == "-- done: 3 steps, 6,000 in / 600 out tokens, 8.0 s"
    assert sum(line.startswith("-- done") for line in lines) == 1
    assert any("checking again in 30 s" in note for note in notes)


def test_an_outage_nobody_waits_for_is_a_stop() -> None:
    transcript, _ = render(*outage(SessionEnded(reason="limit")))

    assert transcript == (
        f"-- stopped (provider_unavailable): {LOST}: 1 step, 1,000 in / 100 out tokens, 2.0 s\n"
    )


def test_a_wait_that_gives_up_ends_as_a_stop_after_saying_it_waited() -> None:
    transcript, _ = render(*outage(waiting(), waiting(), waiting("model.gave_up")))

    lines = transcript.splitlines()
    assert len(lines) == 2  # the wait is announced once per outage
    assert lines[0].startswith("-- waiting for the model server")
    assert lines[1].startswith("-- stopped (provider_unavailable)")


def test_a_new_turn_after_an_outage_is_not_counted_with_it() -> None:
    # A turn for a new message (no `continues`) is not a continuation: the outage is
    # reported as a stop and the new turn counts on its own.
    transcript, _ = render(
        *outage(
            TurnStarted(turn_id=TURN_2),
            response(1, input_tokens=2_000, output_tokens=200),
            TurnEnded(turn_id=TURN_2, reason="completed", steps=1),
        )
    )

    lines = transcript.splitlines()
    assert lines[0].startswith("-- stopped (provider_unavailable)")
    assert lines[1] == "-- done: 1 step, 2,000 in / 200 out tokens, 2.0 s"


def test_the_outage_line_machine_implements_its_table() -> None:
    assert_transition_table(new_outage_line, OUTAGE_LINE_TRANSITIONS)


# --- the error of an outage the run waits out (#131) ------------------------------------

UNREACHABLE = "model server unreachable (ConnectError: All connection attempts failed)"


def unreachable() -> list[Event]:
    """The engine's order: the (non-fatal) error, then the turn's end."""
    return [
        TurnStarted(turn_id=TURN),
        response(1, input_tokens=1_000, output_tokens=100),
        ErrorEvent(
            code="provider.unavailable", message=UNREACHABLE, error_type="ProviderUnavailable"
        ),
        TurnEnded(turn_id=TURN, reason="provider_unavailable", steps=1, detail=UNREACHABLE),
    ]


def test_a_run_that_recovers_prints_no_error_line() -> None:
    transcript, notes = render(
        *unreachable(),
        waiting(),
        WarningEvent(code="model.back", message="back after 1 check(s)"),
        TurnStarted(turn_id=TURN_2, continues=TURN),
        response(1, input_tokens=2_000, output_tokens=200),
        TurnEnded(turn_id=TURN_2, reason="completed", steps=1),
        SessionEnded(reason="completed"),
    )

    assert transcript.splitlines()[-1].startswith("-- done:")
    assert not any(note.startswith("error:") for note in notes)
    assert notes[:3] == [
        f"warning: {UNREACHABLE}",
        "warning: the model server is not there; checking again in 30 s",
        "warning: back after 1 check(s)",
    ]


def test_an_outage_nobody_waits_for_still_prints_its_error() -> None:
    transcript, notes = render(*unreachable(), SessionEnded(reason="completed"))

    assert transcript.startswith("-- stopped (provider_unavailable)")
    assert notes == [f"error: {UNREACHABLE}"]


def test_an_outage_error_left_at_the_end_is_an_error() -> None:
    _, notes = render(*unreachable())

    assert notes == [f"error: {UNREACHABLE}"]


def test_a_fatal_or_other_error_is_never_held() -> None:
    _, notes = render(
        ErrorEvent(code="provider.unavailable", message="gone", fatal=True),
        ErrorEvent(code="trace.failed", message="disk full"),
    )

    assert notes == ["error: gone", "error: disk full"]


def test_the_jsonl_stream_keeps_the_outage_error_as_a_non_fatal_error() -> None:
    written: list[str] = []
    renderer = JsonlRenderer(written.append)
    for envelope in envelopes(*unreachable(), waiting()):
        renderer.handle(envelope)

    lines = [json.loads(line) for line in "".join(written).splitlines()]
    errors = [line for line in lines if line["type"] == "error"]
    assert len(errors) == 1
    assert errors[0]["code"] == "provider.unavailable"
    assert errors[0]["fatal"] is False
    assert [line["type"] for line in lines][-2:] == ["turn.ended", "warning"]
