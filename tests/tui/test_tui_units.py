"""The parts of the terminal UI that need no terminal: parsing, history, figures, views."""

import io
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from rich.console import Console

from atrox.core import IllegalTransition, SessionId, TurnId, Usage
from atrox.engine import LOOP_MACHINE_NAME
from atrox.events import (
    ContextBudgetUpdated,
    Envelope,
    Event,
    ModelResponseComplete,
    ModelTextDelta,
    ModelTimings,
    PolicyModeChanged,
    SessionTainted,
    StateChanged,
)
from atrox.safety import Action, ApprovalPrompt
from atrox.tui.approval import action_view
from atrox.tui.commands import COMMANDS, complete_command, find_context, parse_command
from atrox.tui.diff import call_view, diff_lines, lexer_for
from atrox.tui.history import InputHistory
from atrox.tui.mentions import WorkspaceIndex, rank
from atrox.tui.model import SANDBOX_MACHINE_NAME, StatusModel, taint_label
from atrox.tui.state import UI_TRANSITIONS, UiState, new_ui_machine
from atrox.tui.statusbar import gauge, status_line
from atrox.tui.text import clean, display_path, format_duration, format_tokens, one_line
from atrox.tui.theme import DARK, LIGHT, choose_palette, palette_named

_T0 = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)


def envelope(event: Event, seq: int = 1, after_s: float = 0.0) -> Envelope:
    return Envelope(
        session_id=SessionId("ses_test"),
        seq=seq,
        ts=_T0 + timedelta(seconds=after_s),
        event=event,
    )


def estimated(status: StatusModel) -> bool:
    return status.speed_estimated


def plain(renderable: object, width: int = 100) -> str:
    console = Console(file=io.StringIO(), width=width, record=True, color_system=None)
    console.print(renderable)
    return console.export_text()


# --- the UI's state machine ------------------------------------------------------------


def test_every_legal_ui_transition_works_and_every_other_raises() -> None:
    for start, targets in UI_TRANSITIONS.items():
        for target in UiState:
            machine = new_ui_machine()
            path = {
                UiState.IDLE: [],
                UiState.RUNNING: [UiState.RUNNING],
                UiState.STOPPING: [UiState.RUNNING, UiState.STOPPING],
                UiState.CANCELLING: [UiState.RUNNING, UiState.STOPPING, UiState.CANCELLING],
                UiState.WAITING: [UiState.RUNNING, UiState.WAITING],
                UiState.CLOSED: [UiState.CLOSED],
            }[start]
            for step in path:
                machine.transition(step)
            assert machine.state is start
            if target in targets:
                machine.transition(target)
                assert machine.state is target
            else:
                with pytest.raises(IllegalTransition):
                    machine.transition(target)


# --- slash commands and completion ----------------------------------------------------


def test_parse_command_recognises_commands_but_not_paths() -> None:
    assert parse_command("/help") == ("help", "")
    assert parse_command("  /mode plan ") == ("mode", "plan")
    assert parse_command("/frobnicate x") == ("frobnicate", "x")
    assert parse_command("/usr/bin/env is missing") is None
    assert parse_command("hello /help") is None


def test_every_command_of_the_issue_exists() -> None:
    names = {command.name for command in COMMANDS}
    wanted = {"help", "compact", "undo", "rewind", "model", "mcp", "memory", "skills"}
    wanted |= {"sessions", "mode", "guardrails", "clear", "exit", "goal"}
    assert wanted <= names


def test_completion_contexts() -> None:
    command = find_context("/se", first_line=True)
    assert command is not None
    assert command.kind == "command"
    assert [entry.label for entry in complete_command(command)] == ["/sessions"]
    argument = find_context("/guardrails o", first_line=True)
    assert argument is not None
    assert [entry.label for entry in complete_command(argument)] == ["on", "off"]
    assert find_context("/help", first_line=False) is None
    mention = find_context("read @src/ma", first_line=False)
    assert mention is not None
    assert (mention.kind, mention.start, mention.query) == ("mention", 5, "src/ma")
    assert find_context("mail me@example", first_line=True) is None


def test_input_history_keeps_the_draft_and_skips_repeats() -> None:
    history = InputHistory(["a", "b", "b", ""])
    assert history.entries == ("a", "b")
    assert history.previous("draft") == "b"
    assert history.previous("ignored") == "a"
    assert history.previous("ignored") is None
    assert history.following() == "b"
    assert history.following() == "draft"
    assert history.following() is None


def test_input_history_is_bounded() -> None:
    history = InputHistory((str(n) for n in range(10)), limit=3)
    assert history.entries == ("7", "8", "9")


# --- mentions -----------------------------------------------------------------------------


def test_rank_prefers_file_names() -> None:
    assert rank("src/main.py", "main") == 0
    assert rank("src/main.py", "src") == 1
    assert rank("src/domain.py", "main") == 2
    assert rank("main/x.py", "in/x") == 3
    assert rank("src/main.py", "smp") == 4
    assert rank("src/main.py", "zz") == -1


def test_workspace_index_skips_noise_and_is_bounded(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "HEAD").write_text("x", encoding="utf-8")
    (tmp_path / "node_modules" / "pkg").mkdir(parents=True)
    (tmp_path / "src").mkdir()
    for n in range(5):
        (tmp_path / "src" / f"m{n}.py").write_text("", encoding="utf-8")
    index = WorkspaceIndex(tmp_path)
    index.refresh()
    assert "src/" in index.entries
    assert not any(entry.startswith((".git", "node_modules")) for entry in index.entries)
    assert [c.replacement for c in index.complete("m3")] == ["@src/m3.py "]
    small = WorkspaceIndex(tmp_path, max_entries=3)
    small.refresh()
    assert len(small.entries) == 3


# --- text helpers and views ------------------------------------------------------------


def test_clean_strips_terminal_control_characters() -> None:
    assert clean("a\x1b[2Jb\rc\x07\td\n") == "a[2Jbc\td\n"


def test_small_formatters() -> None:
    assert format_duration(400) == "0.4s"
    assert format_duration(125_000) == "2m 05s"
    assert format_tokens(812) == "812"
    assert format_tokens(6600) == "6.6k"
    assert format_tokens(1_200_000) == "1.2M"
    assert one_line("first\nsecond", 20) == "first …"
    assert one_line("x" * 30, 10) == "x" * 9 + "…"


def test_display_path_hides_the_home_directory(tmp_path: Path) -> None:
    assert display_path(tmp_path / "a" / "b", home=tmp_path) == "~/a/b"
    assert display_path(tmp_path, home=tmp_path) == "~"


def test_diff_of_an_edit() -> None:
    assert diff_lines("a\nb\nc", "a\nB\nc") == [" a", "-b", "+B", " c"]
    view = call_view(
        "edit", {"path": "x.py", "old_text": "b", "new_text": "B"}, DARK, max_lines=None
    )
    assert view is not None
    assert view.title == "x.py  +1 -1"
    assert lexer_for("x.py") == "python"
    assert lexer_for("Makefile") == "text"


def test_a_long_write_is_cut_with_a_count() -> None:
    content = "\n".join(f"line {n}" for n in range(50))
    view = call_view("write", {"path": "x.txt", "content": content}, DARK, max_lines=6)
    assert view is not None
    assert view.hidden == 44


def test_approval_view_shows_the_exact_payload() -> None:
    def prompt(action: Action) -> ApprovalPrompt:
        return ApprovalPrompt(approval_id="a1", action=action, rule_id="r", reason="why")

    shell = plain(action_view(prompt(Action("bash", {"command": "git push origin main"})), DARK))
    assert "git push origin main" in shell
    fetch = plain(
        action_view(
            prompt(Action("http_fetch", {"url": "https://example.com/x", "method": "post"})),
            DARK,
        )
    )
    assert "POST https://example.com/x" in fetch
    assert '"method": "post"' in fetch
    domain = plain(action_view(prompt(Action("api.example.com", kind="network_domain")), DARK))
    assert "api.example.com" in domain


# --- the status figures and line ------------------------------------------------------


def test_status_model_follows_the_events() -> None:
    status = StatusModel(model="m")
    assert status.apply(
        envelope(
            ContextBudgetUpdated(
                window_tokens=32000,
                prefix_tokens=2000,
                history_tokens=7500,
                history_budget_tokens=25000,
            )
        )
    )
    assert status.context_fraction == pytest.approx(9500 / 32000)
    assert status.compact_mark == pytest.approx((2000 + 0.8 * 25000) / 32000)
    status.apply(envelope(PolicyModeChanged(mode="plan", guardrails="off", by="user")))
    assert (status.mode, status.guardrails) == ("plan", False)
    status.apply(envelope(StateChanged(machine=SANDBOX_MACHINE_NAME, old="a", new="running")))
    assert status.sandbox_state == "running"
    status.apply(
        envelope(StateChanged(machine=LOOP_MACHINE_NAME, old="idle", new="awaiting_model"))
    )
    assert status.activity == "thinking"


def test_speed_is_estimated_while_streaming_and_measured_at_the_end() -> None:
    status = StatusModel(model="m")
    turn = TurnId("trn_1")
    status.apply(envelope(ModelTextDelta(turn_id=turn, step=1, text="x" * 40)))
    status.apply(envelope(ModelTextDelta(turn_id=turn, step=1, text="x" * 40), after_s=1.0))
    assert estimated(status)
    assert status.tokens_per_second == pytest.approx(20.0)
    done = ModelResponseComplete(
        turn_id=turn,
        step=1,
        finish_reason="stop",
        usage=Usage(input_tokens=1000, output_tokens=60, cached_input_tokens=900),
        timings=ModelTimings(total_ms=3000, first_token_ms=1000),
    )
    status.apply(envelope(done))
    assert not estimated(status)
    assert status.tokens_per_second == pytest.approx(30.0)
    assert status.cached_rate == pytest.approx(0.9)


def test_gauge_marks_the_compaction_threshold() -> None:
    filled, mark, empty = gauge(0.6, 0.8, width=10)
    assert mark == "┃"
    assert len(filled) == 8
    assert len(filled + mark + empty) == 10
    assert filled.count("━") == 5


def test_status_line_figures_and_badge() -> None:
    status = StatusModel(
        model="qwen3",
        prefix_tokens=10,
        history_tokens=10,
        history_budget_tokens=100,
        window_tokens=120,
        cached_rate=0.5,
    )
    status.tokens_per_second = 31.4
    line = status_line(status, DARK, width=140, busy=True, elapsed_s=4, queued=2).plain
    assert "4s" in line
    assert "2 queued" in line
    assert "cache 50%" in line
    assert "31 tok/s" in line
    assert "17% of 120" in line
    assert "GUARDRAILS OFF" not in line
    status.guardrails = False
    narrow = status_line(status, DARK, width=24, busy=False).plain
    assert narrow.startswith(" GUARDRAILS OFF ")
    assert len(narrow) <= 24


def test_themes() -> None:
    assert choose_palette({}) is DARK
    assert choose_palette({"ATROX_TUI_THEME": "Light"}) is LIGHT
    assert palette_named(LIGHT.name) is LIGHT
    assert palette_named("textual-dark") is DARK


def test_untrusted_content_shows_in_the_status_line() -> None:
    status = StatusModel(model="qwen3")
    assert "UNTRUSTED" not in status_line(status, DARK, width=140, busy=False).plain
    status.tainted = True
    assert "UNTRUSTED" in status_line(status, DARK, width=140, busy=False).plain


def test_a_taint_event_sets_the_source() -> None:
    status = StatusModel(model="qwen3")
    status.apply(
        envelope(SessionTainted(source_kind="mcp", source="mcp__web__fetch", detail="web page"))
    )
    assert (status.tainted, status.taint_source) == (True, "mcp: mcp__web__fetch")
    assert "UNTRUSTED" in status_line(status, DARK, width=160, busy=False).plain
    long = taint_label("workspace", "C:/Users/someone/projects/a-very-long-project-name")
    assert long == "workspace a-very-long-project-name"
    assert len(taint_label("mcp", "mcp__" + "x" * 80)) < 40


@pytest.mark.parametrize("width", [40, 50, 60, 80])
@pytest.mark.parametrize("guardrails", [True, False])
def test_the_taint_badge_always_fits(width: int, guardrails: bool) -> None:
    status = StatusModel(model="qwen3-coder-30b-a3b-instruct-q4_k_m", guardrails=guardrails)
    status.apply(
        envelope(
            SessionTainted(
                source_kind="workspace",
                source="C:/Users/someone/projects/some-long-project-directory-name",
                detail="the workspace is not trusted",
            )
        )
    )
    line = status_line(status, DARK, width=width, busy=True, elapsed_s=12).plain
    assert "UNTRUSTED" in line
    assert ("GUARDRAILS OFF" in line) is not guardrails
    assert len(line) <= width
