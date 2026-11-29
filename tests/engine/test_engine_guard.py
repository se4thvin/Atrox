"""Loop guard, repeated-text detection, verify tracking and the prompt prefix."""

import pytest
from engine_fixtures import simple_spec

from atrox.core import ToolCallId, ToolCallPart, ToolResult
from atrox.engine import (
    DEFAULT_SYSTEM_PROMPT,
    NOTE_PREFIX,
    EmptySlot,
    GuardAction,
    LoopGuard,
    RepetitionDetector,
    StaticSlot,
    VerifyTracker,
    build_prefix,
    call_signature,
)
from atrox.engine.guard import (
    GuardFinding,
    empty_response_note,
    loop_guard_note,
    repetition_note,
    truncated_response_note,
    verify_note,
)
from atrox.providers import estimate_request_tokens
from atrox.tools import default_registry


def part(name: str, arguments: str, parsed: dict[str, object] | None) -> ToolCallPart:
    return ToolCallPart(id=ToolCallId("c"), name=name, arguments=arguments, parsed=parsed)


OK = ToolResult.ok("same output")


# --- LoopGuard ------------------------------------------------------------------------


def test_signature_ignores_key_order_and_whitespace() -> None:
    first = part("grep", '{"pattern": "x", "path": "."}', {"pattern": "x", "path": "."})
    second = part("grep", '{"path":".","pattern":"x"}', {"path": ".", "pattern": "x"})
    other = part("grep", '{"pattern": "y"}', {"pattern": "y"})

    assert call_signature(first) == call_signature(second)
    assert call_signature(first) != call_signature(other)
    assert call_signature(first) != call_signature(
        part("glob", "{}", {"pattern": "x", "path": "."})
    )


def test_unparsed_calls_are_compared_by_their_raw_text() -> None:
    assert call_signature(part("bash", "{oops", None)) == call_signature(
        part("bash", "{oops", None)
    )
    assert call_signature(part("bash", "{oops", None)) != call_signature(part("bash", "{oop", None))
    # Arguments that cannot be serialised canonically fall back to the raw text too.
    weird = part("bash", '{"n": NaN}', {"n": float("nan")})
    assert call_signature(weird) == 'bash\x00{"n": NaN}'


def test_nudge_at_three_and_stop_at_five() -> None:
    guard = LoopGuard()
    call = part("bash", "{}", {"command": "ls"})

    findings = [guard.record(call, OK) for _ in range(6)]

    assert findings[:2] == [None, None]
    assert findings[2] == GuardFinding("identical_call", 3, GuardAction.NUDGE, "bash")
    assert findings[3] is None  # one nudge, not one per repetition
    assert findings[4] == GuardFinding("identical_call", 5, GuardAction.STOP, "bash")
    assert findings[5] == GuardFinding("identical_call", 6, GuardAction.STOP, "bash")


def test_a_different_result_or_different_arguments_is_not_a_repetition() -> None:
    guard = LoopGuard()
    call = part("bash", "{}", {"command": "pytest"})

    assert all(guard.record(call, ToolResult.ok(f"{n} failed")) is None for n in range(10))
    assert all(
        guard.record(part("bash", "{}", {"command": f"echo {n}"}), OK) is None for n in range(10)
    )


def test_alternating_between_two_dead_ends_is_caught() -> None:
    guard = LoopGuard()
    one, two = part("bash", "{}", {"command": "a"}), part("bash", "{}", {"command": "b"})

    actions = []
    for _ in range(5):
        for call in (one, two):
            finding = guard.record(call, OK)
            actions.append(None if finding is None else finding.action)

    assert actions.count(GuardAction.NUDGE) == 2
    assert actions[8:] == [GuardAction.STOP, GuardAction.STOP]


def test_repetitions_far_apart_fall_out_of_the_window() -> None:
    guard = LoopGuard(nudge_after=2, stop_after=3)  # window: 9 calls
    status = part("bash", "{}", {"command": "git status"})

    for round_ in range(4):
        assert guard.record(status, OK) is None
        for n in range(9):
            other = part("read", "{}", {"path": f"{round_}/{n}"})
            assert guard.record(other, ToolResult.ok(f"{round_}/{n}")) is None


def test_identical_errors_are_counted_across_arguments() -> None:
    guard = LoopGuard()
    error = ToolResult.error("old_text not found")

    findings = [
        guard.record(part("edit", "{}", {"path": "a", "old_text": str(n)}), error) for n in range(5)
    ]

    assert findings[2] == GuardFinding("identical_error", 3, GuardAction.NUDGE, "edit")
    assert findings[4] == GuardFinding("identical_error", 5, GuardAction.STOP, "edit")
    # The same text from another tool, or as a success, is something else.
    assert guard.record(part("write", "{}", {"n": 1}), error) is None
    assert guard.record(part("edit", "{}", {"n": 2}), ToolResult.ok("old_text not found")) is None


def test_a_stop_wins_over_a_nudge_and_reset_forgets() -> None:
    guard = LoopGuard(nudge_after=2, stop_after=3)
    error = ToolResult.error("boom")
    same = part("x", "{}", {"a": 1})

    guard.record(part("x", "{}", {"a": 0}), error)
    guard.record(same, error)  # errors: 2 (nudge), calls: 1
    finding = guard.record(same, error)  # errors: 3 (stop), calls: 2 (nudge)

    assert finding == GuardFinding("identical_error", 3, GuardAction.STOP, "x")
    guard.reset()
    assert guard.record(same, error) is None


@pytest.mark.parametrize(("nudge", "stop"), [(1, 5), (3, 3), (5, 3)])
def test_thresholds_must_be_ordered(nudge: int, stop: int) -> None:
    with pytest.raises(ValueError, match="nudge_after"):
        LoopGuard(nudge, stop)


# --- RepetitionDetector ---------------------------------------------------------------


def feed(detector: RepetitionDetector, text: str, chunk: int = 7) -> int | None:
    """Feed ``text`` in small pieces; return how many characters went in before it fired."""
    for start in range(0, len(text), chunk):
        if detector.feed(text[start : start + chunk]):
            return start + chunk
    return None


@pytest.mark.parametrize(
    "unit",
    [
        "x",
        "ha",
        "I will now fix the bug. ",
        "Let me check the file again.\n",
        "The quick brown fox jumps over the lazy dog and then does it all over again, " * 3,
    ],
)
def test_a_repeated_unit_is_detected(unit: str) -> None:
    text = "Some normal introduction first. " + unit * max(400, 2000 // len(unit))
    fired = feed(RepetitionDetector(), text)

    assert fired is not None
    assert fired < 800 + 7 * len(unit) + 200


def test_normal_text_is_not_a_loop() -> None:
    prose = " ".join(
        f"Sentence number {n} says something about topic {n * 7 % 13}." for n in range(400)
    )
    code = "\n".join(f"    result_{n} = compute(value_{n}, offset={n % 5})" for n in range(300))
    table = "\n".join(f"| row {n} | {n * n} | ok |" for n in range(300))

    for text in (prose, code, table):
        assert feed(RepetitionDetector(), text) is None


def test_short_repetitions_are_tolerated() -> None:
    rule = "-" * 300 + "\n" + "=" * 300 + "\n"
    listing = "- item\n" * 40  # 280 characters
    paragraph = "This paragraph is said three times, which a model may do. " * 3

    for text in (rule, listing, paragraph, rule + listing + paragraph):
        assert feed(RepetitionDetector(), "Intro. " + text + " And a normal ending.") is None


def test_thresholds_are_configurable_and_checked() -> None:
    eager = RepetitionDetector(min_chars=64, min_repeats=3, max_period=8)

    assert feed(eager, "abc" * 60) is not None
    assert (
        feed(RepetitionDetector(min_chars=64, min_repeats=3, max_period=8), "0123456789" * 60)
        is None
    )
    with pytest.raises(ValueError, match="min_repeats"):
        RepetitionDetector(min_repeats=1)


# --- VerifyTracker --------------------------------------------------------------------


def test_edits_stay_unverified_until_a_command_runs() -> None:
    tracker = VerifyTracker()

    tracker.record("read", ToolResult.ok("..."))
    assert list(tracker.unverified) == []
    tracker.record("write", ToolResult.ok("Created a.py", path="a.py"))
    tracker.record("edit", ToolResult.ok("Edited b.py", path="b.py"))
    tracker.record("edit", ToolResult.ok("Edited a.py", path="a.py"))
    tracker.record("edit", ToolResult.error("no match", path="c.py"))
    tracker.record("grep", ToolResult.ok("..."))
    assert list(tracker.unverified) == ["a.py", "b.py"]
    tracker.record("bash", ToolResult.ok("[exit 1]\n2 failed"))
    assert list(tracker.unverified) == []


def test_reading_an_edited_file_back_checks_that_file_only() -> None:
    tracker = VerifyTracker()
    tracker.record("write", ToolResult.ok("Created", path="a.md"))
    tracker.record("write", ToolResult.ok("Created", path="b.md"))

    tracker.record("read", ToolResult.ok("1\tx", path="other.md"))
    tracker.record("read", ToolResult.error("not found", path="a.md"))
    tracker.record("grep", ToolResult.ok("a.md:1:x", path="a.md"))
    assert list(tracker.unverified) == ["a.md", "b.md"]
    tracker.record("read", ToolResult.ok("1\tx", path="a.md"))
    assert list(tracker.unverified) == ["b.md"]
    tracker.record("edit", ToolResult.ok("Edited", path="a.md"))  # changed again
    assert list(tracker.unverified) == ["b.md", "a.md"]


def test_one_reminder_per_turn() -> None:
    tracker = VerifyTracker()
    assert list(tracker.take_reminder()) == []

    tracker.record("write", ToolResult.ok("Created", path="a.py"))
    assert list(tracker.take_reminder()) == ["a.py"]
    assert list(tracker.take_reminder()) == []
    tracker.reset()
    assert list(tracker.unverified) == []
    tracker.record("write", ToolResult.ok("Created"))  # no path in the metadata
    assert list(tracker.take_reminder()) == ["write"]


def test_tool_sets_are_configurable() -> None:
    tracker = VerifyTracker(edit_tools=frozenset({"patch"}), check_tools=frozenset({"run_tests"}))

    tracker.record("write", ToolResult.ok("x", path="a"))
    assert list(tracker.unverified) == []
    tracker.record("patch", ToolResult.ok("x", path="a"))
    tracker.record("bash", ToolResult.ok("x"))
    assert list(tracker.unverified) == ["a"]
    tracker.record("run_tests", ToolResult.ok("x"))
    assert list(tracker.unverified) == []


# --- notes ----------------------------------------------------------------------------


def test_every_note_is_marked_as_coming_from_the_harness() -> None:
    finding = GuardFinding("identical_call", 3, GuardAction.NUDGE, "bash")
    all_notes = [
        loop_guard_note(finding),
        loop_guard_note(GuardFinding("identical_error", 4, GuardAction.NUDGE, "edit")),
        repetition_note(),
        truncated_response_note(reasoning_only=True),
        truncated_response_note(reasoning_only=False),
        empty_response_note(),
        verify_note(("a.py",)),
    ]

    assert all(note.startswith(NOTE_PREFIX) for note in all_notes)
    assert len(set(all_notes)) == len(all_notes)
    assert "`edit` has now failed 4 times" in all_notes[1]
    listed = verify_note(tuple(f"f{n}.py" for n in range(8)))
    assert "f0.py, f1.py, f2.py, f3.py, f4.py and 3 more" in listed


# --- prompt prefix --------------------------------------------------------------------


def test_the_prefix_is_deterministic_and_has_no_changing_values() -> None:
    specs = default_registry().specs()

    first, second = build_prefix(specs), build_prefix(default_registry().specs())

    assert first == second
    assert first.serialized() == second.serialized()
    assert first.fingerprint() == second.fingerprint()
    assert len(first.fingerprint()) == 64
    assert first.system.text == DEFAULT_SYSTEM_PROMPT.strip() + "\n"
    assert [spec.name for spec in first.tools] == list(default_registry().names)
    assert first.request(()) == (first.system,)


def test_the_default_prompt_covers_what_a_local_model_must_know() -> None:
    prompt = DEFAULT_SYSTEM_PROMPT

    for needle in (
        "/workspace",
        "pip install -q",
        "apt-get -qq",
        "Verify your work",
        "log file",
        "`offset`",
        "without a tool call",
        "Never repeat the same call",
    ):
        assert needle in prompt
    # Prefix budget (docs/DESIGN.md section 5): system prompt + tools <= ~5K tokens.
    prefix = build_prefix(default_registry().specs())
    assert estimate_request_tokens((prefix.system,), prefix.tools) < 3500


def test_slots_are_added_only_when_they_have_text() -> None:
    specs = (simple_spec("probe"),)
    bare = build_prefix(specs, system_prompt="Be brief.")

    assert bare.system.text == "Be brief.\n"
    assert build_prefix(specs, system_prompt="Be brief.", agents_md=EmptySlot()) == bare
    assert build_prefix(specs, system_prompt="Be brief.", memory_index=StaticSlot("  \n")) == bare
    full = build_prefix(
        specs,
        system_prompt="Be brief.\n\n",
        agents_md=StaticSlot("Use tabs.\n"),
        memory_index=StaticSlot("- notes/build.md: how to build"),
    )
    assert full.system.text == (
        "Be brief.\n\n"
        "# Project instructions (AGENTS.md)\n\nUse tabs.\n\n"
        "# Memory index\n\n- notes/build.md: how to build\n"
    )
    assert full.fingerprint() != bare.fingerprint()


def test_the_fingerprint_covers_the_tools_but_not_their_annotations() -> None:
    plain = simple_spec("probe")
    annotated = plain.model_copy(update={"annotations": {"readOnlyHint": True}})
    reworded = plain.model_copy(update={"description": "Another description."})

    base = build_prefix((plain,), system_prompt="p").fingerprint()
    assert build_prefix((annotated,), system_prompt="p").fingerprint() == base
    assert build_prefix((reworded,), system_prompt="p").fingerprint() != base
    assert build_prefix((plain, simple_spec("b")), system_prompt="p").fingerprint() != base


def test_the_skills_slot_sits_between_the_instructions_and_the_memory_index() -> None:
    specs = (simple_spec("probe"),)

    full = build_prefix(
        specs,
        system_prompt="Be brief.",
        agents_md=StaticSlot("Use tabs."),
        memory_index=StaticSlot("- notes/build.md: how to build"),
        skills=StaticSlot("- pdf-forms: Fills PDF forms."),
    )

    assert full.system.text == (
        "Be brief.\n\n"
        "# Project instructions (AGENTS.md)\n\nUse tabs.\n\n"
        "# Skills\n\n- pdf-forms: Fills PDF forms.\n\n"
        "# Memory index\n\n- notes/build.md: how to build\n"
    )
    assert build_prefix(specs, system_prompt="Be brief.", skills=EmptySlot()).system.text == (
        "Be brief.\n"
    )
