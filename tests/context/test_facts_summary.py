"""Harness-tracked facts and the handoff summary (request and validation)."""

import pytest
from context_fixtures import SUMMARY_TEXT, assistant, lines, result, tool_call, user

from atrox.context import (
    SUMMARY_SECTIONS,
    FactRules,
    HarnessFacts,
    ToolOutputLedger,
    extract_facts,
    installed_packages,
    parse_summary,
    summary_instruction,
)
from atrox.core import CompactionError, Message
from atrox.providers import estimate_text_tokens

# --- packages -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("pip install -q requests 'numpy>=1.26'", ("pip: requests", "pip: numpy>=1.26")),
        ("python3 -m pip install --upgrade pip setuptools", ("pip: pip", "pip: setuptools")),
        ("pip install -r requirements.txt", ("pip: -r requirements.txt",)),
        ("pip install -e . --index-url https://example.test/simple", ("pip: -e .",)),
        ("uv pip install ruff && uv add httpx --group dev", ("pip: ruff", "uv: httpx")),
        (
            "sudo apt-get update -qq && sudo apt-get install -y -qq git curl",
            ("apt: git", "apt: curl"),
        ),
        ("DEBIAN_FRONTEND=noninteractive apt install -y jq", ("apt: jq",)),
        ("npm install --silent", ("npm: (project dependencies)",)),
        ("npm i -D typescript@5 > /dev/null 2>&1", ("npm: typescript@5",)),
        ("cd app; yarn add react | tail -n 3", ("yarn: react",)),
        ("cargo add serde --features derive", ("cargo: serde",)),
        (
            "/usr/bin/pip3 install flask\ngo install example.test/x/tool@latest",
            ("pip: flask", "go: example.test/x/tool@latest"),
        ),
        ("pip install 'unbalanced", ("pip: 'unbalanced",)),
        ("pip --version && echo pip install nothing", ()),
        ("pip uninstall -y requests", ()),
        ("pytest -q", ()),
        ("", ()),
    ],
)
def test_packages_are_read_from_install_commands(command: str, expected: tuple[str, ...]) -> None:
    assert installed_packages(command) == expected


# --- extraction ---------------------------------------------------------------------


def worked() -> list[Message]:
    """A history that touches files, installs packages and keeps a todo list."""
    footer = (
        "[output truncated: 400 lines, 9000 bytes, ~3000 tokens in full. Full output: "
        "/workspace/.agent/logs/out/o_test.log (long lines were shortened).]"
    )
    return [
        user("Build the service."),
        assistant("", tool_call("c1", "read", path="README.md")),
        result("c1", "readme text"),
        assistant("", tool_call("c2", "write", path="src/app.py", content="x = 1\n")),
        result("c2", "wrote src/app.py"),
        assistant("", tool_call("c3", "bash", command="pip install -q flask")),
        result("c3", "[no output]"),
        assistant("", tool_call("c4", "bash", command="pip install -q notapackage")),
        result("c4", "[exit 1]\nERROR: No matching distribution found"),
        assistant("", tool_call("c5", "edit", path="src/app.py", old_text="1", new_text="2")),
        result("c5", "edit failed: old_text not found", is_error=True),
        assistant("", tool_call("c6", "edit", path="src/util.py", old_text="a", new_text="b")),
        result("c6", "edited"),
        assistant(
            "",
            tool_call(
                "c7",
                "todo",
                todos=[
                    {"content": "write  the app", "status": "completed"},
                    {"content": "add tests", "status": "in_progress"},
                    {"content": "document", "status": "pending"},
                ],
            ),
        ),
        result("c7", "Todos (1/3 completed)"),
        assistant("", tool_call("c8", "bash", command="pytest -q")),
        result("c8", lines(5) + "\n" + footer),
        assistant("", tool_call("c9", "read", path="src/app.py")),
        result("c9", "x = 1"),
        assistant("", tool_call("c10", "read", path="docs/api.md")),
        result("c10", "api"),
    ]


def test_facts_are_read_from_successful_tool_calls() -> None:
    facts = extract_facts(worked())

    assert facts.files_changed == ("src/app.py", "src/util.py")
    # A file that was also changed is not listed again as read.
    assert facts.files_read == ("README.md", "docs/api.md")
    # The failed install installed nothing.
    assert facts.packages == ("pip: flask",)
    assert facts.todos == ("[x] write the app", "[>] add tests", "[ ] document")
    assert facts.outputs == ("/workspace/.agent/logs/out/o_test.log (bash pytest -q)",)
    assert not facts.empty


def test_the_ledger_adds_spill_paths_of_short_outputs_and_real_exit_codes() -> None:
    history = worked()
    ledger = ToolOutputLedger()
    ledger.record("c3", "[no output]", exit_code=1, spill_path="/workspace/.agent/logs/out/o3.log")

    facts = extract_facts(history, ledger=ledger)

    assert facts.packages == ()  # the ledger says the install failed
    assert facts.outputs == (
        "/workspace/.agent/logs/out/o3.log (bash pip install -q flask)",
        "/workspace/.agent/logs/out/o_test.log (bash pytest -q)",
    )


def test_masked_results_still_give_their_facts() -> None:
    history: list[Message] = [
        user("task"),
        assistant("", tool_call("a", "bash", command="pip install -q rich")),
        result("a", "[output of bash pip install -q rich: 3 lines, exit 0 → /w/o/a.log]"),
        assistant("", tool_call("b", "bash", command="pip install -q nope")),
        result("b", "[output of bash pip install -q nope: 9 lines, exit 1 → /w/o/b.log]"),
    ]

    facts = extract_facts(history)

    assert facts.packages == ("pip: rich",)
    assert facts.outputs == (
        "/w/o/a.log (bash pip install -q rich)",
        "/w/o/b.log (bash pip install -q nope)",
    )


def test_an_empty_history_has_no_facts() -> None:
    facts = extract_facts([user("hello")])

    assert facts.empty
    assert facts.render() == ""
    assert facts == HarnessFacts()


def test_odd_arguments_are_ignored_not_fatal() -> None:
    history: list[Message] = [
        user("task"),
        assistant("", tool_call("a", "write", path=7), tool_call("b", "todo", todos="all of it")),
        result("a", "ok"),
        result("b", "ok"),
        assistant("", tool_call("c", "todo", todos=[{"content": " ", "status": "pending"}, 3])),
        result("c", "ok"),
        result("orphan", "no call for this one"),
    ]

    facts = extract_facts(history)

    assert facts.files_changed == ()
    assert facts.todos == ("(the list was cleared)",)


def test_lists_are_capped_keeping_the_newest() -> None:
    history: list[Message] = [user("task")]
    for number in range(8):
        history += [
            assistant("", tool_call(f"w{number}", "write", path=f"f{number}.py", content="")),
            result(f"w{number}", "ok"),
        ]
    history += [
        assistant("", tool_call("again", "edit", path="f1.py", old_text="a", new_text="b")),
        result("again", "ok"),
    ]

    facts = extract_facts(history, rules=FactRules(max_files_changed=3))

    assert facts.files_changed == ("f6.py", "f7.py", "f1.py")


# --- carried across compactions -----------------------------------------------------


def test_facts_survive_rendering_and_parsing() -> None:
    facts = extract_facts(worked())

    text = facts.render()

    assert HarnessFacts.parse(text) == facts
    assert text.splitlines()[:3] == [
        "Files changed (written or edited), most recent last:",
        "- src/app.py",
        "- src/util.py",
    ]
    assert "- pip: flask" in text
    assert "- [>] add tests" in text
    # Deterministic: the same history gives the same bytes.
    assert extract_facts(worked()).render() == text


def test_newer_facts_are_merged_into_earlier_ones() -> None:
    earlier = HarnessFacts(
        files_changed=("a.py", "b.py"),
        files_read=("notes.md", "c.py"),
        packages=("pip: flask", "apt: git"),
        todos=("[ ] one",),
        outputs=("/o/1.log (bash make)",),
    )
    newer = HarnessFacts(
        files_changed=("a.py", "c.py"),
        files_read=("d.py",),
        packages=("pip: rich", "pip: flask"),
        outputs=("/o/2.log (bash pytest)",),
    )

    merged = earlier.merged(newer)

    assert merged.files_changed == ("b.py", "a.py", "c.py")
    assert merged.files_read == ("notes.md", "d.py")  # c.py is now a changed file
    assert merged.packages == ("pip: flask", "apt: git", "pip: rich")
    assert merged.todos == ("[ ] one",)  # no newer list: the old one stands
    assert merged.outputs == ("/o/1.log (bash make)", "/o/2.log (bash pytest)")
    assert merged.render().count("- pip: flask, rich") == 1
    assert earlier.merged(HarnessFacts(todos=("[x] one",))).todos == ("[x] one",)


def test_a_damaged_facts_block_gives_fewer_facts_not_an_error() -> None:
    text = (
        "noise\nFiles read, most recent last:\n- a.py\nnot an item\n- stray\n"
        "Packages installed:\n- broken"
    )

    facts = HarnessFacts.parse(text)

    assert facts.files_read == ("a.py",)
    assert facts.packages == ()


# --- the summary request ------------------------------------------------------------


def test_the_first_request_asks_for_a_summary_with_the_eight_sections() -> None:
    text = summary_instruction(update=False, max_tokens=1_500, note_prefix="[system note] ")

    assert text.startswith("[system note] The context window is almost full")
    assert "Write a handoff summary" in text
    assert "Update that summary" not in text
    assert "do not call any tool" in text
    positions = [text.index(f"## {title}\n") for title in SUMMARY_SECTIONS]
    assert positions == sorted(positions)
    assert SUMMARY_SECTIONS == (
        "Goal",
        "Done",
        "Current state",
        "Decisions",
        "Errors & dead ends",
        "Next steps",
        "Key references",
        "File findings",
    )
    assert "these 8 headings" in text
    assert "what the file is for" in text
    assert "about 900 words" in text
    # Deterministic.
    assert text == summary_instruction(update=False, max_tokens=1_500, note_prefix="[system note] ")


def test_with_an_earlier_summary_the_request_asks_for_an_update() -> None:
    text = summary_instruction(update=True, max_tokens=600)

    assert "Update that summary" in text
    assert "complete updated summary" in text
    assert "Write a handoff summary" not in text
    assert "about 350 words" in text


# --- validation ---------------------------------------------------------------------


def parse(text: str, cap: int = 1_500) -> str:
    return parse_summary(text, max_tokens=cap, estimate_tokens=estimate_text_tokens).text


def test_a_complete_summary_is_accepted_and_laid_out() -> None:
    text = parse("Here is the summary.\n\n" + SUMMARY_TEXT)

    assert text.startswith("## Goal\nMake the test suite")
    assert [line[3:] for line in text.splitlines() if line.startswith("## ")] == list(
        SUMMARY_SECTIONS
    )
    assert "Here is the summary" not in text
    assert parse(text) == text  # a fixed point


def test_other_heading_styles_and_names_are_recognised() -> None:
    text = parse(
        "**Goal**: ship the parser fix, tests green\n"
        "### 2. Progress\n- lexer fixed\n"
        "Current state:\nfailing: 2\nErrors: 2 left in the grammar tests\n"
        "__Decisions & rationale__\n(nothing)\n"
        "# Errors and dead ends\n- parsy cannot be installed\n"
        "6) Pending / next steps\n1. fix precedence\n"
        "KEY REFERENCES\n- grammar.py:120\n"
        "Findings per file:\n- grammar.py: the grammar; precedence at l.120\n"
    )

    assert "## Goal\nship the parser fix, tests green" in text
    assert "## Done\n- lexer fixed" in text
    # A line with text after the colon and no heading mark is body text.
    assert "## Current state\nfailing: 2\nErrors: 2 left in the grammar tests" in text
    assert "## Decisions\n(nothing)" in text
    assert "## Next steps\n1. fix precedence" in text
    assert "## Key references\n- grammar.py:120\n\n" in text
    assert text.endswith("## File findings\n- grammar.py: the grammar; precedence at l.120")


def test_a_missing_section_is_rejected_by_name() -> None:
    without = SUMMARY_TEXT.replace("## Decisions\n", "").replace("## Key references\n", "")

    with pytest.raises(CompactionError, match="missing the sections Decisions, Key references"):
        parse(without)
    with pytest.raises(CompactionError, match=r"missing the section Goal$"):
        parse(SUMMARY_TEXT.replace("## Goal\n", "Aim\n"))


def test_an_empty_or_free_form_answer_is_rejected() -> None:
    with pytest.raises(CompactionError, match="missing the sections Goal, Done"):
        parse("I fixed the lexer and will now continue with the grammar.")
    skeleton = "\n".join(f"## {title}\n(nothing)" for title in SUMMARY_SECTIONS)
    with pytest.raises(CompactionError, match="no content"):
        parse(skeleton)


def test_a_summary_far_over_the_cap_is_rejected() -> None:
    bloated = SUMMARY_TEXT.replace("## Done\n", "## Done\n" + lines(400) + "\n")

    with pytest.raises(CompactionError, match=r"too long: about \d+ tokens, the limit is 1500"):
        parse(bloated)
    assert parse(SUMMARY_TEXT, cap=200)  # up to twice the cap is tolerated (estimates)
    with pytest.raises(CompactionError, match="too long"):
        parse(SUMMARY_TEXT, cap=60)


def test_a_section_written_twice_is_joined() -> None:
    text = parse(SUMMARY_TEXT + "\n## Done\n- also fixed the docs\n")

    done = text.split("## Done\n")[1].split("\n\n## ")[0]
    assert done.startswith("- Fixed the off-by-one")
    assert done.endswith("- also fixed the docs")
