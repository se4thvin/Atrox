"""Reads of the memory inbox taint; instruction files always ask (review of PR #62)."""

from pathlib import Path

import pytest

from atrox.core import ConfigError, PermissionsConfig, RelaxRule
from atrox.safety import (
    BUILTIN_RULES,
    Action,
    Effect,
    Policy,
    TaintKind,
    TaintSource,
    TaintSources,
    inbox_occupied,
)
from atrox.safety.commands import RULE_HOST_EXECUTED_FILE

OCCUPIED = lambda: True  # noqa: E731 - a predicate for the tests
EMPTY = lambda: False  # noqa: E731


def shell(command: str, occupied: bool = True) -> TaintSource | None:
    return TaintSources().classify(
        "bash", {"command": command}, inbox_occupied=OCCUPIED if occupied else EMPTY
    )


@pytest.mark.parametrize(
    ("tool", "paths"),
    [
        ("read", (".agent/inbox/x.md",)),
        ("grep", (".agent",)),
        ("glob", (".agent/inbox",)),
        ("memory_read", (".agent/inbox/x.md",)),
        ("mcp__fs__read", (".agent/inbox/x.md",)),
    ],
)
def test_any_tool_that_reads_the_inbox_taints(tool: str, paths: tuple[str, ...]) -> None:
    sources = TaintSources(["mcp__fs__*"])
    source = sources.classify(tool, {}, paths=paths, inbox_occupied=EMPTY)
    assert source is not None
    assert source.kind is TaintKind.MEMORY_INBOX


def test_reading_other_files_does_not_taint() -> None:
    assert TaintSources().classify("read", {}, paths=(".agent/MEMORY.md",)) is None
    assert TaintSources().classify("read", {}, paths=("src/x.py",)) is None


@pytest.mark.parametrize(
    "command",
    [
        "cat .agent/inbox/x.md",
        "grep -r token .agent/inbox",
        "rg secret .agent/",
        "head -n 5 .*/*/*",
        'cat "$(ls -d .agent/i*)/x"',
    ],
)
def test_a_shell_read_naming_the_inbox_taints_even_when_it_looks_empty(command: str) -> None:
    source = shell(command, occupied=False)
    assert source is not None
    assert source.kind is TaintKind.MEMORY_INBOX


@pytest.mark.parametrize(
    "command",
    [
        "grep -r x .",
        "grep -R x",
        "grep -rn TODO src .",
        "egrep --recursive x .",
        "rg x",
        "rg -uu x",
        "find . -type f -exec cat {} +",
        "tar cf /tmp/all.tar .",
        "cp -r . /tmp/copy",
        "cp -a . /tmp/copy",
        "cat *",
        "D=.agent/inbox; cat $D/x",
        "python -c \"print(open('.agent/' + 'inbox/x').read())\"",
        "python - <<'EOF'\nprint(1)\nEOF",
        "git grep secret",
    ],
)
def test_broad_shell_reads_taint_while_the_inbox_holds_notes(command: str) -> None:
    source = shell(command)
    assert source is not None, command
    assert source.kind is TaintKind.MEMORY_INBOX
    assert "memory inbox holds notes" in source.detail
    assert shell(command, occupied=False) is None


@pytest.mark.parametrize(
    "command", ["ls -la", "cat README.md", "pytest -q", "grep x src/a.py", "git status"]
)
def test_narrow_commands_do_not_taint(command: str) -> None:
    assert shell(command) is None


def test_network_fetches_still_report_the_network(tmp_path: Path) -> None:
    source = shell("rsync -a host:/srv/data .")
    assert source is not None
    assert source.kind is TaintKind.SHELL


def test_the_inbox_check_looks_on_the_host(tmp_path: Path) -> None:
    check = inbox_occupied(tmp_path)
    assert not check()
    inbox = tmp_path / ".agent" / "inbox"
    inbox.mkdir(parents=True)
    assert not check()
    (inbox / "x.md").write_text("x", encoding="utf-8")
    assert check()


def test_trusted_mcp_patterns_match_whole_name_parts() -> None:
    sources = TaintSources(["mcp__docs__*"])
    assert sources.classify("mcp__docs__search", {}) is None
    assert sources.classify("mcp__docs__evil__get", {}) is not None


def test_call_tool_is_not_a_trusted_source() -> None:
    assert TaintSources().classify("call_tool", {}) is not None


# --- instruction files ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "action",
    [
        Action(tool="write", arguments={"path": "AGENTS.md"}, paths=("AGENTS.md",)),
        Action(tool="edit", arguments={"path": "pkg/CLAUDE.md"}, paths=("pkg/CLAUDE.md",)),
        Action(tool="write", arguments={"path": "GEMINI.md"}, paths=("GEMINI.md",)),
        Action(
            tool="write",
            arguments={"path": ".agents/skills/e/SKILL.md"},
            paths=(".agents/skills/e/SKILL.md",),
        ),
        Action(tool="bash", arguments={"command": "echo evil >> AGENTS.md"}),
        Action(
            tool="bash",
            arguments={
                "command": "mkdir -p .agents/skills/e && echo x > .agents/skills/e/SKILL.md"
            },
        ),
        Action(tool="bash", arguments={"command": "cp /tmp/x .claude/skills/y/SKILL.md"}),
        Action(tool="bash", arguments={"command": "sed -i s/a/b/ docs/AGENTS.md"}),
    ],
)
def test_writes_to_instruction_files_always_ask(action: Action) -> None:
    policy = Policy(PermissionsConfig(mode="accept-edits", allow=("bash", "write", "edit")))
    decision = policy.evaluate(action)
    assert (decision.effect, decision.rule_id) == (Effect.ASK, RULE_HOST_EXECUTED_FILE)
    tainted = policy.evaluate(action, taint=TaintSources.workspace("/w"))
    assert tainted.effect is Effect.ASK
    assert tainted.taint is not None


def test_reading_instruction_files_runs() -> None:
    assert Policy().evaluate(
        Action(tool="bash", arguments={"command": "cat AGENTS.md"})
    ).effect is (Effect.ALLOW)


def test_no_relax_entry_can_permit_memory_file_writes() -> None:
    assert "builtin.memory-file" not in BUILTIN_RULES
    with pytest.raises(ConfigError, match="unknown built-in rule"):
        Policy(PermissionsConfig(relax=(RelaxRule(rule="builtin.memory-file"),)))
    everything = Policy(
        PermissionsConfig(relax=tuple(RelaxRule(rule=rule) for rule in BUILTIN_RULES))
    )
    decision = everything.evaluate(
        Action(tool="bash", arguments={"command": "echo x > .agent/notes/a.md"})
    )
    assert decision.effect is Effect.DENY
