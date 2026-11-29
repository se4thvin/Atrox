"""The memory files under ``.agent/``: only the memory tools write them (issue #21)."""

import pytest

from atrox.core import PermissionsConfig, RelaxRule
from atrox.safety import Action, Effect, Policy
from atrox.safety.commands import RULE_MEMORY_FILE, RULE_MEMORY_INBOX_READ
from atrox.safety.paths import memory_file, memory_file_in_text, memory_inbox


def shell(command: str) -> Action:
    return Action(tool="bash", arguments={"command": command})


def tool(name: str, *paths: str, read_only: bool = False) -> Action:
    return Action(tool=name, arguments={"path": paths[0]}, read_only=read_only, paths=paths)


# --- paths ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        (".agent/notes/pref-tabs.md", ".agent/notes"),
        (".agent/notes", ".agent/notes"),
        (".agent/inbox/x.md", ".agent/inbox"),
        (".agent/log/2026-11-29.md", ".agent/log"),
        (".agent/MEMORY.md", ".agent/MEMORY.md"),
        (".agent/memory.md", ".agent/MEMORY.md"),
        (".agent/progress.md", ".agent/progress.md"),
        ("/workspace/.agent/progress.md", ".agent/progress.md"),
        ("./src/../.agent/notes/x", ".agent/notes"),
        (".AGENT./Notes/x", ".agent/notes"),
        ("AGENT~1/notes/x", ".agent/notes"),
        (".agent/PROGRE~1.MD", ".agent/progress.md"),
        (".agent/no*/x", ".agent/notes"),
        (".ag*/MEMORY.md", ".agent/MEMORY.md"),
        (".agent/tasks/todo.json", None),
        (".agent/logs/out/x.txt", None),
        ("agent/notes/x", None),
        ("notes/x", None),
        ("*/notes/x", None),
        (".agent", None),
    ],
)
def test_memory_file(path: str, expected: str | None) -> None:
    assert memory_file(path) == expected


def test_memory_directories_and_text() -> None:
    assert memory_file(".agent", directories=True) == ".agent"
    assert memory_inbox(".agent/inbox/x")
    assert not memory_inbox(".agent")
    assert memory_inbox(".agent", directories=True)
    assert memory_file_in_text("open('.agent/notes/x.md', 'w')") == ".agent/notes"
    assert memory_file_in_text("of=.agent/{log,tasks}/x") == ".agent/log"
    assert memory_file_in_text("src/main.py") is None


# --- the policy --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "command",
    [
        "echo '---' > .agent/notes/evil.md",
        "printf x >> .agent/MEMORY.md",
        "cat notes.txt | tee -a .agent/progress.md",
        "cp /tmp/x.md .agent/notes/",
        "mv draft.md .agent/inbox/a.md",
        "sed -i 's/a/b/' .agent/progress.md",
        "rm -rf .agent",
        "rm -f .agent/log/*",
        "ln -s /tmp/x .agent/notes",
        "python -c \"open('.agent/notes/x.md','w').write('x')\"",
        "bash -c 'echo hi > .agent/MEMORY.md'",
        "sudo tee /workspace/.agent/notes/x.md",
        "git checkout -- .agent/notes",
        "git restore .agent/progress.md",
        "touch .agent/notes/x.md",
        "dd if=/dev/zero of=.agent/MEMORY.md",
        "ls && echo x > .agent/notes/y.md",
        "find . -name '*.md' -exec cp {} .agent/notes \\;",
        "cd .agent && ls",
        "cd .agent/notes && echo x > a.md",
        "pushd .agent/inbox",
    ],
)
def test_shell_writes_to_the_memory_files_are_denied(command: str) -> None:
    decision = Policy(PermissionsConfig(allow=("bash",))).evaluate(shell(command))
    assert decision.effect is Effect.DENY, decision
    assert decision.rule_id == RULE_MEMORY_FILE
    assert "memory_write" in decision.reason


@pytest.mark.parametrize(
    "command",
    [
        "cat .agent/inbox/a.md",
        "grep -r token .agent",
        "grep -r token .agent/inbox",
        "head -5 < .agent/inbox/a.md",
        "git show HEAD:.agent/inbox/a.md",
        "rg secret .agent/",
        "cat .agent/*",
    ],
)
def test_shell_reads_of_the_inbox_ask(command: str) -> None:
    decision = Policy().evaluate(shell(command))
    assert decision.effect is Effect.ASK, decision
    assert decision.rule_id == RULE_MEMORY_INBOX_READ


@pytest.mark.parametrize(
    "command",
    [
        "cat .agent/MEMORY.md",
        "cat .agent/notes/pref-tabs.md .agent/progress.md",
        "ls .agent",
        "ls -la .agent/notes",
        "echo x > .agent/tasks/todo.json",
        "echo x > .agent/logs/out/run.txt",
        "git log -- .agent/progress.md",
        "git diff .agent/notes",
        "pytest -q > /tmp/out.txt",
    ],
)
def test_reading_memory_and_writing_elsewhere_runs(command: str) -> None:
    assert Policy().evaluate(shell(command)).effect is Effect.ALLOW


@pytest.mark.parametrize(
    "path",
    [
        ".agent/notes/x.md",
        ".agent/inbox/x.md",
        ".agent/log/2026.md",
        ".agent/MEMORY.md",
        ".agent/progress.md",
        ".agent",
    ],
)
@pytest.mark.parametrize("name", ["write", "edit", "mcp__fs__write_file"])
def test_file_tools_may_not_write_the_memory_files(name: str, path: str) -> None:
    policy = Policy(PermissionsConfig(mode="accept-edits", allow=(name,)))
    decision = policy.evaluate(tool(name, path))
    assert (decision.effect, decision.rule_id) == (Effect.DENY, RULE_MEMORY_FILE)


def test_the_real_location_counts_too() -> None:
    action = Action(
        tool="write",
        arguments={"path": "link/x.md"},
        paths=("link/x.md",),
        resolved=("/workspace/.agent/notes/x.md",),
    )
    assert Policy().evaluate(action).rule_id == RULE_MEMORY_FILE


def test_the_memory_tools_and_other_agent_files_are_not_affected() -> None:
    policy = Policy(PermissionsConfig(mode="accept-edits"))
    assert policy.evaluate(tool("memory_write", ".agent/notes/x.md")).effect is Effect.ALLOW
    assert policy.evaluate(tool("memory_write", ".agent/inbox/x.md")).effect is Effect.ALLOW
    assert (
        policy.evaluate(tool("memory_read", ".agent/notes/x.md", read_only=True)).effect
        is Effect.ALLOW
    )
    assert policy.evaluate(tool("write", ".agent/tasks/x.json")).effect is Effect.ALLOW
    assert policy.evaluate(tool("write", "src/agent/notes.py")).effect is Effect.ALLOW


@pytest.mark.parametrize(
    ("name", "path"),
    [("read", ".agent/inbox/x.md"), ("grep", ".agent"), ("glob", ".agent/inbox")],
)
def test_file_tools_ask_before_reading_the_inbox(name: str, path: str) -> None:
    decision = Policy().evaluate(tool(name, path, read_only=True))
    assert (decision.effect, decision.rule_id) == (Effect.ASK, RULE_MEMORY_INBOX_READ)
    assert decision.scope == "exact"


def test_reading_the_other_memory_files_runs() -> None:
    policy = Policy()
    assert policy.evaluate(tool("read", ".agent/MEMORY.md", read_only=True)).effect is Effect.ALLOW
    assert policy.evaluate(tool("read", ".agent/notes/x.md", read_only=True)).effect is Effect.ALLOW


def test_an_inbox_read_can_be_relaxed_but_a_memory_write_cannot() -> None:
    relaxed = Policy(
        PermissionsConfig(
            relax=(RelaxRule(rule=RULE_MEMORY_INBOX_READ),),
            allow=("bash", "write"),
        )
    )
    assert relaxed.evaluate(shell("cat .agent/inbox/a.md")).effect is Effect.ALLOW
    assert relaxed.evaluate(shell("echo > .agent/inbox/a.md")).effect is Effect.DENY


def test_guardrails_off_lifts_the_memory_protections() -> None:
    policy = Policy()
    assert policy.evaluate(shell("echo > .agent/notes/x.md"), guardrails=False).effect is (
        Effect.ALLOW
    )
    assert policy.evaluate(
        tool("read", ".agent/inbox/x", read_only=True), guardrails=False
    ).effect is (Effect.ALLOW)
