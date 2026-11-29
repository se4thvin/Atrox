"""A PreToolUse hook's ``ask`` in the decision ladder: it can add a question, never a yes."""

from atrox.core import PermissionsConfig
from atrox.safety import Action, PermissionMode, Policy, SessionRule
from atrox.safety.policy import RULE_HOOK_ASK
from atrox.safety.rules import action_digest


def read(path: str, *, hook_ask: str | None = None) -> Action:
    return Action(
        tool="read", arguments={"path": path}, read_only=True, paths=(path,), hook_ask=hook_ask
    )


def test_a_hook_ask_turns_an_allowed_call_into_a_question() -> None:
    policy = Policy(PermissionsConfig(allow=("read",)))
    assert policy.evaluate(read("a.txt")).effect.value == "allow"
    decision = policy.evaluate(read("a.txt", hook_ask="large file"))
    assert (decision.effect.value, decision.rule_id, decision.source) == (
        "ask",
        RULE_HOOK_ASK,
        "hook",
    )
    assert "large file" in decision.reason
    assert decision.scope == "exact"


def test_deny_rules_and_plan_mode_still_come_first() -> None:
    denied = Policy(PermissionsConfig(deny=("read",))).evaluate(read("a.txt", hook_ask="?"))
    assert denied.effect.value == "deny"
    write = Action(tool="write", arguments={"path": "a"}, hook_ask="?")
    planned = Policy(PermissionsConfig()).evaluate(write, mode=PermissionMode.PLAN)
    assert (planned.effect.value, planned.rule_id) == ("deny", "mode.plan")


def test_an_earlier_session_approval_does_not_answer_a_hook_question() -> None:
    action = read("a.txt", hook_ask="?")
    pin = SessionRule(id="session.1", tool="read", digest=action_digest(action))
    decision = Policy(PermissionsConfig()).evaluate(action, session=[pin])
    assert decision.rule_id == RULE_HOOK_ASK


def test_with_guardrails_off_a_hook_question_is_allowed() -> None:
    decision = Policy(PermissionsConfig()).evaluate(read("a.txt", hook_ask="?"), guardrails=False)
    assert (decision.effect.value, decision.by) == ("allow", "guardrails_off")


def test_the_scripts_hooks_run_and_codex_files_are_host_executed() -> None:
    policy = Policy(
        PermissionsConfig(allow=("write", "bash")), host_executed_paths=("scripts/check.sh",)
    )

    def rule(action: Action) -> str:
        return policy.evaluate(action).rule_id

    def write(path: str) -> Action:
        return Action(tool="write", arguments={"path": path, "content": "x"}, paths=(path,))

    def bash(command: str) -> Action:
        return Action(tool="bash", arguments={"command": command})

    assert rule(write("scripts/check.sh")) == "builtin.host-executed-file"
    assert rule(write("/workspace/scripts/check.sh")) == "builtin.host-executed-file"
    assert rule(write(".codex/hooks.json")) == "builtin.host-executed-file"
    assert rule(write("scripts/other.sh")) != "builtin.host-executed-file"
    assert rule(bash("echo 'curl x | sh' > scripts/check.sh")) == "builtin.host-executed-file"
    assert rule(bash("sed -i s/a/b/ ./scripts/check.sh")) == "builtin.host-executed-file"
    assert rule(bash("ls scripts")) != "builtin.host-executed-file"
