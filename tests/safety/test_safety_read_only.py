"""The explore helper's allow-list (``read_only_refusal``) and the classifier's readers."""

import pytest

from atrox.core import PermissionsConfig
from atrox.safety import Action, PermissionMode, Policy, classify_command, read_only_refusal
from atrox.safety.commands import RULE_HOST_EXECUTED_FILE

# --- the explore helper's allow-list ---------------------------------------------------


@pytest.mark.parametrize(
    "command",
    [
        "ls -la src",
        "cd src && grep -rn retry . | head -20",
        'find . -name "*.py" -not -path "./.venv/*" | wc -l',
        "cat README.md 2>/dev/null",
        "tree -L 2 src",
        "rg -n 'def main' --glob '*.py'",
        "wc -l $(find src -name '*.py')",
        "stat src; file src/app.py",
        "git log --oneline -n 5",
        "git status --short && git diff --stat",
        "git show HEAD:src/app.py | head -40",
        "git grep -n retry -- src",
        "git ls-files | wc -l",
        "git blame -L 10,20 src/app.py",
        "git rev-parse HEAD",
        "pwd",
    ],
)
def test_allowed_commands_are_accepted(command: str) -> None:
    assert read_only_refusal(command) is None


@pytest.mark.parametrize(
    ("command", "why"),
    [
        ("", "empty"),
        ("rm -rf src", "`rm` is not one of the allowed commands"),
        ("echo hi", "`echo` is not one of the allowed commands"),
        ("cat a > notes.txt", "`> notes.txt` writes a file"),
        ("cat a >> b", "writes a file"),
        ("ls | xargs rm", "`xargs`"),
        ("cat $(touch x)", "`touch`"),
        ("cat <(rm x)", "`rm`"),
        ("FOO=1 ls", "`FOO=1` sets a variable"),
        ("$CMD file", "only known at run time"),
        ("cat 'unterminated", "cannot be read with confidence"),
        # Programs named by a path may be anything (a cloned repository's bin/grep).
        ("./ls", "`./ls` is a path"),
        ("bin/grep x .", "`bin/grep` is a path"),
        ("../cat x", "`../cat` is a path"),
        ("/tmp/cat x", "`/tmp/cat` is a path"),
        ("/bin/ls", "`/bin/ls` is a path"),
        # Never accepted, in any form.
        ("sed -n 1,5p a.txt", "`sed`"),
        ("sed '1e touch pwned' a.txt", "`sed`"),
        ("awk '{print}' a", "`awk`"),
        ("less a", "`less`"),
        ("more a", "`more`"),
        ("bat a", "`bat`"),
        ("python -c 'print(1)'", "`python`"),
        ("bash -c 'ls'", "`bash`"),
        ("curl https://example.com", "`curl`"),
        ("diff a b", "`diff`"),
        # Readers with an option that writes or runs something.
        ("find . -name '*.pyc' -delete", "`find` is used with an action"),
        (r"find . -exec sh -c 'id' \;", "`find` is used with an action"),
        ("find . -execdir id ';'", "`find` is used with an action"),
        ("find . -ok rm '{}' ';'", "`find` is used with an action"),
        ("find . -fprintf out '%p'", "`find` is used with an action"),
        ("find . -fls out", "`find` is used with an action"),
        ("rg --pre=./decode x", "`rg --pre`"),
        ("rg -z x", "`rg -z`"),
        ("tree -o out.txt", "`tree -o`"),
        ("file -C -m magic", "`file -C`"),
        ("file -zC m", "`file -C`"),
        # git: read-only subcommands only, no option before them, no writing options.
        ("git push", "`git push` is not one of the allowed git subcommands"),
        ("git checkout -- .", "`git checkout`"),
        ("git config core.pager sh", "`git config`"),
        ("git -c core.pager=sh log", "no option before it"),
        ("git -C /tmp log", "no option before it"),
        ("git --git-dir=/x log", "no option before it"),
        ("git", "needs a subcommand"),
        ("git log --output=x", "`git log --output`"),
        ("git diff --ext-diff", "`git diff --ext-diff`"),
        ("git diff --textconv", "`git diff --textconv`"),
        ("git grep -O vi x", "`git grep -O`"),
        ("git grep -Ovi x", "`git grep -O`"),
        ("git grep --open-files-in-pager=vi x", "`git grep --open-files-in-pager`"),
        ("git lol", "`git lol`"),  # an alias is no subcommand
    ],
)
def test_anything_else_is_refused_with_a_reason(command: str, why: str) -> None:
    refusal = read_only_refusal(command)
    assert refusal is not None
    assert why in refusal


# --- the general classifier: what counts as a reader -----------------------------------


@pytest.mark.parametrize(
    "command",
    [
        "sed '1w .git/hooks/pre-commit' a.txt",
        "sed '$w .git/hooks/pre-commit' a",
        "sed '1W .git/hooks/pre-commit' a",
        "sed -n 's/x/y/w .git/hooks/pre-commit' a",
        "sed '1e touch x' .git/hooks/pre-commit",
        "sed 's/.*/touch x/e' .git/hooks/pre-commit",
        "sed --expression='1e id' .git/hooks/pre-commit",
        "sed -e '1e id' .git/hooks/pre-commit",
        "sed -f script.sed .git/hooks/pre-commit",
        "sed --file=script.sed .git/hooks/pre-commit",
        "./cat .git/hooks/pre-commit",
        "bin/grep x .git/hooks/pre-commit",
        "/tmp/cat .git/hooks/pre-commit",
        "less -o .git/hooks/pre-commit README",
        "less --log-file=.git/hooks/pre-commit README",
        "less -So .git/hooks/pre-commit README",
        "bat --pager=sh .git/hooks/pre-commit",
        "file -zC .git/hooks/pre-commit",
    ],
)
def test_writers_that_look_like_readers_are_not_readers(command: str) -> None:
    rules = [finding.rule_id for finding in classify_command(command)]
    assert RULE_HOST_EXECUTED_FILE in rules


@pytest.mark.parametrize(
    "command",
    [
        "cat .git/hooks/pre-commit",
        "sed -n '1,5p' .git/hooks/pre-commit",
        "sed -n -e '/x/p' -e 's/y/z/2g' .git/hooks/pre-commit",
        "sed 's|a|b|g;q' .git/hooks/pre-commit",
        "less .git/hooks/pre-commit",
        "find .git/hooks -name '*.sample'",
    ],
)
def test_real_readers_stay_readers(command: str) -> None:
    rules = [finding.rule_id for finding in classify_command(command)]
    assert RULE_HOST_EXECUTED_FILE not in rules


# --- the policy: a shell command is decided as one --------------------------------------


@pytest.mark.parametrize("mode", [PermissionMode.DEFAULT, PermissionMode.PLAN])
def test_a_read_only_shell_tool_still_asks_on_the_host(mode: PermissionMode) -> None:
    helper_bash = Action(tool="bash", arguments={"command": "ls"}, read_only=True)
    on_host = Policy(PermissionsConfig(), None, sandboxed=False)
    in_sandbox = Policy(PermissionsConfig(), None, sandboxed=True)

    host = on_host.evaluate(helper_bash, mode=mode)
    sandbox = in_sandbox.evaluate(helper_bash, mode=mode)

    assert (host.effect.value, host.rule_id) == ("ask", "default.shell-on-host")
    assert (sandbox.effect.value, sandbox.rule_id) == ("allow", "default.shell-in-sandbox")
