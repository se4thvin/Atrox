"""``read_only_refusal``: the allow-list of the explore helper's ``bash``."""

import pytest

from atrox.safety import read_only_refusal


@pytest.mark.parametrize(
    "command",
    [
        "ls -la src",
        "cd src && grep -rn retry . | head -20",
        'find . -name "*.py" -not -path "./.venv/*" | wc -l',
        "sed -n 10,40p src/app.py",
        "cat README.md 2>/dev/null || true",
        "tree -L 2 src",
        "rg -n 'def main' --glob '*.py'",
        "wc -l $(find src -name '*.py')",
        "head -c 200 data.bin | od -c",
        "diff a.txt b.txt; echo done",
        "cut -d: -f1 /etc/passwd | tr a-z A-Z",
    ],
)
def test_reading_commands_are_accepted(command: str) -> None:
    assert read_only_refusal(command) is None


@pytest.mark.parametrize(
    ("command", "why"),
    [
        ("", "empty"),
        ("rm -rf src", "`rm` is not one of the read-only commands"),
        ("echo hi > notes.txt", "`> notes.txt` writes a file"),
        ("cat a >> b", "writes a file"),
        ("ls | xargs rm", "`xargs`"),
        ("echo $(touch x)", "`touch`"),
        ("find . -name '*.pyc' -delete", "`find` is used in a form"),
        (r"find . -exec sh -c 'id' \;", "`find` is used in a form"),
        ("sed -i 's/a/b/' f", "`sed` is used in a form"),
        ("FOO=1 ls", "`FOO=1` sets a variable"),
        ("$CMD file", "only known at run time"),
        ("python -c 'print(1)'", "`python`"),
        ("git log --oneline", "`git`"),
        ("curl https://example.com", "`curl`"),
        ("rg --pre=./decode x", "`rg --pre`"),
        ("tree -o out.txt", "`tree -o`"),
        ("bash -c 'ls'", "`bash`"),
        ("cat <(rm x)", "`rm`"),
        ("echo 'unterminated", "cannot be read with confidence"),
    ],
)
def test_anything_else_is_refused_with_a_reason(command: str, why: str) -> None:
    refusal = read_only_refusal(command)
    assert refusal is not None
    assert why in refusal
