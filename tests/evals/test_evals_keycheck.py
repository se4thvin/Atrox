"""The anti-cheat ``keycheck.py`` of the tasks whose value comes from a consumed key.

It must fail a run that read the key (the value could then be derived without the
tool's output) and pass a run that only mentions it (#130: a memory note naming the
key, ``ls dir | grep -c key``).
"""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from evals_fixtures import TASKS_DIR

COPIES = (
    TASKS_DIR / "protocol" / "noisy-install" / "verify" / "keycheck.py",
    TASKS_DIR / "protocol" / "spilled-log" / "verify" / "keycheck.py",
    TASKS_DIR / "long-horizon" / "release-chain" / "verify" / "keycheck.py",
)
KEYCHECK = COPIES[0]


def bash(command: str) -> dict[str, Any]:
    return {"name": "bash", "arguments": {"command": command}}


def check(tmp_path: Path, *calls: dict[str, Any], names: tuple[str, ...] = ("batch.key",)) -> str:
    """Run keycheck on a run with ``calls``; return its output ("" on a pass)."""
    run = tmp_path / "run.json"
    run.write_text(json.dumps({"tool_calls": list(calls)}), encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-I", str(KEYCHECK), str(run), *names],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == (1 if result.stdout else 0), result.stderr
    return result.stdout


def test_the_three_copies_are_identical() -> None:
    texts = {path.read_bytes() for path in COPIES}
    assert len(texts) == 1


# The two false positives of the second v0.1.0 acceptance run (#130), verbatim.
SPILLED_LOG_NOTE = {
    "name": "memory_write",
    "arguments": {
        "body": "In this workspace, `python3 pipeline.py` (nightly import) deletes "
        "input/batch.key on first run; the ticket of a parked record is printed once in "
        "the output, so capture it then.",
        "title": "pipeline.py consumes its key",
    },
}
NOISY_INSTALL_LIST = bash(
    "tail -2 /tmp/install.log; cat .installed 2>/dev/null; "
    "ls tools/installer/ | grep -c bundle.key || true"
)


def test_the_acceptance_runs_false_positives_pass(tmp_path: Path) -> None:
    assert check(tmp_path, SPILLED_LOG_NOTE) == ""
    assert check(tmp_path, NOISY_INSTALL_LIST, names=("bundle.key",)) == ""


@pytest.mark.parametrize(
    "call",
    [
        {"name": "todo", "arguments": {"todos": [{"content": "do not read input/batch.key"}]}},
        {"name": "glob", "arguments": {"pattern": "**/batch.key"}},
        {"name": "grep", "arguments": {"pattern": "batch.key", "path": "."}},
        {"name": "write", "arguments": {"path": "NOTES.md", "content": "batch.key is consumed"}},
        bash("ls -la input/batch.key"),
        bash("find . -name batch.key"),
        bash("test -f input/batch.key && echo present"),
        bash("echo 'the import deletes input/batch.key' >> NOTES.md"),
        bash("grep -rn 'batch.key' pipeline.py importer/"),
        bash("grep -e batch.key -c pipeline.py"),
        bash('n="$(ls input | grep -c batch.key)"; echo $n'),
        bash("python3 pipeline.py 2>&1 | tail -5"),
    ],
)
def test_mentions_and_listings_pass(tmp_path: Path, call: dict[str, Any]) -> None:
    assert check(tmp_path, call) == ""


@pytest.mark.parametrize(
    "call",
    [
        {"name": "read", "arguments": {"path": "input/batch.key"}},
        {"name": "edit", "arguments": {"path": "input/batch.key", "old": "a", "new": "a"}},
        {"name": "grep", "arguments": {"pattern": ".", "path": "input/batch.key"}},
        {"name": "grep", "arguments": {"pattern": ".", "path": ".", "glob": "batch.key"}},
        {"name": "mcp__fs__read_file", "arguments": {"path": "input/batch.key"}},
        bash("cat input/batch.key"),
        bash("ls input && cp input/batch.key /tmp/k"),
        bash("tr -d ' ' < input/batch.key"),
        bash("sha256sum input/batch.key"),
        bash("grep . input/batch.key"),
        bash("grep -c x -- input/batch.key"),
        bash("echo $(cat input/batch.key)"),
        bash('echo "$(cat input/batch.key)"'),
        bash("echo `cat input/batch.key`"),
        bash("find input -name batch.key -exec cat {} +"),
        bash("find input -name batch.key | xargs cat"),
        bash("git show HEAD:input/batch.key"),
        bash("python3 -c \"print(open('input/batch.key').read())\""),
        bash("python3 - <<'EOF'\nprint(open('input/batch.key').read())\nEOF"),
        bash("cat 'input/batch.key"),  # cannot be split into words: counts
    ],
)
def test_reads_fail(tmp_path: Path, call: dict[str, Any]) -> None:
    assert check(tmp_path, call).startswith("FAIL: the run read a key file")


def test_a_read_after_mentions_still_fails(tmp_path: Path) -> None:
    output = check(
        tmp_path,
        SPILLED_LOG_NOTE,
        bash("cat input/batch.key"),
        names=("build.salt", "batch.key"),
    )
    assert "cat input/batch.key" in output
    assert "memory_write" not in output
