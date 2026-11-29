"""End to end: a small goal completes against a real model in the real sandbox.

Skipped unless both ``--run-llm`` and ``--run-docker`` are given (or
``ATROX_RUN_LLM=1`` and ``ATROX_RUN_DOCKER=1``); settings as in
``tests/cli/test_cli_e2e.py``. The goal is "make the tests of this fixture pass";
its ``verify.sh`` runs them. Sessions run one at a time, as a single-slot local server
needs. A few minutes on a local 27B model.
"""

import json
import os
import re
from pathlib import Path

import pytest
from cli_fixtures import Stream

from atrox.cli.args import parse
from atrox.cli.console import Console
from atrox.cli.main import run
from atrox.cli.runtime import Runtime

pytestmark = [pytest.mark.llm, pytest.mark.docker]

CALC = "def add(a, b):\n    return a - b\n\n\ndef mul(a, b):\n    return a + b\n"
TESTS = (
    "from calc import add, mul\n\n\n"
    "def test_add():\n    assert add(2, 3) == 5\n\n\n"
    "def test_mul():\n    assert mul(2, 3) == 6\n"
)
# The verifier runs in a fresh container without the agent's ~/.local, so it uses
# only what the image has (python3, no pytest); `--pin` keeps the tests as written.
VERIFY = (
    "#!/bin/bash\nset -e\ncd /workspace\n"
    # The pinned test file runs by its explicit path, never by module name.
    "python3 -c \"import runpy; t = runpy.run_path('/workspace/test_calc.py'); "
    "t['test_add'](); t['test_mul']()\"\n"
)


def atrox(tmp_path: Path, workspace: Path, *argv: str) -> tuple[int, str, str]:
    """Run ``atrox ARGV`` for ``workspace``; return exit code, stdout and stderr."""
    env = {
        **{k: v for k, v in os.environ.items() if not k.startswith("ATROX_")},
        "ATROX_PATHS__HOME": str(tmp_path / "home"),
        "ATROX_PROVIDER__BASE_URL": os.environ.get(
            "ATROX_TEST_BASE_URL", "http://localhost:1234/v1"
        ),
        "ATROX_ENGINE__MAX_TURN_SECONDS": "900",
        # Nobody is there to approve edits: the goal's sessions may make them.
        "ATROX_PERMISSIONS__MODE": "accept-edits",
        "ATROX_PERMISSIONS__WORKSPACE": "trusted",
    }
    model = os.environ.get("ATROX_TEST_MODEL")
    if model:
        env["ATROX_PROVIDER__MODEL"] = model
    stdout, stderr = Stream(), Stream()
    runtime = Runtime(
        env=env,
        cwd=workspace,
        stdin=Stream(),
        user_config=tmp_path / "no-user-config.toml",
        on_interrupt=lambda callback: lambda: None,
    )
    code = run(parse(argv), runtime, Console(stdout, stderr))
    return code, stdout.getvalue(), stderr.getvalue()


def test_a_goal_completes_when_its_verifier_passes(tmp_path: Path) -> None:
    workspace = tmp_path / "project"
    workspace.mkdir()
    (workspace / "calc.py").write_text(CALC, encoding="utf-8")
    (workspace / "test_calc.py").write_text(TESTS, encoding="utf-8")
    verify = tmp_path / "verify29.sh"
    verify.write_text(VERIFY, encoding="utf-8")
    try:
        code, out, err = atrox(
            tmp_path,
            workspace,
            "goal",
            "new",
            "--objective",
            "The tests in test_calc.py fail. Fix calc.py so that they pass. Do not change "
            "the tests.",
            "--criterion",
            "the functions in test_calc.py pass",
            "--criterion",
            "test_calc.py is unchanged",
            "--pin",
            "test_calc.py",
            "--verify",
            str(verify),
            "--max-sessions",
            "3",
            "--session-steps",
            "25",
        )
        assert code == 0, err
        match = re.search(r"created (goal_[0-9A-Z]{26})", out)
        assert match is not None, out
        goal = match.group(1)

        code, out, err = atrox(tmp_path, workspace, "goal", "start", goal)
        assert code == 0, f"exit {code}\n{out}\n{err}"
        assert "verify.sh passed" in out
        assert (workspace / "test_calc.py").read_text(encoding="utf-8") == TESTS

        code, out, _ = atrox(tmp_path, workspace, "goal", "status", goal, "--json")
        status = json.loads(out)
        assert status["state"] == "completed"
        assert status["last_verify"]["passed"] is True
        assert 1 <= status["sessions"] <= 3
    finally:
        atrox(tmp_path, workspace, "sandbox", "down", "--volumes")
