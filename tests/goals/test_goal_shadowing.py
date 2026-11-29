"""The verifier cannot be fooled by code that shadows a pinned test (re-review of #72)."""

import os
import py_compile
import subprocess
import sys
from pathlib import Path

import pytest

from atrox.goals.pins import pin_files
from atrox.goals.verify import clean_command
from atrox.sandbox.isolated import IsolatedRun, argv_environment, isolated_argv

POSIX_TOOLS = os.name == "posix" and all(
    Path(tool).exists() for tool in ("/bin/bash", "/usr/bin/sha256sum", "/usr/bin/find")
)
TEST = b"def test_add():\n    assert 2 + 3 == 5\n"


def _forge(directory: Path) -> None:
    """Leave bytecode that says `forged` for a module whose source says `source`."""
    module = directory / "probe72.py"
    module.write_bytes(b"VALUE = 'forged'\n")
    stamp = module.stat().st_mtime_ns
    py_compile.compile(str(module), cfile=None, doraise=True)
    # Same size, same mtime: the stale-bytecode check cannot tell.
    module.write_bytes(b"VALUE = 'source'\n")
    os.utime(module, ns=(stamp, stamp))


def _value(directory: Path, **env: str) -> str:
    clean = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    result = subprocess.run(
        [sys.executable, "-c", "import probe72; print(probe72.VALUE)"],
        cwd=directory,
        env={**clean, "PYTHONDONTWRITEBYTECODE": "1", **env},
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def test_forged_bytecode_is_loaded_unless_the_cache_prefix_points_elsewhere(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    _forge(workspace)
    # The probe is real: a plain interpreter runs the forged bytecode ...
    assert _value(workspace) == "forged"
    # ... and with the verifier's setting it runs the source.
    assert _value(workspace, PYTHONPYCACHEPREFIX=str(tmp_path / "cache")) == "source"


def test_both_verifier_paths_keep_bytecode_out_of_the_workspace(tmp_path: Path) -> None:
    run = IsolatedRun(image="sha256:x", workspace=tmp_path, script=tmp_path / "v.sh", timeout_s=10)
    env = argv_environment(isolated_argv(run))
    assert env["PYTHONDONTWRITEBYTECODE"] == "1"
    assert env["PYTHONPYCACHEPREFIX"].startswith("/tmp/")
    command = clean_command("/tmp/atrox-goal-abc")
    assert "'PYTHONPYCACHEPREFIX=/tmp/atrox-goal-abc/pycache'" in command
    assert "'PYTHONDONTWRITEBYTECODE=1'" in command


def _workspace(tmp_path: Path) -> Path:
    workspace = tmp_path / "ws"
    (workspace / "tests").mkdir(parents=True)
    (workspace / "tests" / "test_calc.py").write_bytes(TEST)
    return workspace


def _pinned(workspace: Path) -> bytes:
    return pin_files(
        b"#!/bin/bash\necho reached\n", workspace, ["tests/test_calc.py"], root=str(workspace)
    )


def test_the_pin_block_guards_against_lookalikes(tmp_path: Path) -> None:
    text = _pinned(_workspace(tmp_path)).decode()
    assert "tests/test_calc ]" in text  # a same-name package directory
    assert "tests/__pycache__/test_calc.*.pyc" in text
    assert "tests/test_calc.*.so" in text
    assert "-name '*.pth'" in text
    assert "sitecustomize.py" in text
    assert text.index("sha256sum --check") < text.index("echo reached")


def _run(script: bytes, tmp_path: Path) -> subprocess.CompletedProcess[str]:
    path = tmp_path / "verify72.sh"
    path.write_bytes(script)
    return subprocess.run(["/bin/bash", str(path)], capture_output=True, text=True, check=False)


@pytest.mark.skipif(not POSIX_TOOLS, reason="needs bash, sha256sum and find (POSIX)")
@pytest.mark.parametrize(
    "probe",
    [
        "package",
        "bytecode",
        "extension",
        "pth",
        "sitecustomize",
        "changed",
    ],
)
def test_a_shadowed_or_changed_pinned_test_fails_the_check(tmp_path: Path, probe: str) -> None:
    workspace = _workspace(tmp_path)
    script = _pinned(workspace)
    assert _run(script, tmp_path).returncode == 0  # untouched: the verifier runs
    tests = workspace / "tests"
    if probe == "package":
        (tests / "test_calc").mkdir()
        (tests / "test_calc" / "__init__.py").write_bytes(b"def test_add(): pass\n")
    elif probe == "bytecode":
        (tests / "__pycache__").mkdir()
        (tests / "__pycache__" / "test_calc.cpython-312.pyc").write_bytes(b"forged")
    elif probe == "extension":
        (tests / "test_calc.cpython-312-x86_64-linux-gnu.so").write_bytes(b"\x7fELF")
    elif probe == "pth":
        (workspace / "lib").mkdir()
        (workspace / "lib" / "evil.pth").write_bytes(b"import os\n")
    elif probe == "sitecustomize":
        (workspace / "sitecustomize.py").write_bytes(b"import builtins\n")
    else:
        (tests / "test_calc.py").write_bytes(TEST.replace(b"5", b"6"))
    result = _run(script, tmp_path)
    assert result.returncode == 1, result.stdout
    assert "reached" not in result.stdout
    assert "atrox pin check" in result.stderr
