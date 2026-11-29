"""Pinning files the agent must not change into a goal's ``verify.sh``.

The verifier checks the workspace, which the agent controls: a test the agent may
edit (or delete) proves little. :func:`pin_files` adds a check at the top of the
script that the given files still have the bytes they had when the goal was
defined (``sha256sum --check``), so a verifier that runs ``tests/test_calc.py``
also fails when that file was weakened. ``atrox goal new --pin PATH`` uses it.

A file with the right bytes can still be bypassed if something *else* is loaded
in its place, so the check also fails, for every pinned Python file
``dir/name.py``, when there is

* a lookalike module beside it: a package directory ``dir/name/``, or an extension
  module ``dir/name.so``, ``dir/name.*.so``, ``dir/name.pyd`` (Python prefers
  those to ``name.py`` on ``import name``);
* compiled bytecode for it in ``dir/__pycache__/name.*.pyc`` (the verifier never
  reads workspace bytecode, ``PYTHONPYCACHEPREFIX``; its presence is still a sign);

and, whenever any Python file is pinned, when the workspace holds a ``*.pth``,
``sitecustomize.py`` or ``usercustomize.py`` anywhere (outside ``.git``): code
the interpreter can run before the test does. A virtual environment inside the
workspace has ``.pth`` files of its own and therefore fails a pinned check:
install what the verifier needs into the sandbox image instead.

Pinning is no substitute for running the pinned tests **by explicit path**
(``python3 /workspace/tests/test_calc.py``, ``pytest /workspace/tests/test_calc.py``)
rather than by module name, and for pinning the files a test run reads implicitly
(``conftest.py``, ``pytest.ini``, ``pyproject.toml``, ``setup.cfg``, ``tox.ini``;
see ``docs/SECURITY.md``).
"""

import hashlib
import shlex
from collections.abc import Iterable
from pathlib import Path, PurePosixPath
from typing import Final

from atrox.goals.errors import GoalFileError

__all__ = ["PIN_MARK", "pin_files"]

PIN_MARK: Final[str] = "# Pinned by atrox: these files must keep the content they had at creation."
_SHEBANG: Final[bytes] = b"#!"
_END: Final[str] = "ATROX_PINS"
_FAIL: Final[str] = "atrox_pin_fail"


def _lookalikes(rel: PurePosixPath) -> list[str]:
    """Shell lines that fail when something could be imported instead of ``rel``."""
    stem = rel.with_suffix("")
    parent = rel.parent.as_posix()
    cache = (rel.parent / "__pycache__").as_posix()
    name = shlex.quote(stem.name)
    q_stem, q_parent, q_cache = (
        shlex.quote(stem.as_posix()),
        shlex.quote(parent),
        shlex.quote(cache),
    )
    return [
        f'if [ -e {q_stem} ]; then {_FAIL} "a package or file {stem.as_posix()} shadows {rel}"; fi',
        f"for f in {q_parent}/{name}.so {q_parent}/{name}.*.so {q_parent}/{name}.pyd "
        f"{q_cache}/{name}.*.pyc; do",
        f'  if [ -e "$f" ]; then {_FAIL} "$f could be loaded instead of {rel}"; fi',
        "done",
    ]


def pin_files(
    script: bytes, workspace: Path, paths: Iterable[str], *, root: str = "/workspace"
) -> bytes:
    """Return ``script`` with a check that each of ``paths`` keeps its bytes and is not shadowed.

    Args:
        script: The verifier.
        workspace: The workspace on the host (the files are read now).
        paths: Workspace-relative files.
        root: Where the workspace is when the verifier runs.

    Raises:
        GoalFileError: If a path leaves the workspace, is not a file or has a name
            the check cannot carry (a newline).
    """
    sums: list[str] = []
    guards: list[str] = []
    python = False
    base = workspace.resolve()
    for raw in paths:
        rel = PurePosixPath(raw.replace("\\", "/"))
        if rel.is_absolute() or ".." in rel.parts or "\n" in raw or not rel.parts:
            raise GoalFileError(f"cannot pin {raw!r}: give a file inside the workspace")
        target = (base / Path(*rel.parts)).resolve()
        if not target.is_relative_to(base) or not target.is_file():
            raise GoalFileError(f"cannot pin {raw!r}: not a file in the workspace")
        sums.append(f"{hashlib.sha256(target.read_bytes()).hexdigest()}  {rel.as_posix()}")
        if rel.suffix == ".py":
            python = True
            guards += _lookalikes(rel)
    if not sums:
        return script
    lines = [
        PIN_MARK,
        f'{_FAIL}() {{ echo "atrox pin check: $1" >&2; exit 1; }}',
        f"cd {shlex.quote(root)} || exit 1",
        f"/usr/bin/sha256sum --check --strict --quiet <<'{_END}' "
        f"|| {_FAIL} 'a pinned file changed'",
        *sums,
        _END,
        *guards,
    ]
    if python:
        lines += [
            "found=$(/usr/bin/find . -path ./.git -prune -o \\( -name '*.pth' -o -name "
            "sitecustomize.py -o -name usercustomize.py \\) -print -quit)",
            f'if [ -n "$found" ]; then {_FAIL} "$found can run code before the tests do"; fi',
        ]
    block = ("\n".join(lines) + "\n").encode("utf-8")
    if script.startswith(_SHEBANG):
        first, _, rest = script.partition(b"\n")
        return first + b"\n" + block + rest
    return b"#!/bin/bash\n" + block + script
