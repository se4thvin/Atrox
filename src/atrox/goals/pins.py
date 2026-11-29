"""Pinning files the agent must not change into a goal's ``verify.sh``.

The verifier checks the workspace, which the agent controls: a test the agent may
edit (or delete) proves little. :func:`pin_files` adds a check at the top of the
script that the given files still have the bytes they had when the goal was
defined (``sha256sum --check``), so a verifier that runs ``pytest tests/`` also
fails when ``tests/`` was weakened. ``atrox goal new --pin PATH`` uses it.

The block looks like this::

    #!/bin/bash
    # Pinned by atrox: these files must keep the content they had at creation.
    cd /workspace || exit 1
    /usr/bin/sha256sum --check --strict --quiet <<'ATROX_PINS' || exit 1
    3f1c...  tests/test_calc.py
    ATROX_PINS
"""

import hashlib
from collections.abc import Iterable
from pathlib import Path, PurePosixPath
from typing import Final

from atrox.goals.errors import GoalFileError

__all__ = ["PIN_MARK", "pin_files"]

PIN_MARK: Final[str] = "# Pinned by atrox: these files must keep the content they had at creation."
_SHEBANG: Final[bytes] = b"#!"
_END: Final[str] = "ATROX_PINS"


def pin_files(script: bytes, workspace: Path, paths: Iterable[str]) -> bytes:
    """Return ``script`` with a check that each of ``paths`` keeps its current bytes.

    Args:
        script: The verifier.
        workspace: The workspace on the host (the files are read now).
        paths: Workspace-relative files.

    Raises:
        GoalFileError: If a path leaves the workspace, is not a file or has a name
            the check cannot carry (a newline).
    """
    lines: list[str] = []
    root = workspace.resolve()
    for raw in paths:
        rel = PurePosixPath(raw.replace("\\", "/"))
        if rel.is_absolute() or ".." in rel.parts or "\n" in raw or not rel.parts:
            raise GoalFileError(f"cannot pin {raw!r}: give a file inside the workspace")
        target = (root / Path(*rel.parts)).resolve()
        if not target.is_relative_to(root) or not target.is_file():
            raise GoalFileError(f"cannot pin {raw!r}: not a file in the workspace")
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        lines.append(f"{digest}  {rel.as_posix()}")
    if not lines:
        return script
    block = "\n".join(
        [
            PIN_MARK,
            "cd /workspace || exit 1",
            f"/usr/bin/sha256sum --check --strict --quiet <<'{_END}' || exit 1",
            *lines,
            _END,
            "",
        ]
    ).encode("utf-8")
    if script.startswith(_SHEBANG):
        first, _, rest = script.partition(b"\n")
        return first + b"\n" + block + rest
    return b"#!/bin/bash\n" + block + script
