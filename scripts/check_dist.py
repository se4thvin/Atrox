"""Check the built sdist and wheel in ``dist/`` before they are published.

Fails (exit 1) unless there is exactly one wheel and one sdist of the project's
version, and the wheel carries what an installed ``atrox`` needs: the package, its
``py.typed`` marker, the sandbox's Dockerfile and compose files, the console script
and the front-end entry point, and no bytecode. The sdist must carry the sources,
the tests and the sandbox directory.

Usage::

    uv build && uv run python scripts/check_dist.py [DIST_DIR]
"""

import sys
import tarfile
import tomllib
import zipfile
from pathlib import Path
from typing import Final

__all__ = ["check", "main"]

ROOT: Final[Path] = Path(__file__).resolve().parent.parent

WHEEL_FILES: Final[tuple[str, ...]] = (
    "atrox/__init__.py",
    "atrox/py.typed",
    "atrox/cli/main.py",
    "atrox/sandbox/_assets/Dockerfile",
    "atrox/sandbox/_assets/compose.yaml",
    "atrox/sandbox/_assets/compose.gpu.yaml",
    "atrox/sandbox/_assets/compose.egress.yaml",
    "atrox/sandbox/_assets/egress/allowlist.txt",
    "atrox/sandbox/_assets/egress/squid.conf",
)
SDIST_FILES: Final[tuple[str, ...]] = (
    "pyproject.toml",
    "README.md",
    "LICENSE",
    "CHANGELOG.md",
    "src/atrox/__init__.py",
    "src/atrox/py.typed",
    "sandbox/Dockerfile",
    "sandbox/compose.yaml",
    "tests/conftest.py",
)
ENTRY_POINTS: Final[tuple[str, ...]] = (
    "atrox = atrox.cli.main:main",
    "interactive = atrox.tui.launch:launch",
)


def check(dist: Path) -> list[str]:
    """Return the problems found in ``dist`` (empty when everything is in order)."""
    version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"][
        "version"
    ]
    wheels = sorted(dist.glob("*.whl"))
    sdists = sorted(dist.glob("*.tar.gz"))
    problems: list[str] = []
    if [w.name for w in wheels] != [f"atrox-{version}-py3-none-any.whl"]:
        problems.append(f"expected one wheel atrox-{version}-py3-none-any.whl, found {wheels}")
    if [s.name for s in sdists] != [f"atrox-{version}.tar.gz"]:
        problems.append(f"expected one sdist atrox-{version}.tar.gz, found {sdists}")
    if problems:
        return problems

    with zipfile.ZipFile(wheels[0]) as wheel:
        names = set(wheel.namelist())
        problems += [f"wheel lacks {name}" for name in WHEEL_FILES if name not in names]
        problems += [f"wheel holds bytecode: {n}" for n in sorted(names) if n.endswith(".pyc")]
        info = f"atrox-{version}.dist-info"
        entry_points = wheel.read(f"{info}/entry_points.txt").decode()
        problems += [
            f"wheel lacks the entry point {line!r}"
            for line in ENTRY_POINTS
            if line not in entry_points
        ]
        metadata = wheel.read(f"{info}/METADATA").decode()
        if f"Version: {version}\n" not in metadata:
            problems.append("wheel metadata has the wrong version")
        if "](docs/" in metadata:
            problems.append("the README in the metadata still has relative links")

    with tarfile.open(sdists[0]) as sdist:
        prefix = f"atrox-{version}/"
        members = {name.removeprefix(prefix) for name in sdist.getnames()}
        problems += [f"sdist lacks {name}" for name in SDIST_FILES if name not in members]
        problems += [f"sdist holds bytecode: {n}" for n in sorted(members) if n.endswith(".pyc")]
    return problems


def main(argv: list[str] | None = None) -> int:
    """Check ``dist/`` (or the directory given) and report the problems."""
    args = sys.argv[1:] if argv is None else argv
    dist = Path(args[0]) if args else ROOT / "dist"
    problems = check(dist)
    for problem in problems:
        sys.stderr.write(f"check_dist: {problem}\n")
    if not problems:
        sys.stdout.write(f"check_dist: {dist} is in order\n")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
