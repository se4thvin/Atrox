"""The documentation stays in step with the code.

* ``docs/guide/config-reference.md`` is what ``scripts/config_reference.py``
  generates from the configuration models;
* every relative link in the repository's Markdown points at a file that exists,
  and every ``#anchor`` at a heading of that file;
* every slash command of the TUI and every ``atrox`` subcommand is documented in
  the user guide.
"""

import argparse
import importlib.util
import re
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Final

import pytest

from atrox.cli.args import build_parser
from atrox.tui.commands import COMMANDS

ROOT: Final[Path] = Path(__file__).resolve().parent.parent
GUIDE: Final[Path] = ROOT / "docs" / "guide"
# Data, not documentation: the eval fixtures, environments, build output.
SKIPPED_DIRS: Final[frozenset[str]] = frozenset(
    {".git", ".venv", "node_modules", "dist", "build", ".pytest_cache", ".mypy_cache"}
)
SKIPPED_PREFIXES: Final[tuple[Path, ...]] = (ROOT / "evals" / "tasks",)

_FENCE: Final[re.Pattern[str]] = re.compile(r"^(```|~~~).*?^\1", re.MULTILINE | re.DOTALL)
_INLINE_CODE: Final[re.Pattern[str]] = re.compile(r"`[^`\n]*`")
_COMMENT: Final[re.Pattern[str]] = re.compile(r"<!--.*?-->", re.DOTALL)
_LINK: Final[re.Pattern[str]] = re.compile(r"!?\[[^\]\n]*\]\(([^)\s]+)\)")
_HEADING: Final[re.Pattern[str]] = re.compile(r"^#{1,6}\s+(.+?)\s*#*\s*$", re.MULTILINE)


def _load_script(name: str) -> ModuleType:
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"atrox_scripts_{name}", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _markdown_files() -> Iterator[Path]:
    for path in sorted(ROOT.rglob("*.md")):
        if SKIPPED_DIRS.intersection(path.relative_to(ROOT).parts):
            continue
        if any(path.is_relative_to(prefix) for prefix in SKIPPED_PREFIXES):
            continue
        yield path


def _prose(text: str) -> str:
    """Return ``text`` without code blocks, inline code and comments."""
    return _INLINE_CODE.sub("", _FENCE.sub("", _COMMENT.sub("", text)))


def _slug(heading: str) -> str:
    """Return GitHub's anchor for a heading."""
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading).replace("`", "")
    text = re.sub(r"[^\w\- ]", "", text.strip().lower())
    return text.replace(" ", "-")


def _anchors(path: Path) -> set[str]:
    text = _FENCE.sub("", path.read_text(encoding="utf-8"))
    seen: dict[str, int] = {}
    anchors: set[str] = set()
    for heading in _HEADING.findall(text):
        slug = _slug(heading)
        count = seen.get(slug, 0)
        anchors.add(slug if count == 0 else f"{slug}-{count}")
        seen[slug] = count + 1
    return anchors


def test_config_reference_is_up_to_date() -> None:
    module = _load_script("config_reference")
    expected = module.render()
    current = module.OUTPUT.read_text(encoding="utf-8")
    assert current == expected, (
        "docs/guide/config-reference.md is stale: run `uv run python scripts/config_reference.py`"
    )


def test_config_reference_lists_every_key() -> None:
    module = _load_script("config_reference")
    text = module.OUTPUT.read_text(encoding="utf-8")
    for name, model, is_list in module.sections():
        prefix = f"{name}[]" if is_list else name
        for row in module.rows(prefix, model):
            assert f"| `{row.key}` |" in text
            assert row.description, f"{row.key} has no description in its model's docstring"


@pytest.mark.parametrize(
    "path", list(_markdown_files()), ids=lambda p: p.relative_to(ROOT).as_posix()
)
def test_relative_links_resolve(path: Path) -> None:
    broken: list[str] = []
    for target in _LINK.findall(_prose(path.read_text(encoding="utf-8"))):
        if re.match(r"^[a-z][a-z0-9+.-]*:", target):
            continue  # https:, mailto: ...
        file_part, _, anchor = target.partition("#")
        linked = (path.parent / file_part).resolve() if file_part else path
        if not linked.exists():
            broken.append(f"{target}: no such file")
        elif anchor and linked.suffix == ".md" and anchor not in _anchors(linked):
            broken.append(f"{target}: no heading #{anchor}")
    assert not broken, f"{path.relative_to(ROOT)}: " + "; ".join(broken)


def test_every_slash_command_is_documented() -> None:
    text = (GUIDE / "tui.md").read_text(encoding="utf-8")
    missing = [f"/{c.name}" for c in COMMANDS if f"`/{c.name}" not in text]
    assert not missing, f"docs/guide/tui.md does not mention {missing}"


def test_every_subcommand_is_documented() -> None:
    text = (GUIDE / "commands.md").read_text(encoding="utf-8")
    parser = build_parser()
    groups = [
        action for action in parser._actions if isinstance(action, argparse._SubParsersAction)
    ]
    assert groups
    missing = [f"atrox {name}" for name in groups[0].choices if f"`atrox {name}" not in text]
    assert not missing, f"docs/guide/commands.md does not mention {missing}"
