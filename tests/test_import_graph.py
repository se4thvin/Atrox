"""Static import-graph rules that import-linter cannot express.

The module import graph of ``atrox`` is built from source with ``ast`` (every ``import``
and ``from ... import``, absolute or relative, wherever it appears in a file) and two
rules from ``docs/ARCHITECTURE.md`` section 2 are checked on it:

* 2.3: no import cycle of any shape. import-linter's ``acyclic_siblings`` contract
  misses a package ``__init__`` that imports a child module which imports the package
  back; this test rejects every cycle in the module graph.
* 2.4: ``atrox.core`` imports nothing from ``atrox`` outside ``atrox.core`` (the root
  package included, which the ``layers`` contract does not cover) and otherwise only
  the standard library and pydantic. That is an allow-list, and import-linter's
  ``forbidden`` contract is a deny-list.

An import of a package counts as a dependency on that package's ``__init__`` only, not on
its parents, so a package may re-export names from its own children.
"""

import ast
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Final

import pytest

import atrox

ATROX_ROOT: Final[Path] = Path(atrox.__file__).parent
CORE_ALLOWED_THIRD_PARTY: Final[frozenset[str]] = frozenset({"pydantic"})

Graph = dict[str, set[str]]


def discover_modules(root: Path, package: str) -> dict[str, Path]:
    """Map every module name under ``package`` (rooted at ``root``) to its file."""
    modules: dict[str, Path] = {}
    for path in sorted(root.rglob("*.py")):
        parts = list(path.relative_to(root).with_suffix("").parts)
        if parts[-1] == "__init__":
            parts.pop()
        modules[".".join([package, *parts])] = path
    return modules


def imported_names(module: str, path: Path) -> set[str]:
    """Return every absolute dotted name that ``module`` imports.

    ``from a.b import c`` yields ``a.b.c``: the caller decides whether that is the
    module ``a.b.c`` or the name ``c`` inside ``a.b``.
    """
    is_package = path.name == "__init__.py"
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                # Level 1 is the containing package: the module itself for an __init__.
                anchor = module.split(".")
                drop = node.level - 1 if is_package else node.level
                anchor = anchor[: len(anchor) - drop]
                base = ".".join([*anchor, base] if base else anchor)
            names.update(f"{base}.{alias.name}" for alias in node.names)
    return names


def resolve_internal(name: str, modules: Iterable[str]) -> str | None:
    """Return the longest known module that ``name`` refers to, if any."""
    known = set(modules)
    parts = name.split(".")
    while parts:
        candidate = ".".join(parts)
        if candidate in known:
            return candidate
        parts.pop()
    return None


def build_graph(root: Path, package: str) -> tuple[Graph, Graph]:
    """Build the internal module graph and the external top-level imports per module."""
    modules = discover_modules(root, package)
    internal: Graph = {name: set() for name in modules}
    external: Graph = {name: set() for name in modules}
    for module, path in modules.items():
        for name in imported_names(module, path):
            if name == package or name.startswith(f"{package}."):
                target = resolve_internal(name, modules)
                if target is not None:
                    internal[module].add(target)
            else:
                external[module].add(name.split(".")[0])
    return internal, external


def find_cycles(graph: Mapping[str, set[str]]) -> list[list[str]]:
    """Return every group of modules that import each other (Tarjan's SCC, iterative)."""
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    cycles: list[list[str]] = []

    for start in sorted(graph):
        if start in index:
            continue
        index[start] = low[start] = len(index)
        stack.append(start)
        on_stack.add(start)
        work = [(start, iter(sorted(graph[start])))]
        while work:
            node, successors = work[-1]
            pushed = False
            for nxt in successors:
                if nxt not in index:
                    index[nxt] = low[nxt] = len(index)
                    stack.append(nxt)
                    on_stack.add(nxt)
                    work.append((nxt, iter(sorted(graph[nxt]))))
                    pushed = True
                    break
                if nxt in on_stack:
                    low[node] = min(low[node], index[nxt])
            if pushed:
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[node])
            if low[node] == index[node]:
                component: list[str] = []
                while True:
                    member = stack.pop()
                    on_stack.discard(member)
                    component.append(member)
                    if member == node:
                        break
                if len(component) > 1 or node in graph[node]:
                    cycles.append(sorted(component))
    return sorted(cycles)


def core_violations(
    internal: Mapping[str, set[str]], external: Mapping[str, set[str]], package: str
) -> dict[str, set[str]]:
    """Return the imports of ``<package>.core`` modules that rule 2.4 does not allow.

    Not allowed: any module of ``package`` outside ``<package>.core`` (the root package
    included), and any third-party package other than pydantic.
    """
    allowed = sys.stdlib_module_names | CORE_ALLOWED_THIRD_PARTY
    core = f"{package}.core"

    def in_core(module: str) -> bool:
        return module == core or module.startswith(f"{core}.")

    violations: dict[str, set[str]] = {}
    for module in internal:
        if not in_core(module):
            continue
        bad = {target for target in internal[module] if not in_core(target)}
        bad |= external[module] - allowed
        if bad:
            violations[module] = bad
    return violations


def write_package(root: Path, files: Mapping[str, str]) -> Path:
    """Create a throwaway package named ``pkg`` under ``root`` and return its directory."""
    for relative, source in files.items():
        path = root / "pkg" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
    return root / "pkg"


# --- the rules, applied to atrox ---------------------------------------------------


def test_atrox_has_no_import_cycles() -> None:
    internal, _ = build_graph(ATROX_ROOT, "atrox")
    assert internal, "no modules found"
    assert find_cycles(internal) == []


def test_atrox_core_imports_only_itself_stdlib_and_pydantic() -> None:
    internal, external = build_graph(ATROX_ROOT, "atrox")
    assert core_violations(internal, external, "atrox") == {}


def test_real_graph_sees_the_cli_importing_the_root_package() -> None:
    internal, _ = build_graph(ATROX_ROOT, "atrox")
    # `atrox.cli.args` reads the version from the root package, and the entry point
    # imports the parser (the commands are imported inside functions, also seen).
    assert "atrox" in internal["atrox.cli.args"]
    assert {"atrox.cli.args", "atrox.cli.headless"} <= internal["atrox.cli.main"]


# --- the checker itself, on throwaway packages -------------------------------------


def test_acyclic_package_passes(tmp_path: Path) -> None:
    root = write_package(
        tmp_path,
        {
            "__init__.py": "",
            "core/__init__.py": "from .a import X\nfrom pkg.core import b\n",
            "core/a.py": "from . import b\nX = 1\n",
            "core/b.py": "import os\n",
            "top.py": "from pkg.core import X\nfrom .core.a import X as Y\n",
        },
    )
    internal, _ = build_graph(root, "pkg")
    assert internal["pkg.core"] == {"pkg.core.a", "pkg.core.b"}
    assert internal["pkg.core.a"] == {"pkg.core.b"}
    assert internal["pkg.top"] == {"pkg.core", "pkg.core.a"}
    assert find_cycles(internal) == []


@pytest.mark.parametrize(
    ("files", "expected"),
    [
        pytest.param(
            {"a.py": "from pkg import b\n", "b.py": "import pkg.a\n"},
            [["pkg.a", "pkg.b"]],
            id="siblings",
        ),
        pytest.param(
            {"core/__init__.py": "from .a import X\n", "core/a.py": "import pkg.core\nX = 1\n"},
            [["pkg.core", "pkg.core.a"]],
            id="init-and-child-absolute",
        ),
        pytest.param(
            {"core/__init__.py": "from . import a\n", "core/a.py": "from . import NAME\n"},
            [["pkg.core", "pkg.core.a"]],
            id="init-and-child-relative",
        ),
        pytest.param(
            {
                "x/__init__.py": "",
                "x/m.py": "from ..y.n import N\n",
                "y/__init__.py": "",
                "y/n.py": "from ..z import o\n",
                "z/__init__.py": "",
                "z/o.py": "def f():\n    from pkg.x import m\n",
            },
            [["pkg.x.m", "pkg.y.n", "pkg.z.o"]],
            id="three-packages-with-a-function-level-import",
        ),
        pytest.param({"a.py": "import pkg.a\n"}, [["pkg.a"]], id="self-import"),
    ],
)
def test_cycles_are_reported(
    tmp_path: Path, files: dict[str, str], expected: list[list[str]]
) -> None:
    root = write_package(tmp_path, {"__init__.py": "", **files})
    internal, _ = build_graph(root, "pkg")
    assert find_cycles(internal) == expected


def test_core_allow_list(tmp_path: Path) -> None:
    root = write_package(
        tmp_path,
        {
            "__init__.py": "",
            "core/__init__.py": "import json\nfrom pydantic import BaseModel\n",
            "core/ok.py": "from . import NAME\nfrom pkg.core.sub import deep\n",
            "core/sub/__init__.py": "",
            "core/sub/deep.py": "from ... import core\n",
            "core/bad.py": "import httpx\nfrom mcp.client import stdio\nimport os.path\n",
            "core/root.py": "from pkg import __version__\n",
            "core/up.py": "from ..providers import x\nfrom .. import events\n",
            "providers/__init__.py": "import httpx\n",
            "events.py": "from pkg.core import ok\n",
        },
    )
    internal, external = build_graph(root, "pkg")
    assert core_violations(internal, external, "pkg") == {
        "pkg.core.bad": {"httpx", "mcp"},
        "pkg.core.root": {"pkg"},
        "pkg.core.up": {"pkg.providers", "pkg.events"},
    }
