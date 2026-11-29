"""An AST scanner for flag-encoded lifecycles (``docs/ARCHITECTURE.md`` section 3).

Every multi-step lifecycle must be an explicit ``core.statemachine.StateMachine``;
boolean flags, ``None`` sentinels and status strings that stand in for a state are
not allowed. This module finds the patterns that usually mean one, per class:

* ``lifecycle-name``: an instance attribute named like a lifecycle phase
  (``_running``, ``_closed``, ``_phase``, ``_status`` ...) assigned a literal
  (``True``/``False``/``None``/a string) in one of the class's methods.
* ``bool-flag``: an attribute assigned a ``bool`` literal in two or more methods
  and read in a condition.
* ``none-sentinel``: an attribute reset to ``None`` outside ``__init__``,
  set to something else in another method, and read in a condition: a phase
  inferred from which attributes are set.
* ``status-string``: a string literal compared with ``==``/``!=``/``in`` to an
  attribute named ``status``/``state``/``phase``/``stage``.
* ``enum-state``: an attribute assigned an enum member (``Kind.MEMBER``) and
  assigned in two or more methods: a hand-rolled machine without a table.
* ``event-flag``: an ``asyncio.Event`` (or ``threading.Event``) attribute named like
  a lifecycle phase.

The scanner over-reports by design. Every finding is reviewed by hand and is either
converted to a state machine or listed, with a one-line justification, in
``tests/lifecycle_allowlist.py``. ``tests/test_lifecycle_scan.py`` fails on a finding
that is not in the allow-list and on an allow-list entry that matches nothing.
"""

import ast
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

__all__ = ["Finding", "scan_file", "scan_source", "scan_tree"]

LIFECYCLE_WORDS: Final[re.Pattern[str]] = re.compile(
    r"(^|_)(running|closed|closing|started|starting|stopped|stopping|done|active|"
    r"cancell?ed|connected|ready|phase|status|state|finished|opened|shut_?down|"
    r"alive|initiali[sz]ed|loaded|busy|paused|completed|terminated|disposed|"
    r"stage|entered|exited|launched|booted|halted|armed|suspended)($|_)"
)
"""Attribute names that read like a lifecycle phase."""

STATUS_ATTRS: Final[frozenset[str]] = frozenset({"status", "state", "phase", "stage"})
"""Attribute names whose comparison with a string literal is a ``status-string``."""

_INIT_METHODS: Final[frozenset[str]] = frozenset({"__init__", "__post_init__"})
_SEVERAL: Final[int] = 2


@dataclass(frozen=True, slots=True, order=True)
class Finding:
    """One candidate implicit state machine.

    Attributes:
        module: Dotted module name, e.g. ``atrox.tools.todo``.
        owner: Class name, or ``<module>`` for code outside a class.
        attr: The attribute the pattern is about.
        kind: One of the pattern names in the module docstring.
        line: First line where the pattern was seen (informational only).
    """

    module: str
    owner: str
    attr: str
    kind: str
    line: int = field(default=0, compare=False)

    @property
    def key(self) -> tuple[str, str, str, str]:
        """The identity used by the allow-list (the line number is left out)."""
        return (self.module, self.owner, self.attr, self.kind)


@dataclass(slots=True)
class _AttrUse:
    """How one ``self`` attribute is assigned and read across a class's methods."""

    first_line: int
    literal: bool = False
    bool_methods: set[str] = field(default_factory=set)
    none_methods: set[str] = field(default_factory=set)
    value_methods: set[str] = field(default_factory=set)
    assigned_in: set[str] = field(default_factory=set)
    enum_member: bool = False
    tested: bool = False
    event: bool = False


def _self_attr(node: ast.AST) -> str | None:
    if (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id in {"self", "cls"}
    ):
        return node.attr
    return None


def _is_event_ctor(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    if isinstance(func, ast.Attribute):
        return func.attr == "Event"
    return isinstance(func, ast.Name) and func.id == "Event"


def _is_enum_member(node: ast.AST) -> bool:
    """Whether ``node`` looks like ``SomeEnum.MEMBER``."""
    return (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id[:1].isupper()
        and not node.value.id.isupper()
        and node.attr.isupper()
    )


def _conditions(tree: ast.AST) -> Iterator[ast.AST]:
    """Yield every expression whose value decides control flow or a boolean result."""
    for node in ast.walk(tree):
        if isinstance(node, ast.If | ast.While | ast.IfExp | ast.Assert):
            yield node.test
        elif isinstance(node, ast.BoolOp | ast.UnaryOp | ast.Compare):
            yield node
        elif isinstance(node, ast.comprehension):
            yield from node.ifs
        elif isinstance(node, ast.Return) and node.value is not None:
            yield node.value


def _assignments(method: ast.AST) -> Iterator[tuple[str, ast.expr, int]]:
    for node in ast.walk(method):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                name = _self_attr(target)
                if name is not None:
                    yield name, node.value, node.lineno
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            name = _self_attr(node.target)
            if name is not None:
                yield name, node.value, node.lineno


def _record(entry: _AttrUse, method: str, value: ast.expr) -> None:
    """Note one assignment of ``value`` to the attribute in ``method``."""
    entry.assigned_in.add(method)
    entry.enum_member = entry.enum_member or _is_enum_member(value)
    if not isinstance(value, ast.Constant):
        entry.value_methods.add(method)
        entry.event = entry.event or _is_event_ctor(value)
        return
    entry.literal = True
    if isinstance(value.value, bool):
        entry.bool_methods.add(method)
    elif value.value is None:
        entry.none_methods.add(method)
    else:
        entry.value_methods.add(method)


def _collect(cls: ast.ClassDef) -> dict[str, _AttrUse]:
    """Return how each ``self`` attribute is assigned and read in ``cls``'s methods."""
    uses: dict[str, _AttrUse] = {}
    methods = [n for n in cls.body if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)]
    for method in methods:
        for name, value, line in _assignments(method):
            _record(uses.setdefault(name, _AttrUse(line)), method.name, value)
    for method in methods:
        for test in _conditions(method):
            for node in ast.walk(test):
                read = _self_attr(node)
                if read is not None and read in uses:
                    uses[read].tested = True
    return uses


def _kinds(name: str, entry: _AttrUse) -> Iterator[str]:
    """Yield the pattern names that one attribute matches."""
    lifecycle = LIFECYCLE_WORDS.search(name.lstrip("_")) is not None
    if lifecycle and entry.literal:
        yield "lifecycle-name"
    if len(entry.bool_methods) >= _SEVERAL and entry.tested:
        yield "bool-flag"
    resets = entry.none_methods - _INIT_METHODS
    if resets and (entry.value_methods - resets) and entry.tested:
        yield "none-sentinel"
    if entry.enum_member and len(entry.assigned_in) >= _SEVERAL:
        yield "enum-state"
    if lifecycle and entry.event:
        yield "event-flag"


def _scan_class(module: str, cls: ast.ClassDef) -> Iterator[Finding]:
    for name, entry in sorted(_collect(cls).items()):
        for kind in _kinds(name, entry):
            yield Finding(module, cls.name, name, kind, entry.first_line)


def _has_string(node: ast.expr) -> bool:
    if isinstance(node, ast.Constant):
        return isinstance(node.value, str)
    if isinstance(node, ast.Tuple | ast.Set | ast.List):
        return any(isinstance(e, ast.Constant) and isinstance(e.value, str) for e in node.elts)
    return False


def _status_strings(module: str, tree: ast.Module) -> Iterator[Finding]:
    owners: dict[int, str] = {}
    for cls in ast.walk(tree):
        if isinstance(cls, ast.ClassDef):
            for child in ast.walk(cls):
                owners[id(child)] = cls.name  # innermost class wins: walked last
    for node in ast.walk(tree):
        if not isinstance(node, ast.Compare):
            continue
        sides = [node.left, *node.comparators]
        attrs = [s.attr for s in sides if isinstance(s, ast.Attribute) and s.attr in STATUS_ATTRS]
        if attrs and any(_has_string(s) for s in sides):
            owner = owners.get(id(node), "<module>")
            yield Finding(module, owner, attrs[0], "status-string", node.lineno)


def scan_source(source: str, module: str) -> list[Finding]:
    """Return the findings in one module's source, one per (owner, attr, kind)."""
    tree = ast.parse(source)
    found: dict[tuple[str, str, str, str], Finding] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for finding in _scan_class(module, node):
                found.setdefault(finding.key, finding)
    for finding in _status_strings(module, tree):
        found.setdefault(finding.key, finding)
    return sorted(found.values())


def scan_file(path: Path, module: str) -> list[Finding]:
    """Return the findings in one source file, one per (owner, attr, kind)."""
    return scan_source(path.read_text(encoding="utf-8"), module)


def scan_tree(root: Path, package: str) -> list[Finding]:
    """Scan every ``.py`` file under ``root``, the directory of ``package``."""
    findings: list[Finding] = []
    for path in sorted(root.rglob("*.py")):
        parts = list(path.relative_to(root).with_suffix("").parts)
        if parts[-1] == "__init__":
            parts.pop()
        findings.extend(scan_file(path, ".".join([package, *parts])))
    return sorted(findings)
