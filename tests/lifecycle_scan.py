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
* ``literal-state``: a private attribute, whatever its name, that is assigned
  string or enum-member literals in two or more methods and compared in a
  condition; or that is compared to such a literal and assigned in two or more
  methods. This catches a ``_mode`` or ``_status`` if-chain by its shape.
* ``event-flag``: an ``asyncio.Event`` (or ``threading.Event``) attribute named like
  a lifecycle phase.
* ``event-gate``: an ``Event`` attribute, whatever its name, that is ``set()`` in one
  method and checked (``is_set()``) or waited on (``wait()``) in another: a flag
  that gates behaviour.

The scanner over-reports by design. Every finding is reviewed by hand and is either
converted to a state machine or listed, with a one-line justification, in
``tests/lifecycle_allowlist.py``. ``tests/test_lifecycle_scan.py`` fails on a finding
that is not in the allow-list and on an allow-list entry that matches nothing.
"""

import ast
import os
import re
from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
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

MAX_WORKERS: Final[int] = 4
"""Most worker processes :func:`scan_tree` starts."""

_MIN_PARALLEL_FILES: Final[int] = 32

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
    state_literal_methods: set[str] = field(default_factory=set)
    compared: bool = False
    compared_to_literal: bool = False
    set_methods: set[str] = field(default_factory=set)
    check_methods: set[str] = field(default_factory=set)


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
        and node.value.id.lstrip("_")[:1].isupper()
        and not node.value.id.isupper()
        and node.attr.isupper()
    )


def _is_state_literal(node: ast.AST) -> bool:
    """Whether ``node`` is a string literal or looks like ``SomeEnum.MEMBER``."""
    if isinstance(node, ast.Constant):
        return isinstance(node.value, str)
    return _is_enum_member(node)


def _note_compare(node: ast.Compare, compared: dict[str, bool]) -> None:
    """Note the ``self`` attributes compared in ``node`` and whether to a state literal."""
    sides = [node.left, *node.comparators]
    literal = any(
        _is_state_literal(side)
        or (
            isinstance(side, ast.Tuple | ast.Set | ast.List)
            and any(map(_is_state_literal, side.elts))
        )
        for side in sides
    )
    for side in sides:
        name = _self_attr(side)
        if name is not None:
            compared[name] = compared.get(name, False) or literal


_EVENT_CHECKS: Final[frozenset[str]] = frozenset({"is_set", "wait"})


def _event_call(node: ast.Call) -> tuple[str, str] | None:
    """Return ``(attribute, method)`` for a call such as ``self._x.set()``."""
    func = node.func
    if not isinstance(func, ast.Attribute):
        return None
    name = _self_attr(func.value)
    return None if name is None else (name, func.attr)


def _condition_roots(node: ast.AST) -> list[ast.AST]:
    """Return the expressions of ``node`` whose value decides control flow or a result."""
    if isinstance(node, ast.If | ast.While | ast.IfExp | ast.Assert):
        return [node.test]
    if isinstance(node, ast.BoolOp | ast.UnaryOp | ast.Compare):
        return [node]
    if isinstance(node, ast.comprehension):
        return list(node.ifs)
    if isinstance(node, ast.Return) and node.value is not None:
        return [node.value]
    return []


def _assigned(node: ast.AST) -> Iterator[tuple[str, ast.expr]]:
    """Yield ``(attribute, value)`` for each ``self`` attribute that ``node`` assigns."""
    if isinstance(node, ast.Assign):
        for target in node.targets:
            name = _self_attr(target)
            if name is not None:
                yield name, node.value
            elif (
                isinstance(target, ast.Tuple)
                and isinstance(node.value, ast.Tuple)
                and len(target.elts) == len(node.value.elts)
            ):
                # `handle, self._handle = self._handle, None`: a swap is a reset too.
                for element, value in zip(target.elts, node.value.elts, strict=True):
                    name = _self_attr(element)
                    if name is not None:
                        yield name, value
    elif isinstance(node, ast.AnnAssign) and node.value is not None:
        name = _self_attr(node.target)
        if name is not None:
            yield name, node.value


@dataclass(slots=True)
class _Reads:
    """What one walk over a class's methods saw read, before it is matched to assignments."""

    tested: set[str] = field(default_factory=set)
    compared: dict[str, bool] = field(default_factory=dict)
    calls: list[tuple[str, str, str]] = field(default_factory=list)
    seen: set[int] = field(default_factory=set)

    def condition(self, root: ast.AST) -> None:
        """Mark the ``self`` attributes inside ``root``; each node is visited once."""
        stack = [root]
        while stack:
            node = stack.pop()
            if id(node) in self.seen:
                continue  # part of a condition already marked: its subtree is done
            self.seen.add(id(node))
            name = _self_attr(node)
            if name is not None:
                self.tested.add(name)
            stack.extend(ast.iter_child_nodes(node))

    def apply(self, uses: dict[str, _AttrUse]) -> None:
        """Copy what was read onto the attributes that are assigned in the class."""
        for name in self.tested & uses.keys():
            uses[name].tested = True
        for name, literal in self.compared.items():
            if name in uses:
                uses[name].compared = True
                uses[name].compared_to_literal = literal
        for name, verb, method_name in self.calls:
            entry = uses.get(name)
            if entry is None or not entry.event:
                continue
            if verb == "set":
                entry.set_methods.add(method_name)
            elif verb in _EVENT_CHECKS:
                entry.check_methods.add(method_name)


def _record(entry: _AttrUse, method: str, value: ast.expr) -> None:
    """Note one assignment of ``value`` to the attribute in ``method``."""
    entry.assigned_in.add(method)
    entry.enum_member = entry.enum_member or _is_enum_member(value)
    if _is_state_literal(value):
        entry.state_literal_methods.add(method)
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
    """Return how each ``self`` attribute is assigned and read in ``cls``'s methods.

    One walk per method: assignments are recorded at once, reads are gathered and
    matched to the assigned attributes at the end.
    """
    uses: dict[str, _AttrUse] = {}
    reads = _Reads()
    for method in cls.body:
        if not isinstance(method, ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        for node in ast.walk(method):
            for name, value in _assigned(node):
                _record(uses.setdefault(name, _AttrUse(value.lineno)), method.name, value)
            if isinstance(node, ast.Compare):
                _note_compare(node, reads.compared)
            elif isinstance(node, ast.Call):
                call = _event_call(node)
                if call is not None:
                    reads.calls.append((*call, method.name))
            for root in _condition_roots(node):
                reads.condition(root)
    reads.apply(uses)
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
    if name.startswith("_") and (
        (len(entry.state_literal_methods) >= _SEVERAL and entry.compared)
        or (entry.compared_to_literal and len(entry.assigned_in) >= _SEVERAL)
    ):
        yield "literal-state"
    if lifecycle and entry.event:
        yield "event-flag"
    if entry.set_methods and entry.check_methods - entry.set_methods:
        yield "event-gate"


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


def _owned(tree: ast.Module) -> Iterator[tuple[ast.AST, str]]:
    """Yield every node with the name of its innermost enclosing class."""
    stack: list[tuple[ast.AST, str]] = [(tree, "<module>")]
    while stack:
        node, owner = stack.pop()
        yield node, owner
        inner = node.name if isinstance(node, ast.ClassDef) else owner
        stack.extend((child, inner) for child in ast.iter_child_nodes(node))


def _scan_module(module: str, tree: ast.Module) -> Iterator[Finding]:
    """Yield the class findings and the ``status-string`` findings, in one walk."""
    for node, owner in _owned(tree):
        if isinstance(node, ast.ClassDef):
            yield from _scan_class(module, node)
        elif isinstance(node, ast.Compare):
            sides = [node.left, *node.comparators]
            attrs = [
                s.attr for s in sides if isinstance(s, ast.Attribute) and s.attr in STATUS_ATTRS
            ]
            if attrs and any(_has_string(s) for s in sides):
                yield Finding(module, owner, attrs[0], "status-string", node.lineno)


def scan_source(source: str, module: str) -> list[Finding]:
    """Return the findings in one module's source, one per (owner, attr, kind)."""
    tree = ast.parse(source)
    found: dict[tuple[str, str, str, str], Finding] = {}
    for finding in _scan_module(module, tree):
        # The first finding of a key in source order keeps its line number.
        if finding.key not in found or finding.line < found[finding.key].line:
            found[finding.key] = finding
    return sorted(found.values())


def scan_file(path: Path, module: str) -> list[Finding]:
    """Return the findings in one source file, one per (owner, attr, kind)."""
    return scan_source(path.read_text(encoding="utf-8"), module)


def _scan_batch(batch: Sequence[tuple[str, str]]) -> list[Finding]:
    """Scan ``(path, module)`` pairs; the unit of work of one worker process."""
    return [f for path, module in batch for f in scan_file(Path(path), module)]


def scan_tree(root: Path, package: str, *, workers: int | None = None) -> list[Finding]:
    """Scan every ``.py`` file under ``root``, the directory of ``package``.

    Parsing dominates, so the files are spread over a few worker processes
    (``workers``; by default up to :data:`MAX_WORKERS`, and none for a small tree;
    ``1`` scans in this process).
    """
    jobs: list[tuple[str, str]] = []
    for path in sorted(root.rglob("*.py")):
        parts = list(path.relative_to(root).with_suffix("").parts)
        if parts[-1] == "__init__":
            parts.pop()
        jobs.append((str(path), ".".join([package, *parts])))
    if workers is None:
        few = len(jobs) < _MIN_PARALLEL_FILES
        workers = 1 if few else min(MAX_WORKERS, os.cpu_count() or 1)
    count = min(workers, len(jobs))
    if count <= 1:
        return sorted(_scan_batch(jobs))
    batches = [jobs[i::count] for i in range(count)]
    with ProcessPoolExecutor(max_workers=count) as pool:
        return sorted(f for found in pool.map(_scan_batch, batches) for f in found)
