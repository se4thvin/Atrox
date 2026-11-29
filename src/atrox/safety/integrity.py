"""Durable files: verified after every tool call, restored when changed without leave.

Some files in the workspace outlive the session and reach the next one as trusted
context: the memory (``.agent/notes/``, ``.agent/inbox/``, ``.agent/log/``,
``.agent/MEMORY.md``, ``.agent/progress.md``) and the instructions (``AGENTS.md``,
``CLAUDE.md``, ``GEMINI.md`` at the workspace root, ``.agents/skills/``,
``.claude/skills/``, ``.atrox/``). The policy engine asks or denies before a tool
writes them, but it reads text: ``git pull``, ``git checkout``, ``patch``,
``tar x``, ``cp -r staging/. .``, a script, a planted symbolic link or a ``cd``
followed by relative paths change them without naming them. So the harness does not
rely on reading the command. :class:`DurableFiles` keeps a manifest of these files
on the host (kind, SHA-256 and, up to a size, the bytes) and compares it with the
disk after every tool call that ran:

* **Memory files** may only be changed by the memory tools and the harness itself.
  A change made by any other tool is undone at once (from the manifest), published
  as a ``warning`` (``integrity.restored``), audited, and it taints the session
  (:attr:`~atrox.safety.taint.TaintKind.TAMPERING`). No rule or ``relax`` entry
  lifts this.
* **Instruction files** may be changed by ``write``/``edit`` for the paths they
  name, which the policy has already asked a person about
  (``builtin.host-executed-file``). Any other change is put before a person at the
  end of the tool step (``approval.requested`` with kind ``file_change``, through
  the policy gate, so a tainted session needs a human answer); without an
  approval it is undone.

The manifest follows the harness: :meth:`accept_harness_writes` takes the memory
files as they are after the harness wrote them (action log, handoff, inbox
routing), and :meth:`accept` takes everything as it is at the start of a turn
(what the user changed between turns is theirs). With guardrails off nothing is
checked and the manifest is kept current.

Limits: it sees changes, not reads, and only these paths (a nested ``AGENTS.md``
below the root is not watched). A file bigger than :data:`MAX_KEPT_BYTES` is
watched by its hash only; if it changes it cannot be restored, which is reported as
an ``error`` (``integrity.unrestorable``) and taints the session.
"""

import asyncio
import hashlib
import os
import shutil
import stat
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

from atrox.core import IdGenerator, atomic_write_bytes
from atrox.core.errors import SafetyError
from atrox.events import ApprovalRequested, ApprovalResolved, ErrorEvent, EventBus, WarningEvent
from atrox.safety.audit import Actor, AuditLog
from atrox.safety.policy import DEFAULT_MEMORY_TOOLS, PolicyGate
from atrox.safety.rules import DEFAULT_SHELL_TOOLS, Action, Effect
from atrox.safety.taint import TaintKind, TaintSource, TaintTracker

__all__ = [
    "FILE_CHANGE_KIND",
    "INSTRUCTION_PATHS",
    "MAX_KEPT_BYTES",
    "MEMORY_PATHS",
    "DurableFiles",
]

MEMORY_PATHS: Final[tuple[str, ...]] = (
    ".agent/notes",
    ".agent/inbox",
    ".agent/log",
    ".agent/MEMORY.md",
    ".agent/progress.md",
)
"""Workspace paths of the protected memory (files or whole directories)."""

INSTRUCTION_PATHS: Final[tuple[str, ...]] = (
    "AGENTS.md",
    "CLAUDE.md",
    "GEMINI.md",
    ".agents/skills",
    ".claude/skills",
    ".atrox",
)
"""Workspace paths of the instruction files a later session loads."""

FILE_CHANGE_KIND: Final[str] = "file_change"
"""The policy action kind (and ``approval.requested`` kind) of an instruction change."""

MAX_KEPT_BYTES: Final[int] = 8 * 1024 * 1024
"""Largest file whose bytes are kept for a restore; bigger ones are hashed only."""

_TOTAL_KEPT_BYTES: Final[int] = 64 * 1024 * 1024
_CHUNK: Final[int] = 1024 * 1024

Kind = Literal["file", "dir", "link", "other"]


@dataclass(frozen=True, slots=True)
class _Entry:
    kind: Kind
    digest: str = ""
    data: bytes | None = None


Manifest = dict[str, _Entry]


def _under(path: str, roots: Sequence[str]) -> bool:
    lowered = path.lower()
    return any(lowered == r.lower() or lowered.startswith(r.lower() + "/") for r in roots)


def _parents(roots: Sequence[str]) -> tuple[str, ...]:
    found: dict[str, None] = {}
    for root in roots:
        parts = root.split("/")
        for end in range(1, len(parts)):
            found["/".join(parts[:end])] = None
    return tuple(found)


_MEMORY_PARENTS: Final[tuple[str, ...]] = _parents(MEMORY_PATHS)
_INSTRUCTION_PARENTS: Final[tuple[str, ...]] = _parents(INSTRUCTION_PATHS)


class DurableFiles:
    """The manifest of one session's durable files, and what to do when they change.

    The engine calls :meth:`after_call` after each tool call that ran,
    :meth:`after_step` after each model response's tool calls,
    :meth:`accept_harness_writes` after the harness wrote memory, and
    :meth:`accept` at the start of a turn (the ``atrox.engine.taint`` hook).
    """

    def __init__(  # noqa: PLR0913 - the collaborators of one session
        self,
        workspace: Path,
        *,
        bus: EventBus,
        session_id: str,
        ids: IdGenerator,
        guardrails: Callable[[], bool],
        audit: AuditLog | None = None,
        taint: TaintTracker | None = None,
        gate: PolicyGate | None = None,
        memory_tools: frozenset[str] = DEFAULT_MEMORY_TOOLS,
        shell_tools: frozenset[str] = DEFAULT_SHELL_TOOLS,
    ) -> None:
        """Create the guard and take the manifest of the files as they are now.

        Args:
            workspace: The workspace on the host.
            bus: Where warnings and approval events are published.
            session_id: Stamped on audit records.
            ids: Makes approval ids.
            guardrails: Whether the guardrails are on now (read at every check).
            audit: Where restores and decisions are recorded.
            taint: Tainted when a memory file was tampered with.
            gate: Asks a person about an instruction change; ``None`` undoes every
                change that was not made through ``write``/``edit``.
            memory_tools: The tools that may change the memory files.
            shell_tools: Tools whose touched paths are unknown.
        """
        self._root: Final[Path] = workspace
        self._bus: Final[EventBus] = bus
        self._session_id: Final[str] = session_id
        self._ids: Final[IdGenerator] = ids
        self._guardrails: Final[Callable[[], bool]] = guardrails
        self._audit: Final[AuditLog | None] = audit
        self._taint: Final[TaintTracker | None] = taint
        self._gate: Final[PolicyGate | None] = gate
        self._memory_tools: Final[frozenset[str]] = memory_tools
        self._shell_tools: Final[frozenset[str]] = shell_tools
        self._manifest: Manifest = self._scan()
        # Instruction changes waiting for a person's answer: path -> tool.
        self._pending: Final[dict[str, str]] = {}

    # --- what the engine calls ----------------------------------------------------------

    def accept(self) -> None:
        """Take every durable file as it is now (start of a turn)."""
        self._manifest = self._scan()
        self._pending.clear()

    def accept_harness_writes(self) -> None:
        """Take the memory files as they are now: the harness itself just wrote them."""
        current = self._scan()
        self._take(current, [p for p in _changed(self._manifest, current) if _is_memory(p)])

    def after_call(self, tool: str, paths: Sequence[str] = ()) -> None:
        """Compare the durable files with the manifest after ``tool`` ran.

        Args:
            tool: The tool that ran (the routed tool for a ``call_tool`` call).
            paths: The workspace paths it said it touched.
        """
        current = self._scan()
        changed = _changed(self._manifest, current)
        if not self._guardrails():
            self._take(current, changed)
            return
        memory = [p for p in changed if _is_memory(p)]
        if memory:
            if tool in self._memory_tools:
                self._take(current, memory)
            else:
                self._undo(memory, current, tool, "memory")
        named = tuple(p.lower() for p in paths) if tool not in self._shell_tools else ()
        for path in (p for p in changed if not _is_memory(p)):
            if any(path.lower() == n or path.lower().startswith(n + "/") for n in named):
                self._take(current, [path])
            else:
                self._pending.setdefault(path, tool)

    async def after_step(self) -> None:
        """Put each instruction change of the step before a person; undo what is refused.

        Cancelling the call (interrupt, time limit) undoes what was not answered.
        """
        try:
            for root, members in _groups(sorted(self._pending)):
                await self._decide(root, members, self._pending[root])
                for member in members:
                    del self._pending[member]
        finally:
            self.restore_pending()

    def restore_pending(self) -> None:
        """Undo every instruction change still waiting for an answer."""
        if not self._pending:
            return
        current = self._scan()
        tools = sorted(set(self._pending.values()))
        paths = sorted(self._pending)
        self._pending.clear()
        self._undo(paths, current, ", ".join(tools), "instructions")

    # --- deciding -------------------------------------------------------------------------

    async def _decide(self, path: str, members: Sequence[str], tool: str) -> None:
        """Ask once about ``path`` and everything that changed below it (``members``)."""
        current = self._scan()
        if all(self._manifest.get(m) == current.get(m) for m in members):
            return
        if not self._guardrails():
            self._take(current, members)
            return
        before, after = self._manifest.get(path), current.get(path)
        change = "created" if before is None else "deleted" if after is None else "changed"
        action = Action(
            tool=FILE_CHANGE_KIND,
            arguments={"path": path, "change": change, "tool": tool},
            kind=FILE_CHANGE_KIND,
            paths=(path,),
        )
        allowed = False
        if self._gate is not None:
            allowed = await self._ask(action, path, change, tool)
        if allowed:
            self._take(self._scan(), members)
        else:
            self._undo(members, self._scan(), tool, "instructions")

    async def _ask(self, action: Action, path: str, change: str, tool: str) -> bool:
        gate = self._gate
        assert gate is not None
        decision = await gate.check(action)
        if decision.effect is not Effect.ASK:
            return decision.effect is Effect.ALLOW
        approval_id = f"apr_{self._ids.ulid()}"
        payload: dict[str, Any] = {
            "path": path,
            "change": change,
            "tool": tool,
            "rule": decision.rule_id,
            "reason": decision.reason,
        }
        if decision.taint is not None:
            payload["taint"] = decision.taint.to_json()
        self._bus.publish(
            ApprovalRequested(
                approval_id=approval_id,
                kind=FILE_CHANGE_KIND,
                summary=f"keep the change to {path} ({change} by {tool})?",
                payload=payload,
            )
        )
        try:
            answered = await gate.resolve(action, approval_id)
        except asyncio.CancelledError:
            self._bus.publish(
                ApprovalResolved(
                    approval_id=approval_id, decision="denied", by="interrupt", reason="interrupted"
                )
            )
            raise
        allowed = answered.effect is Effect.ALLOW
        self._bus.publish(
            ApprovalResolved(
                approval_id=approval_id,
                decision="approved" if allowed else "denied",
                by=answered.by,
                reason=answered.reason,
            )
        )
        return allowed

    # --- the manifest ---------------------------------------------------------------------

    def _take(self, current: Manifest, paths: Sequence[str]) -> None:
        for path in paths:
            entry = current.get(path)
            if entry is None:
                self._manifest.pop(path, None)
            else:
                self._manifest[path] = entry

    def _scan(self) -> Manifest:
        found: Manifest = {}
        budget = [_TOTAL_KEPT_BYTES]
        for parent in (*_MEMORY_PARENTS, *_INSTRUCTION_PARENTS):
            self._entry(parent, found, budget, recurse=False)
        for root in (*MEMORY_PATHS, *INSTRUCTION_PATHS):
            parents = root.split("/")[:-1]
            if any(
                found.get("/".join(parents[: end + 1]), _Entry("other")).kind != "dir"
                for end in range(len(parents))
            ):
                continue  # a parent is missing or is a link: nothing below it is read
            self._entry(root, found, budget, recurse=True)
        return found

    def _entry(self, rel: str, found: Manifest, budget: list[int], *, recurse: bool) -> None:
        path = self._root / rel
        try:
            info = os.lstat(path)
        except (FileNotFoundError, NotADirectoryError):
            return
        except OSError:
            found[rel] = _Entry("other", "unreadable")
            return
        mode = info.st_mode
        if stat.S_ISLNK(mode):
            target = os.readlink(path).encode("utf-8", "surrogateescape")
            found[rel] = _Entry("link", hashlib.sha256(target).hexdigest(), target)
        elif stat.S_ISDIR(mode):
            found[rel] = _Entry("dir")
            if recurse:
                try:
                    names = sorted(os.listdir(path))
                except OSError:
                    found[rel] = _Entry("other", "unreadable")
                    return
                for name in names:
                    self._entry(f"{rel}/{name}", found, budget, recurse=True)
        elif stat.S_ISREG(mode):
            found[rel] = self._file(path, info.st_size, budget)
        else:
            found[rel] = _Entry("other", str(stat.S_IFMT(mode)))

    @staticmethod
    def _file(path: Path, size: int, budget: list[int]) -> _Entry:
        digest = hashlib.sha256()
        kept = size <= MAX_KEPT_BYTES and size <= budget[0]
        chunks: list[bytes] = []
        try:
            with path.open("rb") as handle:
                while chunk := handle.read(_CHUNK):
                    digest.update(chunk)
                    if kept:
                        chunks.append(chunk)
        except OSError:
            return _Entry("other", "unreadable")
        data = b"".join(chunks) if kept else None
        if data is not None:
            budget[0] -= len(data)
        return _Entry("file", digest.hexdigest(), data)

    # --- undoing --------------------------------------------------------------------------

    def _undo(self, paths: Sequence[str], current: Manifest, tool: str, what: str) -> None:
        failed: list[str] = []
        # Remove what should not be there, deepest first; then rebuild, shallowest first.
        for path in sorted(paths, key=lambda p: p.count("/"), reverse=True):
            want, have = self._manifest.get(path), current.get(path)
            if have is not None and (want is None or want != have) and not _same_dir(want, have):
                failed.extend(self._remove(path))
        for path in sorted(paths, key=lambda p: p.count("/")):
            want = self._manifest.get(path)
            if want is not None and current.get(path) != want:
                failed.extend(self._create(path, want))
        restored = sorted(p for p in paths if p not in failed)
        details: dict[str, Any] = {"paths": list(paths), "tool": tool, "files": what}
        if restored:
            self._bus.publish(
                WarningEvent(
                    code="integrity.restored",
                    message=(
                        f"`{tool}` changed {', '.join(restored)} without leave; the change "
                        "was undone"
                    ),
                    details=details,
                )
            )
        if failed:
            self._bus.publish(
                ErrorEvent(
                    code="integrity.unrestorable",
                    message=f"{', '.join(sorted(failed))} could not be restored",
                    details=details,
                )
            )
        self._record(tool, paths, restored, failed, what)
        if self._taint is not None and (what == "memory" or failed):
            self._taint.taint(
                TaintSource(
                    TaintKind.TAMPERING,
                    tool,
                    f"changed {', '.join(sorted(paths))} outside the tools allowed to",
                )
            )

    def _remove(self, rel: str) -> list[str]:
        path = self._root / rel
        try:
            if path.is_symlink() or not path.is_dir():
                path.unlink()
            else:
                shutil.rmtree(path)
        except FileNotFoundError:
            return []
        except OSError:
            return [rel]
        return []

    def _create(self, rel: str, want: _Entry) -> list[str]:
        path = self._root / rel
        try:
            self._real_parents(rel)
            if want.kind == "dir":
                path.mkdir(exist_ok=True)
            elif want.kind == "link" and want.data is not None:
                os.symlink(want.data.decode("utf-8", "surrogateescape"), path)
            elif want.kind == "file" and want.data is not None:
                atomic_write_bytes(path, want.data)
            else:
                return [rel]
        except OSError:
            return [rel]
        return []

    def _real_parents(self, rel: str) -> None:
        """Make every directory above ``rel`` a real directory (no planted link)."""
        current = self._root
        for part in rel.split("/")[:-1]:
            current = current / part
            if current.is_symlink() or (current.exists() and not current.is_dir()):
                current.unlink()
            current.mkdir(exist_ok=True)

    def _record(
        self,
        tool: str,
        paths: Sequence[str],
        restored: Sequence[str],
        failed: Sequence[str],
        what: str,
    ) -> None:
        if self._audit is None:
            return
        try:
            self._audit.append(
                actor=Actor.RULE,
                action="integrity.restored",
                target=", ".join(sorted(paths))[:300],
                session_id=self._session_id,
                details={
                    "tool": tool,
                    "files": what,
                    "restored": list(restored),
                    "failed": list(failed),
                },
            )
        except SafetyError as exc:
            self._bus.publish(
                ErrorEvent(
                    code="integrity.audit_failed",
                    message=f"a restore of protected files could not be recorded ({exc})",
                    error_type=type(exc).__name__,
                )
            )


def _groups(paths: Sequence[str]) -> list[tuple[str, list[str]]]:
    """Group sorted ``paths`` under the topmost of them: a new directory is one change."""
    groups: list[tuple[str, list[str]]] = []
    for path in paths:
        if groups and path.startswith(groups[-1][0] + "/"):
            groups[-1][1].append(path)
        else:
            groups.append((path, [path]))
    return groups


def _changed(before: Manifest, after: Manifest) -> list[str]:
    return sorted(p for p in before.keys() | after.keys() if before.get(p) != after.get(p))


def _same_dir(want: _Entry | None, have: _Entry | None) -> bool:
    return want is not None and have is not None and want.kind == have.kind == "dir"


def _is_memory(path: str) -> bool:
    return _under(path, MEMORY_PATHS) or path.lower() in (p.lower() for p in _MEMORY_PARENTS)
