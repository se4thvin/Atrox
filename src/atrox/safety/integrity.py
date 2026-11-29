"""Durable files: a host-side manifest of what they should hold, enforced at every step.

Some files in the workspace outlive the session and reach later ones as trusted
context: the memory (``.agent/notes/``, ``.agent/inbox/``, ``.agent/log/``,
``.agent/MEMORY.md``, ``.agent/progress.md``) and the instructions (every
``AGENTS.md``, ``CLAUDE.md`` and ``GEMINI.md`` in the workspace, within the bounds
the instruction loader uses, plus ``.agents/skills/``, ``.claude/skills/`` and
``.atrox/``). The policy engine asks or denies before a tool writes them, but it
reads text, and ``git pull``, ``patch``, ``tar x``, a script, a planted link or a
job left running in the background change them without naming them.

**The manifest says what each file must hold** (kind, SHA-256, and up to a size the
bytes). It is kept on the host under the ATROX home, one per workspace
(:class:`IntegrityManifest`), out of reach of the sandbox, and it changes only

* when a **trusted writer reports the exact bytes it wrote**: the memory layer
  tells it every write (it is the ``FileWitness`` of ``atrox.memory``), so a note a
  memory tool saved, the action log line the harness appended or the handoff it
  wrote are taken byte for byte - never "whatever is on disk now";
* when a **person approves an instruction change**, for the bytes they were shown;
* right after ``write``/``edit`` wrote an instruction file it named (the policy
  asked a person first, ``builtin.host-executed-file``), for that path only.

**Any other difference is a foreign change**, whenever it is seen (:class:`DurableFiles`):

* at **session start**, before anything is loaded into the prompt
  (:func:`check_at_start`): a change made since the manifest was last written - by
  a background job that outlived its session, or by hand - is undone for memory
  files; for instruction files it is undone when the previous session was tainted
  and kept otherwise (that is the user editing ``AGENTS.md``); both are reported;
* **before every tool runs** and **after every tool call**, and before a prompt is
  rebuilt (turn start, compaction): memory changes are undone at once, reported
  (``integrity.restored``), audited and taint the session (``tampering``);
  instruction changes are put before a person at the end of the tool step
  (``approval.requested``, kind ``file_change``, with a diff) and undone unless a
  person approves.

With guardrails off nothing is enforced: the manifest follows the disk.

Limits: changes are seen, not prevented, and only at those points; a file bigger
than :data:`MAX_KEPT_BYTES` is watched by its hash only and cannot be restored
(``integrity.unrestorable``, and the session is tainted). Read-only mounts of these
paths in the container are the complementary wall (sandbox hardening).
"""

import asyncio
import contextlib
import difflib
import hashlib
import json
import os
import shutil
import stat
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Final, Literal

from atrox.core import IdGenerator, atomic_write_bytes, canonical_json
from atrox.core.errors import SafetyError
from atrox.core.fsutil import write_in_place_text
from atrox.events import ApprovalRequested, ApprovalResolved, ErrorEvent, EventBus, WarningEvent
from atrox.safety.audit import Actor, AuditLog
from atrox.safety.policy import PolicyGate
from atrox.safety.rules import DEFAULT_SHELL_TOOLS, Action, Effect
from atrox.safety.taint import TaintKind, TaintSource, TaintTracker

__all__ = [
    "FILE_CHANGE_KIND",
    "INSTRUCTION_NAMES",
    "INSTRUCTION_PATHS",
    "MAX_KEPT_BYTES",
    "MEMORY_PATHS",
    "DurableFiles",
    "IntegrityManifest",
    "StartReport",
    "check_at_start",
]

MEMORY_PATHS: Final[tuple[str, ...]] = (
    ".agent/notes",
    ".agent/inbox",
    ".agent/log",
    ".agent/MEMORY.md",
    ".agent/progress.md",
)
"""Workspace paths of the protected memory (files or whole directories)."""

INSTRUCTION_PATHS: Final[tuple[str, ...]] = (".agents/skills", ".claude/skills", ".atrox")
"""Workspace directories of instructions a later session loads (skills, project config)."""

INSTRUCTION_NAMES: Final[tuple[str, ...]] = ("AGENTS.md", "CLAUDE.md", "GEMINI.md")
"""Instruction file names, watched at the root and in nested directories."""

FILE_CHANGE_KIND: Final[str] = "file_change"
"""The policy action kind (and ``approval.requested`` kind) of an instruction change."""

MAX_KEPT_BYTES: Final[int] = 8 * 1024 * 1024
"""Largest file whose bytes are kept for a restore; bigger ones are hashed only."""

_FORMAT: Final[int] = 1
_NESTED_DEPTH: Final[int] = 5
_NESTED_DIRECTORIES: Final[int] = 5000
# The directories the instruction loader does not enter (``atrox.extensions.instructions``).
_SKIPPED: Final[frozenset[str]] = frozenset(
    {"node_modules", "__pycache__", "venv", "vendor", "dist", "build", "target"}
)
_EDIT_TOOLS: Final[frozenset[str]] = frozenset({"write", "edit"})
_DIFF_CHARS: Final[int] = 4000
_CHUNK: Final[int] = 1024 * 1024

Kind = Literal["file", "link", "other"]


@dataclass(frozen=True, slots=True)
class _Entry:
    kind: Kind
    digest: str
    data: bytes | None = field(default=None, compare=False)


def _entry_of(data: bytes, kind: Kind = "file") -> _Entry:
    kept = data if len(data) <= MAX_KEPT_BYTES else None
    return _Entry(kind, hashlib.sha256(data).hexdigest(), kept)


Snapshot = dict[str, _Entry]


# --- what is protected ----------------------------------------------------------------------


def _lower(path: str) -> str:
    return path.lower()


def _is_memory(rel: str) -> bool:
    low = _lower(rel)
    if low == ".agent":  # the directory itself, replaced by a link or a file
        return True
    return any(low == p.lower() or low.startswith(p.lower() + "/") for p in MEMORY_PATHS)


def _is_instruction(rel: str) -> bool:
    low = _lower(rel)
    if low in (".agents", ".claude"):
        return True
    if PurePosixPath(rel).name.lower() in {n.lower() for n in INSTRUCTION_NAMES}:
        return True
    return any(low == p.lower() or low.startswith(p.lower() + "/") for p in INSTRUCTION_PATHS)


# The memory layer's lock files: empty, never read as content (``atrox.memory.locking``).
_LOCK_FILES: Final[frozenset[str]] = frozenset(
    {".agent/log/write.lock", ".agent/log/progress.lock"}
)


def _protected(rel: str) -> bool:
    return _is_memory(rel) or _is_instruction(rel)


def _scan(root: Path) -> Snapshot:
    """Read every protected file of ``root`` (links are recorded, never followed)."""
    found: Snapshot = {}
    for top in (*MEMORY_PATHS, *INSTRUCTION_PATHS):
        if _real_parents_present(root, top, found):
            _walk(root, top, found)
    for rel in _instruction_files(root):
        _walk(root, rel, found)
    return found


def _real_parents_present(root: Path, rel: str, found: Snapshot) -> bool:
    """Whether every directory above ``rel`` is a real directory; records a link as found."""
    parts = rel.split("/")
    for end in range(1, len(parts)):
        parent = "/".join(parts[:end])
        try:
            info = os.lstat(root / parent)
        except OSError:
            return False
        if stat.S_ISLNK(info.st_mode):
            found[parent] = _link(root / parent)
            return False
        if not stat.S_ISDIR(info.st_mode):
            return False
    return True


def _link(path: Path) -> _Entry:
    target = os.readlink(path).encode("utf-8", "surrogateescape")
    return _Entry("link", hashlib.sha256(b"link:" + target).hexdigest(), target)


def _walk(root: Path, rel: str, found: Snapshot) -> None:
    if rel.lower() in _LOCK_FILES:
        return
    path = root / rel
    try:
        info = os.lstat(path)
    except OSError:
        return
    mode = info.st_mode
    if stat.S_ISLNK(mode):
        found[rel] = _link(path)
    elif stat.S_ISDIR(mode):
        try:
            names = sorted(os.listdir(path))
        except OSError:
            found[rel] = _Entry("other", "unreadable")
            return
        for name in names:
            _walk(root, f"{rel}/{name}", found)
    elif stat.S_ISREG(mode):
        found[rel] = _read(path, info.st_size)
    else:
        found[rel] = _Entry("other", f"mode:{stat.S_IFMT(mode)}")


def _read(path: Path, size: int) -> _Entry:
    digest = hashlib.sha256()
    chunks: list[bytes] = []
    keep = size <= MAX_KEPT_BYTES
    try:
        with path.open("rb") as handle:
            while chunk := handle.read(_CHUNK):
                digest.update(chunk)
                if keep:
                    chunks.append(chunk)
    except OSError:
        return _Entry("other", "unreadable")
    return _Entry("file", digest.hexdigest(), b"".join(chunks) if keep else None)


def _instruction_files(root: Path) -> Iterator[str]:
    """Every instruction file at the root and in nested directories (bounded walk)."""
    queue: deque[tuple[Path, str, int]] = deque([(root, "", 0)])
    scanned = 0
    wanted = {name.lower() for name in INSTRUCTION_NAMES}
    while queue and scanned < _NESTED_DIRECTORIES:
        directory, prefix, depth = queue.popleft()
        scanned += 1
        try:
            with os.scandir(directory) as entries:
                listing = sorted(entries, key=lambda entry: entry.name)
        except OSError:
            continue
        for entry in listing:
            if entry.name.lower() in wanted:
                yield f"{prefix}{entry.name}"
                continue
            if depth >= _NESTED_DEPTH or entry.name.startswith(".") or entry.name in _SKIPPED:
                continue
            try:
                if entry.is_dir(follow_symlinks=False):
                    queue.append((Path(entry.path), f"{prefix}{entry.name}/", depth + 1))
            except OSError:
                continue


def _changed(expected: Snapshot, current: Snapshot) -> list[str]:
    paths = expected.keys() | current.keys()
    return sorted(p for p in paths if expected.get(p) != current.get(p))


# --- the persisted manifest -----------------------------------------------------------------


class IntegrityManifest:
    """What the protected files of one workspace must hold, kept under the ATROX home.

    ``<directory>/manifest.json`` lists each file's kind and SHA-256; the bytes
    live in ``<directory>/blobs/<sha256>`` (content-addressed; unreferenced blobs
    are removed). Both are written atomically after every change. It is also the
    ``FileWitness`` of the memory layer: :meth:`wrote`, :meth:`appended` and
    :meth:`removed` take the exact bytes a trusted writer reports.
    """

    def __init__(self, directory: Path, workspace: Path) -> None:
        """Open the manifest of ``workspace`` in ``directory``; read it if it exists.

        Raises:
            SafetyError: If the stored manifest is damaged.
        """
        self._dir: Final[Path] = directory
        self._root: Final[Path] = workspace
        self._entries: Snapshot = {}
        self._tainted = False
        self._stored = self._load()

    # --- state ------------------------------------------------------------------------

    @property
    def stored(self) -> bool:
        """Whether a manifest was on disk when this object was opened."""
        return self._stored

    @property
    def last_tainted(self) -> bool:
        """Whether a session tainted since the manifest was last marked clean."""
        return self._tainted

    @property
    def workspace(self) -> Path:
        """The workspace on the host."""
        return self._root

    def expected(self) -> Snapshot:
        """A copy of what the files must hold."""
        return dict(self._entries)

    def take(self, rel: str, entry: _Entry | None) -> None:
        """Record ``entry`` (``None``: absent) as what ``rel`` must hold, and save."""
        if entry is None:
            self._entries.pop(rel, None)
        else:
            self._entries[rel] = entry
        self.save()

    def take_all(self, snapshot: Snapshot) -> None:
        """Replace the whole manifest by ``snapshot`` (first use, guardrails off)."""
        self._entries = dict(snapshot)
        self.save()

    def mark_tainted(self, tainted: bool) -> None:
        """Record whether the session using the workspace is tainted, and save."""
        if self._tainted != tainted:
            self._tainted = tainted
            self.save()

    # --- the FileWitness --------------------------------------------------------------

    def wrote(self, path: Path, data: bytes) -> None:
        """A trusted writer replaced ``path`` with ``data``."""
        rel = self._relative(path)
        if rel is not None:
            self.take(rel, _entry_of(data))

    def appended(self, path: Path, data: bytes) -> None:
        """A trusted writer appended ``data`` to ``path``."""
        rel = self._relative(path)
        if rel is None:
            return
        before = self._entries.get(rel)
        if before is None:
            self.take(rel, _entry_of(data))
        elif before.kind == "file" and before.data is not None:
            self.take(rel, _entry_of(before.data + data))
        else:
            # Too big to keep: the hash cannot be extended without the bytes.
            current = _scan_one(self._root, rel)
            self.take(rel, current)

    def removed(self, path: Path) -> None:
        """A trusted writer deleted ``path``."""
        rel = self._relative(path)
        if rel is not None:
            self.take(rel, None)

    # --- storage ----------------------------------------------------------------------

    def save(self) -> None:
        """Write the manifest and its blobs (atomically); remove unreferenced blobs."""
        blobs = self._dir / "blobs"
        referenced: set[str] = set()
        entries: dict[str, Any] = {}
        for rel, entry in sorted(self._entries.items()):
            entries[rel] = {
                "kind": entry.kind,
                "sha256": entry.digest,
                "kept": entry.data is not None,
            }
            if entry.data is not None:
                referenced.add(entry.digest)
                blob = blobs / entry.digest
                if not blob.exists():
                    atomic_write_bytes(blob, entry.data)
        document = {
            "format": _FORMAT,
            "workspace": str(self._root),
            "tainted": self._tainted,
            "entries": entries,
        }
        atomic_write_bytes(self._dir / "manifest.json", canonical_json(document).encode("utf-8"))
        if blobs.is_dir():
            for blob in blobs.iterdir():
                if blob.name not in referenced:
                    blob.unlink(missing_ok=True)

    def _load(self) -> bool:
        path = self._dir / "manifest.json"
        try:
            document = json.loads(path.read_bytes())
        except FileNotFoundError:
            return False
        except (OSError, ValueError) as exc:
            raise SafetyError(f"the integrity manifest {path} cannot be read: {exc}") from exc
        if not isinstance(document, dict) or document.get("format") != _FORMAT:
            raise SafetyError(f"the integrity manifest {path} has an unknown format")
        self._tainted = document.get("tainted") is True
        entries = document.get("entries")
        if not isinstance(entries, dict):
            raise SafetyError(f"the integrity manifest {path} is damaged")
        for rel, item in entries.items():
            if not isinstance(item, dict) or item.get("kind") not in ("file", "link", "other"):
                raise SafetyError(f"the integrity manifest {path} is damaged at {rel!r}")
            digest = str(item.get("sha256", ""))
            data: bytes | None = None
            if item.get("kept") is True:
                try:
                    data = (self._dir / "blobs" / digest).read_bytes()
                except OSError:
                    data = None
            self._entries[str(rel)] = _Entry(item["kind"], digest, data)
        return True

    def _relative(self, path: Path) -> str | None:
        try:
            rel = Path(os.path.abspath(path)).relative_to(Path(os.path.abspath(self._root)))
        except ValueError:
            return None
        text = rel.as_posix()
        return text if _protected(text) else None


def _scan_one(root: Path, rel: str) -> _Entry | None:
    found: Snapshot = {}
    _walk(root, rel, found)
    return found.get(rel)


# --- undoing --------------------------------------------------------------------------------


def _undo(root: Path, expected: Snapshot, current: Snapshot, paths: Sequence[str]) -> list[str]:
    """Make ``paths`` hold what ``expected`` says; return the ones that could not be."""
    failed: list[str] = []
    for rel in sorted(paths, key=lambda p: p.count("/"), reverse=True):
        if current.get(rel) is not None and expected.get(rel) != current.get(rel):
            failed.extend(_remove(root, rel))
    for rel in sorted(paths, key=lambda p: p.count("/")):
        want = expected.get(rel)
        if want is not None and _scan_one(root, rel) != want:
            failed.extend(_create(root, rel, want))
    return failed


def _remove(root: Path, rel: str) -> list[str]:
    path = root / rel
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


def _write_back(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path``, in place when it is text.

    The sandbox may bind-mount single memory files read-only, and such a mount
    follows the inode.
    """
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        atomic_write_bytes(path, data)
        return
    write_in_place_text(path, text)


def _create(root: Path, rel: str, want: _Entry) -> list[str]:
    path = root / rel
    try:
        current = root
        for part in rel.split("/")[:-1]:
            current = current / part
            if current.is_symlink() or (current.exists() and not current.is_dir()):
                current.unlink()
            current.mkdir(exist_ok=True)
        if want.kind == "link" and want.data is not None:
            os.symlink(want.data.decode("utf-8", "surrogateescape"), path)
        elif want.kind == "file" and want.data is not None:
            _write_back(path, want.data)
        else:
            return [rel]
    except OSError:
        return [rel]
    return []


@dataclass(frozen=True, slots=True)
class StartReport:
    """What :func:`check_at_start` found.

    Attributes:
        restored: Protected files changed since the manifest was written, undone.
        kept: Instruction files changed since then and kept (the previous session
            was clean, so this is taken as the user's edit).
        failed: Files that could not be restored.
        first_use: No manifest was stored: the files as they are now became it.
    """

    restored: tuple[str, ...] = ()
    kept: tuple[str, ...] = ()
    failed: tuple[str, ...] = ()
    first_use: bool = False


def check_at_start(
    manifest: IntegrityManifest,
    *,
    guardrails: bool = True,
    audit: AuditLog | None = None,
    session_id: str | None = None,
) -> StartReport:
    """Verify the protected files against the stored manifest, before anything is loaded.

    Memory files are restored. Instruction files are restored when a tainted
    session used the workspace since the manifest was marked clean, and kept (and
    reported) otherwise. A workspace seen for the first time, or guardrails off,
    takes the files as they are.
    """
    root = manifest.workspace
    current = _scan(root)
    if not manifest.stored or not guardrails:
        manifest.take_all(current)
        manifest.mark_tainted(False)
        return StartReport(first_use=not manifest.stored)
    expected = manifest.expected()
    changed = _changed(expected, current)
    foreign = [p for p in changed if _is_memory(p) or manifest.last_tainted]
    kept = [p for p in changed if p not in foreign]
    failed = _undo(root, expected, current, foreign) if foreign else []
    after = _scan(root)
    for rel in kept:
        manifest.take(rel, after.get(rel))
    manifest.mark_tainted(False)
    report = StartReport(
        restored=tuple(p for p in foreign if p not in failed),
        kept=tuple(kept),
        failed=tuple(failed),
    )
    if audit is not None and changed:
        # Reported through the StartReport either way; the session start goes on.
        with contextlib.suppress(SafetyError):
            audit.append(
                actor=Actor.RULE,
                action="integrity.start_check",
                target=", ".join(changed)[:300],
                session_id=session_id,
                details={
                    "restored": list(report.restored),
                    "kept": list(report.kept),
                    "failed": list(report.failed),
                },
            )
    return report


# --- the guard of one session --------------------------------------------------------------


class DurableFiles:
    """Enforces the manifest during one session (the ``atrox.engine.taint`` hook)."""

    def __init__(  # noqa: PLR0913 - the collaborators of one session
        self,
        manifest: IntegrityManifest,
        *,
        bus: EventBus,
        session_id: str,
        ids: IdGenerator,
        guardrails: Callable[[], bool],
        audit: AuditLog | None = None,
        taint: TaintTracker | None = None,
        gate: PolicyGate | None = None,
        shell_tools: frozenset[str] = DEFAULT_SHELL_TOOLS,
    ) -> None:
        """Create the guard over ``manifest``; see the module docstring.

        Args:
            manifest: The workspace's manifest (checked with :func:`check_at_start`).
            bus: Where warnings and approval events are published.
            session_id: Stamped on audit records.
            ids: Makes approval ids.
            guardrails: Whether the guardrails are on now (read at every check).
            audit: Where restores and decisions are recorded.
            taint: Tainted when a memory file was tampered with; its taint is
                recorded in the manifest, so the next session start knows.
            gate: Asks a person about an instruction change; ``None`` undoes every
                change ``write``/``edit`` did not make.
            shell_tools: Tools whose touched paths are unknown.
        """
        self._manifest: Final[IntegrityManifest] = manifest
        self._root: Final[Path] = manifest.workspace
        self._bus: Final[EventBus] = bus
        self._session_id: Final[str] = session_id
        self._ids: Final[IdGenerator] = ids
        self._guardrails: Final[Callable[[], bool]] = guardrails
        self._audit: Final[AuditLog | None] = audit
        self._taint: Final[TaintTracker | None] = taint
        self._gate: Final[PolicyGate | None] = gate
        self._shell_tools: Final[frozenset[str]] = shell_tools
        # Instruction changes waiting for a person's answer: path -> who changed it.
        self._pending: Final[dict[str, str]] = {}
        if taint is not None:
            taint.when_tainted(lambda _source: manifest.mark_tainted(True))

    # --- what the engine calls ----------------------------------------------------------

    def verify(self, what: str = "before a prompt is built") -> None:
        """Undo foreign memory changes and queue foreign instruction changes now.

        Called before each tool runs, when a turn starts and before a compaction:
        nothing a background job wrote in the meantime is read as trusted.
        """
        self._check(what, ())

    def after_call(self, tool: str, paths: Sequence[str] = ()) -> None:
        """Check the protected files after ``tool`` ran.

        Args:
            tool: The tool that ran (the routed tool for a ``call_tool`` call).
            paths: The workspace paths it said it touched. For ``write``/``edit``,
                an instruction file among them is taken as written (the policy
                asked a person before); nothing else any tool did is taken.
        """
        named = tuple(p.lower() for p in paths) if tool in _EDIT_TOOLS else ()
        self._check(tool, named)

    async def after_step(self) -> None:
        """Put each queued instruction change before a person; undo what is refused.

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
        tools = ", ".join(sorted(set(self._pending.values())))
        paths = sorted(self._pending)
        self._pending.clear()
        self._restore(paths, _scan(self._root), tools, "instructions")

    # --- checking ---------------------------------------------------------------------

    def _check(self, tool: str, named: tuple[str, ...]) -> None:
        current = _scan(self._root)
        expected = self._manifest.expected()
        changed = _changed(expected, current)
        if not changed:
            return
        if not self._guardrails():
            self._manifest.take_all(current)
            return
        memory = [p for p in changed if _is_memory(p)]
        if memory:
            self._restore(memory, current, tool, "memory")
        for rel in changed:
            if _is_memory(rel):
                continue
            low = rel.lower()
            if any(low == n or low.startswith(n + "/") for n in named):
                self._manifest.take(rel, current.get(rel))
                self._pending.pop(rel, None)
            else:
                self._pending.setdefault(rel, tool)

    # --- deciding -----------------------------------------------------------------------

    async def _decide(self, path: str, members: Sequence[str], tool: str) -> None:
        """Ask once about ``path`` and everything that changed below it (``members``)."""
        current = _scan(self._root)
        expected = self._manifest.expected()
        if all(expected.get(m) == current.get(m) for m in members):
            return
        if not self._guardrails():
            for member in members:
                self._manifest.take(member, current.get(member))
            return
        before, after = expected.get(path), current.get(path)
        change = "created" if before is None else "deleted" if after is None else "changed"
        action = Action(
            tool=FILE_CHANGE_KIND,
            arguments={"path": path, "change": change, "tool": tool},
            kind=FILE_CHANGE_KIND,
            paths=(path,),
        )
        allowed = False
        if self._gate is not None:
            allowed = await self._ask(action, path, change, tool, _diff(expected, current, members))
        if allowed:
            # Exactly what the person was shown; a change made since is foreign again.
            for member in members:
                self._manifest.take(member, current.get(member))
            later = _scan(self._root)
            moved = [m for m in members if later.get(m) != current.get(m)]
            if moved:
                self._pending.update(dict.fromkeys(moved, tool))
        else:
            self._restore(list(members), _scan(self._root), tool, "instructions")

    async def _ask(self, action: Action, path: str, change: str, tool: str, diff: str) -> bool:
        gate = self._gate
        if gate is None:  # pragma: no cover - checked by the caller
            return False
        decision = await gate.check(action)
        if decision.effect is not Effect.ASK:
            return decision.effect is Effect.ALLOW
        approval_id = f"apr_{self._ids.ulid()}"
        payload: dict[str, Any] = {
            "path": path,
            "change": change,
            "tool": tool,
            "diff": diff,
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

    # --- undoing ------------------------------------------------------------------------

    def _restore(self, paths: Sequence[str], current: Snapshot, tool: str, what: str) -> None:
        expected = self._manifest.expected()
        failed = _undo(self._root, expected, current, paths)
        restored = sorted(p for p in paths if p not in failed)
        details: dict[str, Any] = {"paths": list(paths), "tool": tool, "files": what}
        if restored:
            self._bus.publish(
                WarningEvent(
                    code="integrity.restored",
                    message=(
                        f"{', '.join(restored)} changed outside the tools allowed to change "
                        f"it ({tool}); the change was undone"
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
                    f"{', '.join(sorted(paths))} changed outside the tools allowed to",
                )
            )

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
    """Group changed paths under their topmost new directory: one question per change.

    A file whose directory did not exist before is grouped under the highest such
    directory, so a planted skill is one question, not one per file.
    """
    groups: list[tuple[str, list[str]]] = []
    for path in paths:
        if groups and path.startswith(groups[-1][0] + "/"):
            groups[-1][1].append(path)
        else:
            groups.append((path, [path]))
    return groups


def _diff(expected: Snapshot, current: Snapshot, members: Sequence[str]) -> str:
    """A unified diff of the change, for the person deciding (bounded)."""
    lines: list[str] = []
    for member in members:
        before, after = expected.get(member), current.get(member)
        old = _text(before)
        new = _text(after)
        lines.extend(
            difflib.unified_diff(
                old, new, fromfile=f"a/{member}", tofile=f"b/{member}", lineterm=""
            )
        )
    text = "\n".join(lines)
    return text if len(text) <= _DIFF_CHARS else text[: _DIFF_CHARS - 1] + "…"


def _text(entry: _Entry | None) -> list[str]:
    if entry is None:
        return []
    if entry.kind != "file" or entry.data is None:
        return [f"<{entry.kind} {entry.digest[:12]}>"]
    return entry.data.decode("utf-8", "replace").splitlines()
