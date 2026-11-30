"""The slash commands that act on the session's subsystems.

``/compact``, ``/undo``, ``/rewind``, ``/snapshots``, ``/mcp``, ``/memory``,
``/skills`` and ``/trust`` call the session's controls (``atrox.app.Session``: the
same operations back the ``atrox`` subcommands) and turn the result into something
to show. :class:`Controls` holds no Textual widget; each command returns a
:class:`Reply` that the application adds to the conversation.

Approvals of MCP servers and changed tool definitions are bound to what was
*shown*: ``/mcp`` lists each pending server with its definition and each changed
tool with its new definition hash, and ``/mcp approve NAME`` approves exactly the
fingerprint or hash that listing showed. If the definition changed since, the
approval is refused and the listing must be looked at again.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from rich.console import Group, RenderableType
from rich.table import Table
from rich.text import Text

from atrox.app import Session
from atrox.core import AtroxError, NothingToUndo
from atrox.tui.blocks import NoticeKind
from atrox.tui.exact import visible
from atrox.tui.text import NOTE_PREFIX, one_line, plural
from atrox.tui.theme import Palette

__all__ = ["MAX_INDEX_LINES", "SNAPSHOTS_SHOWN", "Controls", "Reply"]

SNAPSHOTS_SHOWN: Final[int] = 15
"""Snapshots ``/snapshots`` lists (the newest)."""

MAX_INDEX_LINES: Final[int] = 40
"""Lines of the memory index ``/memory`` shows."""

_MIB: Final[int] = 1024 * 1024


@dataclass(frozen=True, slots=True)
class Reply:
    """What a command shows.

    Attributes:
        body: A line (a notice) or a block of output.
        kind: How a line is marked.
    """

    body: str | RenderableType
    kind: NoticeKind = NoticeKind.INFO


def _grid(palette: Palette, *styles: str) -> Table:
    table = Table.grid(padding=(0, 2))
    for style in styles:
        table.add_column(style=style or palette.foreground, no_wrap=False)
    return table


class Controls:
    """Runs the subsystem commands of one session (see the module docstring)."""

    def __init__(self, session: Session) -> None:
        """Create the controls of ``session``."""
        self.session: Final[Session] = session
        # What the latest /mcp listing showed: name -> fingerprint / definition hash.
        self._shown_servers: dict[str, str] = {}
        self._shown_tools: dict[str, str] = {}
        # What the latest /hooks listing showed: hook id -> fingerprint (never empty).
        self._shown_hooks: dict[str, str] = {}

    # --- context ------------------------------------------------------------------------

    def compact(self, *, busy: bool) -> Reply:
        """``/compact``: ask for a compaction at the next safe point.

        Between turns a history too short for a compaction to help is answered
        at once, without asking the model anything (issue #118); in a turn the
        engine makes the same check at the safe point.
        """
        if not busy and (why := self.session.nothing_to_compact()) is not None:
            return Reply(why)
        if not self.session.compact_now():
            return Reply("this session has no compaction", NoticeKind.WARNING)
        when = "before the next model request" if busy else "when the next turn starts"
        return Reply(f"compaction asked for: it runs {when}")

    # --- snapshots ----------------------------------------------------------------------

    async def rewind(self, argument: str, *, busy: bool) -> Reply:  # noqa: PLR0911 - one per outcome
        """``/undo`` (argument ``""``) and ``/rewind N``, with ``force`` to overwrite."""
        words = argument.split()
        force = "force" in words
        numbers = [word for word in words if word != "force"]
        if busy:
            return Reply("a turn is running: press Esc first, then undo", NoticeKind.WARNING)
        try:
            steps = int(numbers[0]) if numbers else 1
        except ValueError:
            return Reply(
                "/rewind takes a number of write steps, e.g. /rewind 2", NoticeKind.WARNING
            )
        if steps < 1:
            return Reply("/rewind takes at least 1 step", NoticeKind.WARNING)
        try:
            outcome = await self.session.rewind(steps, force=force)
        except NothingToUndo as exc:
            return Reply(str(exc), NoticeKind.WARNING)
        except AtroxError as exc:
            return Reply(str(exc), NoticeKind.ERROR)
        what = "the last write step" if steps == 1 else f"the last {steps} write steps"
        text = (
            f"undid {what}: the workspace is as {visible(outcome.restored.reason)}. "
            f"/rewind can take this back too (the state before is "
            f"{outcome.result.undo_snapshot}). The conversation is unchanged; the agent "
            "is told at its next step."
        )
        self.session.inject(
            f"{NOTE_PREFIX} The user undid {what} of the workspace: the "
            f"files are now as they were {outcome.restored.reason}. Changes made since "
            "then are gone."
        )
        if outcome.audit_problem:
            text += f" Not recorded in the audit log: {outcome.audit_problem}"
            return Reply(text, NoticeKind.WARNING)
        return Reply(text, NoticeKind.DONE)

    async def snapshots(self, palette: Palette) -> Reply:
        """``/snapshots``: the newest snapshots and which ``/rewind N`` restores each."""
        try:
            overview = await self.session.snapshots()
        except AtroxError as exc:
            return Reply(str(exc), NoticeKind.ERROR)
        if not overview.snapshots:
            return Reply("no snapshots of this workspace yet")
        undo_steps = {snapshot_id: n for n, snapshot_id in enumerate(overview.undoable, 1)}
        table = _grid(palette, f"bold {palette.accent}", palette.muted, palette.muted, "", "")
        newest = sorted(overview.snapshots, key=lambda snapshot: snapshot.created, reverse=True)
        for snapshot in newest[:SNAPSHOTS_SHOWN]:
            steps = undo_steps.get(snapshot.id)
            table.add_row(
                str(snapshot.id)[:12],
                snapshot.created.astimezone().strftime("%m-%d %H:%M"),
                snapshot.kind.value,
                f"/rewind {steps}" if steps is not None else "",
                one_line(visible(snapshot.reason), 70),
            )
        size = overview.size
        footer = f"{plural(len(overview.snapshots), 'snapshot')}"
        if size is not None:
            footer += f", {size.bytes / _MIB:.1f} MiB"
        footer += "  ·  /undo takes back the last write step  ·  /rewind N the last N"
        return Reply(Group(table, Text(footer, style=palette.muted)))

    # --- MCP ------------------------------------------------------------------------------

    async def mcp(self, argument: str, palette: Palette) -> Reply:
        """``/mcp``: servers, pending approvals; ``/mcp approve NAME`` approves one."""
        words = argument.split()
        if words and words[0] == "approve":
            return await self._approve(words[1:])
        return await self._mcp_listing(palette)

    async def _mcp_listing(self, palette: Palette) -> Reply:
        session = self.session
        parts: list[RenderableType] = []
        servers = session.mcp_status()
        if servers:
            table = _grid(palette, f"bold {palette.foreground}", "", palette.muted)
            for server in servers:
                state = Text(
                    server.state,
                    style=palette.success if server.state == "ready" else palette.warning,
                )
                detail = plural(server.tools, "tool") if not server.error else visible(server.error)
                table.add_row(visible(server.name), state, detail)
            parts.append(table)
        else:
            parts.append(Text("no MCP servers in this session", style=palette.muted))
        pending = await session.pending_mcp_servers()
        self._shown_servers = {row.name: row.fingerprint for row in pending}
        for row in pending:
            parts.append(
                Text(
                    f"\nwaiting for approval: {visible(row.name)} ({row.transport}, from "
                    f"{visible(row.source)})",
                    style=f"bold {palette.warning}",
                )
            )
            definition = json.dumps(
                row.definition or {}, ensure_ascii=False, indent=2, sort_keys=True
            )
            parts.append(Text(visible(definition), style=palette.foreground))
            parts.append(
                Text(
                    f"fingerprint {row.fingerprint[:16]}  ·  /mcp approve {row.name}",
                    style=palette.muted,
                )
            )
        changes = session.pending_tool_changes()
        self._shown_tools = {change.tool: change.definition_hash for change in changes}
        for change in changes:
            parts.append(
                Text(
                    f"\ndefinition changed, tool disabled: {visible(change.tool)} (server "
                    f"{visible(change.server)}), new hash {change.definition_hash[:16]}  ·  "
                    f"/mcp approve {change.tool}",
                    style=f"bold {palette.warning}",
                )
            )
        if pending or changes:
            parts.append(
                Text(
                    "Approving binds to exactly what is shown above. A server approved now "
                    "starts from the next session on.",
                    style=palette.muted,
                )
            )
        return Reply(Group(*parts))

    async def _approve(self, names: Sequence[str]) -> Reply:
        if not names:
            return Reply(
                "/mcp approve NAME: a server or tool from the /mcp listing", NoticeKind.WARNING
            )
        session = self.session
        done: list[str] = []
        problems: list[str] = []
        servers = {name: self._shown_servers[name] for name in names if name in self._shown_servers}
        if servers:
            outcome = await session.approve_mcp_servers(servers)
            done.extend(f"server {name} (from the next session on)" for name in outcome.changed)
            problems.extend(
                f"{name} changed since it was shown: run /mcp again" for name in outcome.mismatched
            )
            if outcome.audit_problem:
                problems.append(f"not recorded in the audit log: {outcome.audit_problem}")
        for name in names:
            if name in servers:
                continue
            definition_hash = self._shown_tools.get(name)
            if definition_hash is None:
                problems.append(f"{name} is not in the latest /mcp listing: run /mcp first")
            elif session.approve_tool_change(name, definition_hash):
                done.append(f"tool {name}")
            else:
                problems.append(f"{name} changed again since it was shown: run /mcp again")
        text = "; ".join(
            part for part in (f"approved {', '.join(done)}" if done else "", *problems) if part
        )
        return Reply(text, NoticeKind.WARNING if problems else NoticeKind.DONE)

    # --- hooks ------------------------------------------------------------------------------

    async def hooks(self, argument: str, palette: Palette) -> Reply:
        """``/hooks``: project hooks waiting for approval; ``/hooks approve ID`` approves one."""
        words = argument.split()
        if words and words[0] == "approve":
            return await self._approve_hooks(words[1:])
        try:
            pending = await self.session.pending_hooks()
        except (AtroxError, OSError) as exc:
            return Reply(str(exc), NoticeKind.ERROR)
        # Only a hook shown with a fingerprint can be approved, and only as shown.
        self._shown_hooks = {row.id: row.fingerprint for row in pending if row.fingerprint}
        if not pending:
            return Reply("no project hooks wait for approval")
        parts: list[RenderableType] = []
        for row in pending:
            parts.append(
                Text(
                    f"waiting for approval: {visible(row.id)}  ({visible(row.event)}"
                    + (f", matcher {visible(row.matcher)}" if row.matcher else "")
                    + f", from {visible(row.source)})",
                    style=f"bold {palette.warning}",
                )
            )
            parts.append(Text(f"  runs: {visible(row.command)}", style=palette.foreground))
            for script in row.scripts:
                parts.append(Text(f"  script: {visible(script)}", style=palette.foreground))
            if row.fingerprint:
                parts.append(
                    Text(
                        f"  fingerprint {row.fingerprint[:16]}  ·  /hooks approve {row.id}",
                        style=palette.muted,
                    )
                )
        parts.append(
            Text(
                "A hook runs on this machine with your rights, outside the sandbox. "
                "Approving binds to the command and scripts exactly as shown.",
                style=palette.muted,
            )
        )
        return Reply(Group(*parts))

    async def _approve_hooks(self, ids: Sequence[str]) -> Reply:
        if not ids:
            return Reply("/hooks approve ID: a hook from the /hooks listing", NoticeKind.WARNING)
        shown = {hook: self._shown_hooks[hook] for hook in ids if self._shown_hooks.get(hook)}
        problems = [
            f"{hook} is not in the latest /hooks listing: run /hooks first"
            for hook in ids
            if hook not in shown
        ]
        done: list[str] = []
        if shown:
            outcome = await self.session.approve_hooks(shown)
            done.extend(outcome.changed)
            problems.extend(
                f"{hook} changed since it was shown: run /hooks again"
                for hook in outcome.mismatched
            )
            if outcome.audit_problem:
                problems.append(f"not recorded in the audit log: {outcome.audit_problem}")
        text = "; ".join(
            part
            for part in (
                f"approved {', '.join(done)}: runs from the next hook event on" if done else "",
                *problems,
            )
            if part
        )
        return Reply(text, NoticeKind.WARNING if problems else NoticeKind.DONE)

    # --- memory and skills ------------------------------------------------------------------

    async def memory(self, palette: Palette) -> Reply:
        """``/memory``: counts, the index, the latest handoff."""
        try:
            overview = await self.session.memory_overview()
        except (AtroxError, OSError) as exc:
            return Reply(str(exc), NoticeKind.ERROR)
        if not overview.exists:
            return Reply("no project memory yet (.agent/ does not exist)")
        head = Text(
            f"{plural(overview.notes, 'note')} ({overview.active} active), "
            f"{overview.inbox} in the inbox, {plural(overview.sessions, 'handoff entry')}",
            style=f"bold {palette.foreground}",
        )
        lines = overview.index.rstrip("\n").splitlines()
        shown = "\n".join(lines[:MAX_INDEX_LINES])
        parts: list[RenderableType] = [head, Text(visible(shown), style=palette.foreground)]
        if len(lines) > MAX_INDEX_LINES:
            parts.append(
                Text(
                    f"… {len(lines) - MAX_INDEX_LINES} more lines of the index", style=palette.muted
                )
            )
        if overview.inbox:
            parts.append(
                Text(
                    f"{overview.inbox} notes wait in the inbox (written while the session "
                    "had read untrusted content)",
                    style=palette.warning,
                )
            )
        for problem in overview.invalid:
            parts.append(Text(f"not a valid note: {visible(problem)}", style=palette.warning))
        return Reply(Group(*parts))

    def skills(self, palette: Palette) -> Reply:
        """``/skills``: the skills listed to the model, those held back, problems."""
        summary = self.session.skills_overview()
        if not (summary.active or summary.pending_trust or summary.problems):
            return Reply("no skills in this session")
        parts: list[RenderableType] = []
        if summary.active:
            parts.append(
                Text(
                    f"{plural(len(summary.active), 'skill')} available:",
                    style=f"bold {palette.foreground}",
                )
            )
            parts.append(Text("  " + ", ".join(visible(name) for name in summary.active)))
        if summary.pending_trust:
            parts.append(
                Text(
                    f"held back until the project is trusted (/trust): "
                    f"{', '.join(visible(name) for name in summary.pending_trust)}",
                    style=palette.warning,
                )
            )
        for problem in summary.problems:
            parts.append(Text(f"problem: {visible(problem)}", style=palette.warning))
        return Reply(Group(*parts))

    # --- trust ----------------------------------------------------------------------------

    async def trust(self, argument: str) -> Reply:
        """``/trust``: trust the workspace from the next session on; ``/trust revoke``."""
        session = self.session
        if argument.strip() == "revoke":
            revoked = await session.revoke_project_trust()
            return Reply(
                "the project is no longer trusted" if revoked else "the project was not trusted"
            )
        try:
            await session.trust_project()
        except (AtroxError, OSError) as exc:
            return Reply(str(exc), NoticeKind.ERROR)
        return Reply(
            "trusted this project as its .atrox/config.toml is now: its settings and skills "
            "apply from the next session on (/sessions resume to reopen this one)",
            NoticeKind.DONE,
        )
