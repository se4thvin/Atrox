"""Finding, listing and forking stored sessions, for the front ends.

Thin functions over :class:`atrox.engine.SessionStore`. Listing reads only the
first line of each session file, so it stays fast with many long sessions.
"""

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from atrox.app.paths import AppPaths, workspace_key
from atrox.core import Clock, IdGenerator, SessionError, SessionId, SystemClock
from atrox.engine import SessionStore, StoredSession
from atrox.events import format_ts

__all__ = [
    "SessionSummary",
    "find_session",
    "fork_session",
    "latest_session",
    "list_sessions",
    "load_session",
    "why_not_resumable",
]


@dataclass(frozen=True, slots=True)
class SessionSummary:
    """One line of a session listing.

    Attributes:
        session_id: Id of the session.
        created_at: When it was created, as recorded in its header.
        modified: When its file was last written.
        model: The model it was started with.
        workspace: The project directory it was started in, if recorded.
        parent_session_id: The session it was forked from, or that started it
            as a subagent; ``None`` for a session of its own.
        size_bytes: Size of the session file.
        parent_relation: ``"fork"`` or ``"subagent"``; ``None`` without a parent.
    """

    session_id: SessionId
    created_at: str
    modified: datetime
    model: str
    workspace: str | None
    parent_session_id: SessionId | None
    size_bytes: int
    parent_relation: str | None = None


def list_sessions(
    paths: AppPaths, *, workspace: Path | None = None, subagents: bool = False
) -> tuple[SessionSummary, ...]:
    """Return the stored sessions, most recently used first.

    Args:
        paths: Where ATROX keeps its files.
        workspace: Only sessions started in this directory; ``None`` lists all.
        subagents: Whether to list the sessions of subagents (``explore``) too.
            They are left out by default: they cannot be resumed, and the latest
            session of a workspace is the one the user worked in.

    A session whose header cannot be read is left out: one damaged file must not
    hide the others.
    """
    store = SessionStore(paths.sessions)
    wanted = workspace_key(workspace) if workspace is not None else None
    summaries: list[SessionSummary] = []
    for session_id in store.list():
        try:
            header = store.header(session_id)
            stat = store.path(session_id).stat()
        except (SessionError, OSError):
            continue
        if not subagents and header.parent_relation == "subagent":
            continue
        if wanted is not None and (
            header.workspace is None or workspace_key(header.workspace) != wanted
        ):
            continue
        summaries.append(
            SessionSummary(
                session_id=session_id,
                created_at=header.created_at,
                modified=datetime.fromtimestamp(stat.st_mtime, tz=UTC),
                model=header.model,
                workspace=header.workspace,
                parent_session_id=header.parent_session_id,
                size_bytes=stat.st_size,
                parent_relation=header.parent_relation,
            )
        )
    # Ids sort by creation time, which breaks ties between equal modification times.
    summaries.sort(key=lambda summary: (summary.modified, summary.session_id), reverse=True)
    return tuple(summaries)


def latest_session(paths: AppPaths, workspace: Path) -> SessionId | None:
    """Return the most recently used session of ``workspace``, if there is one."""
    sessions = list_sessions(paths, workspace=workspace)
    return sessions[0].session_id if sessions else None


def find_session(paths: AppPaths, text: str) -> SessionId:
    """Return the id of the stored session that ``text`` names.

    ``text`` is a full id, or any unambiguous beginning or end of one (the last few
    characters of an id are what tells sessions apart).

    Raises:
        SessionError: If no session matches, or more than one does.
    """
    ids = SessionStore(paths.sessions).list()
    if text in ids:
        return SessionId(text)
    matches = [sid for sid in ids if text and (sid.startswith(text) or sid.endswith(text))]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise SessionError(f"no session matches {text!r} (see `atrox sessions list`)")
    raise SessionError(f"{text!r} matches {len(matches)} sessions: {', '.join(matches[:5])}")


def load_session(paths: AppPaths, session_id: SessionId) -> StoredSession:
    """Read a stored session without opening it for writing.

    Raises:
        SessionError: If the session does not exist or its file is damaged.
    """
    return SessionStore(paths.sessions).load(session_id)


def why_not_resumable(stored: StoredSession) -> str | None:
    """Return why a session has no turn to carry on, or ``None`` if it has one.

    A turn can be carried on (``Session.resume_turn``) when the last one ended as
    interrupted (Ctrl+C, a step, token or time limit, the model server going away),
    or when the process died in the middle of one: the file then holds messages
    after the last finished turn. A session whose last turn completed or failed,
    and a fork that has not run yet, need a new task instead.
    """
    session_id = stored.header.session_id
    recorded = stored.turns[-1].message_count if stored.turns else 0
    forked = stored.header.forked_at_message or 0
    if len(stored.messages) > max(recorded, forked):
        return None  # an unfinished turn: the process died in it
    if not stored.turns:
        return f"{session_id} has no turn to carry on yet"
    last = stored.turns[-1]
    if last.state == "interrupted":
        return None
    how = "completed" if last.state == "done" else f"failed ({last.reason})"
    return f"the last turn of {session_id} {how}"


def fork_session(
    paths: AppPaths,
    source: SessionId,
    *,
    upto: int | None = None,
    ids: IdGenerator | None = None,
    clock: Clock | None = None,
) -> StoredSession:
    """Copy the first ``upto`` messages of ``source`` into a new session.

    The source is not changed. Continue the fork by resuming its id.

    Args:
        paths: Where ATROX keeps its files.
        source: The session to copy from.
        upto: How many messages to copy; ``None`` copies all.
        ids: Generator of the new id.
        clock: Source of the creation time.

    Raises:
        SessionError: If the source does not exist, is a subagent's session, or
            ``upto`` is out of range.
    """
    ids = ids if ids is not None else IdGenerator()
    clock = clock if clock is not None else SystemClock()
    store = SessionStore(paths.sessions)
    header = store.header(source)
    if header.parent_relation == "subagent":
        # Its prompt names tools (a restricted `bash`) that a fork would not have.
        raise SessionError(
            f"{source} is the session of a subagent of {header.parent_session_id}; "
            "it cannot be forked"
        )
    return store.fork(source, ids.session_id(), created_at=format_ts(clock.now()), upto=upto)
