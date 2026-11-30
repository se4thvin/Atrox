"""The goal's state file: what the supervisor knows, persisted after every transition.

``<home>/goals/<workspace key>/<goal id>/state.json``, canonical JSON, written
atomically (temporary file, ``fsync``, rename): a crash leaves the previous version
or the new one, never a torn file. It lives under the ATROX home, outside the
workspace and so out of the sandbox's reach.

The state *is* the goal's machine state; the counters next to it (sessions run,
tokens spent, sessions in a row without progress, verifier failures), the open
completion claim, the last verifier result and the sticky taint are what the
supervisor needs to carry on after a crash exactly where it was.
"""

from dataclasses import dataclass, field
from typing import Any, Final

from atrox.core import GoalId
from atrox.goals.errors import GoalFileError
from atrox.goals.states import GoalState

__all__ = [
    "RECORD_FORMAT",
    "Claim",
    "GoalRecord",
    "SessionEntry",
    "VerifierResult",
    "VerifierRun",
    "WakeRecord",
]

RECORD_FORMAT: Final[int] = 1
_KEPT_SESSIONS: Final[int] = 20


@dataclass(frozen=True, slots=True)
class Claim:
    """The agent's claim that the goal is complete, waiting for the verifier.

    Attributes:
        summary: What the agent says it did.
        session_id: The session that made the claim.
        source: ``tool`` (it called ``goal_complete``) or ``heuristic`` (its last
            answer said so).
    """

    summary: str
    session_id: str
    source: str = "tool"

    def to_json(self) -> dict[str, Any]:
        """Return the JSON form."""
        return {"summary": self.summary, "session_id": self.session_id, "source": self.source}

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "Claim":
        """Read the JSON form."""
        return cls(str(data["summary"]), str(data["session_id"]), str(data.get("source", "tool")))


@dataclass(frozen=True, slots=True)
class VerifierResult:
    """One run of the pristine ``verify.sh``.

    Attributes:
        passed: Exit status 0 within the timeout.
        exit_code: The exit status; ``None`` if it did not run to an exit.
        output: The tail of its combined output.
        duration_ms: How long it ran.
        timed_out: Whether it was killed at the timeout.
        error: Why it could not run at all (an infrastructure problem), if so.
        at: When it finished.
        sha256: Hash of the script that ran.
    """

    passed: bool
    exit_code: int | None
    output: str
    duration_ms: int
    timed_out: bool = False
    error: str | None = None
    at: str = ""
    sha256: str = ""

    @property
    def infrastructure_error(self) -> bool:
        """Whether the verifier could not run (not a verdict on the work)."""
        return self.error is not None and self.exit_code is None and not self.timed_out

    def to_json(self) -> dict[str, Any]:
        """Return the JSON form."""
        return {
            "passed": self.passed,
            "exit_code": self.exit_code,
            "output": self.output,
            "duration_ms": self.duration_ms,
            "timed_out": self.timed_out,
            "error": self.error,
            "at": self.at,
            "sha256": self.sha256,
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "VerifierResult":
        """Read the JSON form."""
        code = data.get("exit_code")
        error = data.get("error")
        return cls(
            passed=data.get("passed") is True,
            exit_code=code if isinstance(code, int) else None,
            output=str(data.get("output", "")),
            duration_ms=int(data.get("duration_ms", 0)),
            timed_out=data.get("timed_out") is True,
            error=str(error) if error is not None else None,
            at=str(data.get("at", "")),
            sha256=str(data.get("sha256", "")),
        )


@dataclass(frozen=True, slots=True)
class VerifierRun:
    """A verifier result and the complete output it was cut from.

    Attributes:
        result: What goes into the state file and the events.
        full_output: Everything the script wrote, for the log file.
    """

    result: VerifierResult
    full_output: str


@dataclass(frozen=True, slots=True)
class SessionEntry:
    """What one work session did, for ``atrox goal status``.

    Attributes:
        session_id: The session.
        ended: How its turn ended (``completed``, ``step_limit`` ... or ``crashed``).
        tokens: Tokens it used (for a crashed session: what it was charged
            before the crash).
        steps: Model requests it made (not known for a crashed session).
        progress: Whether it changed anything (see the supervisor).
    """

    session_id: str
    ended: str
    tokens: int = 0
    steps: int = 0
    progress: bool = False

    def to_json(self) -> dict[str, Any]:
        """Return the JSON form."""
        return {
            "session_id": self.session_id,
            "ended": self.ended,
            "tokens": self.tokens,
            "steps": self.steps,
            "progress": self.progress,
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "SessionEntry":
        """Read the JSON form."""
        return cls(
            str(data["session_id"]),
            str(data["ended"]),
            int(data.get("tokens", 0)),
            int(data.get("steps", 0)),
            data.get("progress") is True,
        )


@dataclass(frozen=True, slots=True)
class WakeRecord:
    """What a sleeping or waiting goal waits for (``atrox.goals.wake``).

    Attributes:
        kind: ``timer`` (``sleep``) or ``job`` (``wait_for_job``).
        at: For a timer: when to wake. For a job: when to stop waiting (the
            wait's timeout). UTC timestamps; never past the goal's deadline.
        job_id: For a job: the goal's background job in the sandbox.
        reason: Why the agent went to sleep (its own words).
        since: When the goal went to sleep.
        forced: Set when a person asked for an early wake while no supervisor
            ran (``atrox goal wake``): the next supervisor wakes the goal at once.
    """

    kind: str
    at: str | None = None
    job_id: str | None = None
    reason: str = ""
    since: str | None = None
    forced: str | None = None

    def to_json(self) -> dict[str, Any]:
        """Return the JSON form."""
        return {
            "kind": self.kind,
            "at": self.at,
            "job_id": self.job_id,
            "reason": self.reason,
            "since": self.since,
            "forced": self.forced,
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "WakeRecord":
        """Read the JSON form."""
        return cls(
            str(data["kind"]),
            _opt(data.get("at")),
            _opt(data.get("job_id")),
            str(data.get("reason", "")),
            _opt(data.get("since")),
            _opt(data.get("forced")),
        )


@dataclass(slots=True)
class GoalRecord:
    """The supervisor's durable knowledge of one goal (the state file's content).

    Mutable: the supervisor changes it and then persists it, always together with
    a transition or right after a session ended.

    Attributes:
        goal_id: The goal.
        state: The machine state.
        revision: Bumped on every write; lets readers notice a change.
        updated_at: When it was last written.
        reason: Why the last transition happened.
        activated_at: When the goal left ``DRAFT``.
        deadline: When the wall-clock budget runs out (moved on by pauses).
        held_since: When the goal entered ``PAUSED`` or ``BLOCKED``.
        sessions: Work sessions started.
        tokens: Tokens spent over all sessions.
        no_progress: Sessions in a row that changed nothing.
        verify_failures: Verifier runs that did not pass.
        infra_failures: Verifier runs in a row that could not run at all.
        current_session: The session running in ``WORKING`` (also after a crash).
        current_tokens: Tokens the current session was charged so far (persisted
            as they are charged), so a session cut off by a crash still shows
            what it used (#119).
        claim: The completion claim being verified.
        last_verify: The latest verifier result.
        blocked_reason: Why the goal is blocked.
        failure: What kind of failure ended the goal: ``budget`` (it may be
            extended), or ``None``.
        outage: What is not there (the model server, the sandbox) while the
            supervisor waits for it to come back; ``None`` otherwise.
        pending_block: Why the goal must wait for the user once the outage is
            over (an approval request of the session the outage cut short that
            nobody could answer); ``None`` otherwise.
        user_note: What the user said when resuming; goes into the next prompt.
        taint: The first taint of any of the goal's sessions (sticky).
        fingerprint: The workspace fingerprint after the last session.
        approved_digest: ``definition_digest`` of the approved definition.
        tamper_reported: The workspace digest last reported as changed.
        wake: What a sleeping or waiting goal waits for.
        sandbox_note: What the latest session start did with a sandbox
            container whose mounts were stale (kept for a waited job, or
            recreated), if anything (#116).
        jobs_note: What became of the goal's background jobs when it last
            stopped (``atrox.goals.ending``).
        event_seq: The next ``seq`` of the goal's event stream.
        history: The latest sessions, oldest first.
    """

    goal_id: GoalId
    state: GoalState = GoalState.DRAFT
    revision: int = 0
    updated_at: str = ""
    reason: str | None = None
    activated_at: str | None = None
    deadline: str | None = None
    held_since: str | None = None
    sessions: int = 0
    tokens: int = 0
    no_progress: int = 0
    verify_failures: int = 0
    infra_failures: int = 0
    current_session: str | None = None
    current_tokens: int = 0
    claim: Claim | None = None
    last_verify: VerifierResult | None = None
    blocked_reason: str | None = None
    failure: str | None = None
    outage: str | None = None
    pending_block: str | None = None
    user_note: str | None = None
    taint: dict[str, Any] | None = None
    fingerprint: str | None = None
    approved_digest: str = ""
    tamper_reported: str | None = None
    wake: WakeRecord | None = None
    jobs_note: str | None = None
    sandbox_note: str | None = None
    event_seq: int = 1
    history: list[SessionEntry] = field(default_factory=list)

    def add_session(self, entry: SessionEntry) -> None:
        """Append ``entry`` to the history, keeping the latest few."""
        self.history.append(entry)
        del self.history[:-_KEPT_SESSIONS]

    def to_json(self) -> dict[str, Any]:
        """Return the JSON form (``format`` included)."""
        return {
            "format": RECORD_FORMAT,
            "goal_id": self.goal_id,
            "state": self.state.value,
            "revision": self.revision,
            "updated_at": self.updated_at,
            "reason": self.reason,
            "activated_at": self.activated_at,
            "deadline": self.deadline,
            "held_since": self.held_since,
            "sessions": self.sessions,
            "tokens": self.tokens,
            "no_progress": self.no_progress,
            "verify_failures": self.verify_failures,
            "infra_failures": self.infra_failures,
            "current_session": self.current_session,
            "current_tokens": self.current_tokens,
            "claim": self.claim.to_json() if self.claim is not None else None,
            "last_verify": self.last_verify.to_json() if self.last_verify is not None else None,
            "blocked_reason": self.blocked_reason,
            "failure": self.failure,
            "outage": self.outage,
            "pending_block": self.pending_block,
            "user_note": self.user_note,
            "taint": self.taint,
            "fingerprint": self.fingerprint,
            "approved_digest": self.approved_digest,
            "tamper_reported": self.tamper_reported,
            "wake": self.wake.to_json() if self.wake is not None else None,
            "jobs_note": self.jobs_note,
            "sandbox_note": self.sandbox_note,
            "event_seq": self.event_seq,
            "history": [entry.to_json() for entry in self.history],
        }

    @classmethod
    def from_json(cls, data: Any) -> "GoalRecord":
        """Read the JSON form.

        Raises:
            GoalFileError: If it is not a state file of a format this version reads.
        """
        if not isinstance(data, dict) or data.get("format") != RECORD_FORMAT:
            raise GoalFileError("not a goal state file of a known format")
        try:
            return cls(
                goal_id=GoalId(str(data["goal_id"])),
                state=GoalState(data["state"]),
                revision=int(data.get("revision", 0)),
                updated_at=str(data.get("updated_at", "")),
                reason=_opt(data.get("reason")),
                activated_at=_opt(data.get("activated_at")),
                deadline=_opt(data.get("deadline")),
                held_since=_opt(data.get("held_since")),
                sessions=int(data.get("sessions", 0)),
                tokens=int(data.get("tokens", 0)),
                no_progress=int(data.get("no_progress", 0)),
                verify_failures=int(data.get("verify_failures", 0)),
                infra_failures=int(data.get("infra_failures", 0)),
                current_session=_opt(data.get("current_session")),
                current_tokens=int(data.get("current_tokens", 0)),
                claim=Claim.from_json(data["claim"]) if data.get("claim") else None,
                last_verify=(
                    VerifierResult.from_json(data["last_verify"])
                    if data.get("last_verify")
                    else None
                ),
                blocked_reason=_opt(data.get("blocked_reason")),
                failure=_opt(data.get("failure")),
                outage=_opt(data.get("outage")),
                pending_block=_opt(data.get("pending_block")),
                user_note=_opt(data.get("user_note")),
                taint=dict(data["taint"]) if isinstance(data.get("taint"), dict) else None,
                fingerprint=_opt(data.get("fingerprint")),
                approved_digest=str(data.get("approved_digest", "")),
                tamper_reported=_opt(data.get("tamper_reported")),
                wake=WakeRecord.from_json(data["wake"]) if data.get("wake") else None,
                jobs_note=_opt(data.get("jobs_note")),
                sandbox_note=_opt(data.get("sandbox_note")),
                event_seq=max(1, int(data.get("event_seq", 1))),
                history=[SessionEntry.from_json(item) for item in data.get("history", [])],
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise GoalFileError(f"the goal state file is damaged: {exc}") from exc


def _opt(value: object) -> str | None:
    return str(value) if value is not None else None
