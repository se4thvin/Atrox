"""The goal file: ``.agent/goals/<id>/goal.md``, its budgets and its validation.

A goal file is Markdown with a small, fixed frontmatter::

    ---
    id: goal_01JDV5Q8K0000000000000000D
    title: Make the test suite pass
    created: 2026-11-29T12:00:00Z
    status: working
    verify: verify.sh
    verify_timeout: 10m
    verify_network: off
    permission_mode: default
    budgets:
      wall_clock: 1d
      tokens: 5000000
      max_sessions: 20
      session_steps: 60
      no_progress_sessions: 3
    ---

    # Objective

    The tests in tests/ fail since the refactoring; make them pass again.

    # Success criteria

    - `pytest` passes
    - no test is skipped or deleted

    # Notes

    Optional free text for the agent.

``status`` is a *mirror* of the supervisor's state file, rewritten after every
transition; editing it changes nothing. ``verify`` is ``verify.sh`` (the script
next to the file) or ``none``; ``verify_network`` (``off`` by default) gives the
verifier's container a network. Durations are a number of seconds or a sum of
``<n>d``/``<n>h``/``<n>m``/``<n>s`` parts (``1h30m``). Every key is optional
except ``id``, ``title`` and ``created``; a missing budget takes the default.

``permission_mode`` (``default``, ``accept-edits`` or ``plan``; absent by default)
can only make the goal's work sessions *stricter* than the mode they would run in
(``accept-edits`` unless the user chose one, ``atrox.app.goalctl``). The goal file
sits in the workspace, so it is never a way to relax the user's permissions: there
is no stronger mode to name, and no key for the guardrails or the sandbox.

The parser is strict about structure (unknown keys and sections are errors, so a
typo never silently means "use the default") and :func:`render_goal` writes the one
canonical form. :func:`definition_digest` hashes that form *without* the status
line: two files with the same digest define the same goal.
"""

import hashlib
import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Final

from atrox.core import GoalId
from atrox.goals.errors import GoalFileError

__all__ = [
    "DEFAULT_BUDGETS",
    "GOAL_FILE",
    "GOAL_ID_PATTERN",
    "GOAL_PERMISSION_MODES",
    "VERIFY_FILE",
    "Budgets",
    "GoalSpec",
    "criteria_from_lines",
    "definition_digest",
    "format_duration",
    "parse_duration",
    "parse_goal",
    "parse_tokens",
    "render_goal",
]

GOAL_FILE: Final[str] = "goal.md"
VERIFY_FILE: Final[str] = "verify.sh"
GOAL_ID_PATTERN: Final[re.Pattern[str]] = re.compile(r"goal_[0-9A-HJKMNP-TV-Z]{26}")
"""``goal_`` and a ULID, as :meth:`atrox.core.IdGenerator.goal_id` makes them."""

_MAX_TITLE: Final[int] = 120
_MAX_TEXT: Final[int] = 4000
_MAX_CRITERIA: Final[int] = 20
_MAX_CRITERION: Final[int] = 500
_MAX_VERIFY_TIMEOUT_S: Final[int] = 6 * 3600
_MAX_WALL_CLOCK_S: Final[int] = 365 * 86400
_UNITS: Final[tuple[tuple[str, int], ...]] = (("d", 86400), ("h", 3600), ("m", 60), ("s", 1))
_DURATION_PART: Final[re.Pattern[str]] = re.compile(r"(\d+)([dhms])")
_TOKENS: Final[re.Pattern[str]] = re.compile(r"(\d+)([kKmM]?)")
_KEY_LINE: Final[re.Pattern[str]] = re.compile(r"([a-z_]+):(?:\s+(.*))?")
_BULLET: Final[re.Pattern[str]] = re.compile(r"(?:[-*+]|\d+[.)])\s+(.*)")
_SECTIONS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "objective": "objective",
        "success criteria": "criteria",
        "criteria": "criteria",
        "notes": "notes",
    }
)
_TOP_KEYS: Final[frozenset[str]] = frozenset(
    {
        "id",
        "title",
        "created",
        "status",
        "verify",
        "verify_timeout",
        "verify_network",
        "permission_mode",
        "budgets",
    }
)
GOAL_PERMISSION_MODES: Final[tuple[str, ...]] = ("default", "accept-edits", "plan")
"""The modes a goal file may name (``permissions.mode``'s values; none is above
``accept-edits``)."""
_FENCE: Final[str] = "---"


@dataclass(frozen=True, slots=True)
class Budgets:
    """What a goal may spend, over all of its work sessions together.

    Attributes:
        wall_clock_s: Seconds from activation until the goal fails (time spent
            paused or blocked is not counted).
        tokens: Model tokens (prompt plus output) over all sessions.
        max_sessions: Work sessions in total.
        session_steps: Model requests in one session (the engine's step cap).
        no_progress_sessions: Sessions in a row without progress after which the
            goal is blocked for the user.
        verify_timeout_s: Seconds ``verify.sh`` may run.
    """

    wall_clock_s: int = 86400
    tokens: int = 5_000_000
    max_sessions: int = 20
    session_steps: int = 60
    no_progress_sessions: int = 3
    verify_timeout_s: int = 600

    def __post_init__(self) -> None:
        """Check the ranges.

        Raises:
            GoalFileError: If a value is out of range.
        """
        checks = (
            ("wall_clock", self.wall_clock_s, 60, _MAX_WALL_CLOCK_S),
            ("tokens", self.tokens, 1000, 10**10),
            ("max_sessions", self.max_sessions, 1, 10_000),
            ("session_steps", self.session_steps, 1, 10_000),
            ("no_progress_sessions", self.no_progress_sessions, 1, 1000),
            ("verify_timeout", self.verify_timeout_s, 1, _MAX_VERIFY_TIMEOUT_S),
        )
        for name, value, low, high in checks:
            if not low <= value <= high:
                raise GoalFileError(f"{name} must be between {low} and {high}, got {value}")


DEFAULT_BUDGETS: Final[Budgets] = Budgets()


@dataclass(frozen=True, slots=True)
class GoalSpec:
    """One goal's definition, as the goal file states it.

    Attributes:
        goal_id: The goal's id; also the name of its directory.
        title: One line.
        created: When the goal was created (``YYYY-MM-DDTHH:MM:SSZ``).
        objective: What should be achieved.
        criteria: The success criteria, one per item.
        notes: Optional free text for the agent.
        has_verifier: Whether ``verify.sh`` decides completion (``verify:``).
        verify_network: Whether the verifier may use the network.
        budgets: What the goal may spend.
        status: The status line as found in the file (a mirror; informative only).
        permission_mode: The mode the goal asks its work sessions to run in, if
            any; it can only make them stricter (see the module docstring).
    """

    goal_id: GoalId
    title: str
    created: str
    objective: str
    criteria: tuple[str, ...]
    notes: str = ""
    has_verifier: bool = True
    verify_network: bool = False
    budgets: Budgets = field(default_factory=Budgets)
    status: str | None = None
    permission_mode: str | None = None

    def __post_init__(self) -> None:
        """Validate the fields.

        Raises:
            GoalFileError: If a field is empty, too long or malformed.
        """
        if GOAL_ID_PATTERN.fullmatch(self.goal_id) is None:
            raise GoalFileError(f"not a goal id: {self.goal_id!r}")
        if not self.title.strip() or "\n" in self.title or len(self.title) > _MAX_TITLE:
            raise GoalFileError(f"the title must be one line of 1-{_MAX_TITLE} characters")
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", self.created) is None:
            raise GoalFileError(f"created must be YYYY-MM-DDTHH:MM:SSZ, got {self.created!r}")
        if not self.objective.strip():
            raise GoalFileError("the objective is empty")
        if len(self.objective) > _MAX_TEXT or len(self.notes) > _MAX_TEXT:
            raise GoalFileError(f"the objective and the notes are limited to {_MAX_TEXT} chars")
        if not self.criteria:
            raise GoalFileError("a goal needs at least one success criterion")
        if self.permission_mode is not None and self.permission_mode not in GOAL_PERMISSION_MODES:
            raise GoalFileError(
                f"permission_mode must be one of {', '.join(GOAL_PERMISSION_MODES)}, "
                f"got {self.permission_mode!r}"
            )
        if len(self.criteria) > _MAX_CRITERIA:
            raise GoalFileError(f"at most {_MAX_CRITERIA} success criteria")
        for item in self.criteria:
            if not item.strip() or "\n" in item or len(item) > _MAX_CRITERION:
                raise GoalFileError(
                    f"each success criterion is one line of 1-{_MAX_CRITERION} characters"
                )

    def with_status(self, status: str | None) -> "GoalSpec":
        """Return a copy whose status line is ``status``."""
        return replace(self, status=status)


# --- durations and numbers ------------------------------------------------------------


def parse_duration(text: str) -> int:
    """Return the seconds of ``90``, ``90s``, ``10m``, ``1h30m`` or ``2d``.

    Raises:
        GoalFileError: If the text is not a duration.
    """
    value = text.strip().lower().replace(" ", "")
    if value.isdigit():
        return int(value)
    parts = _DURATION_PART.findall(value)
    if not parts or "".join(n + u for n, u in parts) != value:
        raise GoalFileError(f"not a duration: {text!r} (use e.g. 90s, 10m, 8h, 2d or 1h30m)")
    units = dict(_UNITS)
    return sum(int(number) * units[unit] for number, unit in parts)


def format_duration(seconds: int) -> str:
    """Return the canonical spelling of a duration (``5400`` -> ``1h30m``)."""
    if seconds <= 0:
        return "0s"
    out: list[str] = []
    rest = seconds
    for unit, size in _UNITS:
        count, rest = divmod(rest, size)
        if count:
            out.append(f"{count}{unit}")
    return "".join(out)


def parse_tokens(text: str) -> int:
    """Return the count of ``2000000``, ``500k`` or ``2M``.

    Raises:
        GoalFileError: If the text is not a token count.
    """
    value = text.strip().replace("_", "").replace(",", "")
    match = _TOKENS.fullmatch(value)
    if match is None:
        raise GoalFileError(f"not a token count: {text!r} (use e.g. 2000000, 500k or 2M)")
    scale = {"": 1, "k": 1000, "m": 1_000_000}[match.group(2).lower()]
    return int(match.group(1)) * scale


def _parse_count(name: str, text: str) -> int:
    value = text.strip()
    if not value.isdigit():
        raise GoalFileError(f"{name} must be a whole number, got {text!r}")
    return int(value)


# --- reading --------------------------------------------------------------------------


def parse_goal(text: str) -> GoalSpec:
    """Parse a goal file.

    Raises:
        GoalFileError: If the file does not follow the format (the message names
            the problem and, where it helps, the line).
    """
    lines = text.replace("\r\n", "\n").split("\n")
    if not lines or lines[0].strip() != _FENCE:
        raise GoalFileError("a goal file starts with a --- frontmatter line")
    try:
        end = next(i for i in range(1, len(lines)) if lines[i].strip() == _FENCE)
    except StopIteration:
        raise GoalFileError("the frontmatter is not closed with a --- line") from None
    keys, budgets = _frontmatter(lines[1:end])
    sections = _sections(lines[end + 1 :])
    missing = [name for name in ("id", "title", "created") if name not in keys]
    if missing:
        raise GoalFileError(f"the frontmatter needs {', '.join(missing)}")
    verify = keys.get("verify", "verify.sh").strip().lower()
    if verify not in ("verify.sh", "none"):
        raise GoalFileError(f"verify must be verify.sh or none, got {verify!r}")
    network = keys.get("verify_network", "off").strip().lower()
    if network not in ("on", "off"):
        raise GoalFileError(f"verify_network must be on or off, got {network!r}")
    if "verify_timeout" in keys:
        budgets["verify_timeout_s"] = parse_duration(keys["verify_timeout"])
    mode = keys["permission_mode"].strip().lower() if "permission_mode" in keys else None
    return GoalSpec(
        goal_id=GoalId(keys["id"].strip()),
        title=keys["title"].strip(),
        created=keys["created"].strip(),
        objective=sections.get("objective", "").strip(),
        criteria=_criteria(sections.get("criteria", "")),
        notes=sections.get("notes", "").strip(),
        has_verifier=verify == "verify.sh",
        verify_network=network == "on",
        budgets=Budgets(**budgets),
        status=keys["status"].strip() if keys.get("status") else None,
        permission_mode=mode,
    )


def _value(raw: str | None) -> str:
    value = (raw or "").strip()
    if value.startswith('"'):
        try:
            decoded = json.loads(value)
        except ValueError:
            raise GoalFileError(f"badly quoted value: {value}") from None
        if not isinstance(decoded, str):
            raise GoalFileError(f"badly quoted value: {value}")
        return decoded
    return value


def _frontmatter(lines: list[str]) -> tuple[dict[str, str], dict[str, int]]:
    keys: dict[str, str] = {}
    budgets: dict[str, int] = {}
    in_budgets = False
    for number, line in enumerate(lines, start=2):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        indented = line[:1] in (" ", "\t")
        match = _KEY_LINE.fullmatch(line.strip())
        if match is None:
            raise GoalFileError(f"line {number}: expected `key: value`, got {line.strip()!r}")
        key, raw = match.group(1), match.group(2)
        if indented:
            if not in_budgets:
                raise GoalFileError(f"line {number}: unexpected indentation")
            budgets.update(_budget(key, _value(raw), number))
            continue
        in_budgets = key == "budgets"
        if key not in _TOP_KEYS:
            raise GoalFileError(f"line {number}: unknown key {key!r}")
        if key in keys:
            raise GoalFileError(f"line {number}: {key} is given twice")
        if in_budgets:
            if raw:
                raise GoalFileError(f"line {number}: the budgets go on indented lines")
            keys[key] = ""
            continue
        keys[key] = _value(raw)
    return keys, budgets


def _budget(key: str, value: str, number: int) -> dict[str, int]:
    if key == "wall_clock":
        return {"wall_clock_s": parse_duration(value)}
    if key == "tokens":
        return {"tokens": parse_tokens(value)}
    if key in ("max_sessions", "session_steps", "no_progress_sessions"):
        return {key: _parse_count(key, value)}
    raise GoalFileError(f"line {number}: unknown budget {key!r}")


def _sections(lines: list[str]) -> dict[str, str]:
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for line in lines:
        if line.startswith("# "):
            name = _SECTIONS.get(line[2:].strip().lower())
            if name is None:
                raise GoalFileError(
                    f"unknown section {line.strip()!r} (use # Objective, "
                    "# Success criteria and # Notes)"
                )
            if name in sections:
                raise GoalFileError(f"section {line.strip()!r} appears twice")
            current = name
            sections[name] = []
            continue
        if current is None:
            if line.strip():
                raise GoalFileError("text before the first section (# Objective)")
            continue
        sections[current].append(line)
    return {name: "\n".join(body).strip() for name, body in sections.items()}


def _criteria(text: str) -> tuple[str, ...]:
    items: list[str] = []
    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped:
            continue
        match = _BULLET.fullmatch(stripped)
        if match is not None:
            items.append(match.group(1).strip())
        elif items:
            items[-1] = f"{items[-1]} {stripped}"
        else:
            items.append(stripped)
    return tuple(items)


# --- writing --------------------------------------------------------------------------


def _quoted(value: str) -> str:
    needs = value != value.strip() or value.startswith(('"', "#")) or not value
    return json.dumps(value, ensure_ascii=False) if needs else value


def render_goal(spec: GoalSpec, *, status: str | None = None) -> str:
    """Return the canonical text of ``spec``'s goal file.

    Args:
        spec: The goal.
        status: The status line to write; ``None`` writes none (the form that
            :func:`definition_digest` hashes).
    """
    b = spec.budgets
    lines = [
        _FENCE,
        f"id: {spec.goal_id}",
        f"title: {_quoted(spec.title)}",
        f"created: {spec.created}",
    ]
    if status is not None:
        lines.append(f"status: {status}")
    lines += [
        f"verify: {'verify.sh' if spec.has_verifier else 'none'}",
        f"verify_timeout: {format_duration(b.verify_timeout_s)}",
        f"verify_network: {'on' if spec.verify_network else 'off'}",
    ]
    if spec.permission_mode is not None:
        # Only when set: the digest of a goal without one stays what it was.
        lines.append(f"permission_mode: {spec.permission_mode}")
    lines += [
        "budgets:",
        f"  wall_clock: {format_duration(b.wall_clock_s)}",
        f"  tokens: {b.tokens}",
        f"  max_sessions: {b.max_sessions}",
        f"  session_steps: {b.session_steps}",
        f"  no_progress_sessions: {b.no_progress_sessions}",
        _FENCE,
        "",
        "# Objective",
        "",
        spec.objective.strip(),
        "",
        "# Success criteria",
        "",
        *(f"- {item}" for item in spec.criteria),
    ]
    if spec.notes.strip():
        lines += ["", "# Notes", "", spec.notes.strip()]
    return "\n".join(lines) + "\n"


def definition_digest(spec: GoalSpec, verify_script: bytes | None) -> str:
    """Return the SHA-256 of the goal's definition: the file without status, and the script.

    Args:
        spec: The goal.
        verify_script: The bytes of ``verify.sh``; ``None`` for a goal without one.
    """
    digest = hashlib.sha256(render_goal(spec).encode("utf-8"))
    digest.update(b"\0verify\0")
    if verify_script is not None:
        digest.update(hashlib.sha256(verify_script).digest())
    return digest.hexdigest()


def criteria_from_lines(lines: Iterable[str]) -> tuple[str, ...]:
    """Return success criteria from free lines: one per line, bullets stripped, blanks skipped."""
    items: list[str] = []
    for line in lines:
        stripped = " ".join(line.split())
        match = _BULLET.fullmatch(stripped)
        text = match.group(1).strip() if match is not None else stripped
        if text:
            items.append(text)
    return tuple(items)
