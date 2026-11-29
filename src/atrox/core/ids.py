"""Typed identifiers and their generator.

Ids are plain strings at runtime and distinct types for mypy (``NewType``), so a
``ToolCallId`` cannot be passed where a ``SessionId`` is expected. Generated ids are
ULIDs (48-bit millisecond timestamp + 80 random bits, 26 Crockford base32 characters)
behind a short prefix: they sort by creation time as plain strings and need nothing
outside the standard library.

Ids that arrive from outside (a tool-call id chosen by a model server) are wrapped
as-is: ``ToolCallId(raw)``.
"""

import os
import time
from collections.abc import Callable
from typing import Final, NewType

__all__ = [
    "GoalId",
    "IdGenerator",
    "MessageId",
    "SessionId",
    "ToolCallId",
    "TurnId",
    "ulid",
]

SessionId = NewType("SessionId", str)
"""Identifies one session (one append-only conversation log)."""

TurnId = NewType("TurnId", str)
"""Identifies one user turn (a user message and the agent steps that answer it)."""

MessageId = NewType("MessageId", str)
"""Identifies one message in a session."""

ToolCallId = NewType("ToolCallId", str)
"""Identifies one tool call; links a ``ToolCallPart`` to its ``ToolMessage``."""

GoalId = NewType("GoalId", str)
"""Identifies one long-horizon goal."""

_CROCKFORD: Final[str] = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
_TIME_BITS: Final[int] = 48
_RANDOM_BITS: Final[int] = 80
_RANDOM_BYTES: Final[int] = _RANDOM_BITS // 8
_MAX_TIME_MS: Final[int] = (1 << _TIME_BITS) - 1
_MAX_RANDOM: Final[int] = (1 << _RANDOM_BITS) - 1
# 26 characters of 5 bits: the top character holds the 3 highest bits.
_TOP_SHIFT: Final[int] = 125


def _system_time_ms() -> int:
    return time.time_ns() // 1_000_000


def _encode(timestamp_ms: int, random: int) -> str:
    if not 0 <= timestamp_ms <= _MAX_TIME_MS:
        raise ValueError(f"timestamp out of range for a ULID: {timestamp_ms}")
    value = (timestamp_ms << _RANDOM_BITS) | random
    return "".join(_CROCKFORD[(value >> shift) & 31] for shift in range(_TOP_SHIFT, -1, -5))


def ulid(timestamp_ms: int | None = None, randomness: bytes | None = None) -> str:
    """Return a ULID: 26 Crockford base32 characters that sort by timestamp.

    Args:
        timestamp_ms: Milliseconds since the Unix epoch. Defaults to the system time.
        randomness: Exactly 10 bytes. Defaults to ``os.urandom(10)``.

    Returns:
        The ULID in upper case.

    Raises:
        ValueError: If the timestamp does not fit 48 bits or ``randomness`` is not
            10 bytes long.
    """
    ms = _system_time_ms() if timestamp_ms is None else timestamp_ms
    rand = os.urandom(_RANDOM_BYTES) if randomness is None else randomness
    if len(rand) != _RANDOM_BYTES:
        raise ValueError(f"a ULID needs {_RANDOM_BYTES} random bytes, got {len(rand)}")
    return _encode(ms, int.from_bytes(rand, "big"))


class IdGenerator:
    """Makes typed, time-sortable ids; strictly increasing per generator.

    Two ids made in the same millisecond (or after the wall clock stepped back) still
    sort in creation order: the generator then reuses its last timestamp and
    increments the random part, as the ULID spec's monotonic mode does. The state for
    that lives on the instance, so the composition root creates one generator and
    passes it down. Not thread-safe; ATROX is single-threaded asyncio.

    Example:
        >>> gen = IdGenerator(time_ms=lambda: 0, entropy=lambda n: bytes(n))
        >>> gen.session_id()
        'ses_00000000000000000000000000'
        >>> gen.session_id()
        'ses_00000000000000000000000001'
    """

    def __init__(
        self,
        *,
        time_ms: Callable[[], int] = _system_time_ms,
        entropy: Callable[[int], bytes] = os.urandom,
    ) -> None:
        """Create a generator.

        Args:
            time_ms: Returns milliseconds since the Unix epoch. Inject a fake in tests
                (for a ``Clock``: ``lambda: int(clock.now().timestamp() * 1000)``).
            entropy: Returns the requested number of random bytes.
        """
        self._time_ms: Final[Callable[[], int]] = time_ms
        self._entropy: Final[Callable[[int], bytes]] = entropy
        self._last_ms = -1
        self._last_random = 0

    def ulid(self) -> str:
        """Return the next ULID, greater than every ULID this generator made before.

        Raises:
            ValueError: If the time source returns a value that does not fit 48 bits.
        """
        ms = self._time_ms()
        if ms > self._last_ms:
            random = int.from_bytes(self._entropy(_RANDOM_BYTES), "big") & _MAX_RANDOM
        else:
            ms = self._last_ms
            random = self._last_random + 1
            if random > _MAX_RANDOM:
                ms, random = ms + 1, 0
        encoded = _encode(ms, random)
        self._last_ms, self._last_random = ms, random
        return encoded

    def session_id(self) -> SessionId:
        """Return a new ``ses_<ulid>`` id."""
        return SessionId(f"ses_{self.ulid()}")

    def turn_id(self) -> TurnId:
        """Return a new ``turn_<ulid>`` id."""
        return TurnId(f"turn_{self.ulid()}")

    def message_id(self) -> MessageId:
        """Return a new ``msg_<ulid>`` id."""
        return MessageId(f"msg_{self.ulid()}")

    def tool_call_id(self) -> ToolCallId:
        """Return a new ``call_<ulid>`` id, for calls the model server gave no id."""
        return ToolCallId(f"call_{self.ulid()}")

    def goal_id(self) -> GoalId:
        """Return a new ``goal_<ulid>`` id."""
        return GoalId(f"goal_{self.ulid()}")
