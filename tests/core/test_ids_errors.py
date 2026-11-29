import inspect
from enum import Enum

import pytest

from atrox.core import (
    AtroxError,
    ContextLengthExceeded,
    IdGenerator,
    IllegalTransition,
    PolicyDenied,
    ProviderError,
    ProviderUnavailable,
    RateLimited,
    SessionId,
    ToolCallId,
    errors,
    ulid,
)

CROCKFORD = set("0123456789ABCDEFGHJKMNPQRSTVWXYZ")

# --- ids ---------------------------------------------------------------------------


def test_ulid_shape() -> None:
    value = ulid()
    assert len(value) == 26
    assert set(value) <= CROCKFORD


def test_ulid_is_deterministic_given_inputs() -> None:
    assert ulid(0, bytes(10)) == "0" * 26
    assert ulid(2**48 - 1, b"\xff" * 10) == "7" + "Z" * 25
    # Reference vector from the ULID spec: 1469918176385 ms encodes to 01ARYZ6S41.
    assert ulid(1469918176385, bytes(10)).startswith("01ARYZ6S41")


def test_ulid_sorts_by_time() -> None:
    values = [ulid(ms, b"\xff" * 10 if ms % 2 else bytes(10)) for ms in range(0, 5000, 7)]
    assert values == sorted(values)


def test_ulid_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="timestamp out of range"):
        ulid(-1)
    with pytest.raises(ValueError, match="timestamp out of range"):
        ulid(2**48)
    with pytest.raises(ValueError, match="10 random bytes"):
        ulid(0, b"short")


def test_random_ulids_differ() -> None:
    assert len({ulid() for _ in range(200)}) == 200


def test_generator_prefixes_and_types() -> None:
    gen = IdGenerator()
    session: SessionId = gen.session_id()
    call: ToolCallId = gen.tool_call_id()
    assert session.startswith("ses_")
    assert call.startswith("call_")
    assert gen.turn_id().startswith("turn_")
    assert gen.message_id().startswith("msg_")
    assert gen.goal_id().startswith("goal_")
    assert len(session) == len("ses_") + 26


def test_generator_is_strictly_increasing_within_one_millisecond() -> None:
    gen = IdGenerator(time_ms=lambda: 1_700_000_000_000)
    values = [gen.ulid() for _ in range(500)]
    assert values == sorted(values)
    assert len(set(values)) == 500


def test_generator_survives_the_clock_stepping_back() -> None:
    times = iter([5000, 4000, 4000, 6000])
    gen = IdGenerator(time_ms=lambda: next(times), entropy=lambda n: b"\x80" * n)
    values = [gen.ulid() for _ in range(4)]
    assert values == sorted(values)
    assert len(set(values)) == 4


def test_generator_is_deterministic_with_injected_sources() -> None:
    def make() -> IdGenerator:
        return IdGenerator(time_ms=lambda: 0, entropy=bytes)

    assert make().session_id() == "ses_" + "0" * 26
    gen = make()
    assert [gen.ulid() for _ in range(3)] == ["0" * 26, "0" * 25 + "1", "0" * 25 + "2"]


def test_generator_random_overflow_moves_to_the_next_millisecond() -> None:
    gen = IdGenerator(time_ms=lambda: 7, entropy=lambda n: b"\xff" * n)
    first, second = gen.ulid(), gen.ulid()
    assert first == ulid(7, b"\xff" * 10)
    assert second == ulid(8, bytes(10))


def test_generator_rejects_out_of_range_time_and_stays_usable() -> None:
    times = iter([-5, 10])
    gen = IdGenerator(time_ms=lambda: next(times), entropy=bytes)
    with pytest.raises(ValueError, match="timestamp out of range"):
        gen.ulid()
    assert gen.ulid() == ulid(10, bytes(10))


# --- errors ------------------------------------------------------------------------


def test_every_error_derives_from_atrox_error() -> None:
    classes = [
        obj
        for _, obj in inspect.getmembers(errors, inspect.isclass)
        if obj.__module__ == errors.__name__
    ]
    assert {cls.__name__ for cls in classes} == set(errors.__all__)
    for cls in classes:
        assert issubclass(cls, AtroxError)


def test_event_bus_errors() -> None:
    error = errors.SubscriberOverflowError("tui", 8)
    assert (error.subscriber, error.limit) == ("tui", 8)
    assert "tui" in str(error)
    assert "8" in str(error)
    assert issubclass(errors.BusClosedError, AtroxError)


def test_provider_errors() -> None:
    for cls in (ContextLengthExceeded, RateLimited, ProviderUnavailable):
        assert issubclass(cls, ProviderError)
    plain = ProviderError("boom")
    assert plain.status_code is None
    assert str(plain) == "boom"
    limited = RateLimited("slow down", status_code=429, retry_after=2.5)
    assert (limited.status_code, limited.retry_after) == (429, 2.5)
    assert RateLimited("slow down").retry_after is None
    assert ProviderUnavailable("down", status_code=503).status_code == 503


def test_policy_denied_and_illegal_transition_carry_details() -> None:
    class Light(Enum):
        ON = 1
        OFF = 2

    assert PolicyDenied("no", rule="deny-push").rule == "deny-push"
    assert PolicyDenied("no").rule is None
    exc = IllegalTransition("light", Light.ON, Light.ON)
    assert str(exc) == "light: illegal transition ON -> ON"
    assert (exc.machine, exc.from_state, exc.to_state) == ("light", Light.ON, Light.ON)
