"""The session store: append-only JSONL, crash safety, resume and fork."""

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from engine_fixtures import (
    CREATED_AT,
    MODEL,
    SESSION,
    GateTool,
    assert_valid_history,
    make_rig,
    simple_spec,
    wait_until,
)

from atrox.core import (
    AssistantMessage,
    EngineConfig,
    FileLockedError,
    Message,
    SessionError,
    SessionId,
    TextPart,
    ToolCallId,
    ToolCallPart,
    ToolMessage,
    TurnId,
    UserMessage,
    dump_messages,
)
from atrox.engine import (
    LOST_RESULT_TEXT,
    SESSION_FORMAT_VERSION,
    History,
    LoopState,
    SessionHeader,
    SessionStore,
    TurnRecord,
    build_prefix,
    missing_tool_results,
)
from atrox.events import SessionStarted, WarningEvent
from atrox.providers.fake import RawToolCall, response
from atrox.tools import ToolRegistry, default_registry

PREFIX = build_prefix(default_registry().specs())


def header(session_id: str = SESSION, **changes: Any) -> SessionHeader:
    values: dict[str, Any] = {
        "session_id": SessionId(session_id),
        "created_at": CREATED_AT,
        "model": MODEL,
        "prefix": PREFIX,
        "profile": "qwen3",
        "workspace": "/workspace",
    }
    return SessionHeader(**{**values, **changes})


def call(name: str, **arguments: Any) -> RawToolCall:
    return RawToolCall(name, json.dumps(arguments))


def records(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_bytes().split(b"\n") if line]


CONVERSATION: tuple[Message, ...] = (
    UserMessage.from_text("list the files"),
    AssistantMessage(
        content=(
            TextPart(text="Looking."),
            ToolCallPart(
                id=ToolCallId("call_1"),
                name="bash",
                arguments='{"command": "ls"}',
                parsed={"command": "ls"},
            ),
        )
    ),
    ToolMessage.from_text(ToolCallId("call_1"), "a.py\nb.py"),
    AssistantMessage(content=(TextPart(text="Two files: a.py and b.py. Ünïcode ✓"),)),
)


# --- the file -------------------------------------------------------------------------


def test_a_session_file_is_a_header_then_one_line_per_message_and_turn(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "sessions")
    log = store.create(header())
    for index, message in enumerate(CONVERSATION):
        assert log.append_message(message) == index
    turn = TurnRecord(
        turn_id=TurnId("turn_1"),
        reason="completed",
        state="done",
        steps=2,
        message_count=4,
        input_tokens=900,
        output_tokens=40,
        next_seq=31,
    )
    log.append_turn(turn)
    assert log.message_count == 4
    log.close()
    log.close()
    assert log.closed

    lines = records(store.path(SESSION))
    assert [line["record"] for line in lines] == ["session", *["message"] * 4, "turn"]
    assert lines[0]["format"] == SESSION_FORMAT_VERSION
    assert lines[0]["system"]["content"][0]["text"] == PREFIX.system.text
    assert [tool["name"] for tool in lines[0]["tools"]] == list(default_registry().names)
    assert [line["index"] for line in lines[1:5]] == [0, 1, 2, 3]
    raw = store.path(SESSION).read_bytes()
    assert raw.endswith(b"\n")
    assert b"\r" not in raw
    assert "Ünïcode ✓".encode() in raw  # UTF-8 as itself, canonical JSON

    stored = store.load(SESSION)
    assert stored.header == header()
    assert stored.messages == CONVERSATION
    assert stored.turns == (turn,)
    assert stored.next_seq == 31
    assert not stored.torn
    assert store.exists(SESSION)
    assert store.list() == (SESSION,)
    with pytest.raises(SessionError, match="is closed"):
        log.append_message(CONVERSATION[0])
    log.sync()  # harmless after close


def test_the_same_session_always_gives_the_same_bytes(tmp_path: Path) -> None:
    files = []
    for name in ("one", "two"):
        store = SessionStore(tmp_path / name)
        log = store.create(header())
        for message in CONVERSATION:
            log.append_message(message)
        log.close()
        files.append(store.path(SESSION).read_bytes())

    assert files[0] == files[1]


def test_a_torn_last_line_is_ignored_on_load_and_removed_on_resume(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    log = store.create(header())
    for message in CONVERSATION[:3]:
        log.append_message(message)
    log.close()
    path = store.path(SESSION)
    intact = path.read_bytes()
    path.write_bytes(intact + b'{"index":3,"message":{"content":[{"te')  # crash in mid-write

    stored = store.load(SESSION)
    assert stored.messages == CONVERSATION[:3]
    assert stored.torn
    assert path.read_bytes() != intact  # loading does not write

    resumed, log = store.resume(SESSION)
    assert resumed.messages == CONVERSATION[:3]
    assert not resumed.torn
    assert path.read_bytes() == intact
    assert log.append_message(CONVERSATION[3]) == 3
    log.close()
    assert store.load(SESSION).messages == CONVERSATION


@pytest.mark.parametrize(
    ("damage", "problem"),
    [
        (lambda lines: [lines[0], b"not json", *lines[2:]], r":2: "),
        (
            lambda lines: [lines[0], lines[2], lines[1], *lines[3:]],
            r":2: message index 1, expected 0",
        ),
        (lambda lines: lines[1:], r":1: the first line is not a session header"),
        (lambda lines: [lines[0].replace(b'"format":2', b'"format":99'), *lines[1:]], "format 99"),
        (
            lambda lines: [lines[0], lines[1].replace(b'"role":"user"', b'"role":"x"')],
            r":2: .*'role'",
        ),
        (
            lambda lines: [lines[0].replace(b'"model":', b'"modle":'), *lines[1:]],
            "missing field 'model'",
        ),
        (lambda lines: [lines[0], b"[1, 2]"], "not a JSON object"),
        (
            lambda lines: [lines[0], lines[-1].replace(b'"steps":2', b'"steps":"2"')],
            "steps must be",
        ),
        (lambda lines: [], "no session header"),
    ],
)
def test_damage_anywhere_else_is_an_error(tmp_path: Path, damage: Any, problem: str) -> None:
    store = SessionStore(tmp_path)
    log = store.create(header())
    for message in CONVERSATION:
        log.append_message(message)
    log.append_turn(TurnRecord(TurnId("t"), "completed", "done", 2, 4, 1, 1, 9))
    log.close()
    path = store.path(SESSION)
    lines = path.read_bytes().split(b"\n")[:-1]
    path.write_bytes(b"".join(line + b"\n" for line in damage(lines)))

    with pytest.raises(SessionError, match=problem):
        store.load(SESSION)


def test_blank_lines_are_skipped(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    log = store.create(header())
    log.append_message(CONVERSATION[0])
    log.close()
    path = store.path(SESSION)
    path.write_bytes(path.read_bytes() + b"\n\n")

    assert store.load(SESSION).messages == CONVERSATION[:1]


def test_store_errors(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "none")

    assert store.list() == ()
    assert not store.exists(SESSION)
    with pytest.raises(SessionError, match="does not exist"):
        store.load(SESSION)
    with pytest.raises(SessionError, match="does not exist"):
        store.resume(SESSION)
    for bad in ("", "../escape", "a/b", "a b", "x" * 200, ".hidden"):
        with pytest.raises(SessionError, match="invalid session id"):
            store.path(SessionId(bad))
    store.create(header()).close()
    with pytest.raises(SessionError, match="already exists"):
        store.create(header())
    (store.directory / "notes.txt").write_text("not a session")
    (store.directory / "bad name.jsonl").write_text("{}")
    assert store.list() == (SESSION,)


def test_only_one_writer_per_session(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    log = store.create(header())

    with pytest.raises(FileLockedError):
        store.resume(SESSION)
    with pytest.raises(FileLockedError):
        SessionStore(tmp_path).create(header())
    assert store.load(SESSION).messages == ()  # reading needs no lock
    log.close()
    _, second = store.resume(SESSION)
    second.close()


# --- fork -----------------------------------------------------------------------------


def test_fork_copies_the_prefix_and_the_first_messages(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    log = store.create(header())
    for message in CONVERSATION:
        log.append_message(message)
    log.close()
    original = store.path(SESSION).read_bytes()

    forked = store.fork(SESSION, SessionId("ses_fork"), created_at="later", upto=3)

    assert store.path(SESSION).read_bytes() == original
    assert forked == store.load(SessionId("ses_fork"))
    assert forked.messages == CONVERSATION[:3]
    assert forked.turns == ()
    assert forked.header == header(
        "ses_fork",
        created_at="later",
        parent_session_id=SESSION,
        parent_relation="fork",
        forked_at_message=3,
    )
    assert forked.header.prefix.serialized() == PREFIX.serialized()
    assert store.list() == (SessionId("ses_fork"), SESSION)  # sorted by id
    # Message lines are byte-identical to the original's.
    assert (
        store.path(SessionId("ses_fork")).read_bytes().split(b"\n")[1:4]
        == original.split(b"\n")[1:4]
    )

    everything = store.fork(SESSION, SessionId("ses_all"), created_at="later")
    assert everything.messages == CONVERSATION
    assert store.fork(SESSION, SessionId("ses_none"), created_at="later", upto=0).messages == ()
    with pytest.raises(SessionError, match="already exists"):
        store.fork(SESSION, SessionId("ses_fork"), created_at="later")
    for bad in (-1, 5):
        with pytest.raises(SessionError, match="it has 4 messages"):
            store.fork(SESSION, SessionId("ses_bad"), created_at="later", upto=bad)
    with pytest.raises(SessionError, match="does not exist"):
        store.fork(SessionId("ses_missing"), SessionId("ses_x"), created_at="later")


# --- history --------------------------------------------------------------------------


def test_history_only_grows() -> None:
    history = History(CONVERSATION[:1])

    assert history.append(CONVERSATION[1]) == 1
    assert history.messages == CONVERSATION[:2]
    assert len(history) == 2
    assert not hasattr(history, "pop")
    assert not hasattr(history, "__setitem__")


def test_open_tool_calls_at_the_end_get_error_results() -> None:
    two_calls = AssistantMessage(
        content=(
            ToolCallPart(id=ToolCallId("a"), name="bash", arguments="{}", parsed={}),
            ToolCallPart(id=ToolCallId("b"), name="bash", arguments="{}", parsed={}),
        )
    )
    user = UserMessage.from_text("go")

    assert missing_tool_results(()) == ()
    assert missing_tool_results(CONVERSATION) == ()
    assert missing_tool_results(CONVERSATION[:2]) == (
        ToolMessage.from_text(ToolCallId("call_1"), LOST_RESULT_TEXT, is_error=True),
    )
    assert missing_tool_results((user,)) == ()
    half = (user, two_calls, ToolMessage.from_text(ToolCallId("a"), "ok"))
    assert [m.tool_call_id for m in missing_tool_results(half)] == ["b"]
    assert [m.tool_call_id for m in missing_tool_results((user, two_calls))] == ["a", "b"]


# --- the agent on a store ---------------------------------------------------------------


async def test_resume_rebuilds_the_conversation_and_the_prefix_byte_for_byte(
    tmp_path: Path,
) -> None:
    store = SessionStore(tmp_path)
    scripts = [
        response("Writing.", tool_calls=[call("write", path="a.txt", content="1\n")]),
        response(tool_calls=[call("bash", command="cat a.txt")]),
        response("Done."),
    ]
    first = make_rig(scripts, header=header(), log=store.create(header()))
    result = await first.agent.run_turn("make a.txt")
    assert result.completed
    sent = dump_messages(first.agent.request_messages())
    first.agent.close()
    next_seq = first.bus.next_seq

    stored, log = store.resume(SESSION)
    assert stored.next_seq == next_seq
    assert stored.turns[0].turn_id == result.turn_id
    assert (stored.turns[0].reason, stored.turns[0].state) == ("completed", "done")
    assert (stored.turns[0].steps, stored.turns[0].message_count) == (3, 6)
    second = make_rig(
        [response("It holds 1.")],
        header=stored.header,
        history=stored.messages,
        log=log,
        resumed=True,
        first_seq=stored.next_seq,
    )

    assert second.agent.history == first.agent.history
    assert second.agent.prefix.serialized() == first.agent.prefix.serialized()
    assert dump_messages(second.agent.request_messages()) == sent
    again = await second.agent.run_turn("what is in it?")
    assert again.completed
    # The new request starts with exactly the bytes the old session last sent.
    assert dump_messages(second.requests()[0]).startswith(sent[:-1])
    started = second.of(SessionStarted)[0]
    assert (started.resumed, started.parent_session_id) == (True, None)
    assert second.of(WarningEvent) == []
    second.agent.close()

    final = store.load(SESSION)
    assert final.messages == second.agent.history
    assert len(final.turns) == 2
    # Closing recorded the events that came after the last turn: nothing overlaps.
    assert final.next_seq == second.bus.next_seq
    assert records(store.path(SESSION))[-1] == {
        "record": "end",
        "reason": "completed",
        "next_seq": second.bus.next_seq,
    }
    assert [line["record"] for line in records(store.path(SESSION))].count("session") == 1


async def test_a_fork_continues_separately_from_its_parent(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    parent = make_rig(
        [response("A is first."), response("B is second.")],
        header=header(),
        log=store.create(header()),
    )
    await parent.agent.run_turn("what comes first?")
    await parent.agent.run_turn("and then?")
    parent.agent.close()

    store.fork(SESSION, SessionId("ses_fork"), created_at="later", upto=2)
    stored, log = store.resume(SessionId("ses_fork"))
    child = make_rig(
        [response("C, in this branch.")], header=stored.header, history=stored.messages, log=log
    )
    result = await child.agent.run_turn("and then, differently?")

    assert result.completed
    assert child.agent.session_id == "ses_fork"
    assert child.agent.history[:2] == parent.agent.history[:2]
    assert [m.role for m in child.agent.history] == ["user", "assistant", "user", "assistant"]
    # The shared part is sent with the same bytes: the server's cache is reused.
    shared = dump_messages(parent.requests()[1][:3])
    assert dump_messages(child.requests()[0]).startswith(shared[:-1])
    started = child.of(SessionStarted)[0]
    assert (started.parent_session_id, started.parent_relation, started.resumed) == (
        SESSION,
        "fork",
        False,
    )
    child.agent.close()
    assert store.load(SESSION).messages == parent.agent.history
    assert len(store.load(SessionId("ses_fork")).messages) == 4


async def test_a_session_that_died_in_mid_tool_is_repaired_on_resume(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    log = store.create(header())
    for message in CONVERSATION[:2]:  # the tool call has no result: the process died
        log.append_message(message)
    log.close()

    stored, log = store.resume(SESSION)
    rig = make_rig(
        [response("Let me look again.")],
        header=stored.header,
        history=stored.messages,
        log=log,
        resumed=True,
    )
    result = await rig.agent.run_turn("are you there?")

    assert result.completed
    assert [m.role for m in rig.agent.history] == ["user", "assistant", "tool", "user", "assistant"]
    lost = rig.agent.history[2]
    assert isinstance(lost, ToolMessage)
    assert (lost.tool_call_id, lost.text, lost.is_error) == ("call_1", LOST_RESULT_TEXT, True)
    assert_valid_history(rig.agent.history)
    rig.agent.close()
    assert store.load(SESSION).messages == rig.agent.history


async def test_interrupted_turns_are_recorded_and_stay_valid_on_disk(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    gate = GateTool()
    rig = make_rig(
        [response(tool_calls=[call("gate"), call("bash", command="ls")])],
        extra_tools=[gate],
        header=header(),
        log=store.create(header()),
    )

    task = asyncio.create_task(rig.agent.run_turn("go"))
    await wait_until(gate.started.is_set)
    rig.agent.interrupt()
    await task

    # Read while the session is still open: everything is already in the file.
    stored = store.load(SESSION)
    assert stored.messages == rig.agent.history
    assert_valid_history(stored.messages)
    assert (stored.turns[0].reason, stored.turns[0].state) == ("interrupted", "interrupted")
    assert stored.next_seq == rig.bus.next_seq
    rig.agent.close(reason="interrupted")
    assert rig.agent.state is LoopState.CLOSED


async def test_resuming_with_other_tools_warns_and_uses_the_current_ones(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    store.create(header()).close()
    stored, log = store.resume(SESSION)
    fewer = ToolRegistry([tool for tool in default_registry() if tool.spec.name != "todo"])

    rig = make_rig(
        [response("Hi.")],
        registry=fewer,
        header=stored.header,
        history=stored.messages,
        log=log,
        resumed=True,
    )
    await rig.agent.run_turn("hi")

    warning = rig.of(WarningEvent)[0]
    assert warning.code == "session.tools_changed"
    assert "todo" in warning.details["stored"]
    assert "todo" not in warning.details["current"]
    assert rig.provider.calls[0].tools == fewer.specs()
    assert rig.requests()[0][0] == stored.header.prefix.system  # the system message is kept
    rig.agent.close()


async def test_an_agent_without_a_log_keeps_everything_in_memory() -> None:
    rig = make_rig([response("Hi.")], config=EngineConfig())

    await rig.agent.run_turn("hi")
    rig.agent.close()

    assert len(rig.agent.history) == 2
    assert simple_spec("x").name == "x"


def test_header_reads_only_the_first_line(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    log = store.create(header(workspace="/somewhere"))
    for message in CONVERSATION:
        log.append_message(message)
    log.close()
    # Whatever follows the header is not looked at, damaged or not.
    with store.path(SessionId(SESSION)).open("ab") as handle:
        handle.write(b"this is not a record\n")

    assert store.header(SessionId(SESSION)) == header(workspace="/somewhere")
    with pytest.raises(SessionError):
        store.load(SessionId(SESSION))
    with pytest.raises(SessionError, match="does not exist"):
        store.header(SessionId("ses_missing"))
    (tmp_path / "ses_empty.jsonl").write_bytes(b"")
    with pytest.raises(SessionError, match="no session header"):
        store.header(SessionId("ses_empty"))
