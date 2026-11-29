"""The streaming filters must give the same result however the text is chunked."""

from collections.abc import Sequence

import pytest

from atrox.providers import CallFormat
from atrox.providers.contentfilter import (
    MAX_HELD_CHARS,
    MAX_UNOPENED_THINK_CHARS,
    Holdback,
    ThinkSplitter,
)

ALL = (CallFormat.QWEN_XML, CallFormat.HERMES, CallFormat.JSON)
TAGGED = (CallFormat.QWEN_XML, CallFormat.HERMES)


def chunkings(text: str) -> list[list[str]]:
    """The text whole, one character at a time, and split in two at every position."""
    two = [[text[:cut], text[cut:]] for cut in range(1, len(text))]
    return [[text], list(text), *two]


# --- ThinkSplitter --------------------------------------------------------------------


def split(pieces: Sequence[str]) -> tuple[str, str]:
    splitter = ThinkSplitter()
    out = [part for piece in pieces for part in splitter.feed(piece)] + splitter.flush()
    reasoning = "".join(text for is_reasoning, text in out if is_reasoning)
    answer = "".join(text for is_reasoning, text in out if not is_reasoning)
    return reasoning, answer


THINK_CASES = [
    ("<think>plan</think>answer", "plan", "answer"),
    ("<think>\nplan\n</think>\n\nanswer", "\nplan\n", "answer"),
    ("\n  <think>plan</think>answer", "plan", "answer"),
    ("<think>a < b and </thin not closed</think>ok", "a < b and </thin not closed", "ok"),
    ("<think></think>answer", "", "answer"),
    ("<think>only thinking", "only thinking", ""),
    ("<think>cut </thi", "cut </thi", ""),
    ("<think>done</think>", "done", ""),
    ("<think>done</think>  \n", "done", ""),
    ("plain answer", "", "plain answer"),
    ("  leading space kept", "", "  leading space kept"),
    ("<thinking> is not the tag", "", "<thinking> is not the tag"),
    ("<thi", "", "<thi"),
    ("answer first <think>not reasoning</think>", "", "answer first <think>not reasoning</think>"),
    ("<think>one</think>two<think>three</think>", "one", "two<think>three</think>"),
    ("", "", ""),
    ("   ", "", "   "),
]


@pytest.mark.parametrize(("text", "reasoning", "answer"), THINK_CASES)
def test_think_splitter_for_every_chunking(text: str, reasoning: str, answer: str) -> None:
    for pieces in chunkings(text):
        assert split(pieces) == (reasoning, answer), pieces


def test_think_splitter_streams_reasoning_and_answer_as_they_arrive() -> None:
    splitter = ThinkSplitter()
    assert splitter.feed("<think>step one") == [(True, "step one")]
    assert splitter.feed(" step two</th") == [(True, " step two")]
    assert splitter.feed("ink>\n\nHel") == [(False, "Hel")]
    assert splitter.feed("lo") == [(False, "lo")]
    assert splitter.flush() == []


def split_unopened(pieces: Sequence[str], limit: int = 1000) -> tuple[str, str]:
    splitter = ThinkSplitter(may_be_unopened=True, max_unopened_chars=limit)
    out = [part for piece in pieces for part in splitter.feed(piece)] + splitter.flush()
    reasoning = "".join(text for is_reasoning, text in out if is_reasoning)
    answer = "".join(text for is_reasoning, text in out if not is_reasoning)
    return reasoning, answer


UNOPENED_CASES = [
    # the template opened the block in the prompt: only the closing tag arrives
    ("plan the reply\n</think>\n\nanswer", "plan the reply\n", "answer"),
    ("plan</think>answer </think> again", "plan", "answer </think> again"),
    ("plan</think>", "plan", ""),
    ("</think>answer", "", "answer"),
    # no tag at all: it was the answer
    ("just an answer", "", "just an answer"),
    ("cut </thi", "", "cut </thi"),
    # an explicit opening tag still works
    ("<think>plan</think>answer", "plan", "answer"),
    ("", "", ""),
]


@pytest.mark.parametrize(("text", "reasoning", "answer"), UNOPENED_CASES)
def test_unopened_think_block_for_every_chunking(text: str, reasoning: str, answer: str) -> None:
    for pieces in chunkings(text):
        assert split_unopened(pieces) == (reasoning, answer), pieces


def test_unopened_think_block_shows_nothing_until_it_is_decided() -> None:
    splitter = ThinkSplitter(may_be_unopened=True)
    assert splitter.feed("thinking about it") == []
    assert splitter.feed(" more</think>Hi") == [(True, "thinking about it more"), (False, "Hi")]
    assert splitter.feed(" there") == [(False, " there")]


def test_unopened_wait_is_bounded() -> None:
    splitter = ThinkSplitter(may_be_unopened=True, max_unopened_chars=20)
    assert splitter.feed("x" * 20) == []
    assert splitter.feed("y") == [(False, "x" * 20 + "y")]
    # decided: it is text from here on, a later closing tag included
    assert splitter.feed("z</think>") == [(False, "z</think>")]
    assert 1_024 <= MAX_UNOPENED_THINK_CHARS <= 8_192


def test_reasoning_on_its_own_channel_ends_the_wait() -> None:
    splitter = ThinkSplitter(may_be_unopened=True)
    splitter.reasoning_seen()
    assert splitter.feed("answer") == [(False, "answer")]

    late = ThinkSplitter(may_be_unopened=True)
    assert late.feed("held") == []
    late.reasoning_seen()
    assert late.feed(" text") == [(False, "held text")]


# --- Holdback -------------------------------------------------------------------------


def hold(pieces: Sequence[str], formats: Sequence[CallFormat] = ALL) -> tuple[str, str]:
    holdback = Holdback(formats)
    shown = "".join(holdback.feed(piece) for piece in pieces)
    return shown, holdback.release()


CALL = '{"name": "bash", "arguments": {"command": "ls"}}'

XML = "<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>"
BLOCK = "<tool_call>" + CALL + "</tool_call>"

HOLD_CASES = [
    # (text, shown while streaming, held at the end)
    ("plain text.", "plain text.", ""),
    ("a < b and c > d", "a < b and c > d", ""),
    # a call at the end of the text is held
    ("Sure.\n" + BLOCK, "Sure.\n", BLOCK),
    ("Sure.\n" + BLOCK + "\n", "Sure.\n", BLOCK + "\n"),
    (BLOCK + "\n" + BLOCK, "", BLOCK + "\n" + BLOCK),
    ("<function=bash>\n<parameter=command>\nls", "", "<function=bash>\n<parameter=command>\nls"),
    ("<tool_call>\n" + XML + "\n</tool_call>", "", "<tool_call>\n" + XML + "\n</tool_call>"),
    (XML + "\n</tool_call>\n", "", XML + "\n</tool_call>\n"),
    (
        '<tool_call>\n\nget_weather({"city": "Oslo"})',
        "",
        '<tool_call>\n\nget_weather({"city": "Oslo"})',
    ),
    ("<tool_call>ping()</tool_call>", "", "<tool_call>ping()</tool_call>"),
    (CALL, "", CALL),
    ("  \n" + CALL, "", "  \n" + CALL),
    ("[" + CALL + "]", "", "[" + CALL + "]"),
    # short text that starts like JSON is only decided at the end of the response
    ("{not json at all", "", "{not json at all"),
    # prose after a finished call: it was not the end of the response
    ("Sure.\n" + BLOCK + " tail", "Sure.\n" + BLOCK + " tail", ""),
    (XML + "\nwould list the files.", XML + "\nwould list the files.", ""),
    (BLOCK + "\nand then\n" + BLOCK, BLOCK + "\nand then\n", BLOCK),
    # a tag that nothing callable follows
    (
        "The model writes a <tool_call> block for a tool.",
        "The model writes a <tool_call> block for a tool.",
        "",
    ),
    (
        "Write <tool_call>your call</tool_call> to call.",
        "Write <tool_call>your call</tool_call> to call.",
        "",
    ),
    ("use <function=name> syntax here", "use <function=name> syntax here", ""),
    (
        "use <function>, <tool_calls> or <tool-call>",
        "use <function>, <tool_calls> or <tool-call>",
        "",
    ),
    # examples in code are never held
    (
        "Models emit `" + BLOCK + "` in Hermes format.",
        "Models emit `" + BLOCK + "` in Hermes format.",
        "",
    ),
    ("```\n" + BLOCK + "\n```\nexample", "```\n" + BLOCK + "\n```\nexample", ""),
    ("```xml\n" + XML + "\n```", "```xml\n" + XML + "\n```", ""),
    # fences are text: JSON in a fence is how a model shows an example
    ("```json\n" + CALL + "\n```", "```json\n" + CALL + "\n```", ""),
    ("Run:\n```json\n" + CALL + "\n```\n", "Run:\n```json\n" + CALL + "\n```\n", ""),
    ("```python\nprint(1)\n```", "```python\nprint(1)\n```", ""),
    ("Mid-text {braces} are text", "Mid-text {braces} are text", ""),
    ("`inline` and ``double``", "`inline` and ``double``", ""),
    ("", "", ""),
]


@pytest.mark.parametrize(("text", "shown", "held"), HOLD_CASES)
def test_holdback_for_every_chunking(text: str, shown: str, held: str) -> None:
    for pieces in chunkings(text):
        got_shown, got_held = hold(pieces)
        # nothing is lost or reordered, however the text is cut
        assert got_shown + got_held == text, pieces
        # what may be a call is never shown; plain text is shown, except an
        # undecided tail (whitespace, or the start of an opener) at the very end
        assert got_held.startswith(held), pieces
        assert got_shown.startswith(shown[: len(got_shown)]), pieces
        if held:
            assert got_shown == shown, pieces
        else:
            # only an undecided tail may be left: whitespace or an unfinished tag
            assert len(got_held) <= len("</tool_call>") + 1, pieces


def test_holdback_keeps_an_unfinished_opener_until_it_is_decided() -> None:
    holdback = Holdback(ALL)
    assert holdback.feed("Wait <tool_c") == "Wait "
    assert holdback.held == "<tool_c"
    assert holdback.feed("ase> closed") == "<tool_case> closed"
    assert holdback.feed(" then <tool_") == " then "
    assert holdback.feed("call>") == ""
    assert holdback.feed('{"name"') == ""
    assert holdback.release() == '<tool_call>{"name"'
    assert holdback.held == ""


def test_long_json_without_a_tool_key_is_released_while_streaming() -> None:
    data = '{"rows": [' + ", ".join(str(n) for n in range(400)) + "]}"
    holdback = Holdback(ALL)
    shown = "".join(holdback.feed(char) for char in data)
    assert shown == data
    named = '{"name": "bash", "arguments": {"command": "' + "x" * 2000 + '"}}'
    assert hold(list(named)) == ("", named)


def test_holdback_is_bounded() -> None:
    holdback = Holdback(ALL, max_chars=50)
    assert holdback.feed("<tool_call>" + "x" * 39) == ""
    assert holdback.feed("y") == "<tool_call>" + "x" * 39 + "y"
    assert holdback.held == ""
    # after a release the stream is watched again
    assert holdback.feed("more <function=a>") == "more "
    assert holdback.held == "<function=a>"
    assert MAX_HELD_CHARS >= 16_384


def test_formats_decide_what_is_held() -> None:
    assert hold([CALL], TAGGED) == (CALL, "")
    assert hold(["<tool_call>x"], TAGGED) == ("", "<tool_call>x")
    assert hold(["<tool_call>x"], [CallFormat.JSON]) == ("<tool_call>x", "")
    assert hold(["<tool_call>x", CALL], ()) == ("<tool_call>x" + CALL, "")


def test_a_mention_of_the_tag_does_not_freeze_the_stream() -> None:
    # measured in review: 9 of 541 characters were shown before the end
    prose = "I think <tool_call> is the tag that models use. " + "More explanation follows. " * 20
    holdback = Holdback(ALL)
    shown = "".join(holdback.feed(char) for char in prose)
    assert len(shown) >= len(prose) - 1
    assert shown + holdback.release() == prose
