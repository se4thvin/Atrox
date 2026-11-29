"""Pinned tool results: their own tier-0 cap, and no tier-1 masking."""

from context_fixtures import assistant, count, lines, result, tool_call, user

from atrox.context import (
    PINNED_METADATA_KEY,
    MaskPolicy,
    MemoryOutputSink,
    OutputFacts,
    OutputPipeline,
    ToolOutputLedger,
    estimate_output_tokens,
    is_stub,
    mask_tool_results,
    output_facts,
)
from atrox.core import ContextConfig, Message, ToolMessage

VERBS = ("check", "build", "tag", "sign", "publish", "announce")
GUIDE: str = "\n".join(
    f"Step {n}: " + " ".join(VERBS[(n * k) % 6] for k in range(1, n % 7 + 12)) for n in range(150)
)


def test_the_key_and_the_default_cap() -> None:
    assert PINNED_METADATA_KEY == "pinned"
    assert ContextConfig().pinned_output_cap_tokens == 8_000
    assert ContextConfig().pinned_output_cap_tokens > ContextConfig().tool_output_cap_tokens


def test_a_pinned_output_has_its_own_cap() -> None:
    assert 2_000 < estimate_output_tokens(GUIDE) < 8_000
    pipeline = OutputPipeline(ContextConfig(), MemoryOutputSink())

    ordinary = pipeline.process("out_1", GUIDE)
    pinned = pipeline.process("out_2", GUIDE, pinned=True)

    assert ordinary.truncated
    assert ordinary.kept_tokens <= 2_000
    assert not pinned.truncated
    assert pinned.text == GUIDE
    assert pinned.spill_path is not None  # still saved, like every output
    assert pipeline.process("out_3", GUIDE, pinned=True).text == pinned.text


def test_the_pinned_cap_is_a_cap_and_is_configurable() -> None:
    config = ContextConfig(tool_output_cap_tokens=300, pinned_output_cap_tokens=1_000)
    pipeline = OutputPipeline(config, MemoryOutputSink())

    pinned = pipeline.process("out_1", GUIDE, pinned=True)

    assert pinned.truncated
    assert 300 < pinned.kept_tokens <= 1_000
    assert pinned.text.startswith("Step 0:")
    assert "Step 149:" in pinned.text  # head and tail are kept, as for any output
    assert "[output truncated:" in pinned.text

    # A pinned cap below the ordinary one never makes a pinned result smaller.
    low = OutputPipeline(
        ContextConfig(tool_output_cap_tokens=600, pinned_output_cap_tokens=100), MemoryOutputSink()
    )
    assert (
        low.process("out_1", GUIDE, pinned=True).kept_tokens
        == low.process("out_2", GUIDE).kept_tokens
    )


def history_with_guide() -> tuple[tuple[Message, ...], ToolOutputLedger]:
    ledger = ToolOutputLedger()
    messages: list[Message] = [user("Follow the release procedure.")]
    messages += [
        assistant("Loading the skill.", tool_call("guide", "skill", skill="release")),
        result("guide", GUIDE),
    ]
    ledger.record("guide", GUIDE, exit_code=None, spill_path="/w/out/guide.log", pinned=True)
    for step in range(1, 11):
        text = lines(40, f"step {step}")
        messages += [
            assistant(f"Step {step}.", tool_call(f"c{step}", "bash", command=f"run {step}")),
            result(f"c{step}", text),
        ]
        ledger.record(f"c{step}", text, exit_code=0, spill_path=f"/w/out/c{step}.log")
    return tuple(messages), ledger


def test_a_pinned_result_is_never_masked() -> None:
    history, ledger = history_with_guide()

    outcome = mask_tool_results(
        history, count=count, policy=MaskPolicy(keep_recent=2, keep_recent_errors=0), ledger=ledger
    )

    tool_messages = [m for m in outcome.messages if isinstance(m, ToolMessage)]
    assert tool_messages[0].text == GUIDE  # the oldest result, and the largest
    assert [is_stub(m.text) for m in tool_messages[1:]] == [True] * 8 + [False] * 2
    assert outcome.masked_results == 8
    assert outcome.messages[2] is history[2]

    facts = output_facts(
        tool_messages[0], tool_call("guide", "skill", skill="release"), ledger=ledger
    )
    assert facts == OutputFacts(lines=150, spill_path="/w/out/guide.log", pinned=True)


def test_without_the_ledger_entry_the_result_is_an_ordinary_one() -> None:
    # A resumed session has no ledger: the result is masked like any other, and
    # the stub says how to get the text back.
    history, _ = history_with_guide()

    outcome = mask_tool_results(history, count=count, policy=MaskPolicy(keep_recent=2))

    first = next(m for m in outcome.messages if isinstance(m, ToolMessage))
    assert is_stub(first.text)

    # The entry counts for exactly the text it was recorded for.
    ledger = ToolOutputLedger()
    ledger.record("guide", "other text", exit_code=None, spill_path=None, pinned=True)
    assert ledger.lookup("guide", GUIDE) is None
    looked_up = ledger.lookup("guide", "other text")
    assert looked_up is not None
    assert looked_up.pinned
    ledger.record("plain", "x", exit_code=0, spill_path=None)
    plain = ledger.lookup("plain", "x")
    assert plain is not None
    assert not plain.pinned
