"""Keeps ``docs/PROTOCOL.md`` in step with the event types."""

import re
from pathlib import Path
from typing import Final

import pytest

from atrox.events import (
    ENVELOPE_FIELDS,
    EVENT_TYPES,
    PROTOCOL_VERSION,
    UnknownEvent,
    decode,
    encode,
)
from atrox.events.testing import sample_envelopes
from atrox.tracing import SessionMetrics, TurnMetrics

DOC: Final[Path] = Path(__file__).resolve().parents[2] / "docs" / "PROTOCOL.md"
TEXT: Final[str] = DOC.read_text(encoding="utf-8")
SECTION: Final[re.Pattern[str]] = re.compile(r"^### `([a-z_.]+)`\n(.*?)(?=^##+ )", re.M | re.S)
SECTIONS: Final[dict[str, str]] = {m.group(1): m.group(2) for m in SECTION.finditer(TEXT)}


def test_every_event_type_has_a_section_and_nothing_else_does() -> None:
    assert sorted(SECTIONS) == sorted(EVENT_TYPES)
    for tag in EVENT_TYPES:
        assert f"[`{tag}`](#{tag.replace('.', '')})" in TEXT, f"{tag} missing from the index"


def test_document_states_the_current_version() -> None:
    assert f"Current protocol version: **{PROTOCOL_VERSION}**" in TEXT
    assert f"| {PROTOCOL_VERSION} | " in TEXT.split("## Changes")[1]
    for field in (*ENVELOPE_FIELDS, "type"):
        assert f"| `{field}` |" in TEXT.split("### Envelope")[1].split("###")[0]


@pytest.mark.parametrize("tag", sorted(EVENT_TYPES))
def test_section_lists_every_field(tag: str) -> None:
    documented = set(re.findall(r"^\| `(\w+)` \|", SECTIONS[tag], re.M))
    assert documented == set(EVENT_TYPES[tag].model_fields) - {"type"}


@pytest.mark.parametrize("tag", sorted(EVENT_TYPES))
def test_example_line_is_valid_and_canonical(tag: str) -> None:
    examples = re.findall(r"```json\n(.*?)\n```", SECTIONS[tag], re.S)
    assert len(examples) == 1
    (example,) = examples
    envelope = decode(example)
    assert envelope.type == tag
    assert not isinstance(envelope.event, UnknownEvent)
    assert encode(envelope) == example
    (sample,) = (env for env in sample_envelopes() if env.type == tag)
    assert example == encode(sample)


def test_metrics_fields_are_documented() -> None:
    section = TEXT.split("### Metrics records")[1].split("## Changes")[0]
    documented = set(re.findall(r"^\| `(\w+)` \|", section, re.M))
    assert documented == set(TurnMetrics.model_fields) | set(SessionMetrics.model_fields)
