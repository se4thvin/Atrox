"""Defensive tool-call parsing and repair (``docs/ARCHITECTURE.md`` section 6, rule 6).

A model can get a tool call wrong in two places:

* **The call arrives natively** (``tool_calls`` in the response) but its name or
  arguments are off: broken JSON, a string where an integer belongs, a missing
  required parameter. :func:`parse_native_call` handles this.
* **The call leaks into the text** (``content`` or ``reasoning_content``) because
  the server's template parser did not recognise it. :func:`extract_leaked_calls`
  finds such calls in three families of formats:

  - *Qwen XML*: ``<tool_call><function=name><parameter=key>value</parameter>
    </function></tool_call>``, also without the outer tag or with closing tags
    missing;
  - *Hermes*: ``<tool_call>{"name": ..., "arguments": {...}}</tool_call>``, also
    unclosed, and the ``name({...})`` variant seen inside the tag;
  - *JSON*: the whole text being
    ``{"name": ..., "arguments": {...}}`` for a tool that exists.

  Text *about* tool calls must never run: only calls at the very end of the text
  count, and never one inside a Markdown fence or inline code (see
  :func:`extract_leaked_calls`).

Every result is a :class:`ParsedToolCall` that says whether the call is usable as
is (``OK``), usable after the listed repairs (``REPAIRED``) or not usable
(``INVALID``). An invalid call carries ``error``: a message for the model with the
tool's schema and an example, which the engine returns as the tool result. Nothing
here raises for bad model output.

Pure functions, no state.
"""

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Final

from atrox.core.messages import ToolSpec
from atrox.core.serialization import canonical_json
from atrox.providers.jsonrepair import repair_json
from atrox.providers.schema import example_arguments, validate_arguments

__all__ = [
    "UNPARSED_TOOL_NAME",
    "CallFormat",
    "CallSource",
    "CallStatus",
    "LeakedCalls",
    "ParsedToolCall",
    "build_feedback",
    "extract_leaked_calls",
    "inside_code",
    "parse_native_call",
]

UNPARSED_TOOL_NAME: Final[str] = "invalid_tool_call"
"""Name given to a leaked call whose tool name could not be read at all."""


class CallSource(StrEnum):
    """Where in the response a tool call was found."""

    NATIVE = "native"
    CONTENT = "content"
    REASONING = "reasoning"


class CallFormat(StrEnum):
    """The syntax a tool call was written in."""

    NATIVE = "native"
    QWEN_XML = "qwen_xml"
    HERMES = "hermes"
    JSON = "json"


class CallStatus(StrEnum):
    """Whether a parsed tool call can be run."""

    OK = "ok"
    REPAIRED = "repaired"
    INVALID = "invalid"


@dataclass(frozen=True, slots=True)
class ParsedToolCall:
    """One tool call after parsing, repair and validation.

    Attributes:
        name: Tool name (corrected to the registered name when that was a repair).
        arguments: The arguments text to keep in history: what the model wrote for
            a native call, canonical JSON for a call recovered from text.
        parsed: The arguments to run the tool with, or ``None`` when ``status`` is
            ``INVALID``.
        status: Usable, usable after repair, or unusable.
        source: Where the call was found.
        format: The syntax it was written in.
        repairs: What was fixed. Empty unless ``status`` is ``REPAIRED`` (an
            invalid call may also list repairs made before validation failed).
        error: Feedback for the model when ``status`` is ``INVALID``.
    """

    name: str
    arguments: str
    parsed: dict[str, Any] | None
    status: CallStatus
    source: CallSource
    format: CallFormat
    repairs: tuple[str, ...] = ()
    error: str | None = None


@dataclass(frozen=True, slots=True)
class LeakedCalls:
    """Tool calls recovered from text.

    Attributes:
        calls: The calls, in the order they appear.
        cleaned_text: The text with the calls removed. Equal to the input when
            ``calls`` is empty.
    """

    calls: tuple[ParsedToolCall, ...]
    cleaned_text: str


# --- shared: name resolution, validation, feedback ------------------------------------

_NAME_PREFIXES: Final[tuple[str, ...]] = ("functions.", "function.", "tools.", "tool.")


def _resolve_tool(name: str, tools: Sequence[ToolSpec]) -> tuple[ToolSpec | None, str | None]:
    """Find the tool called ``name``; returns the spec and a repair note, if any."""
    for spec in tools:
        if spec.name == name:
            return spec, None
    folded = name.strip().lower()
    for prefix in _NAME_PREFIXES:
        folded = folded.removeprefix(prefix)
    matches = [spec for spec in tools if spec.name.lower() == folded]
    if len(matches) == 1:
        return matches[0], f"corrected tool name {name!r} to {matches[0].name!r}"
    return None, None


def build_feedback(
    problems: Sequence[str], spec: ToolSpec | None, tools: Sequence[ToolSpec]
) -> str:
    """Write the message that tells the model how to fix a failed tool call.

    Args:
        problems: What is wrong, one short phrase each.
        spec: The tool the model meant, if it could be identified.
        tools: All available tools (listed when ``spec`` is ``None``).

    Returns:
        Text for the tool result: the problems, then the schema and an example of a
        correct call (or the list of tool names).
    """
    lines = ["Invalid tool call: " + "; ".join(problems) + "."]
    if spec is not None:
        example = {"name": spec.name, "arguments": example_arguments(spec.parameters)}
        lines.append(
            f"Tool `{spec.name}` takes arguments matching this JSON Schema: "
            + canonical_json(spec.parameters)
        )
        lines.append("Example of a correct call: " + canonical_json(example))
    elif tools:
        lines.append("Available tools: " + ", ".join(tool.name for tool in tools) + ".")
    else:
        lines.append("No tools are available in this conversation.")
    lines.append("Call the tool again with corrected arguments.")
    return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class _Candidate:
    """A call as read from the wire, before name resolution and validation."""

    name: str
    raw: str
    value: Any  # parsed arguments; anything but a dict is a problem
    repairs: tuple[str, ...]
    problem: str | None  # set when the arguments could not be read at all


def _finish(
    candidate: _Candidate,
    tools: Sequence[ToolSpec],
    source: CallSource,
    call_format: CallFormat,
) -> ParsedToolCall:
    """Resolve the tool, validate the arguments and build the result."""
    native = call_format is CallFormat.NATIVE
    repairs = list(candidate.repairs)

    def invalid(problems: Sequence[str], spec: ToolSpec | None, name: str) -> ParsedToolCall:
        return ParsedToolCall(
            name=name,
            arguments=candidate.raw,
            parsed=None,
            status=CallStatus.INVALID,
            source=source,
            format=call_format,
            repairs=tuple(repairs),
            error=build_feedback(problems, spec, tools),
        )

    if not candidate.name.strip():
        return invalid(["the call has no tool name"], None, UNPARSED_TOOL_NAME)
    spec, name_repair = _resolve_tool(candidate.name, tools)
    if spec is None:
        unread = candidate.name == UNPARSED_TOOL_NAME and candidate.problem is not None
        problem = candidate.problem if unread else None
        return invalid([problem or f"unknown tool `{candidate.name}`"], None, candidate.name)
    if name_repair is not None:
        repairs.append(name_repair)
    if candidate.problem is not None:
        return invalid([candidate.problem], spec, spec.name)
    if not isinstance(candidate.value, dict):
        return invalid(["the arguments must be a JSON object"], spec, spec.name)
    validation = validate_arguments(candidate.value, spec.parameters)
    repairs.extend(validation.repairs)
    if not validation.ok:
        return invalid(validation.errors, spec, spec.name)
    return ParsedToolCall(
        name=spec.name,
        arguments=candidate.raw if native else canonical_json(validation.value),
        parsed=validation.value,
        status=CallStatus.REPAIRED if repairs else CallStatus.OK,
        source=source,
        format=call_format,
        repairs=tuple(repairs),
    )


# --- native calls ---------------------------------------------------------------------


def parse_native_call(
    name: str,
    arguments: str,
    tools: Sequence[ToolSpec],
    *,
    truncated: bool = False,
) -> ParsedToolCall:
    """Parse, repair and validate a call that arrived in native ``tool_calls``.

    Args:
        name: The function name the model gave.
        arguments: The arguments string, as streamed.
        tools: The tools offered in the request.
        truncated: Whether the response stopped at the output limit. Arguments
            that are incomplete are then rejected instead of being closed, because
            the missing part is unknown.

    Returns:
        The parsed call; ``arguments`` is always the original string.
    """
    return _finish(
        _read_arguments(name, arguments, truncated=truncated),
        tools,
        CallSource.NATIVE,
        CallFormat.NATIVE,
    )


def _read_arguments(name: str, arguments: str, *, truncated: bool) -> _Candidate:
    if not arguments.strip():
        return _Candidate(name, arguments, {}, ("read empty arguments as {}",), None)
    parsed = repair_json(arguments, allow_truncated=not truncated)
    if parsed is None:
        problem = (
            "the arguments were cut off by the output limit; make the call shorter"
            if truncated
            else "the arguments are not valid JSON"
        )
        return _Candidate(name, arguments, None, (), problem)
    if parsed.trailing[:1] in ("{", "["):
        # Two JSON values glued together: two calls merged into one by the server.
        problem = "the arguments hold more than one JSON value; send one object per call"
        return _Candidate(name, arguments, None, (), problem)
    value, repairs = parsed.value, list(parsed.repairs)
    if isinstance(value, str):
        inner = repair_json(value)
        if inner is not None and isinstance(inner.value, dict):
            value = inner.value
            repairs.extend(("decoded arguments that were JSON-encoded twice", *inner.repairs))
    return _Candidate(name, arguments, value, tuple(repairs), None)


# --- leaked calls ---------------------------------------------------------------------

_SEGMENT: Final[re.Pattern[str]] = re.compile(
    r"<tool_call>(?P<block>.*?)(?:</tool_call>|(?=<tool_call>)|\Z)"
    r"|(?P<bare><function=[^>\n<]+>.*?)"
    r"(?:</function>\s*(?:</tool_call>)?|(?=<function=)|(?=<tool_call>)|\Z)",
    re.DOTALL,
)
_FUNCTION: Final[re.Pattern[str]] = re.compile(
    r"<function=(?P<name>[^>\n<]+)>(?P<body>.*?)(?:</function>|(?=<function=)|\Z)", re.DOTALL
)
_PARAMETER: Final[re.Pattern[str]] = re.compile(
    r"<parameter=(?P<name>[^>\n<]+)>(?P<value>.*?)(?:</parameter>|(?=<parameter=)|\Z)", re.DOTALL
)
_CALL_SYNTAX: Final[re.Pattern[str]] = re.compile(
    r"\A\s*(?P<name>[A-Za-z_][\w.\-]*)\s*\((?P<args>.*?)\)?\s*\Z", re.DOTALL
)
_STRAY_TAGS: Final[re.Pattern[str]] = re.compile(r"</?tool_call>|</function>")
_BLANK_RUN: Final[re.Pattern[str]] = re.compile(r"\n{3,}")
_ARGUMENT_KEYS: Final[tuple[str, ...]] = ("arguments", "parameters", "args", "input", "tool_input")
_TAGGED: Final[frozenset[CallFormat]] = frozenset({CallFormat.QWEN_XML, CallFormat.HERMES})


def extract_leaked_calls(
    text: str,
    tools: Sequence[ToolSpec],
    *,
    formats: Sequence[CallFormat] = (CallFormat.QWEN_XML, CallFormat.HERMES, CallFormat.JSON),
    source: CallSource = CallSource.CONTENT,
) -> LeakedCalls:
    """Find tool calls written into ``text`` instead of being sent natively.

    A model also *writes about* tool calls: it shows an example, explains a format,
    says what it would run. Running such text would be a serious error, so a call
    is only accepted where a real leaked call sits, at the very end of the text:

    * tagged calls (Qwen XML, Hermes) count only as the tail of the text: after the
      last call there is nothing but whitespace, and calls before it count only
      when nothing but whitespace separates them from the next one;
    * a tagged call inside a Markdown fence or an inline code span never counts;
    * the JSON format counts only when the *whole* text is the call (never inside
      a fence, never with prose around it) and names a tool that exists.

    Tagged formats are tried first; JSON only when they found nothing.

    Args:
        text: The response text (content or reasoning).
        tools: The tools offered in the request.
        formats: The formats to look for (from the model profile).
        source: Recorded on the calls: which channel ``text`` came from.

    Returns:
        The calls and the text before them. With no calls, the text unchanged.
    """
    if _TAGGED.intersection(formats) and ("<tool_call>" in text or "<function=" in text):
        tagged = _extract_tagged(text, tools, formats, source)
        if tagged is not None:
            return tagged
    if CallFormat.JSON in formats:
        found = _known_json_calls(text.strip(), tools, source)
        if found:
            return LeakedCalls(tuple(found), "")
    return LeakedCalls((), text)


def inside_code(text: str, position: int) -> bool:
    """Whether ``position`` in ``text`` lies in a Markdown fence or inline code span.

    Counts the fence markers before the position, and the backticks before it on
    its own line. Good enough to tell an example from a call; not a Markdown parser.
    """
    before = text[:position]
    if before.count("```") % 2:
        return True
    line = before[before.rfind("\n") + 1 :].replace("```", "")
    return bool(line.count("`") % 2)


def _tidy(text: str) -> str:
    return _BLANK_RUN.sub("\n\n", text).strip()


def _extract_tagged(
    text: str,
    tools: Sequence[ToolSpec],
    formats: Sequence[CallFormat],
    source: CallSource,
) -> LeakedCalls | None:
    """Return the tagged calls at the tail of ``text``, or ``None`` if there are none."""
    tail: list[ParsedToolCall] = []
    start = len(text)
    for match in reversed(list(_SEGMENT.finditer(text))):
        if _STRAY_TAGS.sub("", text[match.end() : start]).strip():
            break  # something other than whitespace follows: not the tail
        found = (
            []
            if inside_code(text, match.start())
            else _segment_calls(match, tools, formats, source)
        )
        if not found:
            break
        tail[:0] = found
        start = match.start()
    if not tail:
        return None
    return LeakedCalls(tuple(tail), _tidy(text[:start]))


def _segment_calls(
    match: re.Match[str],
    tools: Sequence[ToolSpec],
    formats: Sequence[CallFormat],
    source: CallSource,
) -> list[ParsedToolCall]:
    block = match.group("block")
    body = block if block is not None else match.group("bare")
    if "<function=" in body:
        if CallFormat.QWEN_XML not in formats:
            return []
        return [
            _finish(_qwen_candidate(function, tools), tools, source, CallFormat.QWEN_XML)
            for function in _FUNCTION.finditer(body)
        ]
    if CallFormat.HERMES not in formats or not body.strip():
        return []
    closed = match.group().endswith("</tool_call>")
    return [
        _finish(candidate, tools, source, CallFormat.HERMES)
        for candidate in _hermes_candidates(body, closed=closed)
    ]


def _qwen_candidate(function: re.Match[str], tools: Sequence[ToolSpec]) -> _Candidate:
    name = function.group("name").strip().strip("\"'")
    body = function.group("body")
    spec, _ = _resolve_tool(name, tools)
    properties = spec.parameters.get("properties") if spec is not None else None
    arguments: dict[str, Any] = {}
    for parameter in _PARAMETER.finditer(body):
        key = parameter.group("name").strip().strip("\"'")
        schema = properties.get(key) if isinstance(properties, Mapping) else None
        arguments[key] = _qwen_value(parameter.group("value"), schema)
    repairs: tuple[str, ...] = ()
    if not arguments and body.strip():
        inline = repair_json(body)
        if inline is None or not isinstance(inline.value, dict):
            return _Candidate(name, body.strip(), None, (), "the parameters could not be read")
        arguments = inline.value
        repairs = ("read JSON arguments inside <function=...>", *inline.repairs)
    return _Candidate(name, body.strip(), arguments, repairs, None)


def _qwen_value(raw: str, schema: object) -> Any:
    """Convert one ``<parameter=...>`` body, which is always text, to a JSON value.

    A parameter whose schema allows a string keeps its text (minus the one newline
    the format puts on each side). Other parameters are read as JSON when
    possible; what cannot be read is left for the validator to coerce or report.
    """
    text = raw.removeprefix("\r\n").removeprefix("\n")
    text = text.removesuffix("\n").removesuffix("\r")
    declared = schema.get("type") if isinstance(schema, Mapping) else None
    types = [declared] if isinstance(declared, str) else declared
    if isinstance(types, list) and "string" in types:
        return text
    try:
        return json.loads(text.strip())
    except ValueError:
        return text


def _hermes_candidates(body: str, *, closed: bool) -> list[_Candidate]:
    """Read the inside of a ``<tool_call>`` block that is not Qwen XML.

    A block that cannot be read becomes one unusable candidate, so the model is
    told, unless it is neither closed nor JSON-like: an opening tag followed by
    ordinary prose is the model talking *about* the tag.
    """
    stripped = body.strip()
    parsed = repair_json(stripped) if stripped[:1] in ("{", "[", "`") else None
    if parsed is not None:
        items = parsed.value if isinstance(parsed.value, list) else [parsed.value]
        candidates = [_json_candidate(item, stripped, parsed.repairs) for item in items]
        if candidates and all(candidate is not None for candidate in candidates):
            return [candidate for candidate in candidates if candidate is not None]
    call = _CALL_SYNTAX.match(stripped)
    if call is not None:
        note = "read function-call syntax inside <tool_call>"
        inner = call.group("args").strip()
        arguments = repair_json(inner) if inner else None
        if not inner:
            return [_Candidate(call.group("name"), stripped, {}, (note,), None)]
        if arguments is not None:
            repairs = (note, *arguments.repairs)
            return [_Candidate(call.group("name"), stripped, arguments.value, repairs, None)]
    if not closed and stripped[:1] not in ("{", "["):
        return []
    problem = "the <tool_call> block is not a JSON object with `name` and `arguments`"
    return [_Candidate(UNPARSED_TOOL_NAME, stripped, None, (), problem)]


def _json_candidate(item: Any, raw: str, repairs: tuple[str, ...]) -> _Candidate | None:
    """Read ``{"name": ..., "arguments": ...}`` and its common variants."""
    if not isinstance(item, dict):
        return None
    holder = item
    function = item.get("function")
    if isinstance(function, dict):
        holder = function
    name = holder.get("name")
    if not isinstance(name, str):
        name = next((item[k] for k in ("function", "tool") if isinstance(item.get(k), str)), None)
    if not isinstance(name, str):
        return None
    arguments: Any = {}
    for key in _ARGUMENT_KEYS:
        if key in holder:
            arguments = holder[key]
            break
        if key in item:
            arguments = item[key]
            break
    notes = list(repairs)
    if isinstance(arguments, str):
        inner = repair_json(arguments)
        if inner is not None and isinstance(inner.value, dict):
            arguments = inner.value
            notes.extend(("decoded arguments that were JSON-encoded twice", *inner.repairs))
    if arguments is None:
        arguments = {}
    return _Candidate(name, raw, arguments, tuple(notes), None)


def _known_json_calls(
    text: str, tools: Sequence[ToolSpec], source: CallSource
) -> list[ParsedToolCall]:
    """Return the calls in ``text`` if all of it is calls to tools that exist.

    A fenced block is not accepted: JSON in a fence is how a model shows an example.
    """
    if text[:1] not in ("{", "["):
        return []
    parsed = repair_json(text)
    if parsed is None or "ignored text after the JSON value" in parsed.repairs:
        return []
    items = parsed.value if isinstance(parsed.value, list) else [parsed.value]
    candidates = [_json_candidate(item, text, parsed.repairs) for item in items]
    if not candidates:
        return []
    found: list[ParsedToolCall] = []
    for candidate in candidates:
        if candidate is None or _resolve_tool(candidate.name, tools)[0] is None:
            return []
        found.append(_finish(candidate, tools, source, CallFormat.JSON))
    return found
