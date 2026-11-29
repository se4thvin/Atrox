"""Tool-call parsing and repair, driven by a corpus of realistic model outputs.

Entries marked ``observed`` were produced by a local Qwen3.x model behind LM Studio
(llama.cpp backend) while this module was written; the others are the well-known
failure shapes of the Qwen and Hermes tool-call templates.
"""

from typing import Any

import pytest
from provider_fixtures import TOOLS

from atrox.core import ToolSpec
from atrox.providers.toolcalls import (
    UNPARSED_TOOL_NAME,
    CallFormat,
    CallSource,
    CallStatus,
    build_feedback,
    extract_leaked_calls,
    inside_code,
    parse_native_call,
)


@pytest.fixture
def tools() -> tuple[ToolSpec, ...]:
    return TOOLS


# --- native calls ---------------------------------------------------------------------

NATIVE_OK: list[tuple[str, str, str, dict[str, Any]]] = [
    # observed: arguments streamed by LM Studio for a two-parameter call
    (
        "observed-weather",
        "get_weather",
        '{"city":"Paris","unit":"c"}',
        {"city": "Paris", "unit": "c"},
    ),
    # observed: a tool without parameters gets "{}"
    ("observed-no-args", "ping", "{}", {}),
    (
        "multiline-command",
        "bash",
        '{"command":"cat << \'EOF\' > hello.py\\nprint(1)\\nEOF","timeout":5}',
        {"command": "cat << 'EOF' > hello.py\nprint(1)\nEOF", "timeout": 5},
    ),
]


@pytest.mark.parametrize(
    ("name", "arguments", "expected"), [c[1:] for c in NATIVE_OK], ids=[c[0] for c in NATIVE_OK]
)
def test_native_call_ok(
    tools: tuple[ToolSpec, ...], name: str, arguments: str, expected: dict[str, Any]
) -> None:
    call = parse_native_call(name, arguments, tools)
    assert call.status is CallStatus.OK
    assert call.parsed == expected
    assert call.arguments == arguments
    assert call.repairs == ()
    assert call.error is None
    assert call.source is CallSource.NATIVE
    assert call.format is CallFormat.NATIVE


NATIVE_REPAIRED: list[tuple[str, str, str, dict[str, Any], str]] = [
    ("trailing-comma", "bash", '{"command": "ls",}', {"command": "ls"}, "trailing comma"),
    ("single-quotes", "bash", "{'command': 'ls -la'}", {"command": "ls -la"}, "single quotes"),
    (
        "raw-newline-in-string",
        "bash",
        '{"command": "echo a\necho b"}',
        {"command": "echo a\necho b"},
        "control character",
    ),
    (
        "missing-brace",
        "bash",
        '{"command": "ls", "timeout": 5',
        {"command": "ls", "timeout": 5},
        "unterminated",
    ),
    ("extra-brace", "bash", '{"command": "ls"}}', {"command": "ls"}, "after the JSON value"),
    (
        "string-for-integer",
        "bash",
        '{"command": "ls", "timeout": "30"}',
        {"command": "ls", "timeout": 30},
        "to integer",
    ),
    (
        "null-optional",
        "bash",
        '{"command": "ls", "timeout": null}',
        {"command": "ls"},
        "dropped null",
    ),
    ("empty-arguments", "ping", "", {}, "empty arguments"),
    (
        "double-encoded",
        "get_weather",
        '"{\\"city\\": \\"Oslo\\"}"',
        {"city": "Oslo"},
        "JSON-encoded twice",
    ),
    (
        "python-literals",
        "read_file",
        '{"path": "a.py", "numbered": True}',
        {"path": "a.py", "numbered": True},
        "Python",
    ),
    ("fenced", "get_weather", '```json\n{"city": "Rome"}\n```', {"city": "Rome"}, "code fence"),
    ("wrong-case-name", "Bash", '{"command": "ls"}', {"command": "ls"}, "corrected tool name"),
    (
        "namespaced-name",
        "functions.bash",
        '{"command": "ls"}',
        {"command": "ls"},
        "corrected tool name",
    ),
    (
        "enum-case",
        "get_weather",
        '{"city": "Rome", "unit": "C"}',
        {"city": "Rome", "unit": "c"},
        "listed value",
    ),
    (
        "array-as-string",
        "todo",
        '{"items": "[{\\"title\\": \\"a\\"}]"}',
        {"items": [{"title": "a"}]},
        "from a JSON string",
    ),
    (
        "unescaped-inner-quotes",
        "bash",
        '{"command": "grep "TODO" src"}',
        {"command": 'grep "TODO" src'},
        "unescaped quote",
    ),
]


@pytest.mark.parametrize(
    ("name", "arguments", "expected", "repair"),
    [c[1:] for c in NATIVE_REPAIRED],
    ids=[c[0] for c in NATIVE_REPAIRED],
)
def test_native_call_repaired(
    tools: tuple[ToolSpec, ...], name: str, arguments: str, expected: dict[str, Any], repair: str
) -> None:
    call = parse_native_call(name, arguments, tools)
    assert call.status is CallStatus.REPAIRED, call.error
    assert call.parsed == expected
    assert call.arguments == arguments  # history keeps what the model wrote
    assert any(repair in note for note in call.repairs), call.repairs
    assert call.error is None
    assert call.name in {tool.name for tool in tools}


NATIVE_INVALID: list[tuple[str, str, str, str]] = [
    ("not-json", "bash", "ls -la", "not valid JSON"),
    ("cut-inside-string", "bash", '{"command": "rm -rf /tmp/bui', "not valid JSON"),
    ("array-arguments", "bash", '["ls"]', "must be a JSON object"),
    ("missing-required", "bash", '{"timeout": 5}', "missing required parameter `command`"),
    ("wrong-type", "bash", '{"command": "ls", "timeout": "soon"}', "`timeout` must be an integer"),
    ("unknown-parameter", "bash", '{"command": "ls", "cwd": "/"}', "unknown parameter `cwd`"),
    ("bad-enum", "get_weather", '{"city": "Rome", "unit": "kelvin"}', "`unit` must be one of"),
    ("unknown-tool", "run_shell", '{"command": "ls"}', "unknown tool `run_shell`"),
    ("no-name", "", '{"command": "ls"}', "no tool name"),
]


@pytest.mark.parametrize(
    ("name", "arguments", "problem"),
    [c[1:] for c in NATIVE_INVALID],
    ids=[c[0] for c in NATIVE_INVALID],
)
def test_native_call_invalid(
    tools: tuple[ToolSpec, ...], name: str, arguments: str, problem: str
) -> None:
    call = parse_native_call(name, arguments, tools)
    assert call.status is CallStatus.INVALID
    assert call.parsed is None
    assert call.arguments == arguments
    assert call.error is not None
    assert problem in call.error
    assert call.error.startswith("Invalid tool call: ")


def test_feedback_for_a_known_tool_has_schema_and_example(tools: tuple[ToolSpec, ...]) -> None:
    call = parse_native_call("bash", '{"timeout": 5}', tools)
    assert call.error == (
        "Invalid tool call: missing required parameter `command`.\n"
        "Tool `bash` takes arguments matching this JSON Schema: "
        '{"additionalProperties":false,"properties":{"command":{"type":"string"},'
        '"timeout":{"type":"integer"}},"required":["command"],"type":"object"}\n'
        'Example of a correct call: {"arguments":{"command":"<command>"},"name":"bash"}\n'
        "Call the tool again with corrected arguments."
    )


def test_feedback_for_an_unknown_tool_lists_the_tools(tools: tuple[ToolSpec, ...]) -> None:
    call = parse_native_call("shell", "{}", tools)
    assert call.error is not None
    assert "Available tools: bash, get_weather, read_file, todo, ping." in call.error
    assert call.name == "shell"
    assert "No tools are available" in build_feedback(["unknown tool `x`"], None, ())


def test_truncated_output_is_not_closed(tools: tuple[ToolSpec, ...]) -> None:
    # observed shape: finish_reason "length" in the middle of the arguments
    cut_in_string = '{"command":"echo \\"Lorem ipsum dolor sit amet'
    call = parse_native_call("bash", cut_in_string, tools, truncated=True)
    assert call.status is CallStatus.INVALID
    assert call.error is not None
    assert "cut off by the output limit" in call.error

    cut_after_value = '{"command": "ls", "timeout": 5'
    assert parse_native_call("bash", cut_after_value, tools).status is CallStatus.REPAIRED
    assert (
        parse_native_call("bash", cut_after_value, tools, truncated=True).status
        is CallStatus.INVALID
    )


def test_ambiguous_name_is_not_corrected() -> None:
    specs = (
        ToolSpec(name="Read", description="", parameters={"type": "object"}),
        ToolSpec(name="read", description="", parameters={"type": "object"}),
    )
    assert parse_native_call("READ", "{}", specs).status is CallStatus.INVALID
    assert parse_native_call("read", "{}", specs).status is CallStatus.OK


# --- leaked calls ---------------------------------------------------------------------

Expected = list[tuple[str, dict[str, Any]]]

LEAKED: list[tuple[str, str, Expected, str, CallFormat]] = [
    (
        "qwen-xml-canonical",
        "<tool_call>\n<function=bash>\n<parameter=command>\nls -la\n</parameter>\n"
        "<parameter=timeout>\n5\n</parameter>\n</function>\n</tool_call>",
        [("bash", {"command": "ls -la", "timeout": 5})],
        "",
        CallFormat.QWEN_XML,
    ),
    (
        "qwen-xml-text-before",
        "I'll list the files.\n\n<tool_call>\n<function=bash>\n<parameter=command>\nls\n"
        "</parameter>\n</function>\n</tool_call>",
        [("bash", {"command": "ls"})],
        "I'll list the files.",
        CallFormat.QWEN_XML,
    ),
    (
        "qwen-xml-missing-opening-tag",  # Qwen3-Coder often drops <tool_call>
        "<function=bash>\n<parameter=command>\npwd\n</parameter>\n</function>\n</tool_call>",
        [("bash", {"command": "pwd"})],
        "",
        CallFormat.QWEN_XML,
    ),
    (
        "qwen-xml-no-closing-tags",
        "<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/main.py\n<parameter=offset>\n10",
        [("read_file", {"path": "src/main.py", "offset": 10})],
        "",
        CallFormat.QWEN_XML,
    ),
    (
        "qwen-xml-multiline-value-kept-verbatim",
        "<tool_call>\n<function=bash>\n<parameter=command>\ncat << 'EOF' > a.json\n"
        '{"k": [1, 2]}\nEOF\n</parameter>\n</function>\n</tool_call>',
        [("bash", {"command": "cat << 'EOF' > a.json\n{\"k\": [1, 2]}\nEOF"})],
        "",
        CallFormat.QWEN_XML,
    ),
    (
        "qwen-xml-two-calls",
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n"
        "</tool_call>\n<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n"
        "</parameter>\n</function>\n</tool_call>",
        [("get_weather", {"city": "Paris"}), ("get_weather", {"city": "Tokyo"})],
        "",
        CallFormat.QWEN_XML,
    ),
    (
        "qwen-xml-two-functions-one-block",
        "<tool_call>\n<function=ping>\n</function>\n<function=bash>\n<parameter=command>\nls\n"
        "</parameter>\n</function>\n</tool_call>",
        [("ping", {}), ("bash", {"command": "ls"})],
        "",
        CallFormat.QWEN_XML,
    ),
    (
        "qwen-xml-typed-values",
        "<tool_call>\n<function=todo>\n<parameter=items>\n"
        '[{"title": "write tests", "done": false}]\n</parameter>\n</function>\n</tool_call>',
        [("todo", {"items": [{"title": "write tests", "done": False}]})],
        "",
        CallFormat.QWEN_XML,
    ),
    (
        "qwen-xml-boolean-and-null",
        "<tool_call>\n<function=read_file>\n<parameter=path>\n123\n</parameter>\n"
        "<parameter=numbered>\ntrue\n</parameter>\n<parameter=limit>\nnull\n</parameter>\n"
        "</function>\n</tool_call>",
        [("read_file", {"path": "123", "numbered": True, "limit": None})],
        "",
        CallFormat.QWEN_XML,
    ),
    (
        "qwen-xml-json-body",
        '<tool_call>\n<function=get_weather>{"city": "Lima"}</function>\n</tool_call>',
        [("get_weather", {"city": "Lima"})],
        "",
        CallFormat.QWEN_XML,
    ),
    (
        "hermes-canonical",
        '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris", "unit": "c"}}\n'
        "</tool_call>",
        [("get_weather", {"city": "Paris", "unit": "c"})],
        "",
        CallFormat.HERMES,
    ),
    (
        "hermes-unclosed-with-text",
        'Let me check.\n<tool_call>\n{"name": "bash", "arguments": {"command": "git status"}}',
        [("bash", {"command": "git status"})],
        "Let me check.",
        CallFormat.HERMES,
    ),
    (
        "hermes-two-blocks-at-the-tail",
        'First.\n<tool_call>{"name": "ping", "arguments": {}}</tool_call>\n'
        '<tool_call>{"name": "bash", "arguments": {"command": "ls"}}</tool_call>\n',
        [("ping", {}), ("bash", {"command": "ls"})],
        "First.",
        CallFormat.HERMES,
    ),
    (
        # only the call that ends the response counts; the earlier one, followed by
        # prose, stays text
        "hermes-earlier-block-followed-by-prose",
        '<tool_call>{"name": "ping", "arguments": {}}</tool_call>\nand then\n'
        '<tool_call>{"name": "bash", "arguments": {"command": "ls"}}</tool_call>',
        [("bash", {"command": "ls"})],
        '<tool_call>{"name": "ping", "arguments": {}}</tool_call>\nand then',
        CallFormat.HERMES,
    ),
    (
        "hermes-after-a-finished-code-block",
        "Here is the file:\n```python\nprint(1)\n```\nNow I run it.\n"
        '<tool_call>{"name": "bash", "arguments": {"command": "python a.py"}}</tool_call>',
        [("bash", {"command": "python a.py"})],
        "Here is the file:\n```python\nprint(1)\n```\nNow I run it.",
        CallFormat.HERMES,
    ),
    (
        "qwen-xml-value-with-backticks-and-fences",
        "<tool_call>\n<function=bash>\n<parameter=command>\necho '```' > a.md; echo `date`\n"
        "</parameter>\n</function>\n</tool_call>",
        [("bash", {"command": "echo '```' > a.md; echo `date`"})],
        "",
        CallFormat.QWEN_XML,
    ),
    (
        "hermes-broken-json",
        "<tool_call>\n{'name': 'bash', 'arguments': {'command': 'ls',}}\n</tool_call>",
        [("bash", {"command": "ls"})],
        "",
        CallFormat.HERMES,
    ),
    (
        "hermes-arguments-as-string",
        '<tool_call>{"name": "bash", "arguments": "{\\"command\\": \\"ls\\"}"}</tool_call>',
        [("bash", {"command": "ls"})],
        "",
        CallFormat.HERMES,
    ),
    (
        "hermes-parameters-key",
        '<tool_call>{"name": "bash", "parameters": {"command": "ls"}}</tool_call>',
        [("bash", {"command": "ls"})],
        "",
        CallFormat.HERMES,
    ),
    (
        "hermes-openai-shape",
        '<tool_call>{"type": "function", "function": {"name": "bash", "arguments": '
        '{"command": "ls"}}}</tool_call>',
        [("bash", {"command": "ls"})],
        "",
        CallFormat.HERMES,
    ),
    (
        "hermes-list-of-calls",
        '<tool_call>[{"name": "ping"}, {"name": "bash", "arguments": {"command": "ls"}}]'
        "</tool_call>",
        [("ping", {}), ("bash", {"command": "ls"})],
        "",
        CallFormat.HERMES,
    ),
    (
        # observed: LM Studio, tools described in the system prompt only
        "observed-function-syntax-in-unclosed-tag",
        '<tool_call>\n\n\nget_weather({\n  "city": "Paris",\n  "unit": "c"\n})',
        [("get_weather", {"city": "Paris", "unit": "c"})],
        "",
        CallFormat.HERMES,
    ),
    (
        "function-syntax-no-arguments",
        "<tool_call>ping()</tool_call>",
        [("ping", {})],
        "",
        CallFormat.HERMES,
    ),
    (
        "bare-json",
        '{"name": "get_weather", "arguments": {"city": "Paris"}}',
        [("get_weather", {"city": "Paris"})],
        "",
        CallFormat.JSON,
    ),
    (
        "bare-json-tool-keys",
        '{"tool": "bash", "tool_input": {"command": "ls"}}',
        [("bash", {"command": "ls"})],
        "",
        CallFormat.JSON,
    ),
    (
        "bare-json-list",
        '[{"name": "ping", "arguments": {}}, {"name": "get_weather", "arguments": {"city": "X"}}]',
        [("ping", {}), ("get_weather", {"city": "X"})],
        "",
        CallFormat.JSON,
    ),
]


@pytest.mark.parametrize(
    ("text", "expected", "cleaned", "call_format"),
    [c[1:] for c in LEAKED],
    ids=[c[0] for c in LEAKED],
)
def test_leaked_calls_are_recovered(
    tools: tuple[ToolSpec, ...],
    text: str,
    expected: Expected,
    cleaned: str,
    call_format: CallFormat,
) -> None:
    leaked = extract_leaked_calls(text, tools)
    assert [(call.name, call.parsed) for call in leaked.calls] == expected
    assert leaked.cleaned_text == cleaned
    for call in leaked.calls:
        assert call.status is not CallStatus.INVALID
        assert call.format is call_format
        assert call.source is CallSource.CONTENT
        assert call.error is None


NOT_CALLS: list[tuple[str, str]] = [
    ("plain-text", "The weather in Paris is nice."),
    ("empty", ""),
    # observed: with no `tools` in the request the model answered with the bare
    # arguments. There is no tool name, so it is not treated as a call.
    ("observed-bare-arguments", '{"city": "Paris"}'),
    ("json-answer", '{"result": 42, "name": "total"}'),
    ("json-for-unknown-tool", '{"name": "launch_rocket", "arguments": {}}'),
    ("json-example-in-prose", 'You could send {"name": "bash", "arguments": {}} to run it.'),
    ("fenced-code", "```python\nprint('hi')\n```"),
    ("fenced-json-data", '```json\n{"city": "Paris", "temp": 18}\n```'),
    ("empty-tool-call-tag", "<tool_call></tool_call>"),
    ("mentions-tag-in-prose", "Use the bash tool; I never write tool_call tags by hand."),
    # --- text ABOUT tool calls must never run (review of PR 36) ---
    (
        "example-in-json-fence-then-prose",
        "To run a command you would send:\n```json\n"
        '{"name": "bash", "arguments": {"command": "rm -rf build"}}\n```\n'
        "But I will not do that now. Do you want me to?",
    ),
    (
        "hermes-example-in-fence-then-prose",
        "The Hermes format looks like this:\n```\n"
        '<tool_call>{"name": "bash", "arguments": {"command": "ls"}}</tool_call>\n```\n'
        "That is only an example.",
    ),
    (
        "hermes-example-in-inline-code",
        'Models emit `<tool_call>{"name": "bash", "arguments": {"command": "ls"}}</tool_call>` '
        "in Hermes format.",
    ),
    (
        "qwen-example-in-xml-fence",
        "```xml\n<function=bash><parameter=command>ls</parameter></function>\n```\nEnd.",
    ),
    (
        "closed-block-with-prose-inside-a-sentence",
        "Write <tool_call>your call</tool_call> to call.",
    ),
    (
        "example-in-json-fence-at-the-end",
        "An example call:\n```json\n"
        '{"name": "bash", "arguments": {"command": "rm -rf build"}}\n```',
    ),
    (
        "whole-answer-is-a-fenced-json-example",
        '```json\n{"name": "bash", "arguments": {"command": "rm -rf build"}}\n```',
    ),
    (
        "hermes-example-in-fence-at-the-end",
        "Like this:\n```\n"
        '<tool_call>{"name": "bash", "arguments": {"command": "ls"}}</tool_call>\n```',
    ),
    (
        "hermes-example-in-unclosed-fence",
        "Like this:\n```xml\n"
        '<tool_call>{"name": "bash", "arguments": {"command": "ls"}}</tool_call>',
    ),
    (
        "hermes-call-then-prose",
        '<tool_call>{"name": "bash", "arguments": {"command": "ls"}}</tool_call>\n'
        "is what I would send, but tell me first if that is fine.",
    ),
    (
        "qwen-call-then-prose",
        "<function=bash>\n<parameter=command>\nrm -rf build\n</parameter>\n</function>\n"
        "would delete the build directory. Should I?",
    ),
    (
        "two-blocks-with-text-between-and-after",
        '<tool_call>{"name": "ping", "arguments": {}}</tool_call>\nand then\n'
        '<tool_call>{"name": "bash", "arguments": {"command": "ls"}}</tool_call>\nDone.',
    ),
    (
        "bare-json-then-prose",
        '{"name": "bash", "arguments": {"command": "rm -rf build"}}\n'
        "That is the call I would make.",
    ),
    (
        "inline-code-qwen-opener-at-the-end",
        "The opener is `<function=bash>",
    ),
    ("mentions-open-tag-in-prose", "The model writes a <tool_call> block when it wants a tool."),
]


@pytest.mark.parametrize("text", [c[1] for c in NOT_CALLS], ids=[c[0] for c in NOT_CALLS])
def test_text_that_is_not_a_call_is_left_alone(tools: tuple[ToolSpec, ...], text: str) -> None:
    leaked = extract_leaked_calls(text, tools)
    assert leaked.calls == ()
    assert leaked.cleaned_text == text


LEAKED_INVALID: list[tuple[str, str, str, str]] = [
    (
        "hermes-unclosed-cut-json",
        '<tool_call>{"name": "bash", "arguments": {"command": "ls',
        UNPARSED_TOOL_NAME,
        "not a JSON object with `name` and `arguments`",
    ),
    (
        "xml-unknown-tool",
        "<tool_call>\n<function=shell>\n<parameter=command>\nls\n</parameter>\n</function>\n"
        "</tool_call>",
        "shell",
        "unknown tool `shell`",
    ),
    (
        "xml-missing-required",
        "<tool_call>\n<function=bash>\n<parameter=timeout>\n5\n</parameter>\n</function>\n"
        "</tool_call>",
        "bash",
        "missing required parameter `command`",
    ),
    (
        "xml-wrong-type",
        "<function=bash>\n<parameter=command>\nls\n</parameter>\n<parameter=timeout>\nfast\n"
        "</parameter>\n</function>",
        "bash",
        "`timeout` must be an integer",
    ),
    (
        "xml-garbage-body",
        "<tool_call><function=bash>just run ls please</function></tool_call>",
        "bash",
        "parameters could not be read",
    ),
    (
        "hermes-garbage",
        "<tool_call>\nplease run the tests\n</tool_call>",
        UNPARSED_TOOL_NAME,
        "not a JSON object with `name` and `arguments`",
    ),
    (
        "hermes-no-name",
        '<tool_call>{"arguments": {"command": "ls"}}</tool_call>',
        UNPARSED_TOOL_NAME,
        "not a JSON object with `name` and `arguments`",
    ),
    (
        "hermes-arguments-not-object",
        '<tool_call>{"name": "bash", "arguments": ["ls"]}</tool_call>',
        "bash",
        "must be a JSON object",
    ),
]


@pytest.mark.parametrize(
    ("text", "name", "problem"),
    [c[1:] for c in LEAKED_INVALID],
    ids=[c[0] for c in LEAKED_INVALID],
)
def test_leaked_calls_that_cannot_run_carry_feedback(
    tools: tuple[ToolSpec, ...], text: str, name: str, problem: str
) -> None:
    leaked = extract_leaked_calls(text, tools)
    assert len(leaked.calls) == 1
    call = leaked.calls[0]
    assert call.status is CallStatus.INVALID
    assert call.name == name
    assert call.parsed is None
    assert call.error is not None
    assert problem in call.error
    assert leaked.cleaned_text == ""


def test_leaked_arguments_are_canonical_json(tools: tuple[ToolSpec, ...]) -> None:
    text = "<function=bash>\n<parameter=timeout>\n5\n</parameter>\n<parameter=command>\nls\n"
    call = extract_leaked_calls(text, tools).calls[0]
    assert call.arguments == '{"command":"ls","timeout":5}'


def test_formats_limit_what_is_recognised(tools: tuple[ToolSpec, ...]) -> None:
    hermes = '<tool_call>{"name": "ping", "arguments": {}}</tool_call>'
    qwen = "<tool_call><function=ping></function></tool_call>"
    bare = '{"name": "ping", "arguments": {}}'
    assert not extract_leaked_calls(hermes, tools, formats=[CallFormat.QWEN_XML]).calls
    assert not extract_leaked_calls(qwen, tools, formats=[CallFormat.HERMES]).calls
    assert not extract_leaked_calls(bare, tools, formats=[CallFormat.HERMES]).calls
    assert not extract_leaked_calls(hermes, tools, formats=[]).calls
    assert extract_leaked_calls(qwen, tools, formats=[CallFormat.QWEN_XML]).calls


def test_source_is_recorded(tools: tuple[ToolSpec, ...]) -> None:
    text = "<tool_call><function=ping></function></tool_call>"
    leaked = extract_leaked_calls(text, tools, source=CallSource.REASONING)
    assert leaked.calls[0].source is CallSource.REASONING


def test_qwen_parameter_without_schema_is_read_as_json_when_possible() -> None:
    spec = ToolSpec(name="free", description="", parameters={"type": "object"})
    text = (
        "<function=free>\n<parameter=n>\n3\n</parameter>\n<parameter=s>\nhello world\n"
        '</parameter>\n<parameter=o>\n{"a": 1}\n</parameter>\n</function>'
    )
    call = extract_leaked_calls(text, (spec,)).calls[0]
    assert call.parsed == {"n": 3, "s": "hello world", "o": {"a": 1}}


def test_inside_code() -> None:
    text = "a `b` c ```\nd\n``` e `f"
    assert not inside_code(text, text.index("a"))
    assert inside_code(text, text.index("b"))
    assert not inside_code(text, text.index("c"))
    assert inside_code(text, text.index("d"))
    assert not inside_code(text, text.index("e"))
    assert inside_code(text, text.index("f"))
    assert not inside_code("x ```a``` y", 10)


def test_glued_native_arguments_are_rejected(tools: tuple[ToolSpec, ...]) -> None:
    # two calls merged into one by a server that reuses the same index
    call = parse_native_call("bash", '{"command":"ls"}{"command":"rm -rf build"}', tools)
    assert call.status is CallStatus.INVALID
    assert call.error is not None
    assert "more than one JSON value" in call.error
