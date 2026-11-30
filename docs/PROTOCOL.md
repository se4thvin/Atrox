# ATROX event protocol

The ATROX engine never prints. It emits **events**, and everything else (the TUI, headless `-p` mode, the tracer, other programs) consumes them. This document is the reference for that stream: the wire format, every event type with its fields and an example line, and the versioning policy.

Current protocol version: **1** (`atrox.events.PROTOCOL_VERSION`).

The Python types live in `atrox.events`. The examples below are the events returned by `atrox.events.testing.sample_events()`; a test (`tests/events/test_events_protocol_doc.py`) fails if this document and the code disagree.

## Wire format

- **JSON Lines.** One event is one JSON object on one line. Lines end with a single `\n` (LF) and never contain one. Text may contain other Unicode line separators (U+2028, U+0085) unescaped, so split a stream on `\n` only.
- **UTF-8**, non-ASCII text written as itself.
- **Canonical JSON.** Keys are sorted by code point, there is no insignificant whitespace, and every field is written, defaults included. The same event always serialises to the same bytes.
- **No floats in declared fields.** Durations are whole milliseconds (`*_ms`), sizes and counts are integers. Free JSON fields (`arguments`, `parsed`, `payload`, `details`) hold whatever the model or tool produced, floats included; they still serialise deterministically.
- **Flat.** The envelope fields and the event's own fields sit side by side in the same object.

### Envelope

Every line has these fields, whatever its type:

| Field | Type | Description |
|---|---|---|
| `type` | string | The event type, e.g. `"turn.started"`. Decides which other fields are present. |
| `session_id` | string | The session the event belongs to. |
| `seq` | integer ≥ 1 | Sequence number within the session: starts at 1 and increases by exactly 1 per event published. A resumed session continues where it stopped. |
| `ts` | string | When the event was published: UTC, always `YYYY-MM-DDTHH:MM:SS.ffffffZ`. Readers accept any ISO 8601 timestamp with an offset. |
| `protocol_version` | integer ≥ 1 | Version of this protocol the line was written with. |

`seq` and `ts` are assigned in one place, the session's event bus, at the moment of publishing. Order by `seq`, not by `ts`: the wall clock can step.

### Conventions

- **Ids** are opaque strings. Ids made by ATROX are a prefix and a ULID (`ses_…`, `turn_…`, `call_…`, `goal_…`); a tool-call id chosen by a model server is passed through unchanged.
- **Open vocabularies.** Fields such as `reason`, `finish_reason`, `kind` or `by` are strings whose known values are listed here. New values can be added without a version bump, so readers must tolerate values they do not know. Fields whose type is written as a list of quoted values (`"approved" | "denied"`) are closed.
- **`null`** means "not applicable" or "not reported", never zero.
- **Required** in the tables below means the field must be present for the line to decode. Writers emit every field.

## Versioning

`protocol_version` is a single integer.

**Compatible changes do not change the version:**

- adding an event type;
- adding an optional field (one with a default) to an existing type or to one of its nested objects;
- adding a kind of content part;
- adding a value to an open vocabulary.

**Incompatible changes increase the version by one:** removing or renaming a type or a field, changing a field's type or meaning, making an optional field required, or changing the envelope.

**What readers must do** (and what `atrox.events.decode` does):

1. A `type` the reader does not know is not an error. `decode` returns an `UnknownEvent` that keeps the type and all fields, and encodes back to the same line.
2. A line whose `protocol_version` is higher than the reader's is treated the same way whatever its type, because the meaning of known types may have changed.
3. Unknown fields of a known type are ignored **at every nesting level**: on the event itself and inside its nested objects (`usage`, `timings`, `call`, each content part).
4. A content part whose `type` the reader does not know is kept as an opaque part (`UnknownPart`) and encodes back unchanged.
5. Anything else that does not fit (not JSON, not an object, a missing field, a field of the wrong shape, a missing envelope field) is a protocol error. Scalars are read strictly: where an integer or a boolean is declared, `"7"`, `7.0` and `1`-for-`true` are protocol errors.

Free JSON fields (`arguments`, `parsed`, `payload`, `details`) are never inspected. Because of rule 3, decoding and re-encoding a line from a newer writer drops the fields this reader does not know; only unknown event types and unknown content parts are preserved byte for byte. A relay that must not lose anything should pass lines through as text.

Every change to this protocol is listed under [Changes](#changes).

## Delivery

Inside the process, events travel on one event bus per session (`atrox.events.EventBus`). Publishing never blocks the engine. Each subscriber has its own bounded queue, and what a slow subscriber receives depends on the kind of event (the **Kind** column below):

- **Lifecycle** events are never dropped. A subscriber that falls so far behind that its queue reaches the hard limit is disconnected with an error instead of silently missing one.
- **Delta** events (`model.text_delta`, `model.reasoning_delta`, `model.tool_call_delta`, `tool.output_chunk`) are a live preview. For a subscriber whose queue is full, consecutive deltas of the same stream are merged into one event (texts joined, `seq` and `ts` of the last one merged in, at most 65 536 characters by default), and deltas that cannot be merged are dropped. Only adjacent deltas are merged: after a drop, nothing more is joined to the delta before the hole, so a delta's text is always a contiguous piece of its stream. No content is lost by any of that: `model.response_complete` carries the whole response and `tool.completed` the result.

Treat deltas as a preview only. If the first `model.tool_call_delta` of a call was dropped, later ones may lack `tool_call_id` and `name` until `model.tool_call_complete` arrives.

So a consumer may see **gaps in `seq`** (deltas merged or dropped for it) but never a reordering, and a consumer that only needs final results can ignore delta events altogether.

## Event index

| Type | Kind | Meaning |
|---|---|---|
| [`session.started`](#sessionstarted) | lifecycle | A session began. |
| [`session.ended`](#sessionended) | lifecycle | A session ended. |
| [`turn.started`](#turnstarted) | lifecycle | A turn began: a user message arrived and the agent starts answering it. |
| [`turn.ended`](#turnended) | lifecycle | A turn ended. |
| [`model.request_started`](#modelrequest_started) | lifecycle | A request was sent to the model. |
| [`model.text_delta`](#modeltext_delta) | delta | A piece of answer text arrived from the model. |
| [`model.reasoning_delta`](#modelreasoning_delta) | delta | A piece of reasoning ("thinking") text arrived from the model. |
| [`model.tool_call_delta`](#modeltool_call_delta) | delta | A piece of a tool call arrived from the model. |
| [`model.tool_call_complete`](#modeltool_call_complete) | lifecycle | The model finished one tool call and the harness parsed it. |
| [`model.response_complete`](#modelresponse_complete) | lifecycle | A model request ended. |
| [`model.response_discarded`](#modelresponse_discarded) | lifecycle | The harness stopped a model response and dropped it from the history. |
| [`tool.requested`](#toolrequested) | lifecycle | The engine accepted a tool call from the model and is about to check policy. |
| [`tool.awaiting_approval`](#toolawaiting_approval) | lifecycle | A tool call is paused until a person decides. |
| [`tool.approved`](#toolapproved) | lifecycle | A tool call may run. |
| [`tool.denied`](#tooldenied) | lifecycle | A tool call was refused. |
| [`tool.started`](#toolstarted) | lifecycle | A tool started running. |
| [`tool.output_chunk`](#tooloutput_chunk) | delta | A piece of live output from a running tool. |
| [`tool.completed`](#toolcompleted) | lifecycle | A tool call finished and its result is about to be appended to history. |
| [`state.changed`](#statechanged) | lifecycle | A state machine moved to a new state. |
| [`context.budget_updated`](#contextbudget_updated) | lifecycle | The context budget was recomputed (normally once per model request). |
| [`context.mask_applied`](#contextmask_applied) | lifecycle | Old tool results were replaced by one-line stubs (tier 1). |
| [`context.compaction_started`](#contextcompaction_started) | lifecycle | Compaction of the history began (tier 2). |
| [`context.compaction_progress`](#contextcompaction_progress) | lifecycle | A running compaction moved on. |
| [`context.compaction_completed`](#contextcompaction_completed) | lifecycle | Compaction finished and the history was rebuilt. |
| [`context.compaction_failed`](#contextcompaction_failed) | lifecycle | Compaction failed. |
| [`approval.requested`](#approvalrequested) | lifecycle | The harness needs a person to decide something. |
| [`approval.resolved`](#approvalresolved) | lifecycle | An approval request was answered. |
| [`policy.mode_changed`](#policymode_changed) | lifecycle | The permission mode or the guardrails master switch was set or changed. |
| [`session.tainted`](#sessiontainted) | lifecycle | The session read content that someone else wrote. |
| [`memory.written`](#memorywritten) | lifecycle | The harness wrote a memory file under `.agent/`. |
| [`goal.started`](#goalstarted) | lifecycle | A goal supervisor began running a goal (goal stream). |
| [`goal.progress`](#goalprogress) | lifecycle | A goal changed status (goal stream). |
| [`goal.verified`](#goalverified) | lifecycle | The goal's approved `verify.sh` ran (goal stream). |
| [`goal.ended`](#goalended) | lifecycle | A goal supervisor stopped running a goal (goal stream). |
| [`steering.queued`](#steeringqueued) | lifecycle | A message for the agent was accepted while it may be busy. |
| [`steering.delivered`](#steeringdelivered) | lifecycle | A steering message became part of the history. |
| [`interrupt.requested`](#interruptrequested) | lifecycle | Someone asked the agent to stop what it is doing. |
| [`loop_guard.triggered`](#loop_guardtriggered) | lifecycle | The loop guard saw the agent repeating itself. |
| [`hook.started`](#hookstarted) | lifecycle | A lifecycle hook command was started. |
| [`hook.completed`](#hookcompleted) | lifecycle | A lifecycle hook command finished, failed or was stopped. |
| [`hook.blocked`](#hookblocked) | lifecycle | Hooks denied, held back or stopped something. |
| [`subagent.started`](#subagentstarted) | lifecycle | A subagent began work for a tool call of this session. |
| [`subagent.event`](#subagentevent) | lifecycle | An event of a running subagent, passed on to show it nested. |
| [`subagent.ended`](#subagentended) | lifecycle | A subagent finished; its report becomes the tool call's result. |
| [`warning`](#warning) | lifecycle | Something unexpected happened that the harness handled. |
| [`error`](#error) | lifecycle | An operation failed. |
| [`trace.truncated`](#tracetruncated) | lifecycle | A trace file reached its size cap. |

## Events: session and turn

### `session.started`

A session began; always the first event of a session. A resumed session keeps its id and its `seq` continues, so its log holds one `session.started` per run, the later ones with `resumed: true`.

| Field | Type | Required | Description |
|---|---|---|---|
| `model` | string | yes | Name of the model the session talks to. |
| `profile` | string \| null | no | Name of the model profile in use, if any. |
| `workspace` | string \| null | no | Workspace directory as the agent sees it, if any. |
| `parent_session_id` | string \| null | no | The session this one descends from: the session it was forked from, or the session that started it as a subagent. `null` for a session of its own, also when it is resumed. |
| `parent_relation` | string \| null | no | How it descends: `"fork"` or `"subagent"`; `null` without a parent. |
| `resumed` | boolean | no | Whether this run continues a stored session (same id, `seq` continues) instead of starting a new one. |

```json
{"model":"qwen3.8-27b","parent_relation":null,"parent_session_id":null,"profile":"qwen3","protocol_version":1,"resumed":false,"seq":1,"session_id":"ses_01JDV5Q8K0000000000000000A","ts":"2026-11-28T12:00:00.000000Z","type":"session.started","workspace":"/workspace"}
```

### `session.ended`

A session ended; always the last event of a session.

| Field | Type | Required | Description |
|---|---|---|---|
| `reason` | string | yes | Why: `"completed"`, `"interrupted"`, `"error"` or `"limit"`. |
| `detail` | string \| null | no | Optional human-readable detail. |

```json
{"detail":null,"protocol_version":1,"reason":"completed","seq":35,"session_id":"ses_01JDV5Q8K0000000000000000A","ts":"2026-11-28T12:00:08.500000Z","type":"session.ended"}
```

### `turn.started`

A turn began: a user message arrived and the agent starts answering it.

| Field | Type | Required | Description |
|---|---|---|---|
| `turn_id` | string | yes | Id of the turn. |
| `continues` | string \| null | no | For a turn that carries on an earlier one without a new user message (after an outage of the model server, see [`turn.ended`](#turnended)): the id of that turn. `null` for a turn that answers a new user message, and when the earlier turn is not known (a session resumed in a new process). |

```json
{"continues":null,"protocol_version":1,"seq":3,"session_id":"ses_01JDV5Q8K0000000000000000A","ts":"2026-11-28T12:00:00.500000Z","turn_id":"turn_01JDV5Q8K0000000000000000B","type":"turn.started"}
```

### `turn.ended`

A turn ended.

| Field | Type | Required | Description |
|---|---|---|---|
| `turn_id` | string | yes | Id of the turn. |
| `reason` | string | yes | Why: `"completed"` (the model replied without a tool call), `"denial_limit"` (3 tool calls in a row or 20 in the turn were denied), `"interrupted"`, `"error"`, `"step_limit"`, `"token_limit"`, `"time_limit"`, `"loop_guard"`, `"no_progress"` (the model kept answering with nothing usable), `"context_overflow"`, `"provider_unavailable"`, `"hook_blocked"` (a `UserPromptSubmit` hook held the prompt back; it is not in the history) or `"hook_stopped"` (a hook answered `continue: false`). |
| `steps` | integer | yes | Number of model requests made in the turn. |
| `detail` | string \| null | no | Optional human-readable explanation of `reason`. |

Every turn has exactly one `turn.ended`. A turn that ended with `provider_unavailable` can be **continued** in the same session once the model server answers again: by `atrox -p` with `[watchdog] interactive_wait_s` (after `model.waiting` ... `model.back` warnings), by the TUI, or later by `atrox --resume`. The continuation is a turn of its own, with its own `turn_id`, `turn.started` (whose `continues` names the turn it carries on) and `turn.ended`; its step, token and time budgets are what was left of the first. So a headless run can have several `turn.ended` events, and only the last one (or `session.ended`, whose `reason` follows the last turn) says how the task ended. A consumer that wants one result per task reads the last `turn.ended`, or follows the `continues` chain.

```json
{"detail":null,"protocol_version":1,"reason":"completed","seq":33,"session_id":"ses_01JDV5Q8K0000000000000000A","steps":1,"ts":"2026-11-28T12:00:08.000000Z","turn_id":"turn_01JDV5Q8K0000000000000000B","type":"turn.ended"}
```

## Events: model stream

### `model.request_started`

A request was sent to the model.

| Field | Type | Required | Description |
|---|---|---|---|
| `turn_id` | string | yes | Id of the turn. |
| `step` | integer | yes | Number of this request within the turn, starting at 1. |
| `attempt` | integer | no | 1 for the first try, higher for retries of the same step. |
| `model` | string | yes | Name of the model called. |
| `message_count` | integer | yes | Number of messages sent. |
| `tool_count` | integer | yes | Number of tool definitions sent. |
| `purpose` | string | no | What the request is for: `"turn"` (a step of the agent loop) or `"handoff"` (the harness asks the model for the `progress.md` update before a compaction or at session end; the answer is not part of the history, and `step` is the step the request follows). |

```json
{"attempt":1,"message_count":3,"model":"qwen3.8-27b","protocol_version":1,"purpose":"turn","seq":6,"session_id":"ses_01JDV5Q8K0000000000000000A","step":1,"tool_count":9,"ts":"2026-11-28T12:00:01.250000Z","turn_id":"turn_01JDV5Q8K0000000000000000B","type":"model.request_started"}
```

### `model.text_delta`

A piece of answer text arrived from the model (stream delta).

| Field | Type | Required | Description |
|---|---|---|---|
| `turn_id` | string | yes | Id of the turn. |
| `step` | integer | yes | Request number within the turn. |
| `text` | string | yes | The new text. |

```json
{"protocol_version":1,"seq":8,"session_id":"ses_01JDV5Q8K0000000000000000A","step":1,"text":"Running the tests.","ts":"2026-11-28T12:00:01.750000Z","turn_id":"turn_01JDV5Q8K0000000000000000B","type":"model.text_delta"}
```

### `model.reasoning_delta`

A piece of reasoning ("thinking") text arrived from the model (stream delta).

| Field | Type | Required | Description |
|---|---|---|---|
| `turn_id` | string | yes | Id of the turn. |
| `step` | integer | yes | Request number within the turn. |
| `text` | string | yes | The new reasoning text. |

```json
{"protocol_version":1,"seq":7,"session_id":"ses_01JDV5Q8K0000000000000000A","step":1,"text":"Run the tests first.","ts":"2026-11-28T12:00:01.500000Z","turn_id":"turn_01JDV5Q8K0000000000000000B","type":"model.reasoning_delta"}
```

### `model.tool_call_delta`

A piece of a tool call arrived from the model (stream delta).

| Field | Type | Required | Description |
|---|---|---|---|
| `turn_id` | string | yes | Id of the turn. |
| `step` | integer | yes | Request number within the turn. |
| `index` | integer | yes | Position of the tool call within the response, starting at 0. |
| `tool_call_id` | string \| null | no | The call's id, once the model server has sent it. |
| `name` | string \| null | no | The tool's name, once the model server has sent it. |
| `arguments_delta` | string | no | The new piece of the raw arguments text. |

```json
{"arguments_delta":"{\"command\":","index":0,"name":"bash","protocol_version":1,"seq":9,"session_id":"ses_01JDV5Q8K0000000000000000A","step":1,"tool_call_id":"call_01JDV5Q8K0000000000000000C","ts":"2026-11-28T12:00:02.000000Z","turn_id":"turn_01JDV5Q8K0000000000000000B","type":"model.tool_call_delta"}
```

### `model.tool_call_complete`

The model finished one tool call and the harness parsed it.

| Field | Type | Required | Description |
|---|---|---|---|
| `turn_id` | string | yes | Id of the turn. |
| `step` | integer | yes | Request number within the turn. |
| `index` | integer | yes | Position of the tool call within the response, starting at 0. |
| `call` | [`ToolCallPart`](#toolcallpart) | yes | The call: id, name, raw arguments and the parsed arguments (`null` when they could not be parsed). |
| `parse_status` | `"ok"` \| `"repaired"` \| `"failed"` | no | `"ok"` (parsed as sent), `"repaired"` (parsed after the repair layer fixed it) or `"failed"` (not parseable; the error is fed back to the model). |
| `source` | string | no | Where the call was found: `"native"` (the `tool_calls` field), `"content"` or `"reasoning"` (leaked into text). |

```json
{"call":{"arguments":"{\"command\":\"pytest -q\"}","id":"call_01JDV5Q8K0000000000000000C","name":"bash","parsed":{"command":"pytest -q"},"type":"tool_call"},"index":0,"parse_status":"ok","protocol_version":1,"seq":10,"session_id":"ses_01JDV5Q8K0000000000000000A","source":"native","step":1,"ts":"2026-11-28T12:00:02.250000Z","turn_id":"turn_01JDV5Q8K0000000000000000B","type":"model.tool_call_complete"}
```

### `model.response_complete`

A model request ended. Emitted for every `model.request_started`.

A request that failed, was cancelled or was aborted by the harness still gets this event, with `finish_reason` `"error"`, `"cancelled"`, `"repetition"` or `"reasoning_budget"` and whatever arrived so far.

| Field | Type | Required | Description |
|---|---|---|---|
| `turn_id` | string | yes | Id of the turn. |
| `step` | integer | yes | Request number within the turn. |
| `finish_reason` | string | yes | `"stop"`, `"tool_calls"`, `"length"`, `"content_filter"`, `"other"`, `"error"`, `"cancelled"`, `"repetition"` (the harness stopped a response that kept repeating the same text) or `"reasoning_budget"` (the harness stopped a response that reasoned for too long or in circles; it is not kept in the history and the request is normally sent again with less thinking). |
| `content` | array of [content parts](#nested-objects) | no | The complete response: its text, reasoning and tool-call parts in the order the model produced them. |
| `usage` | [`Usage`](#usage) | yes | Token counts, including tokens served from the prompt cache. |
| `timings` | [`ModelTimings`](#modeltimings) | yes | Durations of the request. |
| `purpose` | string | no | What the request was for, as in `model.request_started`. |

```json
{"content":[{"redacted_data":null,"signature":null,"text":"Run the tests first.","type":"reasoning"},{"text":"Running the tests.","type":"text"},{"arguments":"{\"command\":\"pytest -q\"}","id":"call_01JDV5Q8K0000000000000000C","name":"bash","parsed":{"command":"pytest -q"},"type":"tool_call"}],"finish_reason":"tool_calls","protocol_version":1,"purpose":"turn","seq":11,"session_id":"ses_01JDV5Q8K0000000000000000A","step":1,"timings":{"first_token_ms":950,"server_generation_ms":1200,"server_prompt_ms":900,"total_ms":2150},"ts":"2026-11-28T12:00:02.500000Z","turn_id":"turn_01JDV5Q8K0000000000000000B","type":"model.response_complete","usage":{"cache_creation_input_tokens":null,"cached_input_tokens":4800,"input_tokens":6000,"output_tokens":40,"reasoning_tokens":6}}
```

### `model.response_discarded`

The harness stopped a model response and dropped it. Follows the response's `model.response_complete`. Nothing of the response (reasoning, text or tool calls) is in the history, so a front end that showed its deltas should mark them as dropped. Its tokens are still charged: the `usage` of that `model.response_complete` holds what the server reported or, when it reported nothing, an estimate (`input_tokens` from the prompt estimate, `output_tokens` and `reasoning_tokens` from the text received).

| Field | Type | Required | Description |
|---|---|---|---|
| `turn_id` | string | yes | Id of the turn. |
| `step` | integer | yes | Request number within the turn. |
| `reason` | string | yes | Why: `"reasoning_budget"` (it reasoned for too long or in circles) or `"repetition"` (its text kept repeating itself). |
| `kind` | string \| null | no | For `reasoning_budget`, which limit: `"tokens"`, `"seconds"`, `"repetition"` or `"degenerate"`. |
| `retry_effort` | string \| null | no | The thinking effort the same request is sent again with; `null` if it is not sent again as it was. |

```json
{"kind":"seconds","protocol_version":1,"reason":"reasoning_budget","retry_effort":"off","seq":47,"session_id":"ses_01JDV5Q8K0000000000000000A","step":2,"ts":"2026-11-28T12:00:11.500000Z","turn_id":"turn_01JDV5Q8K0000000000000000B","type":"model.response_discarded"}
```

## Events: tool call lifecycle

### `tool.requested`

The engine accepted a tool call from the model and is about to check policy.

| Field | Type | Required | Description |
|---|---|---|---|
| `turn_id` | string | yes | Id of the turn. |
| `tool_call_id` | string | yes | Id of the call. |
| `name` | string | yes | Name of the tool, as the model called it. |
| `arguments` | object \| null | no | The parsed arguments, or `null` if they could not be parsed. |
| `routed_name` | string \| null | no | For a call made through a router (`call_tool`): the name of the tool it stands for. `null` for a direct call, and for a routed call that names no known tool. |

```json
{"arguments":{"command":"pytest -q"},"name":"bash","protocol_version":1,"routed_name":null,"seq":12,"session_id":"ses_01JDV5Q8K0000000000000000A","tool_call_id":"call_01JDV5Q8K0000000000000000C","ts":"2026-11-28T12:00:02.750000Z","turn_id":"turn_01JDV5Q8K0000000000000000B","type":"tool.requested"}
```

### `tool.awaiting_approval`

A tool call is paused until a person decides.

| Field | Type | Required | Description |
|---|---|---|---|
| `turn_id` | string | yes | Id of the turn. |
| `tool_call_id` | string | yes | Id of the call. |
| `approval_id` | string | yes | Id of the matching `approval.requested` event. |

```json
{"approval_id":"apr_1","protocol_version":1,"seq":13,"session_id":"ses_01JDV5Q8K0000000000000000A","tool_call_id":"call_01JDV5Q8K0000000000000000C","ts":"2026-11-28T12:00:03.000000Z","turn_id":"turn_01JDV5Q8K0000000000000000B","type":"tool.awaiting_approval"}
```

### `tool.approved`

A tool call may run.

| Field | Type | Required | Description |
|---|---|---|---|
| `turn_id` | string | yes | Id of the turn. |
| `tool_call_id` | string | yes | Id of the call. |
| `by` | string | yes | Who allowed it: `"policy"`, `"user"` or `"guardrails_off"`. |
| `rule` | string \| null | no | Identifier of the policy rule that allowed it, if any. |

```json
{"by":"user","protocol_version":1,"rule":null,"seq":16,"session_id":"ses_01JDV5Q8K0000000000000000A","tool_call_id":"call_01JDV5Q8K0000000000000000C","ts":"2026-11-28T12:00:03.750000Z","turn_id":"turn_01JDV5Q8K0000000000000000B","type":"tool.approved"}
```

### `tool.denied`

A tool call was refused; the model receives the reason as an error result.

| Field | Type | Required | Description |
|---|---|---|---|
| `turn_id` | string | yes | Id of the turn. |
| `tool_call_id` | string | yes | Id of the call. |
| `by` | string | yes | Who refused it: `"policy"`, `"user"` or `"timeout"` (nobody answered the approval request). |
| `rule` | string \| null | no | Identifier of the policy rule that refused it, if any. |
| `reason` | string | yes | Human-readable reason. |

```json
{"by":"policy","protocol_version":1,"reason":"pushing needs approval","rule":"deny.git_push","seq":17,"session_id":"ses_01JDV5Q8K0000000000000000A","tool_call_id":"call_01JDV5Q8K0000000000000000C","ts":"2026-11-28T12:00:04.000000Z","turn_id":"turn_01JDV5Q8K0000000000000000B","type":"tool.denied"}
```

### `tool.started`

A tool started running.

| Field | Type | Required | Description |
|---|---|---|---|
| `turn_id` | string | yes | Id of the turn. |
| `tool_call_id` | string | yes | Id of the call. |
| `name` | string | yes | Name of the tool, as the model called it. |
| `routed_name` | string \| null | no | For a call made through a router (`call_tool`): the name of the tool it stands for. `null` for a direct call, and for a routed call that names no known tool. |

```json
{"name":"bash","protocol_version":1,"routed_name":null,"seq":18,"session_id":"ses_01JDV5Q8K0000000000000000A","tool_call_id":"call_01JDV5Q8K0000000000000000C","ts":"2026-11-28T12:00:04.250000Z","turn_id":"turn_01JDV5Q8K0000000000000000B","type":"tool.started"}
```

### `tool.output_chunk`

A piece of live output from a running tool (stream delta).

This is the raw output as it is produced, for display. What the model sees is the capped `content` of `tool.completed`.

| Field | Type | Required | Description |
|---|---|---|---|
| `turn_id` | string | yes | Id of the turn. |
| `tool_call_id` | string | yes | Id of the call. |
| `stream` | `"stdout"` \| `"stderr"` | no | `"stdout"` or `"stderr"`. |
| `text` | string | yes | The new output. |

```json
{"protocol_version":1,"seq":19,"session_id":"ses_01JDV5Q8K0000000000000000A","stream":"stdout","text":"12 passed\n","tool_call_id":"call_01JDV5Q8K0000000000000000C","ts":"2026-11-28T12:00:04.500000Z","turn_id":"turn_01JDV5Q8K0000000000000000B","type":"tool.output_chunk"}
```

### `tool.completed`

A tool call finished and its result is about to be appended to history.

| Field | Type | Required | Description |
|---|---|---|---|
| `turn_id` | string | yes | Id of the turn. |
| `tool_call_id` | string | yes | Id of the call. |
| `name` | string | yes | Name of the tool, as the model called it. |
| `is_error` | boolean | yes | Whether the call failed (the model sees the error text). |
| `content` | string | yes | The result as shown to the model, after the output cap. |
| `capped` | boolean | no | Whether `content` was shortened by the output pipeline. |
| `raw_output_path` | string \| null | no | Where the full, uncapped output was saved, if it was. |
| `exit_code` | integer \| null | no | Exit status, for tools that run a process. |
| `duration_ms` | integer | yes | How long the tool ran. |
| `pinned` | boolean | no | Whether the tool marked the result as lasting guidance (the instructions of a skill): it had the larger output cap and is never replaced by a stub. |
| `routed_name` | string \| null | no | For a call made through a router (`call_tool`): the name of the tool it stands for. `null` for a direct call, and for a routed call that names no known tool. |

```json
{"capped":false,"content":"12 passed\n","duration_ms":830,"exit_code":0,"is_error":false,"name":"bash","pinned":false,"protocol_version":1,"raw_output_path":".agent/logs/out/call_01JDV5Q8K0000000000000000C.log","routed_name":null,"seq":20,"session_id":"ses_01JDV5Q8K0000000000000000A","tool_call_id":"call_01JDV5Q8K0000000000000000C","ts":"2026-11-28T12:00:04.750000Z","turn_id":"turn_01JDV5Q8K0000000000000000B","type":"tool.completed"}
```

## Events: state

### `state.changed`

A state machine moved to a new state.

| Field | Type | Required | Description |
|---|---|---|---|
| `machine` | string | yes | Name of the state machine, e.g. `"agent_loop"`. |
| `old` | string | yes | The state it left. |
| `new` | string | yes | The state it entered. |
| `reason` | string \| null | no | Optional human-readable cause. |

```json
{"machine":"agent_loop","new":"awaiting_model","old":"idle","protocol_version":1,"reason":"user message","seq":4,"session_id":"ses_01JDV5Q8K0000000000000000A","ts":"2026-11-28T12:00:00.750000Z","type":"state.changed"}
```

## Events: context

### `context.budget_updated`

The context budget was recomputed (normally once per model request).

| Field | Type | Required | Description |
|---|---|---|---|
| `window_tokens` | integer | yes | Size of the model's context window. |
| `prefix_tokens` | integer | yes | Tokens used by the frozen prompt prefix. |
| `history_tokens` | integer | yes | Tokens used by the conversation history. |
| `history_budget_tokens` | integer | yes | Tokens the history may use. |

```json
{"history_budget_tokens":33000,"history_tokens":1200,"prefix_tokens":4800,"protocol_version":1,"seq":5,"session_id":"ses_01JDV5Q8K0000000000000000A","ts":"2026-11-28T12:00:01.000000Z","type":"context.budget_updated","window_tokens":49152}
```

### `context.mask_applied`

Old tool results were replaced by one-line stubs (tier 1).

| Field | Type | Required | Description |
|---|---|---|---|
| `masked_results` | integer | yes | Number of tool results masked. |
| `tokens_before` | integer | yes | History tokens before masking. |
| `tokens_after` | integer | yes | History tokens after masking. |

```json
{"masked_results":14,"protocol_version":1,"seq":25,"session_id":"ses_01JDV5Q8K0000000000000000A","tokens_after":12500,"tokens_before":21000,"ts":"2026-11-28T12:00:06.000000Z","type":"context.mask_applied"}
```

### `context.compaction_started`

Compaction of the history began (tier 2).

| Field | Type | Required | Description |
|---|---|---|---|
| `trigger` | string | yes | `"threshold"`, `"context_exceeded"` or `"manual"`. |
| `tokens_before` | integer | yes | History tokens before compaction. |

```json
{"protocol_version":1,"seq":26,"session_id":"ses_01JDV5Q8K0000000000000000A","tokens_before":27000,"trigger":"threshold","ts":"2026-11-28T12:00:06.250000Z","type":"context.compaction_started"}
```

### `context.compaction_progress`

A running compaction moved on (tier 2). Published between `context.compaction_started` and the event that ends the compaction, so a front end can show what the harness is doing while the model writes the handoff summary: once per phase and, during `summarising`, again every time the summary has grown by about a hundred tokens. The summary request is the harness's own model call; it has no `model.*` events.

| Field | Type | Required | Description |
|---|---|---|---|
| `phase` | string | yes | `"preparing"` (the pre-compaction hook runs), `"summarising"` (the model writes the summary) or `"rebuilding"` (the new history is put together). |
| `summary_tokens` | integer | no | Estimated tokens of the summary received so far. |
| `detail` | string \| null | no | Optional human-readable note, e.g. `"reduced history"` when the model is shown less than the whole history. |

```json
{"detail":null,"phase":"summarising","protocol_version":1,"seq":37,"session_id":"ses_01JDV5Q8K0000000000000000A","summary_tokens":600,"ts":"2026-11-28T12:00:09.000000Z","type":"context.compaction_progress"}
```

### `context.compaction_completed`

Compaction finished and the history was rebuilt.

| Field | Type | Required | Description |
|---|---|---|---|
| `tokens_before` | integer | yes | History tokens before compaction. |
| `tokens_after` | integer | yes | History tokens after compaction. |
| `summary_tokens` | integer | yes | Size of the handoff summary. |
| `duration_ms` | integer | yes | How long compaction took. |

```json
{"duration_ms":41000,"protocol_version":1,"seq":27,"session_id":"ses_01JDV5Q8K0000000000000000A","summary_tokens":1400,"tokens_after":16000,"tokens_before":27000,"ts":"2026-11-28T12:00:06.500000Z","type":"context.compaction_completed"}
```

### `context.compaction_failed`

Compaction failed; the history is unchanged.

| Field | Type | Required | Description |
|---|---|---|---|
| `reason` | string | yes | Human-readable reason. |
| `consecutive_failures` | integer | yes | Failed compactions in a row, this one included. |

```json
{"consecutive_failures":1,"protocol_version":1,"reason":"summary request timed out","seq":28,"session_id":"ses_01JDV5Q8K0000000000000000A","ts":"2026-11-28T12:00:06.750000Z","type":"context.compaction_failed"}
```

## Events: approvals

### `approval.requested`

The harness needs a person to decide something.

| Field | Type | Required | Description |
|---|---|---|---|
| `approval_id` | string | yes | Id of the request; `approval.resolved` carries the same value. |
| `kind` | string | yes | What is asked: `"tool_call"`, `"memory_write"`, `"plugin_install"` and so on. |
| `summary` | string | yes | One line describing the action. |
| `payload` | object | no | The exact action to be approved, as JSON data. For a tool call: `name`, the unchanged `arguments`, and the `rule` and `reason` that make the policy ask; in a tainted session also `taint` (`kind`, `name`, `detail`, `tool_call_id` of what tainted it): only a person's answer settles such a request, and it counts for that one call. |
| `tool_call_id` | string \| null | no | The tool call this is about, if any. |

```json
{"approval_id":"apr_1","kind":"tool_call","payload":{"command":"pytest -q"},"protocol_version":1,"seq":14,"session_id":"ses_01JDV5Q8K0000000000000000A","summary":"bash: pytest -q","tool_call_id":"call_01JDV5Q8K0000000000000000C","ts":"2026-11-28T12:00:03.250000Z","type":"approval.requested"}
```

### `approval.resolved`

An approval request was answered.

| Field | Type | Required | Description |
|---|---|---|---|
| `approval_id` | string | yes | Id of the request. |
| `decision` | `"approved"` \| `"denied"` | yes | `"approved"` or `"denied"`. |
| `by` | string | yes | Who decided: `"user"`, `"policy"`, `"timeout"`, `"interrupt"` (the turn was interrupted while waiting) or `"error"` (the approval gate failed). |
| `reason` | string \| null | no | Optional human-readable reason. |

```json
{"approval_id":"apr_1","by":"user","decision":"approved","protocol_version":1,"reason":null,"seq":15,"session_id":"ses_01JDV5Q8K0000000000000000A","ts":"2026-11-28T12:00:03.500000Z","type":"approval.resolved"}
```

### `policy.mode_changed`

The permission mode or the guardrails master switch was set or changed. Published once with the starting state (`previous` is `null`; in a session it follows `session.started` and precedes the policy's first decision) and again on every change, so a front end can always show the current state. While `guardrails` is `"off"` every action is allowed without asking, and a front end shows a persistent "GUARDRAILS OFF" indicator; a `warning` with code `guardrails.off` is published as well, and each `tool.approved` carries `by: "guardrails_off"`.

| Field | Type | Required | Description |
|---|---|---|---|
| `mode` | string | yes | The permission mode now in force: `"default"`, `"accept-edits"` or `"plan"`. |
| `guardrails` | `"on"` \| `"off"` | yes | `"on"`, or `"off"` when the master switch lets every action through without asking. |
| `previous` | string \| null | no | The mode before the change; `null` for the first event. |
| `previous_guardrails` | `"on"` \| `"off"` \| null | no | The guardrails state before the change; `null` for the first event. |
| `by` | string | yes | Who set it: `"config"` (start-up) or `"user"`. |

```json
{"by":"config","guardrails":"on","mode":"default","previous":null,"previous_guardrails":null,"protocol_version":1,"seq":38,"session_id":"ses_01JDV5Q8K0000000000000000A","ts":"2026-11-28T12:00:09.250000Z","type":"policy.mode_changed"}
```

### `session.tainted`

The session read content that someone else wrote: the output of a web or fetch tool, of an MCP server the user has not marked trusted, of a shell command that fetched network content, or a workspace marked untrusted (see `docs/PERMISSIONS.md`, "Tainted sessions"). Published once per session, when it becomes tainted, or at the start of a session that is tainted already. Taint is never cleared within a session. While it is `gated`, every always-ask action needs a person's answer (no session approval, `relax` entry or allow rule stands in for it, and a run where nobody can be asked denies it) and memory writes go to the approval inbox. With guardrails off it is tracked but not `gated`.

| Field | Type | Required | Description |
|---|---|---|---|
| `source_kind` | string | yes | `"tool"`, `"mcp"`, `"shell_network"`, `"workspace"`, `"memory_inbox"` (a read of `.agent/inbox`) or `"tampering"` (a protected file changed without leave). |
| `source` | string | yes | The tool (`mcp__github__get_issue`, `bash`) or the workspace. |
| `detail` | string | yes | Why, in words. |
| `tool_call_id` | string \| null | no | The tool call whose result brought the content, if any. |
| `inherited` | boolean | no | Whether the taint was carried over from the stored session (resume, fork). Default `false`. |
| `gated` | boolean | no | Whether the guardrails act on it (`false` with guardrails off). Default `true`. |

```json
{"detail":"output of the MCP server 'github', which is not marked trusted","gated":true,"inherited":false,"protocol_version":1,"seq":42,"session_id":"ses_01JDV5Q8K0000000000000000A","source":"mcp__github__get_issue","source_kind":"mcp","tool_call_id":"call_01JDV5Q8K0000000000000000C","ts":"2026-11-28T12:00:10.250000Z","type":"session.tainted"}
```

## Events: memory

### `memory.written`

The harness wrote a memory file under `.agent/`.

| Field | Type | Required | Description |
|---|---|---|---|
| `path` | string | yes | Path of the file, relative to the workspace. |
| `kind` | string | yes | `"note"`, `"index"`, `"progress"`, `"task"` or `"log"`. |
| `bytes_written` | integer | yes | Size of the content written. |
| `quarantined` | boolean | no | Whether the write went to the approval inbox because the session is tainted. |

```json
{"bytes_written":512,"kind":"progress","path":".agent/progress.md","protocol_version":1,"quarantined":false,"seq":29,"session_id":"ses_01JDV5Q8K0000000000000000A","ts":"2026-11-28T12:00:07.000000Z","type":"memory.written"}
```

## Events: goals

A goal (`docs/DESIGN.md` section 12a) has an event stream of its own, written by its supervisor to `<home>/goals/<workspace id>/<goal id>/events.jsonl` and followed by `atrox goal watch`. On that stream the envelope's `session_id` is the **goal id** (`goal_…`), and `seq` continues across supervisor restarts. Besides the four types below it carries `state.changed` (machine `goal`, one per transition, with the same `old`/`new` values as `goal.progress`) and `warning` events with the codes `goal.definition_changed` (the workspace copy of the goal files differs from the approved one; the approved copy is used and the workspace copy restored), `goal.approved`, `goal.backoff`, `goal.session_failed`, `goal.waiting_for_infrastructure` (an outage of the model server or the sandbox, or a verifier that could not run: `details` has `attempt`, `problem` and `wait_s`), `goal.infrastructure_back`, `goal.infrastructure_gave_up` (the wall-clock budget ran out while waiting), `goal.model_restart`, `goal.model_restarted`, `goal.model_restart_failed` and `goal.model_restart_skipped` (the `[watchdog] restart_command`, see `docs/RELIABILITY.md`), `goal.housekeeping` and `goal.housekeeping_failed` (the automatic clean-up), `goal.mirror_failed` and `goal.audit_failed`. The stream is rotated past `[hygiene] goal_events_max_bytes` (the older part moves to `events.1.jsonl`); `seq` goes on, and a reader whose offset is past the end of the file starts again from its beginning. Each work session is an ordinary session with a stream and trace of its own.

### `goal.started`

A goal supervisor began (or resumed) running a goal.

| Field | Type | Required | Description |
|---|---|---|---|
| `goal_id` | string | yes | Id of the goal. |
| `objective` | string | yes | The goal's title. |
| `status` | string \| null | no | The state the goal was in when the supervisor took it up. |

```json
{"goal_id":"goal_01JDV5Q8K0000000000000000D","objective":"Make the test suite pass","protocol_version":1,"seq":2,"session_id":"ses_01JDV5Q8K0000000000000000A","status":"active","ts":"2026-11-28T12:00:00.250000Z","type":"goal.started"}
```

### `goal.progress`

A goal changed status: one event per transition of its state machine. `failed` is final except after a budget ran out: `atrox goal extend` moves the goal from `failed` back to `active`.

| Field | Type | Required | Description |
|---|---|---|---|
| `goal_id` | string | yes | Id of the goal. |
| `status` | string | yes | The new status: `"draft"`, `"active"`, `"working"`, `"sleeping"`, `"waiting_on_job"`, `"verifying"`, `"paused"`, `"blocked"`, `"completed"`, `"failed"` or `"cancelled"`. |
| `detail` | string \| null | no | Why, in a line. |
| `previous` | string \| null | no | The status before. |
| `work_session_id` | string \| null | no | The work session concerned, if any. |
| `sessions` | integer | no | Work sessions started so far. |
| `tokens` | integer | no | Tokens spent so far, over all sessions. |

```json
{"detail":"session 2 claims completion","goal_id":"goal_01JDV5Q8K0000000000000000D","previous":"working","protocol_version":1,"seq":30,"session_id":"ses_01JDV5Q8K0000000000000000A","sessions":2,"status":"verifying","tokens":48210,"ts":"2026-11-28T12:00:07.250000Z","type":"goal.progress","work_session_id":null}
```

### `goal.verified`

The supervisor ran the goal's approved `verify.sh` in the sandbox. Only a pass completes a goal.

| Field | Type | Required | Description |
|---|---|---|---|
| `goal_id` | string | yes | Id of the goal. |
| `passed` | boolean | yes | Exit status 0 within the time limit. |
| `exit_code` | integer \| null | no | The exit status; `null` if it did not run to an exit. |
| `duration_ms` | integer | no | How long it ran. |
| `timed_out` | boolean | no | Whether it was stopped at its time limit. |
| `output` | string | no | The end of its output (at most 4000 characters); the whole output is kept under the goal's directory. |
| `error` | string \| null | no | Why it could not run at all (the sandbox is down), if so. |
| `sha256` | string | no | Hash of the script that ran: the approved copy. |

```json
{"duration_ms":8200,"error":null,"exit_code":1,"goal_id":"goal_01JDV5Q8K0000000000000000D","output":"FAILED tests/test_calc.py::test_add - assert -1 == 5","passed":false,"protocol_version":1,"seq":46,"session_id":"ses_01JDV5Q8K0000000000000000A","sha256":"9f2c1e0b7d3a4c5e6f708192a3b4c5d6e7f8091a2b3c4d5e6f708192a3b4c5d6","timed_out":false,"ts":"2026-11-28T12:00:11.250000Z","type":"goal.verified"}
```

### `goal.ended`

A goal supervisor stopped running a goal.

| Field | Type | Required | Description |
|---|---|---|---|
| `goal_id` | string | yes | Id of the goal. |
| `outcome` | string | yes | The goal's status then: `"completed"`, `"blocked"`, `"failed"`, `"cancelled"` or `"paused"`; `"stopped"` if the supervisor stopped while the goal could still run (`atrox goal resume` carries on). |
| `detail` | string \| null | no | Optional human-readable detail. |

```json
{"detail":null,"goal_id":"goal_01JDV5Q8K0000000000000000D","outcome":"completed","protocol_version":1,"seq":34,"session_id":"ses_01JDV5Q8K0000000000000000A","ts":"2026-11-28T12:00:08.250000Z","type":"goal.ended"}
```

## Events: steering

A person can talk to the agent while it works. *Inject* delivers a message at the next safe point of the running turn (before the next model request, never between a tool call and its result). *Queue* holds a message until the current turn is over and then starts a new turn with it. *Interrupt* cancels the running model request or tool call; every tool call that was open gets a result (`"Cancelled by user."` for the ones that did not finish), so the history stays valid, and the turn ends with reason `"interrupted"`.

### `steering.queued`

A message for the agent was accepted while it may be busy.

| Field | Type | Required | Description |
|---|---|---|---|
| `mode` | `"inject"` \| `"queue"` | yes | `"inject"` (deliver at the next safe point of the running turn) or `"queue"` (start a new turn with it after the current one). |
| `text` | string | yes | The message. |
| `pending` | integer | yes | Messages of this mode waiting to be delivered, this one included. |

```json
{"mode":"inject","pending":1,"protocol_version":1,"seq":22,"session_id":"ses_01JDV5Q8K0000000000000000A","text":"Use pytest -x.","ts":"2026-11-28T12:00:05.250000Z","type":"steering.queued"}
```

### `steering.delivered`

A steering message reached the conversation: it is now part of the history.

| Field | Type | Required | Description |
|---|---|---|---|
| `mode` | `"inject"` \| `"queue"` | yes | `"inject"` or `"queue"`, as in `steering.queued`. |
| `turn_id` | string | yes | The turn the message became part of (for `"queue"`: the turn it started). |
| `text` | string | yes | The message. |

```json
{"mode":"inject","protocol_version":1,"seq":23,"session_id":"ses_01JDV5Q8K0000000000000000A","text":"Use pytest -x.","ts":"2026-11-28T12:00:05.500000Z","turn_id":"turn_01JDV5Q8K0000000000000000B","type":"steering.delivered"}
```

### `interrupt.requested`

Someone asked the agent to stop what it is doing (Esc in the TUI). Published once per turn, however often it is asked.

| Field | Type | Required | Description |
|---|---|---|---|
| `turn_id` | string | yes | Id of the turn that is interrupted. |
| `during` | string | yes | What was running: `"model"`, `"tools"` or `"approval"`. |
| `reason` | string \| null | no | Optional human-readable cause. |

```json
{"during":"tools","protocol_version":1,"reason":"user pressed Esc","seq":24,"session_id":"ses_01JDV5Q8K0000000000000000A","ts":"2026-11-28T12:00:05.750000Z","turn_id":"turn_01JDV5Q8K0000000000000000B","type":"interrupt.requested"}
```

## Events: hooks

Hooks are commands the user configures (Claude Code's `hooks` settings shape) that ATROX runs on the host at points of the session: before and after a tool call, when a prompt is submitted, when the session starts and ends, when the model wants to stop, before a compaction and when an approval is requested. Each command run is a `hook.started` and a `hook.completed`; when the hooks of one event change what happens, a `hook.blocked` follows. `hook_event` uses the Claude Code event names (`PreToolUse`, `PostToolUse`, `PostToolUseFailure`, `UserPromptSubmit`, `SessionStart`, `SessionEnd`, `Stop`, `PreCompact`, `Notification`). Every hook decision is also written to the audit log.

### `hook.started`

A lifecycle hook command was started on the host.

| Field | Type | Required | Description |
|---|---|---|---|
| `hook_event` | string | yes | The hook event, e.g. `"PreToolUse"`. |
| `hook_id` | string | yes | Where the hook is defined: `<scope>:<event>[group][index]`, scope `user` or `project`. |
| `command` | string | yes | The command as configured, `${VAR}` references unexpanded. |
| `tool_call_id` | string \| null | no | The tool call the hook is about (tool events only). |

```json
{"command":"python3 ~/.atrox/hooks/no_push.py","hook_event":"PreToolUse","hook_id":"user:PreToolUse[0][0]","protocol_version":1,"seq":39,"session_id":"ses_01JDV5Q8K0000000000000000A","tool_call_id":"call_01JDV5Q8K0000000000000000C","ts":"2026-11-28T12:00:09.500000Z","type":"hook.started"}
```

### `hook.completed`

A lifecycle hook command finished, failed or was stopped.

| Field | Type | Required | Description |
|---|---|---|---|
| `hook_event` | string | yes | As in `hook.started`. |
| `hook_id` | string | yes | As in `hook.started`. |
| `status` | string | yes | `"success"` (exit 0), `"blocking"` (exit 2), `"error"` (another exit status, unreadable JSON output, a command that could not be started) or `"timeout"`. |
| `exit_code` | integer \| null | no | The exit status; `null` if the hook did not exit on its own. |
| `duration_ms` | integer | yes | Wall-clock time of the run. |
| `message` | string \| null | no | What went wrong, or the hook's standard error after exit 2; bounded. |
| `system_message` | string \| null | no | `systemMessage` from the hook's JSON output, meant for the user; bounded. |
| `tool_call_id` | string \| null | no | As in `hook.started`. |

```json
{"duration_ms":140,"exit_code":2,"hook_event":"PreToolUse","hook_id":"user:PreToolUse[0][0]","message":"pushing is not allowed from this machine","protocol_version":1,"seq":40,"session_id":"ses_01JDV5Q8K0000000000000000A","status":"blocking","system_message":null,"tool_call_id":"call_01JDV5Q8K0000000000000000C","ts":"2026-11-28T12:00:09.750000Z","type":"hook.completed"}
```

### `hook.blocked`

The hooks of one event decided something that changes what the harness does.

| Field | Type | Required | Description |
|---|---|---|---|
| `hook_event` | string | yes | As in `hook.started`. |
| `decision` | string | yes | `"deny"` (a tool call is refused), `"ask"` (a tool call needs a person), `"block"` (a prompt, a compaction or the end of the turn is held back, or a tool result carries the hook's feedback) `"update_input"` (a tool call's arguments were replaced; they are checked and decided again) or `"stop"` (`continue: false`: the turn ends with reason `hook_stopped`). |
| `reason` | string | yes | The reason, as the model or the user is told; bounded. |
| `hook_ids` | array of string | no | The hooks that decided it. |
| `tool_call_id` | string \| null | no | The tool call concerned (tool events only). |

```json
{"decision":"deny","hook_event":"PreToolUse","hook_ids":["user:PreToolUse[0][0]"],"protocol_version":1,"reason":"pushing is not allowed from this machine","seq":41,"session_id":"ses_01JDV5Q8K0000000000000000A","tool_call_id":"call_01JDV5Q8K0000000000000000C","ts":"2026-11-28T12:00:10.000000Z","type":"hook.blocked"}
```

## Events: subagents

A tool call can hand work to a **subagent**: a session of its own, with a fresh context, that runs while the call runs and whose answer becomes the call's result. Subagents are read-only helpers: `explore` (`atrox.engine.explore`), which investigates the workspace and returns a short report, and the read-only agents of installed plugins (`atrox.engine.agents`), run through the `agent` tool with the same machinery.

The subagent has its own `session_id`, its own `seq` numbering and its own session file. Its `session.started` names the session that started it in `parent_session_id`, with `parent_relation: "subagent"`. Its events reach the parent's stream wrapped in `subagent.event`, between a `subagent.started` and a `subagent.ended` of the parent, so the parent's stream keeps one `session_id` and one gap-free `seq`, and a reader that does not know these types skips the whole nested stream. To show the subagent nested under its tool call, group by `tool_call_id` and decode each `envelope` as a line of its own. Stream deltas and `state.changed` events of the subagent are not passed on; its `model.response_complete` and `tool.*` events carry the same content. So the inner `seq` of the wrapped envelopes has gaps (they are the subagent's own numbers, increasing but not consecutive); order the nested stream by it, and do not count its gaps as missed events.

Subagents never nest: a subagent has no tool that starts another one. On a single-slot local model server they run one at a time, while the parent waits (`explore.concurrency`, 1 by default).

### `subagent.started`

A subagent began work for a tool call of this session.

| Field | Type | Required | Description |
|---|---|---|---|
| `tool_call_id` | string \| null | no | The call of this session the subagent works for. |
| `child_session_id` | string | yes | The subagent's session. |
| `agent` | string | yes | Which subagent: `"explore"`, or a plugin agent's `<plugin>:<agent>` name. |
| `task` | string | yes | What it was asked to do; bounded. |

```json
{"agent":"explore","child_session_id":"ses_01JDV5Q8K0000000000000000F","protocol_version":1,"seq":43,"session_id":"ses_01JDV5Q8K0000000000000000A","task":"Where is the retry delay configured?","tool_call_id":"call_01JDV5Q8K0000000000000000E","ts":"2026-11-28T12:00:10.500000Z","type":"subagent.started"}
```

### `subagent.event`

An event of a running subagent, passed on so front ends can show it nested.

| Field | Type | Required | Description |
|---|---|---|---|
| `tool_call_id` | string \| null | no | The call of this session the subagent works for. |
| `child_session_id` | string | yes | The subagent's session. |
| `envelope` | object | yes | The subagent's event as one wire object (this protocol, with the subagent's `session_id`, `seq` and `ts`). A free JSON field: decode it with the same rules as a line. |

```json
{"child_session_id":"ses_01JDV5Q8K0000000000000000F","envelope":{"arguments":{"pattern":"retry"},"name":"grep","protocol_version":1,"routed_name":null,"seq":4,"session_id":"ses_01JDV5Q8K0000000000000000F","tool_call_id":"call_1","ts":"2026-11-28T12:00:10.400000Z","turn_id":"turn_01JDV5Q8K0000000000000000G","type":"tool.requested"},"protocol_version":1,"seq":44,"session_id":"ses_01JDV5Q8K0000000000000000A","tool_call_id":"call_01JDV5Q8K0000000000000000E","ts":"2026-11-28T12:00:10.750000Z","type":"subagent.event"}
```

### `subagent.ended`

A subagent finished; its report is about to become the tool call's result (`tool.completed` follows).

| Field | Type | Required | Description |
|---|---|---|---|
| `tool_call_id` | string \| null | no | The call of this session the subagent worked for. |
| `child_session_id` | string | yes | The subagent's session. |
| `agent` | string | yes | As in `subagent.started`. |
| `reason` | string | yes | How its work ended: the subagent's `turn.ended` reason (`completed`, `step_limit`, `token_limit`, `time_limit`, `denial_limit`, `context_overflow`, `provider_unavailable`, `error` ...), or `interrupted` when the call was cancelled. |
| `steps` | integer | no | Model requests it made. |
| `tool_calls` | integer | no | Tool calls it ran. |
| `input_tokens` | integer | no | Prompt tokens it used, summed over its requests. |
| `output_tokens` | integer | no | Output tokens it used, summed over its requests. |
| `report_tokens` | integer | no | Estimated size of the report handed back; 0 if there is none. |
| `truncated` | boolean | no | Whether the harness cut the report to `explore.report_max_tokens`. |
| `duration_ms` | integer | no | How long it worked. |

```json
{"agent":"explore","child_session_id":"ses_01JDV5Q8K0000000000000000F","duration_ms":64000,"input_tokens":21000,"output_tokens":900,"protocol_version":1,"reason":"completed","report_tokens":310,"seq":45,"session_id":"ses_01JDV5Q8K0000000000000000A","steps":4,"tool_call_id":"call_01JDV5Q8K0000000000000000E","tool_calls":5,"truncated":false,"ts":"2026-11-28T12:00:11.000000Z","type":"subagent.ended"}
```

## Events: diagnostics

### `loop_guard.triggered`

The loop guard saw the agent repeating itself.

| Field | Type | Required | Description |
|---|---|---|---|
| `turn_id` | string | yes | Id of the turn. |
| `kind` | string | yes | What repeated: `"identical_call"`, `"identical_error"` or `"repeated_text"`. |
| `count` | integer | yes | How many repetitions were seen. |
| `action` | string | yes | What the guard did: `"nudge"` (told the model to try something else) or `"stop"` (ended the turn). |

```json
{"action":"nudge","count":3,"kind":"identical_call","protocol_version":1,"seq":21,"session_id":"ses_01JDV5Q8K0000000000000000A","ts":"2026-11-28T12:00:05.000000Z","turn_id":"turn_01JDV5Q8K0000000000000000B","type":"loop_guard.triggered"}
```

### `warning`

Something unexpected happened that the harness handled.

Codes published by the agent loop: `engine.recovery_nudge` (a response had no answer and no tool call; the model was asked again), `engine.verify_nudge` (the model finished after editing files without checking them and was reminded once), `engine.constrained_retry` (repeated unusable calls of one tool; the next response is constrained to a valid call), `engine.constrained_unsupported` (the server refused such a request; not tried again in this session), `engine.reasoning_budget` (a response reasoned past its budget or degenerated and was stopped; `details` has `kind` — `"tokens"`, `"seconds"`, `"repetition"` or `"degenerate"` —, `reasoning_tokens` (estimated), `seconds`, `effort` and `retry_effort` (the effort the same request is sent again with, or `null` when there is none lower and the model gets a note instead) and `retries`), `session.tools_changed` (a resumed session runs with other tools than it was started with), `memory.failed` (a memory file could not be read or written; the turn went on), `memory.invalid_notes` (at session start: files in `.agent/notes/` do not parse and are left out of the index) and `memory.handoff_fallback` (the model's `progress.md` update was missing or unusable, so the harness wrote the entry from the action log).

Codes published by the composition root (`atrox.app`) at the start of a session's first turn, for things found while the session was being set up: `config.ignored_setting` (a security-sensitive setting of an untrusted project file was not applied; `details` has `key`, `source`, `reason`), `guardrails.off` (guardrails are switched off for this session), `sandbox.host` (commands run on the host, without the sandbox), `provider.model_not_listed`, `provider.model_not_loaded`, `context.window_lowered` (the configured context window is larger than the one the model is loaded with; `details` has `configured` and `loaded`), `session.torn_line`, `session.workspace_changed` and `session.model_changed` (a resumed session continues after a crash, in another directory, or with another model).

Codes published by the session's standard extensions (`atrox.app`; found while the session starts they appear at the start of its first turn, later ones at once): `memory.unavailable` (the workspace's `.agent/` directory cannot be used; the session runs without memory), `instructions.problem` (a project instruction file was passed over or cut; `details` has `path`), `skills.pending_trust` (project skills were not loaded because the project is not trusted; `details` has `skills`), `skills.problem` (a skill was skipped or loaded with a caveat; `details` has `skill`, `source`, `skipped`), `skills.discovery_timeout`, `mcp.config_problem` (an MCP server file or definition could not be used; `details` has `server`, `source`), `mcp.pending_trust` (servers defined by the project were not started because the user has not approved them, or their definition changed since; `details` has `servers` and `changed`), `mcp.server_failed` and `mcp.server_slow` (a server could not be connected, or was still connecting when the session stopped waiting for it; `details` has `server`), `mcp.tool_rejected` (a server's tool definition was refused), the tool catalogue's `tools.added`, `tools.removed`, `tools.restored`, `tools.definition_changed` (`details` has `approved_hash` and `definition_hash`) and `tools.definition_approved` (the tools of an MCP server changed during the session; noticed at the next `tool_search` or routed call), `snapshots.unavailable` (no snapshots are taken in this session, so `atrox undo` cannot restore its steps) and `snapshots.failed` (the snapshot before one write step failed; the step ran and cannot be undone; `details` has `tool` and `tool_call_id`). The connection of each MCP server is a state machine named `mcp:<server>`; its changes are `state.changed` events.

Codes published by the context layer: `context.cache_break` (the server reported fewer cached prompt tokens than the previous request had, with no masking or compaction in between: something changed the earlier prompt or the server lost its state; `details` has `prompt_tokens`, `cached_tokens`, `processed_tokens` and `previous_prompt_tokens`), `context.prompt_shrank` (the server counted a much smaller prompt although nothing was removed: it may be truncating; both compare the turn's own requests only, purpose `"turn"`), `context.nothing_to_compact` (a compaction asked for with `/compact` was not run, without a model request, because it cannot help: the history is too short for a summary to make it smaller, or what must be kept is already over the target; `details.tokens`), `context.pre_compaction_hook_failed` (the hook raised or timed out; compaction went on), `context.mask_rejected` (a masked history was not valid and was not applied) and `context.events_missed`. LM Studio reports no cached tokens, so `context.cache_break` can only appear with servers that do (llama-server, hosted APIs).

| Field | Type | Required | Description |
|---|---|---|---|
| `code` | string | yes | Stable machine-readable code, e.g. `"provider.retry"`. |
| `message` | string | yes | Human-readable message. |
| `details` | object | no | Extra JSON data. |

```json
{"code":"provider.retry","details":{"attempt":2},"message":"model server returned 503, retrying","protocol_version":1,"seq":31,"session_id":"ses_01JDV5Q8K0000000000000000A","ts":"2026-11-28T12:00:07.500000Z","type":"warning"}
```

### `error`

An operation failed.

Codes published while a headless run waits for the model server (`[watchdog] interactive_wait_s`; `details` has `attempt`, `problem` and `wait_s`): `model.waiting`, `model.restart`, `model.restarted`, `model.restart_failed`, `model.restart_skipped`, `model.back` and `model.gave_up`. Codes published by the agent loop: `provider.unavailable`, `provider.error`, `context.length_exceeded`, `tool.crashed` (a tool raised instead of returning an error result; the model got an error result and the turn went on) and `engine.internal` (a bug below the loop; the turn ended with reason `"error"`). `context.length_exceeded` is also published when the harness itself refuses to send a history that is over the limit. Codes published around the context tiers: `context.mask_failed` (the masker raised; the history was left as it was) and `context.compaction_stopped` (compaction failed twice in a row and is only tried again when the context is full; `details.consecutive_failures`).

The composition root publishes `trace.failed` when the session's tracer stopped (disk full, for example); the session itself goes on.

Headless mode (`atrox -p --format jsonl`) writes exactly one `error` line, with `fatal: true`, when no session could be started (exit code 2): `startup.config` (the configuration or the trust store cannot be used), `startup.provider` (the model server is not reachable or has no model), `startup.sandbox` (Docker is missing or the sandbox did not start), `startup.session` (the session to continue does not exist, is damaged or is open elsewhere) or `startup.failed` (anything else, such as an unwritable home directory). No session exists then: the line has a `session_id` of its own and `seq` 1, and it is in no trace.

| Field | Type | Required | Description |
|---|---|---|---|
| `code` | string | yes | Stable machine-readable code, e.g. `"provider.unavailable"`. |
| `message` | string | yes | Human-readable message. |
| `error_type` | string \| null | no | Name of the exception class, if an exception caused it. |
| `fatal` | boolean | no | Whether the session cannot continue. |
| `details` | object | no | Extra JSON data. |

```json
{"code":"provider.unavailable","details":{},"error_type":"ProviderUnavailable","fatal":true,"message":"model server is not reachable","protocol_version":1,"seq":32,"session_id":"ses_01JDV5Q8K0000000000000000A","ts":"2026-11-28T12:00:07.750000Z","type":"error"}
```

## Events: trace marker

### `trace.truncated`

A trace file reached its size cap; no further events were written to it.

Written by the tracer as the last line of a trace file. It is never published on the bus. Its `seq` and `ts` are those of the first event left out.

| Field | Type | Required | Description |
|---|---|---|---|
| `limit_bytes` | integer | yes | The size cap that was reached. |

```json
{"limit_bytes":268435456,"protocol_version":1,"seq":36,"session_id":"ses_01JDV5Q8K0000000000000000A","ts":"2026-11-28T12:00:08.750000Z","type":"trace.truncated"}
```

## Nested objects

`content` in `model.response_complete` is an array of content parts, in the order the model produced them. Each part is an object with a `type`: `{"type":"text","text":…}`, `{"type":"reasoning","text":…,"signature":…,"redacted_data":…}` (`signature` and `redacted_data` are opaque provider tokens that go back to the provider unchanged, or `null`) or a [`ToolCallPart`](#toolcallpart) (`"type":"tool_call"`). A part of any other type is passed through unchanged.

### `ToolCallPart`

A request by the model to run a tool.

| Field | Type | Required | Description |
|---|---|---|---|
| `type` | `"tool_call"` | no | Tag of this part kind. |
| `id` | string | yes | Call id; the answering `ToolMessage` carries the same value. |
| `name` | string | yes | Name of the tool. |
| `arguments` | string | yes | The arguments exactly as the model wrote them (normally a JSON object as text). |
| `parsed` | object \| null | no | `arguments` parsed into an object, or `null` if they could not be parsed (the engine then feeds the parse error back to the model). `parsed` is what the tool runs with and `arguments` is what is replayed; after tool-call repair the two differ on purpose, so nothing checks that they agree. |

### `Usage`

Token counts reported for one model call. `null` means "not reported".

| Field | Type | Required | Description |
|---|---|---|---|
| `input_tokens` | integer \| null | no | Prompt tokens, cached ones included. |
| `output_tokens` | integer \| null | no | Generated tokens, reasoning included. |
| `cached_input_tokens` | integer \| null | no | Prompt tokens served from the provider's cache. |
| `reasoning_tokens` | integer \| null | no | Generated tokens spent on reasoning. |
| `cache_creation_input_tokens` | integer \| null | no | Prompt tokens written to the provider's cache by this call (hosted providers bill these at a different rate). |

### `ModelTimings`

How long one model request took. `null` means "not measured / not reported".

| Field | Type | Required | Description |
|---|---|---|---|
| `total_ms` | integer | yes | Time from sending the request to the end of the response. |
| `first_token_ms` | integer \| null | no | Time from sending the request to the first streamed token. |
| `server_prompt_ms` | integer \| null | no | Prompt-processing time reported by the model server. |
| `server_generation_ms` | integer \| null | no | Generation time reported by the model server. |

## Trace files

The tracer (`atrox.tracing.Tracer`) is an ordinary subscriber that writes two files per session into the trace directory:

- `<session_id>.jsonl`: the event stream exactly as specified above, one line per event in `seq` order. Read it with `atrox.tracing.read_trace`.
- `<session_id>.metrics.jsonl`: derived metrics, one JSON object per line in the same canonical form. These lines are **not** protocol events (no `seq`, `ts` or `type`); they have a `record` field instead.

Rules for the event file:

- It is append-only. A resumed session appends to the same file.
- A reader must ignore a final line that does not end in `\n`: it was torn by a crash in mid-write. The tracer removes such a line before it appends to an existing file.
- It has a size cap (256 MiB by default). The first event that does not fit is replaced by a [`trace.truncated`](#tracetruncated) line and nothing is ever written after it, also not when the session is resumed. The file is therefore at most the cap plus one marker line. Metrics keep being written.
- If the bus had to merge or drop deltas for the tracer, the file has gaps in `seq` and the session record says how many events are missing (`missed_events`).
- An event that cannot be serialised (for example text holding a lone surrogate) is replaced, under the same `seq`, by an [`error`](#error) line with code `trace.unencodable_event`.

Durability: complete lines are handed to the operating system after every batch, so a process crash loses nothing that was written. By default the files are forced to disk (`fsync`) at the end of every turn and session, after a fatal error, and on close; this is configurable (`FsyncPolicy`: `turn`, `always`, `never`).

### Metrics records

A line with `"record":"turn"` is written when a turn ends (or, with `"complete":false`, when the tracer stops while a turn is open). One line with `"record":"session"` is written when the tracer closes; a resumed session gets one per run, each covering that run only. Both also carry `session_id`. Metrics are computed from lifecycle events only, so merged or dropped deltas do not change them. Ratios and rates are the only floats (`cache_hit_ratio` rounded to 4 digits, `tokens_per_second` to 2).

Fields of both kinds of line:

| Field | Type | Required | Description |
|---|---|---|---|
| `requests` | integer | yes | Model requests made (retries included). |
| `input_tokens` | integer | yes | Prompt tokens, cached ones included. |
| `output_tokens` | integer | yes | Generated tokens, reasoning included. |
| `cached_input_tokens` | integer | yes | Prompt tokens served from the model server's cache. |
| `reasoning_tokens` | integer | yes | Generated tokens spent on reasoning. |
| `cache_hit_ratio` | number \| null | yes | Cached over input tokens, counting only requests that reported both; `null` when none did. A sudden drop means the prompt prefix changed. |
| `generation_ms` | integer | yes | Time spent generating: per request the server-reported generation time, else total time minus time to first token; a request that reported neither adds nothing. |
| `tokens_per_second` | number \| null | yes | Output tokens per second of generation time, counting only requests that reported both; `null` when none did. |
| `tool_calls` | integer | yes | Tool calls requested by the model. |
| `tool_errors` | integer | yes | Tool calls that completed with `is_error`. |
| `tool_denials` | integer | yes | Tool calls refused by policy or the user. |
| `parse_failures` | integer | yes | Tool calls whose arguments could not be parsed. |
| `parse_repairs` | integer | yes | Tool calls that parsed only after repair. |
| `loop_guard_triggers` | integer | yes | Times the loop guard fired. |
| `compactions` | integer | yes | Compactions completed. |
| `compaction_failures` | integer | yes | Compactions that failed. |
| `masks` | integer | yes | Times old tool results were masked. |
| `warnings` | integer | yes | `warning` events. |
| `errors` | integer | yes | `error` events. |

Further fields of a `"record":"turn"` line:

| Field | Type | Required | Description |
|---|---|---|---|
| `turn_id` | string | yes | Id of the turn. |
| `complete` | boolean | yes | Whether `turn.ended` was seen. `false` for a turn that was still open when the tracer stopped (crash, cancellation). |
| `end_reason` | string \| null | yes | The `reason` of `turn.ended`, if it was seen. |
| `duration_ms` | integer | yes | Time from `turn.started` to `turn.ended` (or to the last event seen, for an incomplete turn). |
| `time_to_first_token_ms` | integer \| null | yes | Time to first token of the turn's first model request that reported one. |

Further fields of a `"record":"session"` line:

| Field | Type | Required | Description |
|---|---|---|---|
| `session_id` | string | yes | Id of the session. |
| `turns` | integer | yes | Turns started. |
| `events` | integer | yes | Envelopes seen by the tracer. |
| `missed_events` | integer | yes | Events the tracer did not see, counted from gaps in `seq`. Non-zero only if the tracer fell behind and the bus coalesced or dropped stream deltas for it. |
| `truncated` | boolean | yes | Whether the trace file hit its size cap. |

## Changes

| Version | Change |
|---|---|
| 1 | First version: the envelope and the first 33 event types. |
| 1 | Added the optional fields `redacted_data` (reasoning content part) and `cache_creation_input_tokens` (`Usage`). |
| 1 | Added the event types `steering.queued`, `steering.delivered` and `interrupt.requested`. |
| 1 | `session.started`: added the optional fields `parent_relation` and `resumed`; `parent_session_id` now names the parent of a fork or a subagent only (a resumed session has no parent). `turn.ended`: added the optional field `detail` and new values of `reason`. |
| 1 | Readers are stricter: a declared integer or boolean must have exactly that JSON type. Writers always wrote them that way. |
| 1 | Added the event type `context.compaction_progress`. |
| 1 | `tool.completed`: added the optional field `pinned`. |
| 1 | `model.request_started` and `model.response_complete`: added the optional field `purpose` (`"turn"` by default). Warning codes `memory.failed` and `memory.handoff_fallback`. |
| 1 | `tool.requested`, `tool.started` and `tool.completed`: added the optional field `routed_name` (the real tool behind a `call_tool` call); `name` stays the name the model called. Error codes `tool.router_failed`; `tool.crashed` details name the routed tool in `tool` and the called one in `called_as`. |
| 1 | Added the event type `policy.mode_changed`. `turn.ended`: new `reason` value `denial_limit`. `approval.requested`: the `payload` of a tool call also carries `rule` and `reason`. |
| 1 | Warning codes of the standard extensions: `memory.unavailable`, `instructions.problem`, `skills.*`, `mcp.*`, `tools.*` and `snapshots.*`; state machines `mcp:<server>`. |
| 1 | Added the event types `hook.started`, `hook.completed` and `hook.blocked`. `turn.ended`: new `reason` values `hook_blocked` and `hook_stopped`. `tool.approved` / `tool.denied`: new `by` value `hook`. |
| 1 | Added the event type `session.tainted`. `approval.requested`: the `payload` of a tool call in a tainted session also carries `taint`. Error codes `taint.audit_failed` and `session.taint_not_saved`. `approval.requested`: kind `file_change` (an instruction file changed in a tool step; payload `path`, `change`, `tool`, `diff`, `rule`, `reason`). Warning codes `integrity.restored` and `integrity.changed`; error codes `integrity.unrestorable`, `integrity.audit_failed`, `integrity.check_failed`. The `file_change` payload also carries `diff`. |
| 1 | Added the event types `subagent.started`, `subagent.event` and `subagent.ended` (the `explore` subagent); `session.started` with `parent_relation: "subagent"`. |
| 1 | Integrity of host-executed files: warning `integrity.restored` and `integrity.changed` details carry `files: "host-executed"`, `quarantined` (path -> quarantine id of the rejected version) and `quarantine_dropped` (older kept versions dropped to stay within the cap); `integrity.changed` is also published with guardrails off when a host-executed file changes. Startup notice `integrity.host_changed` (host-executed files changed since the last session). Audit action `integrity.quarantine_restored` (`atrox integrity restore`). Warning code `integrity.unverifiable` (details `problems`, `tool`): a scan may have missed something; host-executed writes need a person for the rest of the session. |
| 1 | Added the event type `model.response_discarded`; `model.response_complete`: new `finish_reason` value `reasoning_budget`, and a response the harness stopped carries estimated `usage` when the server reported none. Warning code `engine.reasoning_budget`. |
| 1 | Goals (M7): the goal event stream (envelope `session_id` is the goal id). Added the event type `goal.verified`; `goal.started`: optional field `status`; `goal.progress`: optional fields `previous`, `work_session_id`, `sessions` and `tokens`. Warning codes `goal.*`; state machine `goal`. |
| 1 | `turn.started`: added the optional field `continues` (the turn a continuation carries on, e.g. after an outage of the model server). Warning code `context.nothing_to_compact` (a compaction asked for with `/compact` cannot help and was not run); `context.compaction_started` has trigger `manual` for it. `context.prompt_shrank` and `context.cache_break` compare only the turn's own requests (purpose `"turn"`). |
