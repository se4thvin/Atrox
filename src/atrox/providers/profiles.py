"""Model profiles: what the harness needs to know about a model family.

A profile is immutable data: sampling defaults, how to switch thinking on and off,
which leaked tool-call formats to look for, whether reasoning stays in history, and
default context numbers. The client reads it; nothing in it is behaviour.

Local profiles: ``qwen3`` (the Qwen3.x family, the primary local target) and
``generic`` (any OpenAI-compatible model: send nothing model-specific).

Claude profiles, for the Anthropic Messages client. They differ in how thinking
is switched, which the API fixes per model:

* ``claude``: adaptive thinking that cannot be switched off (Claude Opus 5.5, the
  Claude Fable and Claude Mythos models, and any Claude id not matched below);
* ``claude-between-tools``: Claude Sonnet 5.5, where "off" is ``between_tools``;
* ``claude-switchable``: adaptive thinking that can be disabled (Claude Haiku
  5.5, Claude Opus 5, Claude Sonnet 5, Claude Opus 4.6 to 4.8, Claude Sonnet 4.6);
* ``claude-legacy``: thinking with a token budget (Claude Haiku 4.5 and older).

Selection (:func:`select_profile`): a profile named in the configuration wins;
with no name, or the name ``auto`` (the configuration default), the model id is
matched against each profile's
patterns, and ``generic`` is the fallback.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final, Literal

from atrox.core.errors import ConfigError
from atrox.providers.base import ThinkingEffort
from atrox.providers.toolcalls import CallFormat

__all__ = [
    "ANTHROPIC_PROFILES",
    "AUTO_PROFILE",
    "BUILTIN_PROFILES",
    "CLAUDE",
    "CLAUDE_BETWEEN_TOOLS",
    "CLAUDE_LEGACY",
    "CLAUDE_SWITCHABLE",
    "GENERIC",
    "QWEN3",
    "ModelProfile",
    "SamplingParams",
    "ThinkingControl",
    "ThinkingOff",
    "select_profile",
]

AUTO_PROFILE: Final[str] = "auto"
"""Profile name that means "choose by model id"."""


@dataclass(frozen=True, slots=True)
class SamplingParams:
    """Sampling settings; ``None`` means "do not send, use the server's default".

    Attributes:
        temperature: Sampling temperature.
        top_p: Nucleus sampling threshold.
        top_k: Top-k cut-off (not part of the OpenAI API; local servers accept it).
        presence_penalty: Penalty for tokens that already appeared.
    """

    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    presence_penalty: float | None = None


class ThinkingControl(StrEnum):
    """A request field that switches or scales the model's reasoning.

    ``REASONING_EFFORT``: top-level ``reasoning_effort`` (``none`` / ``low`` /
    ``medium`` / ``high``); honoured by LM Studio and hosted OpenAI-style servers.
    ``ENABLE_THINKING``: ``chat_template_kwargs.enable_thinking`` (on / off only);
    honoured by llama-server and vLLM for Qwen templates.
    ``ADAPTIVE``: Anthropic adaptive thinking, ``thinking: {"type": "adaptive"}``,
    scaled with ``output_config.effort``.
    ``BUDGET``: Anthropic extended thinking with a token budget, ``thinking:
    {"type": "enabled", "budget_tokens": N}`` (models before adaptive thinking).
    """

    REASONING_EFFORT = "reasoning_effort"
    ENABLE_THINKING = "enable_thinking"
    ADAPTIVE = "adaptive"
    BUDGET = "budget"


class ThinkingOff(StrEnum):
    """What an Anthropic model accepts for "do not think" (``ThinkingEffort.OFF``).

    ``DISABLED``: ``thinking: {"type": "disabled"}``.
    ``BETWEEN_TOOLS``: ``thinking: {"type": "between_tools"}``: no thinking before
    the answer, short progress notes between tool calls.
    ``LOWEST_EFFORT``: thinking cannot be switched off; the lowest effort is sent.
    """

    DISABLED = "disabled"
    BETWEEN_TOOLS = "between_tools"
    LOWEST_EFFORT = "lowest_effort"


@dataclass(frozen=True, slots=True)
class ModelProfile:
    """Everything model-specific a model client needs.

    The fields from ``thinking_off`` to ``eager_tool_input`` are read by the
    Anthropic client only; the Chat Completions client ignores them.

    Attributes:
        name: Profile name, as used in configuration.
        id_patterns: Regular expressions searched (case-insensitively) in a model
            id to select this profile automatically.
        sampling_thinking: Sampling defaults when the model reasons.
        sampling_no_thinking: Sampling defaults when reasoning is off.
        thinking_controls: The request fields to set for the thinking effort; all
            listed fields are sent, so one request works on several servers.
        default_thinking: Effort used when a call does not choose one. ``None``
            sends no thinking field at all.
        leaked_call_formats: The tool-call formats to look for in the response
            text when the server delivered no native call.
        keep_reasoning_in_history: Whether earlier reasoning is sent back to the
            model (``reasoning_content`` on assistant messages) or stripped.
        think_opened_in_prompt: Whether the chat template opens the think block
            in the prompt, so that a server which does not split reasoning sends
            content of the form ``reasoning</think>answer``.
        context_window: Default context size in tokens, when configuration does
            not say.
        output_reserve: Default number of tokens kept free for the answer. The
            Anthropic client also sends it as ``max_tokens`` when a call sets no
            output limit (that API requires one).
        thinking_off: How ``ThinkingEffort.OFF`` is expressed.
        thinking_display: The ``thinking.display`` value to request
            (``"summarized"`` makes the reasoning readable); ``None`` leaves the
            model's default.
        thinking_budgets: ``budget_tokens`` for the efforts low, medium and high,
            for ``ThinkingControl.BUDGET``.
        forced_tool_choice: Whether the model accepts being forced to call a
            tool. If not, ``tool_choice="required"`` is sent as ``auto``.
        eager_tool_input: Whether tool definitions ask for tool input to be
            streamed while it is generated (``eager_input_streaming``) instead of
            buffered per key; the input then arrives unvalidated and goes through
            the same repair and validation as any other tool call.
        constrained_output: How the model's servers can be made to answer with
            output of a given shape: ``json_schema`` (a JSON Schema sent as
            ``StreamSettings.response_format``), ``grammar`` (a GBNF grammar
            sent as ``StreamSettings.grammar``) or ``none``. The agent loop
            uses it to retry after repeated malformed tool calls.
        reasoning_budget_tokens: Most reasoning one response may contain before
            the agent loop stops it, in estimated tokens (UTF-8 bytes / 3.2,
            which over-counts this kind of text by about a fifth). ``None`` sets
            no limit.
        reasoning_budget_seconds: Longest the model may reason in one response,
            from its first reasoning delta to its first answer text or tool
            call. ``None`` sets no limit.
        reasoning_retry_efforts: The efforts to retry with after a response's
            reasoning went over budget or degenerated, tried in order and only
            when lower than the effort that overran. A model whose effort levels
            make no difference should list only ``OFF``.
        summary_max_tokens: Size of the handoff summary a compaction asks this
            model for, when ``context.summary_max_tokens`` does not set it;
            ``None`` derives it from the context window
            (``atrox.context.default_summary_tokens``). A model that writes
            long summaries needs the room: one cut at the output limit loses
            its last sections.
    """

    name: str
    id_patterns: tuple[str, ...] = ()
    sampling_thinking: SamplingParams = SamplingParams()
    sampling_no_thinking: SamplingParams = SamplingParams()
    thinking_controls: tuple[ThinkingControl, ...] = ()
    default_thinking: ThinkingEffort | None = None
    leaked_call_formats: tuple[CallFormat, ...] = (
        CallFormat.HERMES,
        CallFormat.QWEN_XML,
        CallFormat.JSON,
    )
    keep_reasoning_in_history: bool = False
    think_opened_in_prompt: bool = False
    context_window: int = 32_768
    output_reserve: int = 4_096
    thinking_off: ThinkingOff = ThinkingOff.DISABLED
    thinking_display: str | None = None
    thinking_budgets: tuple[int, int, int] = (2_048, 8_192, 24_576)
    forced_tool_choice: bool = True
    eager_tool_input: bool = False
    constrained_output: Literal["none", "json_schema", "grammar"] = "none"
    reasoning_budget_tokens: int | None = None
    reasoning_budget_seconds: float | None = None
    reasoning_retry_efforts: tuple[ThinkingEffort, ...] = (ThinkingEffort.LOW, ThinkingEffort.OFF)
    summary_max_tokens: int | None = None

    def sampling(self, effort: ThinkingEffort | None) -> SamplingParams:
        """Return the sampling defaults that go with a thinking effort."""
        if effort is ThinkingEffort.OFF:
            return self.sampling_no_thinking
        return self.sampling_thinking

    def wire_thinking(self, effort: ThinkingEffort | None) -> ThinkingEffort | None:
        """The effort a request for ``effort`` really carries.

        Two efforts with the same result send the same request, so asking again
        with the second one would only repeat the first. ``None`` means no thinking
        field is sent (a profile without thinking controls sends the same request
        for every effort). The profile default stands in for ``None``; an Anthropic
        model that cannot switch thinking off sends its lowest effort for ``OFF``.
        """
        effort = effort if effort is not None else self.default_thinking
        if effort is None or not self.thinking_controls:
            return None
        if (
            effort is ThinkingEffort.OFF
            and ThinkingControl.ADAPTIVE in self.thinking_controls
            and self.thinking_off is ThinkingOff.LOWEST_EFFORT
        ):
            return ThinkingEffort.LOW
        return effort

    def matches(self, model_id: str) -> bool:
        """Whether ``model_id`` matches one of this profile's patterns."""
        return any(re.search(pattern, model_id, re.IGNORECASE) for pattern in self.id_patterns)


# Thinking effort: agent loops should run at LOW (the default below). Against a
# local Qwen3.x the levels low/medium/high showed no clear difference, only "off"
# changes behaviour, and the effort does not bound the reasoning: on a simple
# tool-call task the model has spent a whole 500-600 token output budget on
# reasoning and stopped with finish "length" before calling the tool. Callers
# must leave a generous output limit and handle "length" without a call.
#
# Reasoning budget: over 1,182 responses of this model in the eval traces the
# reasoning was 80 tokens at the median, 709 at p90, 1,503 at p95 and 5,717 at
# p99 (server counts). The budget is in estimated tokens: 8,192 of them are about
# 6,900 real ones, which 7 responses (1 in 170) went over; 5 reasoned for more
# than 300 s (generation ran at about 37 tokens/s). One Terminal-Bench response
# reasoned for 14 minutes (12.5k tokens on a busy server) and never acted. The
# retry runs with thinking off, the only level that changes this model's output.
QWEN3: Final[ModelProfile] = ModelProfile(
    name="qwen3",
    # qwen3, qwen3.8, Qwen-3, Qwen_3.6, qwen3-coder.
    id_patterns=(r"qwen[-_ ]?3",),
    # The Qwen3.x model cards' recommended settings for thinking / non-thinking.
    sampling_thinking=SamplingParams(temperature=1.0, top_p=0.95, top_k=20),
    sampling_no_thinking=SamplingParams(temperature=0.7, top_p=0.8, top_k=20),
    thinking_controls=(ThinkingControl.REASONING_EFFORT, ThinkingControl.ENABLE_THINKING),
    default_thinking=ThinkingEffort.LOW,
    leaked_call_formats=(CallFormat.QWEN_XML, CallFormat.HERMES, CallFormat.JSON),
    keep_reasoning_in_history=True,
    think_opened_in_prompt=True,
    context_window=49_152,
    output_reserve=6_000,
    # LM Studio accepts tools together with a json_schema response_format and the
    # answer comes back as a valid call (checked with Qwen3.8 27B).
    constrained_output="json_schema",
    reasoning_budget_tokens=8_192,
    reasoning_budget_seconds=300.0,
    reasoning_retry_efforts=(ThinkingEffort.OFF,),
    # A 27B Qwen3.8 wrote 1,900-2,100 token summaries against a 1,500 cap: 9 of
    # 18 were cut at the output limit (1,875) and rejected; with 3,000 all held.
    summary_max_tokens=3_000,
)
"""The Qwen3.x family: tuned sampling, thinking kept in history, XML call repair."""

GENERIC: Final[ModelProfile] = ModelProfile(name="generic")
"""Any OpenAI-compatible model: server-default sampling, reasoning stripped."""

# Claude models. No sampling values: API version 2026-10-21 rejects them. No
# default effort either: each model's own default applies ("medium" on Claude
# Opus 5.5 and Claude Haiku 5.5, "high" elsewhere). No reasoning retry efforts:
# changing the thinking settings invalidates the cached messages of the
# Messages API, so a response the agent loop stops for its reasoning is answered
# with a note instead of a retry at another effort. Signed thinking blocks are
# always sent back (the API requires it inside a tool loop and bills only the
# blocks the model reads). The matching order below matters: the specific
# profiles come before ``claude``, which takes every other Claude id.
CLAUDE_BETWEEN_TOOLS: Final[ModelProfile] = ModelProfile(
    name="claude-between-tools",
    id_patterns=(r"claude-sonnet-5-5",),
    thinking_controls=(ThinkingControl.ADAPTIVE,),
    leaked_call_formats=(),
    keep_reasoning_in_history=True,
    context_window=1_000_000,
    output_reserve=64_000,
    thinking_off=ThinkingOff.BETWEEN_TOOLS,
    thinking_display="summarized",
    forced_tool_choice=False,
    eager_tool_input=True,
    reasoning_retry_efforts=(),
)
"""Claude Sonnet 5.5: adaptive thinking; "off" means thinking between tools only."""

CLAUDE_SWITCHABLE: Final[ModelProfile] = ModelProfile(
    name="claude-switchable",
    id_patterns=(
        r"claude-haiku-5",
        r"claude-(?:opus|sonnet)-5(?!-5)",
        r"claude-opus-4-[678]",
        r"claude-sonnet-4-6",
    ),
    thinking_controls=(ThinkingControl.ADAPTIVE,),
    leaked_call_formats=(),
    keep_reasoning_in_history=True,
    context_window=1_000_000,
    output_reserve=64_000,
    thinking_off=ThinkingOff.DISABLED,
    thinking_display="summarized",
    eager_tool_input=True,
    reasoning_retry_efforts=(),
)
"""Claude models whose adaptive thinking can be disabled."""

CLAUDE_LEGACY: Final[ModelProfile] = ModelProfile(
    name="claude-legacy",
    id_patterns=(
        r"claude-(?:haiku|sonnet|opus)-4-5",
        r"claude-(?:sonnet|opus)-4-(?:0|1|20)",
        r"claude-3",
    ),
    thinking_controls=(ThinkingControl.BUDGET,),
    leaked_call_formats=(),
    keep_reasoning_in_history=True,
    context_window=200_000,
    output_reserve=32_000,
    thinking_off=ThinkingOff.DISABLED,
    reasoning_retry_efforts=(),
)
"""Claude models before adaptive thinking: thinking is off unless a call asks."""

CLAUDE: Final[ModelProfile] = ModelProfile(
    name="claude",
    id_patterns=(r"claude", r"fable", r"mythos"),
    thinking_controls=(ThinkingControl.ADAPTIVE,),
    leaked_call_formats=(),
    keep_reasoning_in_history=True,
    context_window=1_000_000,
    output_reserve=64_000,
    thinking_off=ThinkingOff.LOWEST_EFFORT,
    thinking_display="summarized",
    forced_tool_choice=False,
    eager_tool_input=True,
    reasoning_retry_efforts=(),
)
"""Current Claude models (Claude Opus 5.5, Claude Fable): thinking is always on."""

BUILTIN_PROFILES: Final[tuple[ModelProfile, ...]] = (QWEN3, GENERIC)
"""The profiles of the Chat Completions client, in matching order."""

ANTHROPIC_PROFILES: Final[tuple[ModelProfile, ...]] = (
    CLAUDE_BETWEEN_TOOLS,
    CLAUDE_SWITCHABLE,
    CLAUDE_LEGACY,
    CLAUDE,
    *BUILTIN_PROFILES,
)
"""The profiles of the Anthropic client, in matching order. The local profiles
are included so they can be named (a local server that speaks this API)."""


def select_profile(
    name: str | None,
    model_id: str | None,
    profiles: Sequence[ModelProfile] = BUILTIN_PROFILES,
    *,
    fallback: ModelProfile = GENERIC,
) -> ModelProfile:
    """Choose the profile for a model.

    Args:
        name: Profile name from configuration; ``None`` or ``"auto"`` selects by
            model id.
        model_id: The model id, if known.
        profiles: The profiles to choose from, in matching order. For the
            Anthropic client pass :data:`ANTHROPIC_PROFILES` (with
            ``fallback=CLAUDE``).
        fallback: The profile for a model id that matches nothing.

    Returns:
        The named profile; otherwise the first profile with a pattern that
        matches ``model_id``; otherwise ``fallback``. With ``auto`` and no
        model id the result is ``fallback`` whatever the server has loaded, so the
        composition root should ask the server for its model id first.

    Raises:
        ConfigError: If ``name`` is given and no profile has that name.
    """
    if name is not None and name != AUTO_PROFILE:
        for profile in profiles:
            if profile.name == name:
                return profile
        known = ", ".join(sorted({profile.name for profile in profiles} | {AUTO_PROFILE}))
        raise ConfigError(f"unknown model profile {name!r}; known profiles: {known}")
    if model_id is not None:
        for profile in profiles:
            if profile.matches(model_id):
                return profile
    return fallback
