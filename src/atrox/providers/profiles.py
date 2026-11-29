"""Model profiles: what the harness needs to know about a model family.

A profile is immutable data: sampling defaults, how to switch thinking on and off,
which leaked tool-call formats to look for, whether reasoning stays in history, and
default context numbers. The client reads it; nothing in it is behaviour.

Two profiles ship: ``qwen3`` (the Qwen3.x family, the primary local target) and
``generic`` (any OpenAI-compatible model: send nothing model-specific).

Selection (:func:`select_profile`): a profile named in the configuration wins;
with no name, or the name ``auto`` (the configuration default), the model id is
matched against each profile's
patterns, and ``generic`` is the fallback.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from atrox.core.errors import ConfigError
from atrox.providers.base import ThinkingEffort
from atrox.providers.toolcalls import CallFormat

__all__ = [
    "AUTO_PROFILE",
    "BUILTIN_PROFILES",
    "GENERIC",
    "QWEN3",
    "ModelProfile",
    "SamplingParams",
    "ThinkingControl",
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
    """

    REASONING_EFFORT = "reasoning_effort"
    ENABLE_THINKING = "enable_thinking"


@dataclass(frozen=True, slots=True)
class ModelProfile:
    """Everything model-specific the Chat Completions client needs.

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
        output_reserve: Default number of tokens kept free for the answer.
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

    def sampling(self, effort: ThinkingEffort | None) -> SamplingParams:
        """Return the sampling defaults that go with a thinking effort."""
        if effort is ThinkingEffort.OFF:
            return self.sampling_no_thinking
        return self.sampling_thinking

    def matches(self, model_id: str) -> bool:
        """Whether ``model_id`` matches one of this profile's patterns."""
        return any(re.search(pattern, model_id, re.IGNORECASE) for pattern in self.id_patterns)


# Thinking effort: agent loops should run at LOW (the default below). Against a
# local Qwen3.x the levels low/medium/high showed no clear difference, only "off"
# changes behaviour, and the effort does not bound the reasoning: on a simple
# tool-call task the model has spent a whole 500-600 token output budget on
# reasoning and stopped with finish "length" before calling the tool. Callers
# must leave a generous output limit and handle "length" without a call.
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
)
"""The Qwen3.x family: tuned sampling, thinking kept in history, XML call repair."""

GENERIC: Final[ModelProfile] = ModelProfile(name="generic")
"""Any OpenAI-compatible model: server-default sampling, reasoning stripped."""

BUILTIN_PROFILES: Final[tuple[ModelProfile, ...]] = (QWEN3, GENERIC)


def select_profile(
    name: str | None,
    model_id: str | None,
    profiles: Sequence[ModelProfile] = BUILTIN_PROFILES,
) -> ModelProfile:
    """Choose the profile for a model.

    Args:
        name: Profile name from configuration; ``None`` or ``"auto"`` selects by
            model id.
        model_id: The model id, if known.
        profiles: The profiles to choose from, in matching order.

    Returns:
        The named profile; otherwise the first profile with a pattern that
        matches ``model_id``; otherwise :data:`GENERIC`. With ``auto`` and no
        model id the result is ``generic`` whatever the server has loaded, so the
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
    return GENERIC
