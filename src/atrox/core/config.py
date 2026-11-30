"""Immutable configuration models and the loader that builds them.

The configuration is loaded once by the composition root (``atrox.app``) and passed
down; nothing reads configuration from a global. All models are frozen.

Sources, later ones override earlier ones key by key (tables are merged, not
replaced):

1. the defaults declared on the models below;
2. the user file, ``~/.atrox/config.toml``;
3. the project file, ``<project>/.atrox/config.toml``;
4. environment variables named ``ATROX_<SECTION>__<KEY>``;
5. the ``overrides`` mapping given to :func:`load_config` (command-line flags).

:attr:`LoadedConfig.sources` says, for every setting, which of these it came from
(``atrox config show --sources``).

The project file belongs to whatever repository the user happens to open, so it is
not trusted by default: it may tune ordinary settings (model, profile, context
budget ...) but the keys in :data:`PROJECT_RESTRICTED_KEYS`, which could weaken safety
or redirect traffic and files, are *not applied* from it unless the caller passes
``project_trusted=True``. Skipped keys are reported in ``LoadedConfig.ignored`` so the
front end can warn and offer to trust the project. The user file, the environment and
explicit overrides may always set them.

Environment mapping: the prefix ``ATROX_`` is removed, the rest is lower-cased and
split on double underscores into a path into the configuration. Single underscores
belong to the key name::

    ATROX_PROVIDER__MODEL=qwen3            -> provider.model = "qwen3"
    ATROX_PROVIDER__API_KEY_ENV=MY_KEY     -> provider.api_key_env = "MY_KEY"
    ATROX_PROVIDER__TIMEOUTS__READ_S=30    -> provider.timeouts.read_s = 30.0
    ATROX_SANDBOX__GPU=true                -> sandbox.gpu = True
    ATROX_GUARDRAILS__MODE=off             -> guardrails.mode = "off"

Values are strings and are converted by the target field's type (``true``/``false``,
``1``/``0`` for booleans; numbers for numeric fields). ``ATROX_*`` variables without
a double underscore (``ATROX_RUN_DOCKER``, ``ATROX_TEST_BASE_URL`` ...) are not
configuration and are ignored; a variable *with* one that names an unknown key is an
error, like an unknown key in a file.

Example ``config.toml``::

    [provider]
    kind = "chat_completions"
    base_url = "http://localhost:8080/v1"
    model = "qwen3"

    [provider.timeouts]
    read_s = 120

    [context]
    window_tokens = 65536

Three settings are the user's alone and are never applied from a project file,
trusted or not (:data:`USER_ONLY_KEYS`): the guardrails master switch
(``guardrails``), ``sandbox.backend``, ``sandbox.network``, ``sandbox.workspace`` and
``sandbox.container_name``. They decide whether
anything stands between the model and the machine; a project file that sets them is
reported in ``LoadedConfig.ignored``.

Permission rules (``[permissions]``, read by ``atrox.safety``) are the one section
that is never merged from the project file, because a merge would let a repository
replace the user's ``deny`` list. An untrusted project's ``[permissions]`` is skipped
like any restricted key. A trusted project's ``deny``/``ask``/``allow`` lists are
returned separately in ``LoadedConfig.project_permissions`` and are *added* to the
user's rules with less authority (they cannot relax a built-in always-ask rule); its
other ``permissions`` keys are ignored and reported. Example, user file::

    [permissions]
    mode = "default"                       # default | accept-edits | plan
    deny = ["read(**/.env)", "bash(rm -rf /:*)"]
    ask = ["bash(docker:*)"]
    allow = ["bash(npm test:*)", "mcp__github__get_*"]
    trusted_hosts = ["api.internal.example"]
    unattended = "deny"                    # answer when nobody can be asked

    [[permissions.relax]]                  # switch a built-in always-ask rule off ...
    rule = "builtin.git-remote-write"
    match = "bash(git push origin:*)"      # ... for the calls this pattern matches
"""

import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from atrox.core.errors import ConfigError

__all__ = [
    "ANTHROPIC_API_KEY_ENV",
    "ANTHROPIC_BASE_URL",
    "CONFIG_DIR_NAME",
    "CONFIG_FILE_NAME",
    "ENV_PREFIX",
    "MAX_RETRIES",
    "MAX_TIMEOUT_S",
    "PROJECT_RESTRICTED_KEYS",
    "SOURCE_DEFAULT",
    "USER_ONLY_KEYS",
    "AtroxConfig",
    "CliConfig",
    "ContextConfig",
    "EngineConfig",
    "ExploreConfig",
    "GuardrailsConfig",
    "HygieneConfig",
    "IgnoredSetting",
    "IntegrityConfig",
    "LoadedConfig",
    "McpConfig",
    "MemoryConfig",
    "PathsConfig",
    "PermissionsConfig",
    "PluginsConfig",
    "ProjectPermissions",
    "ProviderConfig",
    "RelaxRule",
    "SandboxConfig",
    "SkillsConfig",
    "SnapshotsConfig",
    "TimeoutsConfig",
    "ToolSearchConfig",
    "ToolsConfig",
    "TracingConfig",
    "WatchdogConfig",
    "load_config",
]

ENV_PREFIX: Final[str] = "ATROX_"
ANTHROPIC_BASE_URL: Final[str] = "https://api.anthropic.com"
"""Default ``provider.base_url`` when ``provider.kind`` is ``anthropic``."""
ANTHROPIC_API_KEY_ENV: Final[str] = "ANTHROPIC_API_KEY"
"""Default ``provider.api_key_env`` when ``provider.kind`` is ``anthropic``."""
CONFIG_DIR_NAME: Final[str] = ".atrox"
CONFIG_FILE_NAME: Final[str] = "config.toml"
_ENV_SEPARATOR: Final[str] = "__"
# Upper bounds: no timeout may be infinite (docs/ARCHITECTURE.md section 4), and a
# config file must not be able to get the same effect with a huge number. One day
# is far beyond any real model call; 100 retries is far beyond any useful retry.
MAX_TIMEOUT_S: Final[float] = 86_400.0
MAX_RETRIES: Final[int] = 100
# Sandbox limits: generous ceilings, so a config file cannot switch a limit off by
# asking for an absurd value.
MAX_OUTPUT_BYTES: Final[int] = 1024 * 1024 * 1024
MAX_PIDS_LIMIT: Final[int] = 65_536
MAX_CPUS: Final[float] = 1024.0
# Tool limits: the same idea for the built-in tools.
MAX_TOOL_LINES: Final[int] = 1_000_000
MAX_TOOL_TOKENS: Final[int] = 1_000_000
# A result a tool sizes itself (a ``read`` page, a ``tool_search`` result) must leave
# this share of the tier-0 output cap free, as room for estimation error, so the
# output pipeline never cuts it in the middle.
TOOL_RESULT_CAP_SHARE: Final[float] = 0.9
_DEFAULT_TOOL_SEARCH_RESULT_TOKENS: Final[int] = 1500
MAX_TEXT_FILE_BYTES: Final[int] = 1024 * 1024 * 1024
MAX_TRACE_BYTES: Final[int] = 1024 * 1024 * 1024 * 1024
SOURCE_DEFAULT: Final[str] = "default"
"""The :attr:`LoadedConfig.sources` label of a setting no source has set."""
_SIZE_PATTERN: Final[str] = r"^[1-9][0-9]{0,8}[kmg]$"
# A docker container name that is also safe as an argument (no leading dash).
_CONTAINER_NAME_PATTERN: Final[str] = r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$"

PROJECT_RESTRICTED_KEYS: Final[frozenset[str]] = frozenset(
    {
        "guardrails.mode",
        "sandbox.backend",
        "sandbox.network",
        "sandbox.gpu",
        "sandbox.image",
        "sandbox.container_name",
        "sandbox.workspace",
        "sandbox.default_timeout_s",
        "sandbox.max_output_bytes",
        "sandbox.pids_limit",
        "sandbox.memory_limit",
        "sandbox.cpus",
        "sandbox.tmp_size",
        "sandbox.cache_size",
        "sandbox.stale_keep_max_s",
        "provider.kind",
        "provider.base_url",
        "provider.api_key_env",
        "tools.bash_default_timeout_s",
        "tools.bash_max_timeout_s",
        "tools.helper_timeout_s",
        "tools.max_text_file_bytes",
        "mcp",
        "tool_search",
        "memory",
        "skills",
        "snapshots",
        "integrity",
        "tracing",
        "paths",
        "permissions",
        "watchdog",
        "hygiene",
    }
)
"""Dotted keys an untrusted project file may not set. A key covers everything below
it (``paths`` covers ``paths.home``)."""

USER_ONLY_KEYS: Final[frozenset[str]] = frozenset(
    {
        "guardrails",
        "sandbox.backend",
        "sandbox.network",
        "sandbox.workspace",
        "sandbox.container_name",
        "snapshots",
        "integrity",
        "watchdog",
        "hygiene",
    }
)
"""Dotted keys no project file may set, trusted or not: the guardrails master switch,
the choice of sandbox (backend, network, the directory it mounts and the
container it uses), what undo covers (snapshots) and the caps of the integrity
check (integrity), the model-server watchdog, whose restart command runs on the
host (watchdog), and what the clean-up deletes (hygiene). They decide whether anything
stands between the model and the machine, so only the user's own file, the
environment and the command line set them. (Trusting a project means running its
tools and settings *inside* that choice.)
A key covers everything below it."""

_USER_ONLY_REASON: Final[str] = (
    "a project config may only add deny, ask and allow rules; set this in the user config"
)
_USER_ONLY_KEY_REASON: Final[str] = (
    "only the user config, the environment or the command line may set this, "
    "even for a trusted project"
)
_UNTRUSTED_REASON: Final[str] = (
    "security-sensitive setting in an untrusted project config; "
    "set it in the user config or trust the project"
)


class _Section(BaseModel):
    """Base for config models: immutable, unknown keys rejected."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class TimeoutsConfig(_Section):
    """Time limits for one model call, in seconds.

    Each must be a finite number greater than zero and at most ``MAX_TIMEOUT_S``
    (86400, one day): infinity, NaN and absurdly large values are rejected.

    Attributes:
        connect_s: Limit for opening the connection.
        read_s: Longest silence allowed between two chunks of a streamed response
            (covers prompt processing before the first token).
        total_s: Limit for the whole call.
    """

    connect_s: float = Field(default=10.0, gt=0, le=MAX_TIMEOUT_S, allow_inf_nan=False)
    read_s: float = Field(default=300.0, gt=0, le=MAX_TIMEOUT_S, allow_inf_nan=False)
    total_s: float = Field(default=1800.0, gt=0, le=MAX_TIMEOUT_S, allow_inf_nan=False)


class ProviderConfig(_Section):
    """Which model server to talk to and how.

    Attributes:
        kind: Wire protocol: OpenAI Chat Completions or Anthropic Messages.
        base_url: Root URL of the API. The default is LM Studio's local server, or
            ``https://api.anthropic.com`` when ``kind`` is ``anthropic``.
        api_key_env: *Name* of the environment variable that holds the API key, or
            ``None`` for servers that need none. The key itself is never stored in
            configuration. Defaults to ``ANTHROPIC_API_KEY`` when ``kind`` is
            ``anthropic``.
        model: Model name to request, or ``None`` to use whatever the server has
            loaded.
        profile: Name of the model profile (tool-call format, sampling defaults).
            ``auto`` (the default) picks the profile from the model id.
        timeouts: Time limits for one call.
        max_retries: Retries after a retryable failure (0 disables retrying; at
            most ``MAX_RETRIES``, 100).
        prompt_caching: Whether to mark the frozen prompt prefix and the end of
            the history for the provider's prompt cache (Anthropic
            ``cache_control``). An optimisation only: it changes what a call costs,
            never what is sent to the model. Ignored by providers without such a
            cache.
    """

    kind: Literal["chat_completions", "anthropic"] = "chat_completions"
    base_url: str = Field(default="http://localhost:1234/v1", min_length=1)
    api_key_env: str | None = None
    model: str | None = None
    profile: str = Field(default="auto", min_length=1)
    timeouts: TimeoutsConfig = TimeoutsConfig()
    max_retries: int = Field(default=3, ge=0, le=MAX_RETRIES)
    prompt_caching: bool = True

    @model_validator(mode="before")
    @classmethod
    def _defaults_by_kind(cls, data: Any) -> Any:
        """Fill the address and key variable of a hosted kind when not given."""
        if isinstance(data, Mapping) and data.get("kind") == "anthropic":
            return {
                "base_url": ANTHROPIC_BASE_URL,
                "api_key_env": ANTHROPIC_API_KEY_ENV,
                **data,
            }
        return data


class SandboxConfig(_Section):
    """Where tool commands run.

    Attributes:
        backend: ``docker`` runs commands in a container; ``host`` runs them directly
            on the machine (no isolation).
        container_name: Name of the container to create or reuse. ``None`` (the
            default) gives every workspace its own container, named
            ``atrox-sandbox-<hash of the workspace path>``.
        image: Image the container is created from.
        workspace: The project directory the agent works on (mounted into the
            container). ``None`` means the directory ``atrox`` was started in.
        gpu: Whether to give the container access to the GPU.
        network: ``open`` allows all outbound traffic; ``allowlist`` routes it through
            the egress proxy.
        default_timeout_s: Seconds a command may run when the caller gives no
            timeout. Finite, at most ``MAX_TIMEOUT_S``.
        max_output_bytes: Most bytes of each output stream (stdout, stderr) kept in
            memory per command; the rest is dropped and the result marked truncated.
        pids_limit: Most processes and threads the container may have.
        memory_limit: Most memory the container may use, tmpfs contents included: a
            whole number followed by ``k``, ``m`` or ``g``. Swap is not allowed on
            top. A process that goes over it is killed by the kernel.
        cpus: Most CPU cores the container may use (fractions allowed). ``None``
            means half of the host's cores, at least one.
        tmp_size: Size of the container's ``/tmp`` tmpfs: a whole number followed by
            ``k``, ``m`` or ``g`` (for example ``2g``).
        cache_size: Size of the tmpfs at ``~/.cache`` in the container, same format.
        stale_keep_max_s: Longest a goal's work session may keep a running
            container whose read-only mounts are stale (new protected paths), while
            the job the goal waits for runs in it; after that the container is
            recreated at the next session start even if that kills the job.
    """

    backend: Literal["docker", "host"] = "docker"
    container_name: str | None = Field(default=None, pattern=_CONTAINER_NAME_PATTERN)
    image: str = Field(default="atrox-sandbox:latest", min_length=1)
    workspace: Path | None = None
    gpu: bool = False
    network: Literal["open", "allowlist"] = "open"
    default_timeout_s: float = Field(default=120.0, gt=0, le=MAX_TIMEOUT_S, allow_inf_nan=False)
    max_output_bytes: int = Field(default=8 * 1024 * 1024, gt=0, le=MAX_OUTPUT_BYTES)
    pids_limit: int = Field(default=1024, gt=0, le=MAX_PIDS_LIMIT)
    memory_limit: str = Field(default="8g", pattern=_SIZE_PATTERN)
    cpus: float | None = Field(default=None, gt=0, le=MAX_CPUS, allow_inf_nan=False)
    tmp_size: str = Field(default="2g", pattern=_SIZE_PATTERN)
    cache_size: str = Field(default="2g", pattern=_SIZE_PATTERN)
    stale_keep_max_s: float = Field(default=7200.0, ge=0, le=7 * 86400, allow_inf_nan=False)

    @field_validator("workspace")
    @classmethod
    def _expand_workspace(cls, value: Path | None) -> Path | None:
        return None if value is None else value.expanduser()


class ContextConfig(_Section):
    """The context budget and the thresholds of the context tiers.

    The window is split into the frozen prompt prefix (measured per session), the
    output reserve, the slack and the history budget, which is what is left
    (``docs/DESIGN.md`` section 6). The four sizes at the end of the list are given
    for the reference budget (a 49K window, about 33K of history) and are scaled
    down in proportion when the history budget is smaller.

    Attributes:
        window_tokens: Size of the model's context window.
        output_reserve: Tokens kept free for the model's answer.
        slack_tokens: Tokens kept free for estimation error (the harness has no
            tokenizer) and for what a chat template adds.
        tool_output_cap_tokens: Largest tool result that enters history (tier 0).
        pinned_output_cap_tokens: Largest *pinned* tool result that enters history:
            a result its tool marks as lasting guidance (``pinned`` in the result
            metadata, e.g. the instructions of a skill). Such a result is also
            never masked (tier 1). Never less than ``tool_output_cap_tokens``.
        mask_threshold: Fraction of the history budget at which old tool results are
            masked (tier 1). Half by default: on a 32-49K window, masking first at
            60 % with a quarter of the budget to free (or 8K) fired in 4 of 16
            recorded long sessions; at 50 % with 18 % (or 5K) in 9, and the
            sessions ran longer before their first compaction.
        compact_threshold: Fraction of the history budget at which the history is
            compacted (tier 2). Must be greater than ``mask_threshold``.
        compact_target: Fraction of the history budget a compacted history may
            use at most. A compaction that cannot get below it fails instead of
            being accepted, because a history that stays near the threshold
            would be compacted again every few steps. Must be smaller than
            ``compact_threshold``.
        compact_rebuild_target: Fraction of the history budget a compaction
            fills: the most recent turns are kept word for word until the
            rebuilt history reaches it (``compact_keep_recent_tokens`` at the
            least). 0.42 of a 49K window's history is about 15K tokens, the
            design's "15-18K after": a compaction that leaves only the task,
            the summary and a few turns (7-10K, #109) makes the model read its
            whole working set again. Never above ``compact_target``.
        mask_keep_recent: Number of most recent tool results masking never touches,
            as long as they fit ``compact_keep_recent_tokens`` (scaled like it;
            the newest two are always kept).
        mask_min_freed_tokens: Masking only happens if it frees at least this many
            tokens; it invalidates the server's prompt cache, so a small gain is
            not worth it.
        mask_min_freed_fraction: Masking must also free at least this fraction of
            the history budget; the larger of the two minimums applies.
        mask_min_interval_requests: Fewest model requests between two maskings.
            Every masking makes a local server read the prompt again (35 to 45
            seconds at 40K tokens on a hybrid model), so it must stay rare
            however fast tool output piles up.
        compact_keep_recent_tokens: Size of the most recent turns that compaction
            keeps word for word at the least (more up to
            ``compact_rebuild_target``; less only when the rebuilt history
            would be over ``compact_target``).
        user_messages_max_tokens: Most tokens of later user messages that compaction
            keeps word for word (the original task is always kept).
        summary_max_tokens: Largest handoff summary compaction asks for. ``None``
            (the default) takes it from the model profile, or, if the profile
            has none, derives it from the window and the output reserve
            (``atrox.context.default_summary_tokens``: 3,000 for 49K).
        prompt_margin_fraction: Fraction of the window every model request
            leaves free on top of its calibrated prompt size and its output
            limit (at least 256 tokens), so that an estimate that is still a
            little low never makes a request too long for the server.
    """

    window_tokens: int = Field(default=49_152, gt=0)
    output_reserve: int = Field(default=6_000, gt=0)
    slack_tokens: int = Field(default=3_000, ge=0)
    tool_output_cap_tokens: int = Field(default=2_000, gt=0)
    pinned_output_cap_tokens: int = Field(default=8_000, gt=0)
    mask_threshold: float = Field(default=0.5, gt=0, le=1, allow_inf_nan=False)
    compact_threshold: float = Field(default=0.8, gt=0, le=1, allow_inf_nan=False)
    compact_target: float = Field(default=0.5, gt=0, le=1, allow_inf_nan=False)
    compact_rebuild_target: float = Field(default=0.42, gt=0, le=1, allow_inf_nan=False)
    mask_keep_recent: int = Field(default=6, ge=1)
    mask_min_freed_tokens: int = Field(default=5_000, ge=0)
    mask_min_freed_fraction: float = Field(default=0.18, ge=0, le=1, allow_inf_nan=False)
    mask_min_interval_requests: int = Field(default=10, ge=0)
    compact_keep_recent_tokens: int = Field(default=6_000, gt=0)
    user_messages_max_tokens: int = Field(default=4_000, gt=0)
    summary_max_tokens: int | None = Field(default=None, gt=0)
    prompt_margin_fraction: float = Field(default=0.02, ge=0, lt=0.5, allow_inf_nan=False)

    @model_validator(mode="after")
    def _check_budget(self) -> "ContextConfig":
        if self.output_reserve >= self.window_tokens:
            raise ValueError("output_reserve must be smaller than window_tokens")
        if self.output_reserve + self.slack_tokens >= self.window_tokens:
            raise ValueError("output_reserve plus slack_tokens must be smaller than window_tokens")
        if self.mask_threshold >= self.compact_threshold:
            raise ValueError("mask_threshold must be smaller than compact_threshold")
        if self.compact_target >= self.compact_threshold:
            raise ValueError("compact_target must be smaller than compact_threshold")
        return self


class EngineConfig(_Section):
    """Limits and recovery behaviour of the agent loop.

    Attributes:
        max_steps: Most model requests in one turn.
        max_turn_tokens: Most tokens (prompt plus output, summed over the
            requests) one turn may use.
        max_turn_seconds: Longest wall-clock time of one turn.
        tool_timeout_s: Longest one tool call may run before the engine gives up
            on it. A backstop above the tools' own timeouts.
        approval_timeout_s: Longest the engine waits for a person to answer an
            approval request; after that the call is denied.
        parallel_read_only_tools: Whether a response made only of read-only tool
            calls runs them at the same time. Everything else runs one by one.
        loop_guard_nudge_after: Identical tool calls (or identical errors) after
            which the model is told to try something else.
        loop_guard_stop_after: Identical tool calls (or identical errors) after
            which the turn is stopped. Must be greater than
            ``loop_guard_nudge_after``.
        max_recovery_nudges: Most times in a row the engine nudges the model
            after a response that is empty, reasoning-only, cut off by the output
            limit or aborted for repeating itself, before it stops the turn.
        verify_nudge: Whether the model is reminded once to check its work when
            it finishes after editing files without running anything.
        malformed_calls_before_constrained: Unusable calls of the same tool in a
            row after which the next request constrains the output.
        constrained_retry: How that request is constrained. ``auto`` (the
            default) follows the model profile: a JSON Schema of the tool call
            is sent as ``response_format`` when the profile says the model's
            servers take one. ``response_format`` sends it whatever the
            profile says; ``off`` never constrains.
        thinking: Reasoning effort of loop requests; ``default`` leaves it to the
            model profile.
        max_output_tokens: Output limit per request, reasoning included; ``None``
            leaves it to the model profile.
        repetition_min_chars: Length of repeated text at the end of a streamed
            response from which it counts as a degenerate loop and is aborted.
        repetition_min_repeats: Fewest repetitions of a unit that count as a loop.
        repetition_max_period: Longest repeating unit, in characters, looked for.
        reasoning_budget_tokens: Most reasoning one response may contain, in
            estimated tokens, before the loop stops it and asks again with less
            thinking. ``None`` (the default) takes the model profile's budget;
            0 sets none.
        reasoning_budget_seconds: Longest the model may reason in one response
            before the loop does the same. ``None`` takes the model profile's;
            0 sets none.
        reasoning_budget_retries: Most times in a row one request is asked again
            with less thinking, after its reasoning went over budget or
            degenerated into repeating itself. After that such a response is
            treated as one without an answer (see ``max_recovery_nudges``).
    """

    max_steps: int = Field(default=100, gt=0)
    max_turn_tokens: int = Field(default=4_000_000, gt=0)
    max_turn_seconds: float = Field(default=3600.0, gt=0, le=MAX_TIMEOUT_S, allow_inf_nan=False)
    tool_timeout_s: float = Field(default=900.0, gt=0, le=MAX_TIMEOUT_S, allow_inf_nan=False)
    approval_timeout_s: float = Field(default=3600.0, gt=0, le=MAX_TIMEOUT_S, allow_inf_nan=False)
    parallel_read_only_tools: bool = True
    loop_guard_nudge_after: int = Field(default=3, ge=2)
    loop_guard_stop_after: int = Field(default=5, ge=3)
    max_recovery_nudges: int = Field(default=3, ge=0)
    verify_nudge: bool = True
    malformed_calls_before_constrained: int = Field(default=2, ge=1)
    constrained_retry: Literal["auto", "off", "response_format"] = "auto"
    thinking: Literal["default", "off", "low", "medium", "high"] = "low"
    max_output_tokens: int | None = Field(default=None, gt=0)
    repetition_min_chars: int = Field(default=800, ge=16)
    repetition_min_repeats: int = Field(default=6, ge=3)
    repetition_max_period: int = Field(default=400, ge=1)
    reasoning_budget_tokens: int | None = Field(default=None, ge=0)
    reasoning_budget_seconds: float | None = Field(
        default=None, ge=0, le=MAX_TIMEOUT_S, allow_inf_nan=False
    )
    reasoning_budget_retries: int = Field(default=2, ge=0, le=5)

    @model_validator(mode="after")
    def _check_guard(self) -> "EngineConfig":
        if self.loop_guard_nudge_after >= self.loop_guard_stop_after:
            raise ValueError("loop_guard_nudge_after must be smaller than loop_guard_stop_after")
        return self


class ExploreConfig(_Section):
    """The read-only ``explore`` subagent (``atrox.engine.explore``).

    The main agent hands it a question; it answers from a fresh context with the
    read-only tools and returns a short report, so the files it reads never reach
    the main agent's context.

    Attributes:
        enabled: Whether new sessions get the ``explore`` tool. Turning it off
            changes the tool list, so it applies to new sessions only.
        max_steps: Most model requests of one exploration (the model may ask for
            fewer with the tool's ``max_steps`` argument, never for more).
        max_tokens: Most tokens (prompt plus output, summed over the requests)
            one exploration may use.
        max_seconds: Longest wall-clock time of one exploration, before the
            helper is told to write its report. Keep it below
            ``engine.tool_timeout_s``, which ends the call outright.
        report_max_tokens: Longest report handed back to the main agent; a longer
            one is cut by the harness.
        concurrency: Explorations that may run at the same time when the main
            agent asks for several at once. 1 (the default) runs them one after
            another, which a single-slot local model server needs.
        agents_md: Whether the helper's prompt includes the project's AGENTS.md.
    """

    enabled: bool = True
    max_steps: int = Field(default=12, gt=1, le=100)
    max_tokens: int = Field(default=400_000, gt=0)
    max_seconds: float = Field(default=420.0, gt=0, le=MAX_TIMEOUT_S, allow_inf_nan=False)
    report_max_tokens: int = Field(default=1_000, ge=200, le=8_000)
    concurrency: int = Field(default=1, ge=1, le=16)
    agents_md: bool = False


class PluginsConfig(_Section):
    """Installed plugins (``atrox.extensions.plugins``).

    Attributes:
        agents: Whether sessions offer the plugins' read-only agents through the
            ``agent`` tool (deferred in the tool catalogue). They run like the
            ``explore`` helper, with its caps (``[explore]``). Applies to new
            sessions only.
        clone_timeout_s: Longest time one git fetch of a plugin or marketplace
            may take, all git commands together.
        clone_max_mb: Most disk space one such clone may take (the checkout and
            its ``.git`` together); a larger one is stopped and removed.
        clone_max_files: Most files and directories one such clone may hold.
    """

    agents: bool = True
    clone_timeout_s: float = Field(default=300.0, gt=0, le=MAX_TIMEOUT_S, allow_inf_nan=False)
    clone_max_mb: int = Field(default=100, ge=1, le=10_000)
    clone_max_files: int = Field(default=20_000, ge=100, le=1_000_000)


class ToolsConfig(_Section):
    """Bounds the built-in tools apply (``atrox.tools.ToolLimits``).

    Every limit is finite and has a ceiling, so a configuration file cannot switch
    one off with an absurd value.

    Attributes:
        bash_default_timeout_s: Timeout of a ``bash`` call that gives none.
        bash_max_timeout_s: Largest timeout a ``bash`` call may ask for; larger
            values are lowered to it. Must not be below
            ``bash_default_timeout_s``.
        helper_timeout_s: Timeout of the short helper commands the file and search
            tools run in the sandbox.
        read_default_lines: Lines ``read`` returns when no ``limit`` is given.
        read_max_line_chars: Longest line ``read`` shows before cutting it.
        read_page_tokens: Largest ``read`` result, in estimated tokens; ``read``
            returns fewer lines to stay within it. Must not exceed 90% of
            ``context.tool_output_cap_tokens`` (``TOOL_RESULT_CAP_SHARE``), or
            the output pipeline would cut pages in the middle; checked by
            :class:`AtroxConfig`. When not set, it is derived from the cap
            (1,800 for the default cap of 2,000).
        max_text_file_bytes: Largest file ``read`` and ``edit`` load.
        grep_default_limit: Result lines ``grep`` returns when no ``limit`` is given.
        grep_max_limit: Largest ``limit`` ``grep`` accepts. Must not be below
            ``grep_default_limit``.
        grep_max_columns: Longest matching line ``grep`` shows before cutting it.
        glob_limit: Most paths ``glob`` returns.
        todo_max_items: Most items a todo list may hold.
        todo_max_chars: Longest text of one todo item.
        edit_failures_before_hint: Consecutive failed edits of one file after which
            ``edit`` suggests ``write``.
        diff_max_lines: Longest diff snippet ``edit`` returns.
    """

    bash_default_timeout_s: float = Field(
        default=120.0, gt=0, le=MAX_TIMEOUT_S, allow_inf_nan=False
    )
    bash_max_timeout_s: float = Field(default=600.0, gt=0, le=MAX_TIMEOUT_S, allow_inf_nan=False)
    helper_timeout_s: float = Field(default=30.0, gt=0, le=MAX_TIMEOUT_S, allow_inf_nan=False)
    read_default_lines: int = Field(default=2000, gt=0, le=MAX_TOOL_LINES)
    read_max_line_chars: int = Field(default=2000, gt=0, le=MAX_TOOL_LINES)
    read_page_tokens: int = Field(default=1800, gt=0, le=MAX_TOOL_TOKENS)
    max_text_file_bytes: int = Field(default=16 * 1024 * 1024, gt=0, le=MAX_TEXT_FILE_BYTES)
    grep_default_limit: int = Field(default=100, gt=0, le=MAX_TOOL_LINES)
    grep_max_limit: int = Field(default=1000, gt=0, le=MAX_TOOL_LINES)
    grep_max_columns: int = Field(default=300, gt=0, le=MAX_TOOL_LINES)
    glob_limit: int = Field(default=200, gt=0, le=MAX_TOOL_LINES)
    todo_max_items: int = Field(default=50, gt=0, le=MAX_TOOL_LINES)
    todo_max_chars: int = Field(default=500, gt=0, le=MAX_TOOL_LINES)
    edit_failures_before_hint: int = Field(default=2, ge=1, le=MAX_RETRIES)
    diff_max_lines: int = Field(default=40, gt=0, le=MAX_TOOL_LINES)

    @model_validator(mode="after")
    def _check_order(self) -> "ToolsConfig":
        if self.bash_default_timeout_s > self.bash_max_timeout_s:
            raise ValueError("bash_default_timeout_s must not exceed bash_max_timeout_s")
        if self.grep_default_limit > self.grep_max_limit:
            raise ValueError("grep_default_limit must not exceed grep_max_limit")
        return self


class McpConfig(_Section):
    """Time limits of MCP server connections.

    Only the limits live here; which servers exist is read by the MCP client from
    its own files (``<home>/mcp.json`` and the project's ``.mcp.json``).

    Attributes:
        connect_timeout_s: Limit for starting a server, negotiating the protocol
            and listing its tools.
        call_timeout_s: Limit for one tool call.
        request_timeout_s: Limit for every other request (lists, resource reads,
            prompts).
        shutdown_timeout_s: Limit for closing a server's session.
        input_timeout_s: Longest wait for the user (a form, an OAuth browser step)
            that is not counted against a request's own limit.
        startup_wait_s: Longest a session start waits for the servers' first
            connection. Servers connect in the background; one that is slower
            than this is not in the tool catalogue the session starts with, and
            its tools become searchable when it is ready.
    """

    startup_wait_s: float = Field(default=10.0, gt=0, le=MAX_TIMEOUT_S, allow_inf_nan=False)
    connect_timeout_s: float = Field(default=30.0, gt=0, le=MAX_TIMEOUT_S, allow_inf_nan=False)
    call_timeout_s: float = Field(default=60.0, gt=0, le=MAX_TIMEOUT_S, allow_inf_nan=False)
    request_timeout_s: float = Field(default=30.0, gt=0, le=MAX_TIMEOUT_S, allow_inf_nan=False)
    shutdown_timeout_s: float = Field(default=15.0, gt=0, le=MAX_TIMEOUT_S, allow_inf_nan=False)
    input_timeout_s: float = Field(default=300.0, gt=0, le=MAX_TIMEOUT_S, allow_inf_nan=False)


class ToolSearchConfig(_Section):
    """Which extension tools are deferred behind ``tool_search`` (``[tool_search]``).

    Read by ``atrox.extensions.toolsearch``. The built-in tools are always loaded;
    this section is about the tools of MCP servers and plugins.

    Attributes:
        enabled: With ``false`` nothing is deferred: every tool definition is sent
            with every request and there is no ``tool_search``.
        always_load: Tool-name patterns (``*`` and ``?`` wildcards, e.g.
            ``mcp__github__get_*``) that are always loaded. A server's own
            ``alwaysLoad`` flag has the same effect for all of its tools.
        small_source_max_tools: A server or plugin offering at most this many
            tools has all of them loaded. ``0`` switches the rule off.
        catalogue_max_tokens: Largest catalogue of deferred tools in the prompt
            prefix. Beyond it, sources are shortened to names, then to counts.
        summary_chars: Longest one-line summary of a tool in the catalogue.
        max_results: Definitions ``tool_search`` returns when the model does not
            say. Must not exceed ``max_results_limit``.
        max_results_limit: Largest ``max_results`` the model may ask for.
        result_max_tokens: Largest ``tool_search`` result. Must not exceed 90%
            of ``context.tool_output_cap_tokens``, or the output pipeline would
            cut results in the middle; checked by :class:`AtroxConfig`. When not
            set, it is 1,500, or 90% of the cap if that is smaller.
        pinned_max_tokens: Total size of the ``tool_search`` results of a session
            that are pinned, that is, kept out of tier-1 masking so the
            definitions stay readable. Results beyond the total are ordinary
            tool results. ``0`` pins nothing.
    """

    enabled: bool = True
    always_load: tuple[str, ...] = ()
    small_source_max_tools: int = Field(default=3, ge=0, le=MAX_TOOL_LINES)
    catalogue_max_tokens: int = Field(default=1000, gt=0, le=MAX_TOOL_TOKENS)
    summary_chars: int = Field(default=80, ge=20, le=MAX_TOOL_LINES)
    max_results: int = Field(default=5, gt=0, le=MAX_TOOL_LINES)
    max_results_limit: int = Field(default=10, gt=0, le=MAX_TOOL_LINES)
    result_max_tokens: int = Field(
        default=_DEFAULT_TOOL_SEARCH_RESULT_TOKENS, gt=0, le=MAX_TOOL_TOKENS
    )
    pinned_max_tokens: int = Field(default=3000, ge=0, le=MAX_TOOL_TOKENS)

    @model_validator(mode="after")
    def _check_order(self) -> "ToolSearchConfig":
        if self.max_results > self.max_results_limit:
            raise ValueError("max_results must not exceed max_results_limit")
        return self


class MemoryConfig(_Section):
    """The file memory in the workspace's ``.agent/`` directory (``[memory]``).

    Attributes:
        enabled: Whether sessions use memory at all: the index in the prompt, the
            per-turn "where am I" block, the action log, the handoff in
            ``progress.md`` and the memory tools.
        session_end_handoff: Who writes the handoff when a session ends: ``model``
            asks the model once (one more request on top of the history) if the
            session ran a tool and ended normally; ``harness`` never asks and
            writes the entry from the action log and the todo list.
    """

    enabled: bool = True
    session_end_handoff: Literal["model", "harness"] = "model"


class SkillsConfig(_Section):
    """Agent Skills (``[skills]``).

    Attributes:
        enabled: Whether skills are discovered, listed in the prompt and loadable
            with the ``skill`` tool.
        discovery_timeout_s: Longest a session start waits for the search of the
            skill directories; past it the session starts without skills.
    """

    enabled: bool = True
    discovery_timeout_s: float = Field(default=5.0, gt=0, le=MAX_TIMEOUT_S, allow_inf_nan=False)


class IntegrityConfig(_Section):
    """The caps of the integrity check's scans (``[integrity]``; ``atrox.safety.integrity``).

    Only the user's own configuration, the environment and the command line set
    this section: a project must not be able to lower the caps (to make its files
    unverifiable) or raise them (to make every step slow). Reaching a cap is not an
    attack: the session goes on, but every host-executed write needs a person's
    answer for the rest of it (``integrity.unverifiable``). Raise the caps for a
    monorepo; each check then takes longer.

    Attributes:
        max_tree_entries: Entries tracked one by one in a host-executed tree
            (``.vscode/``, a hooks directory).
        max_hash_seconds: Time one scan may spend hashing host-executed files.
        max_git_dirs: Git directories tracked (repository, submodules, worktrees,
            nested repositories).
        max_includes: Git config ``include``/``includeIf`` targets tracked.
        max_nested_directories: Directories searched for nested repositories and
            instruction files.
    """

    max_tree_entries: int = Field(default=512, ge=1, le=1_000_000)
    max_hash_seconds: float = Field(default=5.0, gt=0, le=MAX_TIMEOUT_S, allow_inf_nan=False)
    max_git_dirs: int = Field(default=64, ge=1, le=100_000)
    max_includes: int = Field(default=64, ge=1, le=100_000)
    max_nested_directories: int = Field(default=5000, ge=1, le=10_000_000)


class SnapshotsConfig(_Section):
    """Workspace snapshots, the store behind ``atrox undo`` (``[snapshots]``).

    Only the user's own configuration, the environment and the command line set
    this section: what undo covers must not be decided from inside the workspace.

    Attributes:
        enabled: Whether a snapshot is taken before every write step.
        extra_excludes: Patterns (``.gitignore`` syntax, relative to the workspace)
            left out of snapshots in addition to the built-in ones.
    """

    enabled: bool = True
    extra_excludes: tuple[str, ...] = ()


class TracingConfig(_Section):
    """The run tracer, which writes every session's events under ``<home>/traces``.

    Attributes:
        enabled: Whether sessions are traced at all.
        max_bytes: Size cap of one session's event file; past it the trace is
            marked truncated and only metrics are written.
    """

    enabled: bool = True
    max_bytes: int = Field(default=256 * 1024 * 1024, gt=0, le=MAX_TRACE_BYTES)


MAX_RESTART_ARGS: Final[int] = 64
_DAY_S: Final[float] = 86_400.0


class WatchdogConfig(_Section):
    """The model-server watchdog (``[watchdog]``; ``atrox.goals.watchdog``).

    When the model server stops answering, goals (and headless runs that ask for it)
    wait with exponential back-off between health checks instead of failing. If
    ``restart_command`` is set, it is run after ``restart_after`` failed checks in a
    row: a command of the user's own, such as an ``lms`` invocation that loads the
    model again. It is **never run by default**, runs without a shell, with a
    timeout, at most once per ``restart_cooldown_s`` across every ATROX process of
    the home (a lock and a time stamp under ``<home>/watchdog``), and every run is
    written to the audit log. Only the user's own configuration, the environment and
    the command line set this section.

    Attributes:
        first_wait_s: The first wait before checking again (then doubled).
        max_wait_s: The longest wait between two checks.
        restart_command: The program and its arguments; empty runs nothing.
        restart_after: Failed health checks in a row before the command runs.
        restart_timeout_s: How long the command may run.
        restart_cooldown_s: The shortest time between two runs of the command.
        max_restarts: Runs of the command per outage; past them the watchdog
            only waits.
        restart_grace_s: How long to give the server after the command before the
            next check.
        interactive_wait_s: How long a headless run (``-p``) waits for the model
            server to come back after a turn ended because it was not there, summed
            over the turn's outages (like ``tui_wait_s``), before it gives up (exit
            code 3, resumable); 0 (default) gives up at once, as before. The turn
            carries on with what is left of its step, token and time budgets, and
            an outage that follows another starts at twice the last wait.
        tui_wait_s: How long the terminal UI waits for the model server per turn,
            summed over the turn's outages, before it stops the turn (resumable with
            ``/continue``).
        max_verifier_errors: A goal's verifier that could not run this many times
            in a row (Docker, a mount, an unreadable workspace) blocks the goal.
    """

    first_wait_s: float = Field(default=30.0, gt=0, le=MAX_TIMEOUT_S, allow_inf_nan=False)
    max_wait_s: float = Field(default=600.0, gt=0, le=MAX_TIMEOUT_S, allow_inf_nan=False)
    restart_command: tuple[str, ...] = Field(default=(), max_length=MAX_RESTART_ARGS)
    restart_after: int = Field(default=2, ge=1, le=1000)
    restart_timeout_s: float = Field(default=180.0, gt=0, le=MAX_TIMEOUT_S, allow_inf_nan=False)
    restart_cooldown_s: float = Field(default=900.0, ge=0, le=MAX_TIMEOUT_S, allow_inf_nan=False)
    max_restarts: int = Field(default=3, ge=0, le=1000)
    restart_grace_s: float = Field(default=30.0, ge=0, le=MAX_TIMEOUT_S, allow_inf_nan=False)
    interactive_wait_s: float = Field(default=0.0, ge=0, le=MAX_TIMEOUT_S, allow_inf_nan=False)
    tui_wait_s: float = Field(default=1800.0, gt=0, le=MAX_TIMEOUT_S, allow_inf_nan=False)
    max_verifier_errors: int = Field(default=5, ge=1, le=1000)

    @field_validator("restart_command")
    @classmethod
    def _plain_arguments(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if any(not part or "\x00" in part for part in value):
            raise ValueError("restart_command must not have empty arguments or NUL bytes")
        return value


class HygieneConfig(_Section):
    """Disk and log hygiene: what ``atrox gc`` (and the automatic clean-up) removes.

    Nothing a running session needs is ever removed: files whose lock a live
    process holds (sessions, traces, goals) are skipped, and spilled tool output
    newer than the oldest live session is kept. The audit log is never deleted, only
    archived (moved to ``archive/``), and quarantined file versions are only removed
    once they are older than ``quarantine_max_age_days``. Only the user's own
    configuration, the environment and the command line set this section.

    Attributes:
        auto: Whether goal supervisors run the clean-up on their own, at most
            once per ``auto_interval_s`` (whichever process gets the lock).
        auto_interval_s: The shortest time between two automatic clean-ups.
        traces_max_bytes: Most bytes all traces together may hold; the oldest
            go first.
        traces_max_age_days: Traces older than this are removed (0 keeps all).
        sessions_max_age_days: Session files not written for this long are
            removed (0 keeps all).
        sessions_max_bytes: Most bytes all session files together may hold; the
            least recently written go first.
        spill_max_bytes: Most bytes of spilled tool output (``.agent/logs/out``)
            per workspace; the oldest go first.
        spill_max_age_days: Spilled output older than this is removed (0 keeps all).
        goal_events_max_bytes: An event stream of a goal larger than this is
            rotated (it moves to ``events.1.jsonl``, replacing the previous one,
            and a fresh stream starts).
        verify_logs_kept: Verifier logs kept per goal (the newest).
        snapshots_max_age_days: Snapshots older than this are dropped (``atrox
            undo`` cannot go back further); the newest one always stays.
        snapshots_per_session: Snapshots kept per session.
        audit_archive_bytes: Archive the live audit log once it is larger than this.
        quarantine_max_age_days: Quarantined file versions older than this are
            removed (0 keeps all).
        temp_max_age_s: Leftover temporary files of interrupted atomic writes
            older than this are removed.
    """

    auto: bool = True
    auto_interval_s: float = Field(default=6 * 3600.0, gt=0, le=30 * _DAY_S, allow_inf_nan=False)
    traces_max_bytes: int = Field(default=2 * 1024**3, gt=0, le=MAX_TRACE_BYTES)
    traces_max_age_days: int = Field(default=30, ge=0, le=36_500)
    sessions_max_age_days: int = Field(default=90, ge=0, le=36_500)
    sessions_max_bytes: int = Field(default=2 * 1024**3, gt=0, le=MAX_TRACE_BYTES)
    spill_max_bytes: int = Field(default=512 * 1024**2, gt=0, le=MAX_TRACE_BYTES)
    spill_max_age_days: int = Field(default=14, ge=0, le=36_500)
    goal_events_max_bytes: int = Field(default=64 * 1024**2, ge=1024, le=MAX_TRACE_BYTES)
    verify_logs_kept: int = Field(default=50, ge=1, le=1_000_000)
    snapshots_max_age_days: int = Field(default=30, ge=1, le=36_500)
    snapshots_per_session: int = Field(default=200, ge=1, le=1_000_000)
    audit_archive_bytes: int = Field(default=256 * 1024**2, ge=1024, le=MAX_TRACE_BYTES)
    quarantine_max_age_days: int = Field(default=90, ge=0, le=36_500)
    temp_max_age_s: float = Field(default=3600.0, ge=1, le=30 * _DAY_S, allow_inf_nan=False)


class CliConfig(_Section):
    """Defaults of the ``atrox`` command line; flags override them.

    Attributes:
        format: Output of headless mode (``-p``): ``jsonl`` is the event stream,
            ``text`` is for people, ``auto`` picks ``text`` on a terminal and
            ``jsonl`` when the output is piped.
        color: Whether ``text`` output is coloured; ``auto`` colours on a terminal
            unless ``NO_COLOR`` is set.
        tool_preview_lines: Lines of each tool result shown in ``text`` output
            (0 shows none).
        show_reasoning: Whether the model's reasoning is shown in ``text`` output.
    """

    format: Literal["auto", "jsonl", "text"] = "auto"
    color: Literal["auto", "always", "never"] = "auto"
    tool_preview_lines: int = Field(default=8, ge=0, le=MAX_TOOL_LINES)
    show_reasoning: bool = False


class GuardrailsConfig(_Section):
    """The guardrails master switch.

    Attributes:
        mode: ``on`` (default) enforces the safety policy. ``off`` bypasses approval
            prompts, taint gating and the policy engine; recovery features
            (snapshots, audit log, loop guards, resource caps) stay active.
    """

    mode: Literal["on", "off"] = "on"

    @property
    def enabled(self) -> bool:
        """Whether guardrails are on."""
        return self.mode == "on"


class RelaxRule(_Section):
    """Switches a built-in always-ask rule off, wholly or for matching calls.

    Attributes:
        rule: Id of the built-in rule, e.g. ``builtin.git-remote-write``.
        match: A rule pattern (``bash(git push origin:*)``, ``mcp__mail__send``);
            the built-in rule is relaxed only for calls it matches. ``None``
            relaxes the rule for every call.
    """

    rule: str = Field(pattern=r"^builtin\.[a-z0-9-]+$")
    match: str | None = Field(default=None, min_length=1)


class ProjectPermissions(_Section):
    """Permission rules a *trusted* project file adds to the user's.

    Attributes:
        deny: Patterns of calls that are refused.
        ask: Patterns of calls a person must approve.
        allow: Patterns of calls that run without asking. They never override a
            built-in always-ask rule or a ``deny``/``ask`` rule.
    """

    deny: tuple[str, ...] = ()
    ask: tuple[str, ...] = ()
    allow: tuple[str, ...] = ()


class PermissionsConfig(ProjectPermissions):
    """The user's permission rules and mode (``[permissions]``; see ``atrox.safety``).

    Precedence is deny, then ask, then allow, in every mode. The pattern syntax is
    documented in ``atrox.safety.rules``.

    Attributes:
        mode: ``default`` asks before file edits and unlisted tools;
            ``accept-edits`` lets file edits inside the workspace through;
            ``plan`` allows read-only tools only.
        relax: Built-in always-ask rules the user switches off.
        trusted_hosts: Hosts (``api.example.com``, ``*.example.com``) that
            mutating HTTP requests may go to without asking.
        unattended: What is answered when a call needs approval and nobody can be
            asked (headless runs): ``deny`` (default) or ``allow``. A tainted
            session denies whatever this says.
        trusted_sources: Tool-name patterns (``mcp__docs__*``, ``web_fetch``)
            whose output does not taint the session (``atrox.safety.taint``).
        workspace: Whether sessions in the workspace start tainted
            (``atrox.safety.taint``). ``auto`` (default) follows project trust:
            a workspace the user has not trusted (``atrox trust``,
            ``--trust-project``) starts tainted. ``trusted`` and ``untrusted``
            override that.
    """

    mode: Literal["default", "accept-edits", "plan"] = "default"
    relax: tuple[RelaxRule, ...] = ()
    trusted_hosts: tuple[str, ...] = ()
    unattended: Literal["deny", "allow"] = "deny"
    trusted_sources: tuple[str, ...] = ()
    workspace: Literal["auto", "trusted", "untrusted"] = "auto"


class PathsConfig(_Section):
    """Where ATROX keeps its own files.

    Attributes:
        home: Directory for user-level state (sessions, audit log, user config).
            A leading ``~`` is expanded.
    """

    home: Path = Field(default=Path("~") / CONFIG_DIR_NAME, validate_default=True)

    @field_validator("home")
    @classmethod
    def _expand_home(cls, value: Path) -> Path:
        return value.expanduser()


class AtroxConfig(_Section):
    """The complete, immutable configuration of one ATROX process.

    Attributes:
        provider: Model server settings.
        sandbox: Execution sandbox settings.
        context: Context budget settings.
        engine: Agent loop limits.
        explore: The read-only ``explore`` subagent.
        plugins: Installed plugins: their agents, the bounds of a git fetch.
        tools: Limits of the built-in tools.
        mcp: Time limits of MCP server connections.
        tool_search: Which extension tools are deferred behind ``tool_search``.
        memory: The file memory in ``.agent/``.
        skills: Agent Skills.
        snapshots: Workspace snapshots (undo).
        tracing: The run tracer.
        watchdog: The model-server watchdog (waiting, an optional restart command).
        hygiene: What ``atrox gc`` and the automatic clean-up remove.
        cli: Defaults of the command line.
        guardrails: The guardrails master switch.
        permissions: The user's permission rules and mode.
        paths: File locations.
    """

    provider: ProviderConfig = ProviderConfig()
    sandbox: SandboxConfig = SandboxConfig()
    context: ContextConfig = ContextConfig()
    engine: EngineConfig = EngineConfig()
    explore: ExploreConfig = ExploreConfig()
    plugins: PluginsConfig = PluginsConfig()
    tools: ToolsConfig = ToolsConfig()
    mcp: McpConfig = McpConfig()
    tool_search: ToolSearchConfig = ToolSearchConfig()
    memory: MemoryConfig = MemoryConfig()
    skills: SkillsConfig = SkillsConfig()
    snapshots: SnapshotsConfig = SnapshotsConfig()
    integrity: IntegrityConfig = IntegrityConfig()
    tracing: TracingConfig = TracingConfig()
    watchdog: WatchdogConfig = WatchdogConfig()
    hygiene: HygieneConfig = HygieneConfig()
    cli: CliConfig = CliConfig()
    guardrails: GuardrailsConfig = GuardrailsConfig()
    permissions: PermissionsConfig = PermissionsConfig()
    paths: PathsConfig = Field(default_factory=PathsConfig)

    @model_validator(mode="after")
    def _fit_tool_results(self) -> "AtroxConfig":
        """Fit the self-sized tool results to the tier-0 output cap.

        A size that is not set is derived from the cap; one that is set must
        leave the margin free, or the pipeline would cut those results in the
        middle (#56).
        """
        cap = self.context.tool_output_cap_tokens
        room = max(1, int(cap * TOOL_RESULT_CAP_SHARE))
        tools, search = self.tools, self.tool_search
        if "read_page_tokens" not in tools.model_fields_set:
            tools = tools.model_copy(update={"read_page_tokens": room})
        elif tools.read_page_tokens > room:
            raise ValueError(
                f"tools.read_page_tokens ({tools.read_page_tokens}) must be at most 90% "
                f"of context.tool_output_cap_tokens ({cap}), that is at most {room}; "
                "lower it, raise the cap, or leave it unset to derive it from the cap"
            )
        if "result_max_tokens" not in search.model_fields_set:
            search = search.model_copy(
                update={"result_max_tokens": min(_DEFAULT_TOOL_SEARCH_RESULT_TOKENS, room)}
            )
        elif search.result_max_tokens > room:
            raise ValueError(
                f"tool_search.result_max_tokens ({search.result_max_tokens}) must be at "
                f"most 90% of context.tool_output_cap_tokens ({cap}), that is at most "
                f"{room}; lower it, raise the cap, or leave it unset"
            )
        # The models are frozen; replacing a validated section before the object is
        # handed out keeps both of them immutable to every caller.
        self.__dict__["tools"] = tools
        self.__dict__["tool_search"] = search
        return self


@dataclass(frozen=True, slots=True)
class IgnoredSetting:
    """A setting that was present in a source but deliberately not applied.

    Attributes:
        key: Dotted key, e.g. ``guardrails.mode``.
        source: Where the setting was found (path of the config file).
        reason: Why it was not applied, in words fit to show the user.
    """

    key: str
    source: str
    reason: str


@dataclass(frozen=True, slots=True)
class LoadedConfig:
    """The result of :func:`load_config`.

    Attributes:
        config: The validated, frozen configuration.
        ignored: Settings that were skipped, sorted by key. Empty when nothing
            was skipped.
        sources: Where each setting's value came from: dotted key (one per leaf
            of the configuration, e.g. ``provider.timeouts.read_s``) to a label.
            ``default`` (:data:`SOURCE_DEFAULT`) for a value no source set,
            the path of the user or project file, ``env ATROX_...`` for an
            environment variable, and the ``overrides_source`` given to
            :func:`load_config` for an override.
        user_config: The user file that was looked for (it may not exist).
        project_config: The project file that was looked for (it may not exist);
            ``None`` when it is the user file.
        project_trusted: Whether the project file was applied in full.
        project_permissions: The ``deny``/``ask``/``allow`` rules of a trusted
            project file. Empty for an untrusted project.
    """

    config: AtroxConfig
    ignored: tuple[IgnoredSetting, ...] = ()
    sources: Mapping[str, str] = field(default_factory=dict)
    user_config: Path | None = None
    project_config: Path | None = None
    project_trusted: bool = False
    project_permissions: ProjectPermissions = field(default_factory=ProjectPermissions)


def load_config(  # noqa: PLR0913 - one keyword per source
    *,
    project_dir: Path | None = None,
    user_config: Path | None = None,
    env: Mapping[str, str] | None = None,
    overrides: Mapping[str, Any] | None = None,
    project_trusted: bool = False,
    overrides_source: str = "override",
    project_content: bytes | None = None,
) -> LoadedConfig:
    """Build the configuration from all sources (see the module docstring for order).

    Missing files are skipped. Every argument has a default taken from the process
    environment; tests pass all of them to stay independent of the machine.

    Args:
        project_dir: Directory whose ``.atrox/config.toml`` is the project file.
            Defaults to the current directory. Parent directories are not searched.
        user_config: Path of the user file. Defaults to ``~/.atrox/config.toml``.
        env: Environment to read ``ATROX_*`` variables from. Defaults to
            ``os.environ``.
        overrides: Nested mapping applied last, e.g.
            ``{"provider": {"model": "qwen3"}}``.
        project_trusted: Whether the user has trusted this project. When false (the
            default), keys in :data:`PROJECT_RESTRICTED_KEYS` found in the project
            file are skipped and listed in the result instead of applied.
        overrides_source: Label for values that come from ``overrides`` in
            :attr:`LoadedConfig.sources` (the command line passes its own).
        project_content: The bytes of the project file, if the caller has read
            them already. The file is then *not* read here. A caller that decides
            ``project_trusted`` from the file's content (a stored hash) must pass
            the very bytes it hashed, so that what was checked is what is applied:
            reading the file a second time would let it be swapped in between.
            Empty bytes stand for "no project file".

    Returns:
        The configuration and the settings that were skipped.

    Raises:
        ConfigError: If a file cannot be read or parsed, or the merged result is not
            valid (unknown key, wrong type, value out of range). The message names
            every offending key.
    """
    if user_config is None:
        user_config = Path.home() / CONFIG_DIR_NAME / CONFIG_FILE_NAME
    if project_dir is None:
        project_dir = Path.cwd()
    project_config = project_dir / CONFIG_DIR_NAME / CONFIG_FILE_NAME

    merged: dict[str, Any] = {}
    set_by: dict[str, str] = {}
    user = _read_toml(user_config)
    _merge(merged, user)
    _note_sources(set_by, user, str(user_config))
    # Started in the home directory, the project file *is* the user file: it has
    # been applied above with the user's authority and is not read again.
    same_file = _same_file(user_config, project_config)
    if same_file:
        project: dict[str, Any] = {}
    elif project_content is not None:
        project = _parse_toml(project_content, project_config)
    else:
        project = _read_toml(project_config)
    dropped: list[str] = []
    if not project_trusted:
        project = _without_restricted(project, "", dropped)
    project_rules, user_only = _split_project_permissions(project)
    never: list[str] = []
    project = _without_keys(project, "", USER_ONLY_KEYS, never)
    _merge(merged, project)
    _note_sources(set_by, project, str(project_config))
    names: dict[str, str] = {}
    from_env = _from_env(os.environ if env is None else env, names)
    _merge(merged, from_env)
    for key in _leaves_of(from_env):
        _note_source(set_by, key, f"env {names[key]}")
    if overrides:
        _merge(merged, overrides)
        _note_sources(set_by, overrides, overrides_source)

    try:
        config = AtroxConfig.model_validate(merged)
    except ValidationError as exc:
        problems = "\n".join(
            f"  {'.'.join(str(part) for part in error['loc']) or '<root>'}: {error['msg']}"
            for error in exc.errors(include_url=False)
        )
        raise ConfigError(f"invalid configuration:\n{problems}") from exc
    try:
        project_permissions = ProjectPermissions.model_validate(project_rules)
    except ValidationError as exc:
        problems = "\n".join(
            f"  permissions.{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
            for error in exc.errors(include_url=False)
        )
        raise ConfigError(f"{project_config}: invalid configuration:\n{problems}") from exc
    skipped = [
        IgnoredSetting(key=key, source=str(project_config), reason=_UNTRUSTED_REASON)
        for key in dropped
    ]
    skipped.extend(
        IgnoredSetting(key=key, source=str(project_config), reason=_USER_ONLY_REASON)
        for key in user_only
    )
    skipped.extend(
        IgnoredSetting(key=key, source=str(project_config), reason=_USER_ONLY_KEY_REASON)
        for key in never
    )
    ignored = tuple(sorted(skipped, key=lambda item: item.key))
    sources = {key: _source_of(key, set_by) for key in _leaves_of(config.model_dump(mode="python"))}
    return LoadedConfig(
        config=config,
        ignored=ignored,
        sources=MappingProxyType(sources),
        user_config=user_config,
        project_config=None if same_file else project_config,
        project_trusted=project_trusted,
        project_permissions=project_permissions,
    )


def _leaves_of(table: Mapping[str, Any], prefix: str = "") -> list[str]:
    """Return the dotted keys of every non-table value in ``table``."""
    keys: list[str] = []
    for name, value in table.items():
        key = f"{prefix}{name}"
        if isinstance(value, Mapping):
            keys.extend(_leaves_of(value, f"{key}."))
        else:
            keys.append(key)
    return keys


def _note_source(set_by: dict[str, str], key: str, source: str) -> None:
    """Record that ``key`` was set by ``source``, replacing what it overrides."""
    # A value replaces everything recorded below its key, and a value below a key
    # that held a plain value takes that key over.
    for known in [k for k in set_by if k.startswith(f"{key}.") or key.startswith(f"{k}.")]:
        del set_by[known]
    set_by[key] = source


def _note_sources(set_by: dict[str, str], table: Mapping[str, Any], source: str) -> None:
    for key in _leaves_of(table):
        _note_source(set_by, key, source)


def _source_of(key: str, set_by: Mapping[str, str]) -> str:
    """Return the source of ``key``: its own, or that of the nearest key above it."""
    parts = key.split(".")
    for end in range(len(parts), 0, -1):
        source = set_by.get(".".join(parts[:end]))
        if source is not None:
            return source
    return SOURCE_DEFAULT


def _without_keys(
    table: Mapping[str, Any], prefix: str, keys: frozenset[str], dropped: list[str]
) -> dict[str, Any]:
    """Return ``table`` without ``keys`` (and what lies below them); names go to ``dropped``.

    As in :func:`_without_restricted`, a plain value sitting where a table with one
    of the keys belongs (``sandbox = "host"``) is dropped too.
    """
    kept: dict[str, Any] = {}
    for name, value in table.items():
        key = f"{prefix}{name}"
        if any(key == k or key.startswith(f"{k}.") for k in keys):
            # An empty table sets nothing (the untrusted filter may have emptied it).
            if value != {}:
                dropped.extend(_leaves(value, key))
        elif isinstance(value, dict):
            kept[name] = _without_keys(value, f"{key}.", keys, dropped)
        elif any(k.startswith(f"{key}.") for k in keys):
            dropped.append(key)
        else:
            kept[name] = value
    return kept


def _split_project_permissions(project: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Take ``permissions`` out of a project table (it is never merged).

    Returns:
        The ``deny``/``ask``/``allow`` lists found, and the dotted names of the
        other ``permissions`` keys, which only the user's own file may set.
    """
    section = project.pop("permissions", None)
    if section is None:
        return {}, []
    if not isinstance(section, dict):
        return {}, ["permissions"]
    rules = {key: value for key, value in section.items() if key in ProjectPermissions.model_fields}
    user_only = [
        leaf
        for key, value in section.items()
        if key not in rules
        for leaf in _leaves(value, f"permissions.{key}")
    ]
    return rules, user_only


def _same_file(first: Path, second: Path) -> bool:
    return first.resolve() == second.resolve()


def _is_restricted(key: str) -> bool:
    """Whether ``key`` is a restricted key or lies below one."""
    return any(key == r or key.startswith(f"{r}.") for r in PROJECT_RESTRICTED_KEYS)


def _leads_to_restricted(key: str) -> bool:
    """Whether a restricted key lies below ``key`` (``guardrails`` -> ``guardrails.mode``)."""
    return any(r.startswith(f"{key}.") for r in PROJECT_RESTRICTED_KEYS)


def _leaves(value: object, key: str) -> list[str]:
    if isinstance(value, dict) and value:
        return [leaf for k, v in value.items() for leaf in _leaves(v, f"{key}.{k}")]
    return [key]


def _without_restricted(
    table: Mapping[str, Any], prefix: str, dropped: list[str]
) -> dict[str, Any]:
    """Return ``table`` without restricted keys; their dotted names go to ``dropped``.

    A non-table value sitting where a table with restricted keys belongs (for example
    ``guardrails = "off"``) is dropped as well, so it cannot stand in for them.
    """
    kept: dict[str, Any] = {}
    for name, value in table.items():
        key = f"{prefix}{name}"
        if _is_restricted(key):
            dropped.extend(_leaves(value, key))
        elif isinstance(value, dict):
            kept[name] = _without_restricted(value, f"{key}.", dropped)
        elif _leads_to_restricted(key):
            dropped.append(key)
        else:
            kept[name] = value
    return kept


def _read_toml(path: Path) -> dict[str, Any]:
    """Return the parsed file, or an empty dict if it does not exist."""
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return {}
    except OSError as exc:
        raise ConfigError(f"{path}: cannot read config file: {exc}") from exc
    return _parse_toml(data, path)


def _parse_toml(data: bytes, path: Path) -> dict[str, Any]:
    """Parse the content of the config file at ``path`` (named in error messages)."""
    try:
        return tomllib.loads(data.decode("utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{path}: not valid TOML: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise ConfigError(f"{path}: cannot read config file: {exc}") from exc


def _from_env(env: Mapping[str, str], names: dict[str, str] | None = None) -> dict[str, Any]:
    """Turn ``ATROX_<SECTION>__<KEY>`` variables into a nested mapping.

    If ``names`` is given, it receives the variable name behind each dotted key.
    """
    result: dict[str, Any] = {}
    # Sorted, so a parent (A__B) is always seen before its children (A__B__C).
    for name in sorted(env):
        if not name.startswith(ENV_PREFIX):
            continue
        rest = name[len(ENV_PREFIX) :]
        if _ENV_SEPARATOR not in rest:
            continue
        keys = [part.lower() for part in rest.split(_ENV_SEPARATOR)]
        if not all(keys):
            raise ConfigError(f"environment variable {name}: empty key in name")
        node = result
        for key in keys[:-1]:
            child = node.setdefault(key, {})
            if not isinstance(child, dict):
                raise ConfigError(f"environment variable {name}: conflicts with another variable")
            node = child
        node[keys[-1]] = env[name]
        if names is not None:
            names[".".join(keys)] = name
    return result


def _merge(base: dict[str, Any], extra: Mapping[str, Any]) -> None:
    """Merge ``extra`` into ``base`` in place; tables merge, other values replace."""
    for key, value in extra.items():
        current = base.get(key)
        if isinstance(current, dict) and isinstance(value, Mapping):
            _merge(current, value)
        elif isinstance(value, Mapping):
            fresh: dict[str, Any] = {}
            _merge(fresh, value)
            base[key] = fresh
        else:
            base[key] = value
