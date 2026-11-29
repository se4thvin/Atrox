"""Builds the model client a configuration asks for.

The composition root (``atrox.app``) calls :func:`build_provider`; it lives in this
layer because the HTTP client it creates may only be imported here
(``docs/ARCHITECTURE.md`` section 2, rule 6).

``provider.kind`` selects the client: ``chat_completions`` or ``anthropic``. The
API key is read from the environment variable the configuration names
(``ANTHROPIC_API_KEY`` by default for ``anthropic``); the key itself never enters
the configuration.
"""

from collections.abc import Mapping

import httpx

from atrox.core.clock import Clock
from atrox.core.config import ANTHROPIC_BASE_URL, ProviderConfig
from atrox.core.errors import ConfigError
from atrox.providers.anthropic import DEFAULT_MODEL, AnthropicProvider
from atrox.providers.base import Provider
from atrox.providers.chat_completions import ChatCompletionsProvider
from atrox.providers.profiles import ANTHROPIC_PROFILES, CLAUDE, select_profile

__all__ = ["build_provider"]


def build_provider(
    config: ProviderConfig,
    clock: Clock,
    *,
    env: Mapping[str, str],
    transport: httpx.AsyncBaseTransport | None = None,
) -> Provider:
    """Create the model client for ``config``.

    Args:
        config: The provider section of the configuration.
        clock: Time source for backoff sleeps and timeouts.
        env: The environment to read the API key from (``os.environ`` in the
            composition root).
        transport: HTTP transport to use instead of the network (tests).

    Returns:
        The client. The caller owns it and must ``close`` it.

    Raises:
        ConfigError: The Claude API is selected and its key variable is not set,
            or the configured profile name is unknown.
    """
    api_key = env.get(config.api_key_env) if config.api_key_env else None
    if config.kind == "anthropic":
        if not api_key and config.base_url.rstrip("/") == ANTHROPIC_BASE_URL:
            raise ConfigError(
                f"provider.kind is 'anthropic' but the environment variable "
                f"{config.api_key_env or 'named by provider.api_key_env'} is not set"
            )
        # A model id that says nothing (a gateway's alias) is still a Claude model.
        profile = select_profile(
            config.profile, config.model or DEFAULT_MODEL, ANTHROPIC_PROFILES, fallback=CLAUDE
        )
        return AnthropicProvider(
            httpx.AsyncClient(transport=transport), config, profile, clock, api_key=api_key
        )
    return ChatCompletionsProvider(
        httpx.AsyncClient(transport=transport),
        config,
        select_profile(config.profile, config.model),
        clock,
        api_key=api_key or None,
    )
