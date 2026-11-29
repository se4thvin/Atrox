"""Asks a model server whether it is there and which models it has.

The composition root (``atrox.app``) calls :func:`probe_server` before the first
request of a session and for ``atrox doctor``. It lives in this layer because it
needs the HTTP client (``docs/ARCHITECTURE.md`` section 2, rule 6).

What is asked:

* ``chat_completions``: ``GET <base_url>/models``, the OpenAI-compatible model
  list. It says which ids exist, not which one is loaded. LM Studio also answers
  ``GET <root>/api/v0/models`` with the load state and the loaded context length
  of each model; that second request is tried and silently skipped when the server
  does not know it (llama-server, vLLM, hosted APIs).
* ``anthropic``: ``GET <root>/v1/models``.

A probe never raises for anything the server or the network does: an unreachable
server is a result (:attr:`ServerProbe.reachable` is false), so callers can turn it
into advice. No generation request is made, so a single-slot local server is not
kept busy.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final
from urllib.parse import urlsplit

import httpx

from atrox.core.config import ProviderConfig
from atrox.providers.anthropic import API_VERSION

__all__ = [
    "DEFAULT_PROBE_TIMEOUT_S",
    "ModelInfo",
    "ServerProbe",
    "probe_server",
    "start_hint",
]

DEFAULT_PROBE_TIMEOUT_S: Final[float] = 5.0
"""Longest a probe waits for each of its requests."""

_API_SUFFIX: Final[str] = "/v1"
_HTTP_OK: Final[int] = 200
_HTTP_UNAUTHORIZED: Final[frozenset[int]] = frozenset({401, 403})
_LOCAL_HOSTS: Final[frozenset[str]] = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0"})
_LM_STUDIO_PORT: Final[int] = 1234
_LLAMA_SERVER_PORT: Final[int] = 8080
_OLLAMA_PORT: Final[int] = 11434
_EMBEDDING_KINDS: Final[frozenset[str]] = frozenset({"embeddings", "embedding"})
_BODY_PREVIEW: Final[int] = 200


@dataclass(frozen=True, slots=True)
class ModelInfo:
    """One model a server lists.

    Attributes:
        id: The model id to put in a request.
        kind: What the server says it is (``llm``, ``vlm``, ``embeddings``), if it
            says.
        loaded: Whether the model is loaded right now; ``None`` if the server does
            not say.
        context_length: The context window the model is loaded with, in tokens;
            ``None`` if the server does not say.
    """

    id: str
    kind: str | None = None
    loaded: bool | None = None
    context_length: int | None = None

    @property
    def is_chat_model(self) -> bool:
        """Whether this looks like a model one can chat with (not an embedder)."""
        if self.kind is not None:
            return self.kind.lower() not in _EMBEDDING_KINDS
        return "embed" not in self.id.lower()


@dataclass(frozen=True, slots=True)
class ServerProbe:
    """What a probe found.

    Attributes:
        url: The URL that was asked for the model list.
        reachable: Whether the server answered that request with a model list.
        models: The models it listed, in the server's order.
        status: The HTTP status of the answer, if there was one.
        detail: Why the server counts as not reachable, in words fit to show; empty
            when it is reachable.
        unauthorized: Whether the server refused the credentials.
    """

    url: str
    reachable: bool
    models: tuple[ModelInfo, ...] = ()
    status: int | None = None
    detail: str = ""
    unauthorized: bool = False

    def find(self, model_id: str) -> ModelInfo | None:
        """Return the listed model called ``model_id``, if there is one."""
        return next((model for model in self.models if model.id == model_id), None)

    def pick_model(self) -> ModelInfo | None:
        """Return the model to use when the configuration names none.

        A loaded chat model if the server reports load states, otherwise the first
        chat model it lists, otherwise ``None``.
        """
        chat = [model for model in self.models if model.is_chat_model]
        loaded = [model for model in chat if model.loaded]
        candidates = loaded or chat
        return candidates[0] if candidates else None


def start_hint(base_url: str) -> str:
    """Return advice for starting the server expected at ``base_url``.

    Recognises the default ports of the common local servers; for anything else
    the advice is to check ``provider.base_url``.
    """
    parts = urlsplit(base_url)
    try:
        port = parts.port
    except ValueError:
        port = None
    local = (parts.hostname or "").lower() in _LOCAL_HOSTS
    if local and port == _LM_STUDIO_PORT:
        return (
            f"LM Studio server not running on :{port} - start it with `lms server start` "
            "(or the Developer tab of the app) and load a model"
        )
    if local and port == _LLAMA_SERVER_PORT:
        return (
            f"no model server on :{port} - start one, for example "
            "`llama-server -m <model.gguf> --jinja --port 8080`"
        )
    if local and port == _OLLAMA_PORT:
        return f"Ollama not running on :{port} - start it with `ollama serve`"
    return (
        f"no model server answers at {base_url} - start it, or set provider.base_url "
        "(--base-url) to where it runs"
    )


async def probe_server(
    config: ProviderConfig,
    *,
    env: Mapping[str, str],
    transport: httpx.AsyncBaseTransport | None = None,
    timeout_s: float = DEFAULT_PROBE_TIMEOUT_S,
) -> ServerProbe:
    """Ask the configured server for its models.

    Args:
        config: The provider section of the configuration.
        env: The environment to read the API key from.
        transport: HTTP transport to use instead of the network (tests).
        timeout_s: Limit for each request; also bounded by
            ``config.timeouts.connect_s`` for opening the connection.

    Returns:
        The result. Never raises for network or server failures.
    """
    api_key = env.get(config.api_key_env) if config.api_key_env else None
    timeout = httpx.Timeout(timeout_s, connect=min(timeout_s, config.timeouts.connect_s))
    base = config.base_url.rstrip("/")
    async with httpx.AsyncClient(transport=transport, timeout=timeout) as client:
        if config.kind == "anthropic":
            headers = {"anthropic-version": API_VERSION}
            if api_key:
                headers["x-api-key"] = api_key
            return await _list_models(
                client, base.removesuffix(_API_SUFFIX) + _API_SUFFIX + "/models", headers
            )
        headers = {"authorization": f"Bearer {api_key}"} if api_key else {}
        probe = await _list_models(client, base + "/models", headers)
        if not probe.reachable:
            return probe
        details = await _lm_studio_details(
            client, base.removesuffix(_API_SUFFIX) + "/api/v0/models", headers
        )
        if not details:
            return probe
        merged = tuple(details.get(model.id, model) for model in probe.models)
        return ServerProbe(url=probe.url, reachable=True, models=merged, status=probe.status)


async def _list_models(
    client: httpx.AsyncClient, url: str, headers: Mapping[str, str]
) -> ServerProbe:
    try:
        response = await client.get(url, headers=dict(headers))
    except httpx.TimeoutException as exc:
        return ServerProbe(url=url, reachable=False, detail=f"timed out ({type(exc).__name__})")
    except (httpx.HTTPError, httpx.InvalidURL, OSError) as exc:
        return ServerProbe(
            url=url, reachable=False, detail=f"{type(exc).__name__}: {exc}".rstrip(": ")
        )
    status = response.status_code
    if status != _HTTP_OK:
        return ServerProbe(
            url=url,
            reachable=False,
            status=status,
            detail=f"HTTP {status}: {response.text[:_BODY_PREVIEW].strip()}".rstrip(": "),
            unauthorized=status in _HTTP_UNAUTHORIZED,
        )
    entries = _entries(response)
    if entries is None:
        return ServerProbe(
            url=url,
            reachable=False,
            status=status,
            detail="the answer is not a model list (is this an OpenAI-compatible API root?)",
        )
    models = tuple(
        ModelInfo(id=str(entry["id"]), kind=_kind(entry))
        for entry in entries
        if isinstance(entry, dict) and entry.get("id")
    )
    return ServerProbe(url=url, reachable=True, models=models, status=status)


async def _lm_studio_details(
    client: httpx.AsyncClient, url: str, headers: Mapping[str, str]
) -> dict[str, ModelInfo]:
    """Return LM Studio's per-model details by id; empty if the server has none."""
    try:
        response = await client.get(url, headers=dict(headers))
    except (httpx.HTTPError, httpx.InvalidURL, OSError):
        return {}
    if response.status_code != _HTTP_OK:
        return {}
    details: dict[str, ModelInfo] = {}
    for entry in _entries(response) or ():
        if not isinstance(entry, dict) or not entry.get("id"):
            continue
        state = entry.get("state")
        length = entry.get("loaded_context_length")
        details[str(entry["id"])] = ModelInfo(
            id=str(entry["id"]),
            kind=_kind(entry),
            loaded=(state == "loaded") if isinstance(state, str) else None,
            context_length=length if isinstance(length, int) and length > 0 else None,
        )
    return details


def _entries(response: httpx.Response) -> list[Any] | None:
    """Return the ``data`` array of a model-list answer, or ``None`` if there is none."""
    try:
        body = json.loads(response.content)
    except ValueError:
        return None
    if isinstance(body, dict) and isinstance(body.get("data"), list):
        entries: list[Any] = body["data"]
        return entries
    return None


def _kind(entry: Mapping[str, Any]) -> str | None:
    kind = entry.get("type")
    # The OpenAI list says `"object": "model"` for everything; only a real kind counts.
    return kind if isinstance(kind, str) and kind != "model" else None
