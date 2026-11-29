"""The model-server probe: what it asks, and that nothing a server does raises."""

import json
from collections.abc import Callable

import httpx
import pytest

from atrox.core import ProviderConfig, TimeoutsConfig
from atrox.providers.health import ModelInfo, ServerProbe, probe_server, start_hint

Handler = Callable[[httpx.Request], httpx.Response]

OPENAI_LIST = {
    "object": "list",
    "data": [
        {"id": "qwen3.8-27b", "object": "model", "owned_by": "organization_owner"},
        {"id": "text-embedding-nomic-embed-text-v1.5", "object": "model"},
    ],
}
LM_STUDIO_LIST = {
    "object": "list",
    "data": [
        {
            "id": "qwen3.8-27b",
            "object": "model",
            "type": "llm",
            "state": "loaded",
            "max_context_length": 262144,
            "loaded_context_length": 32768,
        },
        {
            "id": "text-embedding-nomic-embed-text-v1.5",
            "object": "model",
            "type": "embeddings",
            "state": "not-loaded",
            "max_context_length": 2048,
        },
    ],
}


async def _probe(
    handler: Handler, config: ProviderConfig | None = None, env: dict[str, str] | None = None
) -> tuple[ServerProbe, list[httpx.Request]]:
    requests: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return handler(request)

    probe = await probe_server(
        config if config is not None else ProviderConfig(),
        env=env or {},
        transport=httpx.MockTransport(record),
    )
    return probe, requests


def _json(payload: object, status: int = 200) -> httpx.Response:
    return httpx.Response(status, content=json.dumps(payload).encode())


async def test_lm_studio_reports_load_state_and_context() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return _json(LM_STUDIO_LIST if request.url.path == "/api/v0/models" else OPENAI_LIST)

    probe, requests = await _probe(handler)

    assert [str(r.url) for r in requests] == [
        "http://localhost:1234/v1/models",
        "http://localhost:1234/api/v0/models",
    ]
    assert probe.reachable
    assert probe.status == 200
    assert probe.models == (
        ModelInfo(id="qwen3.8-27b", kind="llm", loaded=True, context_length=32768),
        ModelInfo(
            id="text-embedding-nomic-embed-text-v1.5",
            kind="embeddings",
            loaded=False,
            context_length=None,
        ),
    )
    picked = probe.pick_model()
    assert picked is not None
    assert picked.id == "qwen3.8-27b"
    assert probe.find("qwen3.8-27b") is picked
    assert probe.find("other") is None


async def test_a_plain_openai_server_gives_ids_only() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v0/models":
            return httpx.Response(404, content=b"not found")
        return _json(OPENAI_LIST)

    config = ProviderConfig(base_url="http://localhost:8080/v1/")
    probe, requests = await _probe(handler, config)

    assert str(requests[0].url) == "http://localhost:8080/v1/models"
    assert [m.id for m in probe.models] == [
        "qwen3.8-27b",
        "text-embedding-nomic-embed-text-v1.5",
    ]
    assert all(m.loaded is None and m.context_length is None for m in probe.models)
    # Without a kind, an embedding model is recognised by its name.
    picked = probe.pick_model()
    assert picked is not None
    assert picked.id == "qwen3.8-27b"


def test_pick_model_prefers_a_loaded_chat_model() -> None:
    probe = ServerProbe(
        url="u",
        reachable=True,
        models=(
            ModelInfo(id="a-embed"),
            ModelInfo(id="b", kind="llm", loaded=False),
            ModelInfo(id="c", kind="vlm", loaded=True),
        ),
    )
    picked = probe.pick_model()
    assert picked is not None
    assert picked.id == "c"
    assert (
        ServerProbe(url="u", reachable=True, models=(ModelInfo(id="x-embed"),)).pick_model() is None
    )
    assert ServerProbe(url="u", reachable=True).pick_model() is None


async def test_the_api_key_is_sent_as_a_bearer_token() -> None:
    config = ProviderConfig(base_url="https://api.example/v1", api_key_env="EXAMPLE_KEY")
    probe, requests = await _probe(lambda r: _json(OPENAI_LIST), config, {"EXAMPLE_KEY": "s3cret"})
    assert probe.reachable
    assert requests[0].headers["authorization"] == "Bearer s3cret"
    _, anonymous = await _probe(lambda r: _json(OPENAI_LIST), config)
    assert "authorization" not in anonymous[0].headers


async def test_anthropic_lists_models_with_its_own_headers() -> None:
    config = ProviderConfig(kind="anthropic")
    payload = {"data": [{"id": "claude-opus-5-5", "type": "model"}]}
    probe, requests = await _probe(lambda r: _json(payload), config, {"ANTHROPIC_API_KEY": "k"})
    assert [str(r.url) for r in requests] == ["https://api.anthropic.com/v1/models"]
    assert requests[0].headers["x-api-key"] == "k"
    assert "anthropic-version" in requests[0].headers
    assert probe.models == (ModelInfo(id="claude-opus-5-5"),)


async def test_a_refused_connection_is_a_result_not_an_exception() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("All connection attempts failed", request=request)

    probe, requests = await _probe(refuse)
    assert len(requests) == 1
    assert not probe.reachable
    assert probe.status is None
    assert probe.detail == "ConnectError: All connection attempts failed"
    assert probe.pick_model() is None


async def test_a_timeout_is_a_result() -> None:
    def slow(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("timed out", request=request)

    config = ProviderConfig(timeouts=TimeoutsConfig(connect_s=0.5))
    probe, _ = await _probe(slow, config)
    assert (probe.reachable, probe.detail) == (False, "timed out (ConnectTimeout)")


@pytest.mark.parametrize("status", [401, 403])
async def test_refused_credentials_are_marked(status: int) -> None:
    probe, _ = await _probe(lambda r: httpx.Response(status, content=b'{"error": "bad key"}'))
    assert not probe.reachable
    assert probe.unauthorized
    assert probe.status == status
    assert probe.detail.startswith(f"HTTP {status}")


async def test_a_server_error_and_a_wrong_endpoint_are_not_reachable() -> None:
    probe, _ = await _probe(lambda r: httpx.Response(500, content=b"boom"))
    assert (probe.reachable, probe.unauthorized, probe.detail) == (False, False, "HTTP 500: boom")
    html, _ = await _probe(lambda r: httpx.Response(200, content=b"<html>hello</html>"))
    assert not html.reachable
    assert "not a model list" in html.detail
    other, _ = await _probe(lambda r: _json({"models": []}))
    assert not other.reachable


async def test_odd_entries_and_a_broken_details_endpoint_are_tolerated() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v0/models":
            raise httpx.ReadError("connection reset", request=request)
        return _json({"data": [{"id": "ok"}, {"object": "model"}, "junk", {"id": ""}]})

    probe, _ = await _probe(handler)
    assert probe.models == (ModelInfo(id="ok"),)

    def partial(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v0/models":
            return _json(
                {"data": [{"id": "ok", "state": 3, "loaded_context_length": "big"}, "junk", {}]}
            )
        return _json({"data": [{"id": "ok"}, {"id": "other"}]})

    probe, _ = await _probe(partial)
    assert probe.models == (ModelInfo(id="ok"), ModelInfo(id="other"))


@pytest.mark.parametrize(
    ("base_url", "expected"),
    [
        ("http://localhost:1234/v1", "LM Studio server not running on :1234"),
        ("http://127.0.0.1:1234/v1", "`lms server start`"),
        ("http://localhost:8080/v1", "llama-server"),
        ("http://localhost:11434/v1", "`ollama serve`"),
        ("http://gpu-box:1234/v1", "no model server answers at http://gpu-box:1234/v1"),
        ("https://openrouter.ai/api/v1", "set provider.base_url"),
        ("http://localhost:notaport/v1", "no model server answers"),
    ],
)
def test_start_hint(base_url: str, expected: str) -> None:
    assert expected in start_hint(base_url)
