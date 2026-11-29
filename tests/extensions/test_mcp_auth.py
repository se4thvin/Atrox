"""OAuth: token storage, the loopback redirect listener, and a whole authorization flow."""

import asyncio
import json
import secrets
import socket
import stat
import sys
import time
import urllib.request
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
import uvicorn
from mcp.server.auth.provider import (
    AccessToken,
    AuthorizationCode,
    AuthorizationParams,
    IdentityAssertionParams,
    RefreshToken,
    construct_redirect_uri,
)
from mcp.server.auth.settings import AuthSettings, ClientRegistrationOptions
from mcp.server.mcpserver import MCPServer
from mcp.shared.auth import OAuthClientInformationFull, OAuthToken
from mcp_fakes import now
from pydantic import AnyUrl

from atrox.core import SystemClock
from atrox.extensions.mcp import (
    BackoffPolicy,
    ConnectionSettings,
    ConnectionState,
    FileTokenStorage,
    HttpServerConfig,
    LoopbackOAuthHandler,
    McpManager,
    OAuthCallback,
    OAuthSettings,
    SdkSettings,
)
from atrox.extensions.mcp.auth import restrict_to_owner, token_file
from atrox.extensions.mcp.errors import McpAuthorizationError


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port: int = probe.getsockname()[1]
        return port


# --- storage ------------------------------------------------------------------------


def test_token_file_depends_on_server_and_url(tmp_path: Path) -> None:
    first = token_file(tmp_path, "my server", "https://a.example/mcp")
    assert first.parent == tmp_path / "mcp" / "oauth"
    assert first.name.startswith("my_server-")
    assert first.suffix == ".json"
    assert first == token_file(tmp_path, "my server", "https://a.example/mcp")
    assert first != token_file(tmp_path, "my server", "https://b.example/mcp")
    assert first != token_file(tmp_path, "other", "https://a.example/mcp")


async def test_storage_round_trip_and_clear(tmp_path: Path) -> None:
    storage = FileTokenStorage(tmp_path / "deep" / "tokens.json")
    assert storage.path == tmp_path / "deep" / "tokens.json"
    assert await storage.get_tokens() is None
    assert await storage.get_client_info() is None

    tokens = OAuthToken(access_token="at", refresh_token="rt", expires_in=60, scope="read")
    client = OAuthClientInformationFull(
        client_id="cid", redirect_uris=[AnyUrl("http://127.0.0.1:1/callback")]
    )
    await storage.set_tokens(tokens)
    await storage.set_client_info(client)

    again = FileTokenStorage(storage.path)
    assert await again.get_tokens() == tokens
    loaded = await again.get_client_info()
    assert loaded is not None
    assert loaded.client_id == "cid"
    assert set(json.loads(storage.path.read_text("utf-8"))) == {"tokens", "client_info"}
    assert [path.name for path in storage.path.parent.iterdir()] == ["tokens.json"]  # no temp left

    await again.set_tokens(OAuthToken(access_token="newer"))
    refreshed = await storage.get_tokens()
    assert refreshed is not None
    assert refreshed.access_token == "newer"
    assert await storage.get_client_info() is not None  # untouched by the token update

    storage.clear()
    storage.clear()
    assert await storage.get_tokens() is None


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")
async def test_storage_is_private(tmp_path: Path) -> None:
    storage = FileTokenStorage(tmp_path / "oauth" / "tokens.json")
    await storage.set_tokens(OAuthToken(access_token="secret"))
    assert stat.S_IMODE(storage.path.stat().st_mode) == 0o600
    assert stat.S_IMODE(storage.path.parent.stat().st_mode) == 0o700
    await storage.set_tokens(OAuthToken(access_token="secret2"))
    assert stat.S_IMODE(storage.path.stat().st_mode) == 0o600


@pytest.mark.parametrize("content", ["", "{broken", "[]", '{"tokens": "x"}', '{"tokens": {}}'])
async def test_damaged_storage_reads_as_signed_out(tmp_path: Path, content: str) -> None:
    path = tmp_path / "tokens.json"
    path.write_text(content, encoding="utf-8")
    storage = FileTokenStorage(path)
    assert await storage.get_tokens() is None
    assert await storage.get_client_info() is None
    await storage.set_tokens(OAuthToken(access_token="fresh"))  # and can be written again
    assert await storage.get_tokens() == OAuthToken(access_token="fresh")


# --- the loopback listener ----------------------------------------------------------


async def http_get(port: int, target: str) -> str:
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(f"GET {target} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n".encode())
    await writer.drain()
    response = await reader.read()
    writer.close()
    return response.decode()


async def test_loopback_handler_returns_the_redirect_parameters() -> None:
    port = free_port()
    announced: list[tuple[str, str]] = []
    replies: list[str] = []

    async def announce(server: str, url: str) -> None:
        announced.append((server, url))
        # Something else knocks first; the listener keeps waiting.
        replies.append(await http_get(port, "/favicon.ico"))
        replies.append(await http_get(port, "/callback?state=only"))
        replies.append(
            await http_get(port, "/callback?code=abc%20d&state=xyz&iss=https%3A%2F%2Fas")
        )

    handler = LoopbackOAuthHandler(announce, port=port)
    assert handler.redirect_uri == f"http://127.0.0.1:{port}/callback"
    async with asyncio.timeout(10):
        callback = await handler.authorize("srv", "https://as.example/authorize?x=1")

    assert callback == OAuthCallback(code="abc d", state="xyz", issuer="https://as")
    assert announced == [("srv", "https://as.example/authorize?x=1")]
    assert [reply.split("\r\n")[0] for reply in replies] == [
        "HTTP/1.1 404 Not Found",
        "HTTP/1.1 404 Not Found",
        "HTTP/1.1 200 OK",
    ]
    assert "return to ATROX" in replies[2]
    # The listener is gone once the redirect has arrived.
    with pytest.raises(OSError, match=r".*"):
        await http_get(port, "/callback?code=late")


async def test_loopback_handler_reports_a_refusal() -> None:
    port = free_port()

    async def announce(server: str, url: str) -> None:
        await http_get(port, "/callback?error=access_denied&error_description=The+user+said+no")

    handler = LoopbackOAuthHandler(announce, port=port)
    async with asyncio.timeout(10):
        with pytest.raises(
            McpAuthorizationError, match="authorization was not granted: The user said no"
        ):
            await handler.authorize("srv", "https://as.example/authorize")


async def test_loopback_handler_waits_for_a_busy_port_then_gives_up() -> None:
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        port = taken.getsockname()[1]

        async def never(server: str, url: str) -> None:
            raise AssertionError("never announced")

        handler = LoopbackOAuthHandler(never, port=port, bind_wait_s=0.3)
        started = asyncio.get_running_loop().time()
        with pytest.raises(OSError, match=r".*"):
            await handler.authorize("srv", "https://as.example/authorize")
        assert asyncio.get_running_loop().time() - started >= 0.3

        # The port comes free while the handler is still trying: it carries on.
        async def announce(server: str, url: str) -> None:
            await http_get(port, "/callback?code=late&state=s")

        patient = LoopbackOAuthHandler(announce, port=port, bind_wait_s=10.0)
        pending = asyncio.ensure_future(patient.authorize("srv", "https://as.example/authorize"))
        await asyncio.sleep(0.3)
        taken.close()
        async with asyncio.timeout(10):
            assert (await pending).code == "late"


async def test_an_idle_connection_cannot_hold_up_the_login() -> None:
    # A browser's speculative preconnect: connected, never sends a byte.
    port = free_port()
    idle: list[asyncio.StreamWriter] = []

    async def announce(server: str, url: str) -> None:
        _, writer = await asyncio.open_connection("127.0.0.1", port)
        idle.append(writer)
        await http_get(port, "/callback?code=abc&state=xyz")

    handler = LoopbackOAuthHandler(announce, port=port)
    try:
        async with asyncio.timeout(3):  # used to wait for the idle socket to close
            callback = await handler.authorize("srv", "https://as.example/authorize")
        assert callback.code == "abc"
    finally:
        for writer in idle:
            writer.close()


async def test_two_logins_at_once_take_turns_on_the_port() -> None:
    port = free_port()
    order: list[str] = []
    release_first = asyncio.Event()

    async def announce(server: str, url: str) -> None:
        order.append(f"open {server}")
        if server == "first":
            await release_first.wait()
        await http_get(port, f"/callback?code={server}-code&state=s")
        order.append(f"done {server}")

    handler = LoopbackOAuthHandler(announce, port=port)
    first = asyncio.ensure_future(handler.authorize("first", "https://as.example/a"))
    await asyncio.sleep(0.05)
    second = asyncio.ensure_future(handler.authorize("second", "https://as.example/b"))
    await asyncio.sleep(0.2)
    assert order == ["open first"]  # the second waits; it does not fail on the port
    assert not second.done()

    release_first.set()
    async with asyncio.timeout(10):
        assert [(await first).code, (await second).code] == ["first-code", "second-code"]
    assert order == ["open first", "done first", "open second", "done second"]


# --- a whole flow against the SDK's authorization server ------------------------------


class InMemoryAuthorizationServer:
    """The smallest authorization server the SDK's routes can run on."""

    def __init__(self) -> None:
        self.clients: dict[str, OAuthClientInformationFull] = {}
        self.codes: dict[str, AuthorizationCode] = {}
        self.tokens: dict[str, AccessToken] = {}
        self.authorizations = 0

    async def get_client(self, client_id: str) -> OAuthClientInformationFull | None:
        return self.clients.get(client_id)

    async def register_client(self, client_info: OAuthClientInformationFull) -> None:
        self.clients[client_info.client_id] = client_info

    async def authorize(
        self, client: OAuthClientInformationFull, params: AuthorizationParams
    ) -> str:
        # A real server shows a consent page here; this one consents at once.
        self.authorizations += 1
        code = f"code-{secrets.token_hex(8)}"
        self.codes[code] = AuthorizationCode(
            code=code,
            scopes=params.scopes or [],
            expires_at=time.time() + 300,
            client_id=client.client_id,
            code_challenge=params.code_challenge,
            redirect_uri=params.redirect_uri,
            redirect_uri_provided_explicitly=params.redirect_uri_provided_explicitly,
            resource=params.resource,
        )
        return construct_redirect_uri(str(params.redirect_uri), code=code, state=params.state)

    async def load_authorization_code(
        self, client: OAuthClientInformationFull, authorization_code: str
    ) -> AuthorizationCode | None:
        return self.codes.get(authorization_code)

    async def exchange_authorization_code(
        self, client: OAuthClientInformationFull, authorization_code: AuthorizationCode
    ) -> OAuthToken:
        del self.codes[authorization_code.code]
        token = f"access-{secrets.token_hex(8)}"
        self.tokens[token] = AccessToken(
            token=token,
            client_id=client.client_id,
            scopes=authorization_code.scopes,
            expires_at=int(time.time()) + 3600,
            resource=authorization_code.resource,
        )
        return OAuthToken(access_token=token, expires_in=3600)

    async def load_refresh_token(
        self, client: OAuthClientInformationFull, refresh_token: str
    ) -> RefreshToken | None:
        return None

    async def exchange_refresh_token(
        self, client: OAuthClientInformationFull, refresh_token: RefreshToken, scopes: list[str]
    ) -> OAuthToken:
        raise NotImplementedError

    async def load_access_token(self, token: str) -> AccessToken | None:
        return self.tokens.get(token)

    async def revoke_token(self, token: AccessToken | RefreshToken) -> None:
        self.tokens.pop(token.token, None)

    async def exchange_identity_assertion(
        self, client: OAuthClientInformationFull, params: IdentityAssertionParams
    ) -> OAuthToken:
        raise NotImplementedError


class SecureServer:
    """An MCP server that demands OAuth, with its authorization server, on one port."""

    def __init__(self) -> None:
        self.provider = InMemoryAuthorizationServer()
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._socket.bind(("127.0.0.1", 0))
        port = self._socket.getsockname()[1]
        base = f"http://127.0.0.1:{port}"
        self.url = f"{base}/mcp"
        server = MCPServer(
            "secure",
            log_level="ERROR",
            auth_server_provider=self.provider,
            auth=AuthSettings(
                issuer_url=base,  # type: ignore[arg-type]
                resource_server_url=self.url,  # type: ignore[arg-type]
                client_registration_options=ClientRegistrationOptions(enabled=True),
                validate_token_resource=False,
            ),
        )

        @server.tool()
        def whoami() -> str:
            """Answer only to authorised callers."""
            return "authorised"

        self._uvicorn = uvicorn.Server(
            uvicorn.Config(server.streamable_http_app(), log_level="error")
        )
        self._task: asyncio.Task[None] | None = None

    async def start(self) -> None:
        self._task = asyncio.ensure_future(self._uvicorn.serve(sockets=[self._socket]))
        async with asyncio.timeout(20):
            while not self._uvicorn.started:  # noqa: ASYNC110 - uvicorn offers no event
                await asyncio.sleep(0.01)

    async def stop(self) -> None:
        self._uvicorn.should_exit = True
        if self._task is not None:
            await asyncio.wait({self._task}, timeout=20)
        self._socket.close()


@pytest.fixture
async def secure_server() -> AsyncIterator[SecureServer]:
    server = SecureServer()
    await server.start()
    try:
        yield server
    finally:
        await server.stop()


class Browser:
    """Stands in for the user's browser: opens the URL and follows the redirect."""

    def __init__(self) -> None:
        self.opened: list[tuple[str, str]] = []

    async def __call__(self, server: str, url: str) -> None:
        self.opened.append((server, url))
        await asyncio.to_thread(self._visit, url)

    @staticmethod
    def _visit(url: str) -> None:
        with urllib.request.urlopen(url, timeout=20) as response:
            response.read()


SETTINGS = ConnectionSettings(
    connect_timeout_s=30.0, backoff=BackoffPolicy(initial_s=0.05, max_restarts=0)
)


async def test_oauth_flow_end_to_end_and_tokens_are_reused(
    secure_server: SecureServer, tmp_path: Path
) -> None:
    browser = Browser()
    sdk = SdkSettings(home=tmp_path, oauth=LoopbackOAuthHandler(browser, port=free_port()))
    config = HttpServerConfig(name="secure", url=secure_server.url)

    async with McpManager([config], clock=SystemClock(), settings=SETTINGS, sdk=sdk) as manager:
        await manager.wait_started(30)
        assert now(manager.connections["secure"]) is ConnectionState.READY
        (tool,) = manager.tools()
        assert (await tool.run({})).content == "authorised"

    # Discovery, dynamic registration, PKCE, the browser step and the code exchange ran.
    assert len(browser.opened) == 1
    assert browser.opened[0][0] == "secure"
    assert "code_challenge_method=S256" in browser.opened[0][1]
    assert len(secure_server.provider.clients) == 1
    stored = token_file(tmp_path, "secure", secure_server.url)
    saved = json.loads(stored.read_text("utf-8"))
    assert saved["tokens"]["access_token"] in secure_server.provider.tokens
    assert saved["client_info"]["client_id"] in secure_server.provider.clients
    if sys.platform != "win32":
        assert stat.S_IMODE(stored.stat().st_mode) == 0o600

    # A second session finds the tokens and does not bother the user again.
    async with McpManager([config], clock=SystemClock(), settings=SETTINGS, sdk=sdk) as manager:
        await manager.wait_started(30)
        (tool,) = manager.tools()
        assert (await tool.run({})).content == "authorised"
    assert len(browser.opened) == 1
    assert secure_server.provider.authorizations == 1


async def test_without_an_oauth_handler_a_protected_server_fails_clearly(
    secure_server: SecureServer, tmp_path: Path
) -> None:
    config = HttpServerConfig(name="secure", url=secure_server.url)
    manager = McpManager(
        [config], clock=SystemClock(), settings=SETTINGS, sdk=SdkSettings(home=tmp_path)
    )
    async with manager:
        connection = manager.connections["secure"]
        async with asyncio.timeout(30):
            while now(connection) is not ConnectionState.FAILED:  # noqa: ASYNC110 - polling
                await asyncio.sleep(0.02)
        assert connection.last_error is not None
        assert "cannot connect to MCP server `secure`" in connection.last_error
    assert not (tmp_path / "mcp" / "oauth").exists()


async def test_a_static_authorization_header_is_used_as_is(
    secure_server: SecureServer, tmp_path: Path
) -> None:
    token = "access-preissued"
    secure_server.provider.tokens[token] = AccessToken(
        token=token, client_id="manual", scopes=[], expires_at=int(time.time()) + 3600
    )
    browser = Browser()
    sdk = SdkSettings(home=tmp_path, oauth=LoopbackOAuthHandler(browser, port=free_port()))
    config = HttpServerConfig(
        name="secure",
        url=secure_server.url,
        headers={"authorization": f"Bearer {token}"},
        oauth=OAuthSettings(client_id="ignored"),
    )
    async with McpManager([config], clock=SystemClock(), settings=SETTINGS, sdk=sdk) as manager:
        await manager.wait_started(30)
        (tool,) = manager.tools()
        assert (await tool.run({})).content == "authorised"
    assert browser.opened == []
    assert not (tmp_path / "mcp" / "oauth").exists()


async def test_a_preregistered_client_id_skips_dynamic_registration(
    secure_server: SecureServer, tmp_path: Path
) -> None:
    browser = Browser()
    handler = LoopbackOAuthHandler(browser, port=free_port())
    secure_server.provider.clients["known-client"] = OAuthClientInformationFull(
        client_id="known-client",
        redirect_uris=[AnyUrl(handler.redirect_uri)],
        token_endpoint_auth_method="none",
    )
    config = HttpServerConfig(
        name="secure", url=secure_server.url, oauth=OAuthSettings(client_id="known-client")
    )
    sdk = SdkSettings(home=tmp_path, oauth=handler)
    async with McpManager([config], clock=SystemClock(), settings=SETTINGS, sdk=sdk) as manager:
        await manager.wait_started(30)
        (tool,) = manager.tools()
        assert (await tool.run({})).content == "authorised"
    assert list(secure_server.provider.clients) == ["known-client"]  # nothing was registered
    assert "client_id=known-client" in browser.opened[0][1]


class Refusing:
    """A front end whose user says no (or whose browser step breaks)."""

    def __init__(self, error: Exception) -> None:
        self.error = error
        self.asked = 0

    @property
    def redirect_uri(self) -> str:
        return "http://127.0.0.1:1/callback"

    async def authorize(self, server: str, authorization_url: str) -> OAuthCallback:
        self.asked += 1
        raise self.error


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (McpAuthorizationError("authorization was not granted: access_denied"), "access_denied"),
        (RuntimeError("the browser could not be opened"), "the browser could not be opened"),
    ],
)
async def test_a_refused_login_fails_at_once_and_asks_only_once(
    secure_server: SecureServer, tmp_path: Path, error: Exception, reason: str
) -> None:
    handler = Refusing(error)
    # Default-like policy: five restarts would mean six trips to the browser.
    settings = ConnectionSettings(backoff=BackoffPolicy(initial_s=0.01, max_restarts=5))
    config = HttpServerConfig(name="secure", url=secure_server.url)
    manager = McpManager(
        [config],
        clock=SystemClock(),
        settings=settings,
        sdk=SdkSettings(home=tmp_path, oauth=handler),
    )
    async with manager:
        connection = manager.connections["secure"]
        await manager.wait_started(30)
        async with asyncio.timeout(30):
            while now(connection) is not ConnectionState.FAILED:  # noqa: ASYNC110 - polling
                await asyncio.sleep(0.02)
        await asyncio.sleep(0.3)
        assert handler.asked == 1
        assert connection.last_error is not None
        assert "was not authorized" in connection.last_error
        assert reason in connection.last_error


async def test_a_login_nobody_finishes_fails_at_once(
    secure_server: SecureServer, tmp_path: Path
) -> None:
    asked: list[str] = []

    async def announce(server: str, url: str) -> None:
        asked.append(server)  # the URL is shown, and the user walks away

    handler = LoopbackOAuthHandler(announce, port=free_port())
    settings = ConnectionSettings(
        input_timeout_s=0.3, backoff=BackoffPolicy(initial_s=0.01, max_restarts=5)
    )
    config = HttpServerConfig(name="secure", url=secure_server.url)
    manager = McpManager(
        [config],
        clock=SystemClock(),
        settings=settings,
        sdk=SdkSettings(home=tmp_path, oauth=handler),
    )
    async with manager:
        connection = manager.connections["secure"]
        async with asyncio.timeout(30):
            while now(connection) is not ConnectionState.FAILED:  # noqa: ASYNC110 - polling
                await asyncio.sleep(0.02)
        await asyncio.sleep(0.3)
        assert asked == ["secure"]
        assert connection.last_error is not None
        assert "not completed in time" in connection.last_error


if sys.platform == "win32":

    def _access_entries(path: Path) -> tuple[bool, list[tuple[str, int]]]:
        """Return (ACL is protected from inheritance, [(account SID, ACE flags)])."""
        import win32security  # noqa: PLC0415 - pywin32, Windows only

        descriptor = win32security.GetNamedSecurityInfo(
            str(path), win32security.SE_FILE_OBJECT, win32security.DACL_SECURITY_INFORMATION
        )
        control, _ = descriptor.GetSecurityDescriptorControl()
        acl = descriptor.GetSecurityDescriptorDacl()
        entries = []
        for index in range(acl.GetAceCount()):
            ace = acl.GetAce(index)
            entries.append((win32security.ConvertSidToStringSid(ace[2]), ace[0][1]))
        return bool(control & win32security.SE_DACL_PROTECTED), entries

    _EVERYONE = "S-1-1-0"

    def _let_everyone_in(directory: Path) -> None:
        """Add an inheritable full-control entry for Everyone to ``directory``."""
        import ntsecuritycon  # noqa: PLC0415
        import win32security  # noqa: PLC0415

        descriptor = win32security.GetNamedSecurityInfo(
            str(directory), win32security.SE_FILE_OBJECT, win32security.DACL_SECURITY_INFORMATION
        )
        acl = descriptor.GetSecurityDescriptorDacl()
        acl.AddAccessAllowedAceEx(
            win32security.ACL_REVISION,
            ntsecuritycon.OBJECT_INHERIT_ACE | ntsecuritycon.CONTAINER_INHERIT_ACE,
            ntsecuritycon.FILE_ALL_ACCESS,
            win32security.ConvertStringSidToSid(_EVERYONE),
        )
        win32security.SetNamedSecurityInfo(
            str(directory),
            win32security.SE_FILE_OBJECT,
            win32security.DACL_SECURITY_INFORMATION,
            None,
            None,
            acl,
            None,
        )

    def _current_user_sid() -> str:
        import win32api  # noqa: PLC0415
        import win32con  # noqa: PLC0415
        import win32security  # noqa: PLC0415

        token = win32security.OpenProcessToken(win32api.GetCurrentProcess(), win32con.TOKEN_QUERY)
        sid = win32security.GetTokenInformation(token, win32security.TokenUser)[0]
        return str(win32security.ConvertSidToStringSid(sid))

    async def test_windows_storage_has_an_explicit_owner_only_acl(tmp_path: Path) -> None:
        # An ATROX home outside the user's profile: whatever is created below it
        # would be readable by everyone if the storage relied on inheritance.
        home = tmp_path / "home"
        home.mkdir()
        _let_everyone_in(home)
        (home / "probe").mkdir()
        assert _EVERYONE in [sid for sid, _ in _access_entries(home / "probe")[1]]

        storage = FileTokenStorage(home / "mcp" / "oauth" / "tokens.json")
        await storage.set_tokens(OAuthToken(access_token="secret", refresh_token="refresh"))
        await storage.set_tokens(OAuthToken(access_token="secret2"))  # replaced: still private

        me = _current_user_sid()
        for path in (storage.path.parent, storage.path):
            protected, entries = _access_entries(path)
            assert protected, path
            assert [sid for sid, _ in entries] == [me], path
            assert all(not flags & 0x10 for _, flags in entries), path  # none inherited
        assert await storage.get_tokens() == OAuthToken(access_token="secret2")  # and still usable

    def test_restrict_to_owner_reports_failure(tmp_path: Path) -> None:
        with pytest.raises(OSError, match="cannot restrict access"):
            restrict_to_owner(tmp_path / "does-not-exist")

else:

    def test_restrict_to_owner_sets_private_modes(tmp_path: Path) -> None:
        directory, file = tmp_path / "d", tmp_path / "d" / "f"
        directory.mkdir(mode=0o755)
        file.write_text("x", encoding="utf-8")
        file.chmod(0o644)
        restrict_to_owner(directory)
        restrict_to_owner(file)
        assert stat.S_IMODE(directory.stat().st_mode) == 0o700
        assert stat.S_IMODE(file.stat().st_mode) == 0o600
        with pytest.raises(OSError, match=r".*"):
            restrict_to_owner(tmp_path / "does-not-exist")
