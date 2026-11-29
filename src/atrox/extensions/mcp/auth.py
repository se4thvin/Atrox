"""OAuth for HTTP MCP servers: token storage and the browser step.

The protocol work (metadata discovery, client registration, PKCE, token exchange
and refresh) is the official SDK's ``OAuthClientProvider``. This module supplies
the two things the SDK leaves to the application:

* :class:`FileTokenStorage`: where tokens and the client registration are kept.
  One JSON file per server under ``<atrox home>/mcp/oauth/``, replaced atomically
  and readable by the owner only. On POSIX that is mode ``0600`` in a ``0700``
  directory. On Windows the directory and the file get an explicit, protected
  access-control list with a single entry for the current user, so nothing is
  inherited from wherever the ATROX home happens to be. If the protection cannot
  be applied, the write fails and no token is stored.
* :class:`OAuthHandler`: the protocol a front end implements to send the user to
  the authorization page and to receive the redirect. :class:`LoopbackOAuthHandler`
  is a ready-made implementation that listens on ``127.0.0.1`` for the redirect;
  the front end only has to show or open the URL.

Without a handler, HTTP servers are used unauthenticated (or with the static
``headers`` from their configuration) and a server that demands OAuth fails to
connect with a clear error.
"""

import asyncio
import contextlib
import hashlib
import json
import os
import secrets
import sys
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Protocol, TypeVar
from urllib.parse import parse_qs, urlsplit

from mcp.shared.auth import OAuthClientInformationFull, OAuthToken
from pydantic import BaseModel

from atrox.extensions.mcp.errors import McpAuthorizationError
from atrox.extensions.mcp.naming import sanitize_name_part

__all__ = [
    "DEFAULT_CALLBACK_PORT",
    "FileTokenStorage",
    "LoopbackOAuthHandler",
    "OAuthCallback",
    "OAuthHandler",
    "restrict_to_owner",
    "token_file",
]

_Model = TypeVar("_Model", bound=BaseModel)

DEFAULT_CALLBACK_PORT: Final[int] = 33418
"""Loopback port of the redirect URI. It is part of the client registration, so it
must stay the same from one run to the next."""

_OAUTH_DIR: Final[tuple[str, ...]] = ("mcp", "oauth")
_PRIVATE_FILE: Final[int] = 0o600
_PRIVATE_DIR: Final[int] = 0o700
_OPEN_FLAGS: Final[int] = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
_MAX_REQUEST_LINE: Final[int] = 16 * 1024
_CALLBACK_PATH: Final[str] = "/callback"
_REQUEST_READ_S: Final[float] = 5.0
"""Time a connection to the listener gets to send its request line."""
_LISTENER_CLOSE_S: Final[float] = 2.0
_BIND_RETRY_S: Final[float] = 0.25
_DONE_PAGE: Final[str] = (
    "<!doctype html><meta charset=utf-8><title>ATROX</title>"
    "<p>Authorization received. You can close this tab and return to ATROX.</p>"
)
_DENIED_PAGE: Final[str] = (
    "<!doctype html><meta charset=utf-8><title>ATROX</title>"
    "<p>Authorization was not granted. You can close this tab.</p>"
)


@dataclass(frozen=True, slots=True)
class OAuthCallback:
    """What the authorization server sent back on the redirect.

    Attributes:
        code: The authorization code.
        state: The ``state`` parameter (the SDK checks it against the one it sent).
        issuer: The ``iss`` parameter, if present (checked per RFC 9207).
    """

    code: str
    state: str | None = None
    issuer: str | None = None


class OAuthHandler(Protocol):
    """Implemented by a front end to take the user through the browser step."""

    @property
    def redirect_uri(self) -> str:
        """The redirect URI registered with authorization servers."""
        ...

    async def authorize(self, server: str, authorization_url: str) -> OAuthCallback:
        """Send the user to ``authorization_url`` and return the redirect's parameters.

        Args:
            server: Name of the MCP server that needs authorization.
            authorization_url: The page to open. Show it to the user; open a
                browser only with their consent.

        Raises:
            Exception: Any failure (the user gave up, the listener could not start)
                makes the connection attempt fail with that message.
        """
        ...


def token_file(home: Path, server: str, url: str) -> Path:
    """Return the token file for ``server`` at ``url`` under the ATROX home directory.

    The URL is part of the name, so pointing a server name at a different address
    never reuses the old address's tokens.
    """
    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]
    return home.joinpath(*_OAUTH_DIR, f"{sanitize_name_part(server)}-{digest}.json")


class FileTokenStorage:
    """The SDK's ``TokenStorage`` protocol over one private JSON file."""

    def __init__(self, path: Path) -> None:
        """Use ``path`` as the storage file; it is created on the first write."""
        self._path: Final[Path] = path

    @property
    def path(self) -> Path:
        """The storage file."""
        return self._path

    async def get_tokens(self) -> OAuthToken | None:
        """Return the stored tokens, or ``None`` if there are none (or they are unreadable)."""
        raw = self._read().get("tokens")
        return _validated(OAuthToken, raw)

    async def set_tokens(self, tokens: OAuthToken) -> None:
        """Store ``tokens``, replacing any earlier ones."""
        self._update("tokens", tokens.model_dump(mode="json", exclude_none=True))

    async def get_client_info(self) -> OAuthClientInformationFull | None:
        """Return the stored client registration, or ``None``."""
        raw = self._read().get("client_info")
        return _validated(OAuthClientInformationFull, raw)

    async def set_client_info(self, client_info: OAuthClientInformationFull) -> None:
        """Store the client registration."""
        self._update("client_info", client_info.model_dump(mode="json", exclude_none=True))

    def clear(self) -> None:
        """Delete the stored tokens and registration (sign out)."""
        with contextlib.suppress(FileNotFoundError):
            self._path.unlink()

    def _read(self) -> dict[str, Any]:
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            # Missing or damaged: the same as "not signed in yet".
            return {}
        return data if isinstance(data, dict) else {}

    def _update(self, key: str, value: dict[str, Any]) -> None:
        data = self._read()
        data[key] = value
        payload = json.dumps(data, indent=2, sort_keys=True).encode("utf-8")
        directory = self._path.parent
        directory.mkdir(mode=_PRIVATE_DIR, parents=True, exist_ok=True)
        # Before anything is written: the temporary file below is created inside
        # a directory that already lets nobody else in.
        restrict_to_owner(directory)
        temp = self._path.with_name(f".{self._path.name}.{secrets.token_hex(8)}.tmp")
        try:
            # Created private from the first byte: there is no moment at which the
            # tokens sit in a file with default permissions.
            descriptor = os.open(temp, _OPEN_FLAGS, _PRIVATE_FILE)
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            restrict_to_owner(temp)
            os.replace(temp, self._path)
        except BaseException:
            with contextlib.suppress(OSError):
                temp.unlink()
            raise


if sys.platform == "win32":

    def restrict_to_owner(path: Path) -> None:
        """Give ``path`` a protected ACL whose only entry grants the current user full control.

        "Protected" means inherited entries are removed and none are inherited
        later. On a directory the entry is inheritable, so files created in it
        start out owner-only as well.

        Raises:
            OSError: The ACL could not be set.
        """
        import ntsecuritycon  # noqa: PLC0415 - pywin32, Windows only
        import pywintypes  # noqa: PLC0415
        import win32api  # noqa: PLC0415
        import win32security  # noqa: PLC0415

        try:
            token = win32security.OpenProcessToken(
                win32api.GetCurrentProcess(), ntsecuritycon.TOKEN_QUERY
            )
            owner = win32security.GetTokenInformation(token, win32security.TokenUser)[0]
            inherit = (
                ntsecuritycon.OBJECT_INHERIT_ACE | ntsecuritycon.CONTAINER_INHERIT_ACE
                if path.is_dir()
                else 0
            )
            acl = win32security.ACL()
            acl.AddAccessAllowedAceEx(
                win32security.ACL_REVISION, inherit, ntsecuritycon.FILE_ALL_ACCESS, owner
            )
            win32security.SetNamedSecurityInfo(
                str(path),
                win32security.SE_FILE_OBJECT,
                win32security.DACL_SECURITY_INFORMATION
                | win32security.PROTECTED_DACL_SECURITY_INFORMATION,
                None,
                None,
                acl,
                None,
            )
        except pywintypes.error as exc:
            raise OSError(f"cannot restrict access to {path}: {exc}") from exc

else:

    def restrict_to_owner(path: Path) -> None:
        """Set ``path`` to mode ``0700`` (directory) or ``0600`` (file).

        Raises:
            OSError: The mode could not be set.
        """
        os.chmod(path, _PRIVATE_DIR if path.is_dir() else _PRIVATE_FILE)


def _validated(model: type[_Model], raw: object) -> _Model | None:
    if not isinstance(raw, dict):
        return None
    try:
        return model.model_validate(raw)
    except ValueError:
        return None


class LoopbackOAuthHandler:
    """An :class:`OAuthHandler` that receives the redirect on ``127.0.0.1``.

    ``authorize`` starts a one-request HTTP listener, hands the authorization URL
    to ``announce`` (the front end shows it, or opens the browser), and returns
    when the browser arrives at the redirect URI. The listener exists only for the
    duration of one authorization.

    The port is fixed because it is part of the redirect URI that servers have on
    record. Authorizations therefore take turns: a second server that needs one
    while the user is still busy with the first waits for it (within the caller's
    time limit) instead of failing on the occupied port. If another program holds
    the port, binding is retried for ``bind_wait_s`` before giving up.
    """

    def __init__(
        self,
        announce: Callable[[str, str], Awaitable[None]],
        *,
        port: int = DEFAULT_CALLBACK_PORT,
        bind_wait_s: float = 30.0,
    ) -> None:
        """Create the handler.

        Args:
            announce: Called as ``announce(server, authorization_url)`` once the
                listener is ready.
            port: Loopback port of the redirect URI.
            bind_wait_s: How long to keep trying when the port is in use.
        """
        self._announce: Final[Callable[[str, str], Awaitable[None]]] = announce
        self._port: Final[int] = port
        self._bind_wait_s: Final[float] = bind_wait_s
        self._turn: Final[asyncio.Lock] = asyncio.Lock()

    @property
    def redirect_uri(self) -> str:
        """``http://127.0.0.1:<port>/callback``."""
        return f"http://127.0.0.1:{self._port}{_CALLBACK_PATH}"

    async def authorize(self, server: str, authorization_url: str) -> OAuthCallback:
        """Listen for the redirect, announce the URL, and return the redirect's parameters.

        The caller bounds the wait (the connection's ``input_timeout_s``).

        Raises:
            OSError: The loopback port stayed in use for ``bind_wait_s``.
            McpAuthorizationError: The authorization server reported an error (for
                example the user refused).
        """
        async with self._turn:
            return await self._authorize(server, authorization_url)

    async def _authorize(self, server: str, authorization_url: str) -> OAuthCallback:
        received: asyncio.Future[OAuthCallback] = asyncio.get_running_loop().create_future()
        open_writers: set[asyncio.StreamWriter] = set()

        async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            open_writers.add(writer)
            try:
                async with asyncio.timeout(_REQUEST_READ_S):
                    line = await reader.readuntil(b"\n")
                callback = _parse_callback(line[:_MAX_REQUEST_LINE])
                if callback is None:
                    writer.write(_response(404, "Not found."))
                elif isinstance(callback, McpAuthorizationError):
                    writer.write(_response(200, _DENIED_PAGE))
                    if not received.done():
                        received.set_exception(callback)
                else:
                    writer.write(_response(200, _DONE_PAGE))
                    if not received.done():
                        received.set_result(callback)
                await writer.drain()
            except (OSError, TimeoutError, asyncio.IncompleteReadError, asyncio.LimitOverrunError):
                pass  # a probe, an idle preconnect or a broken connection; keep waiting
            finally:
                open_writers.discard(writer)
                writer.close()

        listener = await self._listen(handle)
        try:
            await self._announce(server, authorization_url)
            return await received
        finally:
            listener.close()
            # Browsers open spare connections and leave them idle. They must not
            # keep the listener, and with it the whole login, from finishing.
            for writer in tuple(open_writers):
                writer.close()
            with contextlib.suppress(TimeoutError):
                async with asyncio.timeout(_LISTENER_CLOSE_S):
                    await listener.wait_closed()
            if received.done() and not received.cancelled():
                received.exception()  # mark as retrieved if nobody awaited it
            else:
                received.cancel()

    async def _listen(
        self, handle: Callable[[asyncio.StreamReader, asyncio.StreamWriter], Awaitable[None]]
    ) -> asyncio.Server:
        waited = 0.0
        while True:
            try:
                return await asyncio.start_server(
                    handle, "127.0.0.1", self._port, limit=_MAX_REQUEST_LINE
                )
            except OSError:
                if waited >= self._bind_wait_s:
                    raise
                await asyncio.sleep(_BIND_RETRY_S)
                waited += _BIND_RETRY_S


def _parse_callback(request_line: bytes) -> OAuthCallback | McpAuthorizationError | None:
    """Parse ``GET /callback?code=...&state=... HTTP/1.1``.

    Returns the parameters, an error to raise if the authorization server reported
    one (``?error=access_denied``), or ``None`` for any other request.
    """
    parts = request_line.decode("latin-1").split()
    if len(parts) < 2 or parts[0] != "GET":  # noqa: PLR2004 - method and target
        return None
    target = urlsplit(parts[1])
    query = parse_qs(target.query)
    if target.path != _CALLBACK_PATH:
        return None
    if "error" in query:
        detail = query.get("error_description", query["error"])[0]
        return McpAuthorizationError(f"authorization was not granted: {detail}")
    code = query.get("code", [""])[0]
    if not code:
        return None
    return OAuthCallback(
        code=code,
        state=query.get("state", [None])[0],
        issuer=query.get("iss", [None])[0],
    )


def _response(status: int, body: str) -> bytes:
    payload = body.encode("utf-8")
    reason = "OK" if status == 200 else "Not Found"  # noqa: PLR2004 - HTTP status
    head = (
        f"HTTP/1.1 {status} {reason}\r\n"
        "Content-Type: text/html; charset=utf-8\r\n"
        f"Content-Length: {len(payload)}\r\n"
        "Cache-Control: no-store\r\n"
        "Connection: close\r\n\r\n"
    )
    return head.encode("ascii") + payload
