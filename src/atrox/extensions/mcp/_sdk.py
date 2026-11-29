"""The edge to the official MCP Python SDK (``mcp`` 2.x).

This is the only module that drives the SDK's client. It opens a session for a
configured server and translates in both directions: the SDK's pydantic models
become the plain values of ``model.py``, and its exceptions become ``McpError``
subclasses. Everything above (the connection supervisor, the tool adapter, the
manager) is written against the ``McpSession`` protocol and never sees the SDK.

What the SDK does for us, so that this module does not:

* **Protocol version.** ``Client(mode="auto")`` probes ``server/discover`` at
  ``2026-07-28`` and falls back to the ``initialize`` handshake (``2025-11-25``
  and older) when the server does not answer it as a modern server would.
* **User input.** On ``2026-07-28`` a server asks through an ``input_required``
  result and the SDK retries the request with the answers; on older versions the
  server sends ``elicitation/create``. Both arrive at the one elicitation callback
  set here. Sampling and roots callbacks are not set, so those capabilities are
  not advertised and such requests are refused.
* **stdio shutdown.** Leaving the transport closes the child's stdin, waits, then
  ends the process tree, shielded from cancellation and with every wait bounded.
  On Windows the tree is a Job Object and always goes as a whole. On POSIX the SDK
  signals the process group only if the server ignores its closed stdin, so this
  module adds a sweep of the group after the SDK's shutdown (``_in_swept_group``):
  no grandchild outlives a closed connection on either platform.
* **OAuth.** ``OAuthClientProvider`` runs discovery, registration, PKCE and
  refresh; ``auth.py`` supplies the storage and the browser step.

The child process of a stdio server gets only the SDK's small default environment
(``PATH``, home directory and the like) plus the ``env`` of its configuration, so
secrets in ATROX's own environment (API keys) are not handed to every server.
"""

import asyncio
import base64
import binascii
import contextlib
import os
import shutil
import signal
import sys
import tempfile
from collections.abc import Awaitable, Mapping
from contextlib import AsyncExitStack
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, Final, Literal, TextIO, TypeVar

from mcp import Client, StdioServerParameters, types
from mcp.client.auth import OAuthClientProvider
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared._httpx_utils import create_mcp_http_client
from mcp.shared.auth import AuthorizationCodeResult, OAuthClientInformationFull, OAuthClientMetadata
from mcp.shared.exceptions import MCPError
from pydantic import AnyUrl, ValidationError

from atrox.core.serialization import canonical_json
from atrox.extensions.mcp.auth import FileTokenStorage, OAuthHandler, token_file
from atrox.extensions.mcp.config import HttpServerConfig, McpServerConfig, StdioServerConfig
from atrox.extensions.mcp.connection import SessionContext, SessionFactory
from atrox.extensions.mcp.errors import (
    McpAuthorizationError,
    McpCallError,
    McpConnectionLost,
    McpError,
    McpUnavailable,
)
from atrox.extensions.mcp.model import (
    CallResult,
    ContentReference,
    McpSession,
    PromptArgument,
    PromptMessage,
    PromptResult,
    RemotePrompt,
    RemoteResource,
    RemoteTool,
    ResourceContent,
    ServerIdentity,
)
from atrox.extensions.mcp.naming import sanitize_name_part
from atrox.extensions.mcp.userinput import UserInputRequest

__all__ = ["SdkSettings", "call_result_from_sdk", "command_available", "sdk_session_factory"]

T = TypeVar("T")

_MAX_PAGES: Final[int] = 100
"""Pages read from one list before giving up on a server whose cursor never ends."""
_STDERR_DIR: Final[tuple[str, ...]] = ("mcp", "logs")
_SHELL: Final[str] = "/bin/sh"
# `$0` is the pid file, `$@` the server's command line. `exec` keeps the pid.
_RECORD_PID_AND_EXEC: Final[str] = 'echo $$ > "$0" && exec "$@"'
_GROUP_GRACE_S: Final[float] = 2.0
"""Time a leftover process group gets between SIGTERM and SIGKILL."""
_GROUP_REAP_S: Final[float] = 2.0
_GROUP_POLL_S: Final[float] = 0.05
_ANNOTATION_NAMES: Final[Mapping[str, str]] = {
    "title": "title",
    "read_only_hint": "readOnlyHint",
    "destructive_hint": "destructiveHint",
    "idempotent_hint": "idempotentHint",
    "open_world_hint": "openWorldHint",
}


@dataclass(frozen=True, slots=True)
class SdkSettings:
    """What the SDK-backed sessions of one ATROX process share.

    Attributes:
        client_name: Name sent to servers as the client's identity.
        client_version: Version sent with it.
        home: The ATROX home directory. OAuth tokens go to ``<home>/mcp/oauth``
            and each stdio server's stderr to ``<home>/mcp/logs/<server>.log``.
            ``None`` (tests, one-off use) keeps nothing: no OAuth, stderr discarded.
        oauth: The front end's browser step. ``None`` disables OAuth.
    """

    client_name: str = "atrox"
    client_version: str = "0"
    home: Path | None = None
    oauth: OAuthHandler | None = None


def sdk_session_factory(settings: SdkSettings | None = None) -> SessionFactory:
    """Return the production session factory, backed by the official SDK."""
    chosen = settings or SdkSettings()

    def open_session(config: McpServerConfig, context: SessionContext) -> "_SdkSessionManager":
        return _SdkSessionManager(config, context, chosen)

    return open_session


class _SdkSessionManager:
    """Async context manager that opens and closes one SDK client.

    Entering and exiting must happen in the same task (the SDK's transports use
    task-bound cancel scopes); the connection supervisor guarantees that.
    """

    def __init__(
        self, config: McpServerConfig, context: SessionContext, settings: SdkSettings
    ) -> None:
        self._config = config
        self._context = context
        self._settings = settings
        self._stack = AsyncExitStack()
        self._authorization_failure: str | None = None

    async def __aenter__(self) -> McpSession:
        try:
            client = await self._open()
        except BaseException as exc:
            # Whatever was opened so far (log file, HTTP client) is closed again,
            # also when the attempt was cancelled or timed out.
            await self._close()
            if isinstance(exc, McpError) or not isinstance(exc, Exception):
                raise
            if self._authorization_failure is not None:
                # Not a network error: the user was asked and the answer was no
                # (or none). The connection must not ask again by retrying.
                raise McpAuthorizationError(
                    f"MCP server `{self._config.name}` was not authorized: "
                    f"{self._authorization_failure}"
                ) from exc
            # Boundary to the SDK: whatever went wrong while connecting (spawn
            # failure, HTTP error, bad handshake, a task-group exception group)
            # is "this server is unavailable", with the cause attached.
            raise McpUnavailable(
                f"cannot connect to MCP server `{self._config.name}`: {_describe(exc)}"
            ) from exc
        return _SdkSession(self._config.name, client)

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool:
        try:
            return bool(await self._stack.__aexit__(exc_type, exc, traceback))
        except Exception as error:
            if error is exc:
                raise
            if exc is None:
                # Teardown noise on an orderly close (a pipe that broke first, an
                # HTTP DELETE that failed): the session is gone either way.
                return False
            # The transport's task group ended the session and reports why.
            raise McpConnectionLost(
                f"MCP server `{self._config.name}`: the connection broke: {_describe(error)}"
            ) from error

    async def _close(self) -> None:
        # Used when connecting failed: the failure is reported, not the cleanup's.
        with contextlib.suppress(Exception):
            await self._stack.aclose()

    async def _open(self) -> Client:
        config = self._config
        context = self._context
        if isinstance(config, StdioServerConfig):
            command, arguments = config.command, list(config.args)
            if sys.platform != "win32":
                command, arguments = self._in_swept_group(config)
            parameters = StdioServerParameters(
                command=command,
                args=arguments,
                env=dict(config.env) or None,
                cwd=config.cwd,
            )
            transport: Any = stdio_client(parameters, errlog=self._stderr_log())
        else:
            http = create_mcp_http_client(
                headers=dict(config.headers) or None, auth=await self._oauth(config)
            )
            await self._stack.enter_async_context(http)
            transport = streamable_http_client(config.url, http_client=http)

        async def on_message(message: object) -> None:
            if isinstance(message, types.ToolListChangedNotification):
                context.on_tools_changed()

        client = Client(
            transport,
            mode="auto",
            client_info=types.Implementation(
                name=self._settings.client_name, version=self._settings.client_version
            ),
            elicitation_callback=self._elicitation() if context.on_input is not None else None,
            message_handler=on_message,
            # Lists are always fetched: the tool definitions are hashed to detect
            # changes, so a cached copy must never stand in for the server's answer.
            cache=None,
        )
        await self._stack.enter_async_context(client)
        return client

    def _in_swept_group(self, config: StdioServerConfig) -> tuple[str, list[str]]:
        """POSIX: wrap the command so that its whole process group is ended on close.

        The SDK starts the server as the leader of a new session and process group,
        but signals the group only when the server ignores its closed stdin. A
        server that exits by itself and leaves children behind would leave them
        running. So the server is started through ``sh``, which records its process
        id (the group's id; ``exec`` keeps it) in a private file, and a callback
        that runs after the SDK's own shutdown ends whatever is left of the group.
        """
        if not command_available(config):
            # `sh` would report this on stderr only; say it where the user looks.
            raise McpUnavailable(
                f"cannot connect to MCP server `{config.name}`: "
                f"command `{config.command}` was not found"
            )
        descriptor, name = tempfile.mkstemp(prefix="atrox-mcp-", suffix=".pid")
        os.close(descriptor)
        self._stack.push_async_callback(_end_process_group, Path(name))
        return _SHELL, ["-c", _RECORD_PID_AND_EXEC, name, config.command, *config.args]

    def _stderr_log(self) -> TextIO:
        """Open where the child's stderr goes: a per-server log file, or nowhere."""
        home = self._settings.home
        if home is None:
            return self._stack.enter_context(open(os.devnull, "w", encoding="utf-8"))
        directory = home.joinpath(*_STDERR_DIR)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{sanitize_name_part(self._config.name)}.log"
        # Truncated per connection: the file shows the latest start, and cannot grow
        # without bound across restarts.
        return self._stack.enter_context(open(path, "w", encoding="utf-8", errors="replace"))

    def _elicitation(self) -> Any:
        server = self._config.name
        on_input = self._context.on_input
        assert on_input is not None  # narrowed by the caller

        async def on_elicit(
            request_context: object, params: types.ElicitRequestParams
        ) -> types.ElicitResult | types.ErrorData:
            del request_context
            if isinstance(params, types.ElicitRequestURLParams):
                request = UserInputRequest(server, "url", params.message, url=params.url)
            else:
                request = UserInputRequest(
                    server, "form", params.message, schema=dict(params.requested_schema)
                )
            response = await on_input(request)
            content = None
            if response.action == "accept" and request.mode == "form":
                content = dict(response.content)
            return types.ElicitResult(action=response.action, content=content)

        return on_elicit

    async def _oauth(self, config: HttpServerConfig) -> OAuthClientProvider | None:
        handler = self._settings.oauth
        home = self._settings.home
        if handler is None or home is None:
            return None
        if any(name.lower() == "authorization" for name in config.headers):
            return None  # a static credential was configured; do not second-guess it
        storage = FileTokenStorage(token_file(home, config.name, config.url))
        redirect = AnyUrl(handler.redirect_uri)
        settings = config.oauth
        if settings is not None and settings.client_id and await storage.get_client_info() is None:
            # A pre-registered public client: skip dynamic registration.
            await storage.set_client_info(
                OAuthClientInformationFull(
                    client_id=settings.client_id,
                    redirect_uris=[redirect],
                    token_endpoint_auth_method="none",
                )
            )
        user_wait = self._context.user_wait
        pending: list[str] = []

        async def on_redirect(authorization_url: str) -> None:
            pending.append(authorization_url)

        async def on_callback() -> AuthorizationCodeResult:
            try:
                async with user_wait():
                    callback = await handler.authorize(config.name, pending.pop())
            except TimeoutError:
                self._authorization_failure = "the authorization was not completed in time"
                raise
            except Exception as exc:
                # Boundary to the front end; the SDK wraps what passes through
                # here, so the reason is kept for `__aenter__` to report.
                self._authorization_failure = str(exc) or type(exc).__name__
                raise
            return AuthorizationCodeResult(
                code=callback.code, state=callback.state, iss=callback.issuer
            )

        return OAuthClientProvider(
            server_url=config.url,
            client_metadata=OAuthClientMetadata(
                client_name="ATROX",
                redirect_uris=[redirect],
                grant_types=["authorization_code", "refresh_token"],
                response_types=["code"],
                token_endpoint_auth_method="none",
                scope=settings.scope if settings is not None else None,
            ),
            storage=storage,
            redirect_handler=on_redirect,
            callback_handler=on_callback,
        )


class _SdkSession:
    """``McpSession`` over an entered SDK ``Client``."""

    def __init__(self, server: str, client: Client) -> None:
        self._server = server
        self._client = client
        info = client.server_info
        self._identity = ServerIdentity(
            protocol_version=client.protocol_version,
            name=info.name if info is not None else "",
            version=info.version if info is not None else "",
            instructions=client.instructions,
        )

    @property
    def identity(self) -> ServerIdentity:
        return self._identity

    async def list_tools(self) -> tuple[RemoteTool, ...]:
        if self._client.server_capabilities.tools is None:
            return ()
        tools: list[RemoteTool] = []
        cursor: str | None = None
        for _ in range(_MAX_PAGES):
            page = await self._guard(self._client.list_tools(cursor=cursor))
            tools.extend(_tool(tool) for tool in page.tools)
            cursor = page.next_cursor
            if cursor is None:
                break
        return tuple(tools)

    async def call_tool(self, name: str, arguments: Mapping[str, Any]) -> CallResult:
        result = await self._guard(self._client.call_tool(name, dict(arguments)))
        return call_result_from_sdk(result)

    async def list_resources(self) -> tuple[RemoteResource, ...]:
        if self._client.server_capabilities.resources is None:
            return ()
        resources: list[RemoteResource] = []
        cursor: str | None = None
        for _ in range(_MAX_PAGES):
            page = await self._guard(self._client.list_resources(cursor=cursor))
            resources.extend(
                RemoteResource(
                    uri=item.uri,
                    name=item.name,
                    title=item.title,
                    description=item.description,
                    mime_type=item.mime_type,
                    size_bytes=item.size,
                )
                for item in page.resources
            )
            cursor = page.next_cursor
            if cursor is None:
                break
        return tuple(resources)

    async def read_resource(self, uri: str) -> tuple[ResourceContent, ...]:
        result = await self._guard(self._client.read_resource(uri))
        return tuple(
            ResourceContent(
                uri=item.uri,
                mime_type=item.mime_type,
                text=item.text if isinstance(item, types.TextResourceContents) else None,
                blob=item.blob if isinstance(item, types.BlobResourceContents) else None,
            )
            for item in result.contents
        )

    async def list_prompts(self) -> tuple[RemotePrompt, ...]:
        if self._client.server_capabilities.prompts is None:
            return ()
        prompts: list[RemotePrompt] = []
        cursor: str | None = None
        for _ in range(_MAX_PAGES):
            page = await self._guard(self._client.list_prompts(cursor=cursor))
            prompts.extend(
                RemotePrompt(
                    name=item.name,
                    title=item.title,
                    description=item.description,
                    arguments=tuple(
                        PromptArgument(
                            name=argument.name,
                            description=argument.description,
                            required=bool(argument.required),
                        )
                        for argument in item.arguments or ()
                    ),
                )
                for item in page.prompts
            )
            cursor = page.next_cursor
            if cursor is None:
                break
        return tuple(prompts)

    async def get_prompt(self, name: str, arguments: Mapping[str, str]) -> PromptResult:
        result = await self._guard(self._client.get_prompt(name, dict(arguments)))
        messages = []
        for message in result.messages:
            text, _ = _render([message.content])
            messages.append(PromptMessage(role=message.role, text=text))
        return PromptResult(messages=tuple(messages), description=result.description)

    async def _guard(self, request: Awaitable[T]) -> T:
        """Await an SDK request, translating its failures."""
        try:
            return await request
        except MCPError as exc:
            if exc.code == types.CONNECTION_CLOSED:
                raise McpConnectionLost(
                    f"MCP server `{self._server}` closed the connection"
                ) from exc
            raise McpCallError(
                f"MCP server `{self._server}` answered with an error: {exc.message}",
                code=exc.code,
            ) from exc
        except ValidationError as exc:
            raise McpCallError(
                f"MCP server `{self._server}` sent a response that does not follow the "
                f"protocol ({exc.error_count()} validation errors)"
            ) from exc
        except (ConnectionError, EOFError) as exc:
            raise McpConnectionLost(f"MCP server `{self._server}`: {_describe(exc)}") from exc
        except TimeoutError:
            raise
        except Exception as exc:
            # Boundary to the SDK: transport errors surface as many types (httpx2,
            # anyio, exception groups). The request failed; the connection's health
            # is judged by what follows.
            raise McpCallError(f"MCP server `{self._server}`: {_describe(exc)}") from exc


def command_available(config: StdioServerConfig) -> bool:
    """Return whether a stdio server's command can be found, the way the child will look.

    A bare name is searched on ``PATH`` (the server's own, if its ``env`` sets
    one). A command with a directory part is a path: taken as is when absolute,
    otherwise relative to the server's ``cwd`` (ATROX's own directory if none).
    """
    command = config.command
    if os.path.dirname(command):
        base = Path(config.cwd) if config.cwd else Path.cwd()
        candidate = base / command  # an absolute `command` replaces `base`
        return candidate.is_file() and os.access(candidate, os.X_OK)
    return shutil.which(command, path=config.env.get("PATH")) is not None


def _recorded_group(pid_file: Path) -> int | None:
    """Read (and remove) the pid file; ``None`` when the shell never got to write it."""
    try:
        group = int(pid_file.read_text(encoding="ascii").strip())
    except (OSError, ValueError):
        return None
    finally:
        with contextlib.suppress(OSError):
            pid_file.unlink()
    return group if group > 1 else None


if sys.platform == "win32":

    async def _end_process_group(pid_file: Path) -> None:
        """Do nothing: on Windows the SDK's Job Object already ends the whole tree."""
        del pid_file

else:

    async def _end_process_group(pid_file: Path) -> None:
        """End the process group recorded in ``pid_file``: SIGTERM, a grace period, SIGKILL.

        Returns at once when the group is already empty (the usual case).
        """
        group = _recorded_group(pid_file)
        if group is None:
            return
        for signal_number, wait_s in (
            (signal.SIGTERM, _GROUP_GRACE_S),
            (signal.SIGKILL, _GROUP_REAP_S),
        ):
            try:
                os.killpg(group, signal_number)
            except (ProcessLookupError, PermissionError):
                return
            waited = 0.0
            while waited < wait_s:
                await asyncio.sleep(_GROUP_POLL_S)
                waited += _GROUP_POLL_S
                try:
                    os.killpg(group, 0)
                except (ProcessLookupError, PermissionError):
                    return


# --- translation --------------------------------------------------------------------


def _describe(exc: BaseException) -> str:
    """One line for an exception, unwrapping single-member exception groups."""
    while isinstance(exc, BaseExceptionGroup) and len(exc.exceptions) == 1:
        exc = exc.exceptions[0]
    text = str(exc).strip()
    return f"{type(exc).__name__}: {text}" if text else type(exc).__name__


def _tool(tool: types.Tool) -> RemoteTool:
    annotations: dict[str, Any] = {}
    if tool.annotations is not None:
        for attribute, wire_name in _ANNOTATION_NAMES.items():
            value = getattr(tool.annotations, attribute)
            if value is not None:
                annotations[wire_name] = value
    return RemoteTool(
        name=tool.name,
        description=tool.description or "",
        input_schema=tool.input_schema,
        title=tool.title,
        output_schema=tool.output_schema,
        annotations=annotations,
    )


def call_result_from_sdk(result: types.CallToolResult) -> CallResult:
    """Translate the SDK's ``CallToolResult`` into a :class:`CallResult`.

    Text parts are joined with newlines. Images, audio and binary resources are
    replaced by one bracketed line each (their bytes never enter the model's
    context) and listed in ``references``. When the tool returned structured
    content and no content blocks at all, the text is the structured content as
    canonical JSON.
    """
    text, references = _render(result.content)
    structured = result.structured_content
    if not result.content and structured is not None:
        text = canonical_json(structured)
    return CallResult(
        text=text,
        structured=structured,
        is_error=result.is_error,
        references=tuple(references),
    )


def _render(blocks: list[types.ContentBlock]) -> tuple[str, list[ContentReference]]:
    lines: list[str] = []
    references: list[ContentReference] = []
    for block in blocks:
        if isinstance(block, types.TextContent):
            lines.append(block.text)
        elif isinstance(block, types.ImageContent | types.AudioContent):
            kind: Literal["image", "audio"] = (
                "image" if isinstance(block, types.ImageContent) else "audio"
            )
            size = _decoded_size(block.data)
            references.append(ContentReference(kind, mime_type=block.mime_type, size_bytes=size))
            lines.append(f"[{kind}: {block.mime_type}, {size} bytes]")
        elif isinstance(block, types.ResourceLink):
            references.append(
                ContentReference(
                    "resource_link",
                    mime_type=block.mime_type,
                    uri=block.uri,
                    name=block.name,
                    size_bytes=block.size,
                )
            )
            detail = f" ({block.mime_type})" if block.mime_type else ""
            lines.append(f"[resource link: {block.uri}{detail}]")
        else:
            resource = block.resource
            if isinstance(resource, types.TextResourceContents):
                lines.append(f"[resource: {resource.uri}]\n{resource.text}")
            else:
                size = _decoded_size(resource.blob)
                references.append(
                    ContentReference(
                        "resource", mime_type=resource.mime_type, uri=resource.uri, size_bytes=size
                    )
                )
                detail = f", {resource.mime_type}" if resource.mime_type else ""
                lines.append(f"[resource: {resource.uri}{detail}, {size} bytes]")
    return "\n".join(lines), references


def _decoded_size(data: str) -> int:
    try:
        return len(base64.b64decode(data, validate=False))
    except (binascii.Error, ValueError):
        return 0
