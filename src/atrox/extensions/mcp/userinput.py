"""User-input requests from MCP servers, and the protocol a front end implements.

A server can ask the user for something while it handles a request: a small form
(a restricted JSON Schema of top-level primitive fields) or a visit to a URL for
anything sensitive. On protocol ``2026-07-28`` the question arrives inside an
``input_required`` result and the client retries the request with the answer; on
``2025-11-25`` it arrives as a server-initiated ``elicitation/create`` request. Both
look the same from here: one :class:`UserInputRequest` in, one
:class:`UserInputResponse` out.

Sampling and roots requests are not supported; servers that send them get an error.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

__all__ = ["InputValue", "UserInputHandler", "UserInputRequest", "UserInputResponse"]

InputValue = str | int | float | bool | list[str] | None
"""A value of one form field."""


@dataclass(frozen=True, slots=True)
class UserInputRequest:
    """A question an MCP server wants the user to answer.

    Attributes:
        server: Name of the server that asks (from the configuration).
        mode: ``form`` (fill in ``schema``) or ``url`` (open ``url`` in a browser).
        message: The server's explanation. Untrusted text: show it as coming from
            the server, never as ATROX's own words.
        schema: ``form`` mode: JSON Schema of the answer (an object of primitive
            properties).
        url: ``url`` mode: the address to open. Show the full URL and ask for
            consent before opening it; never open it automatically.
    """

    server: str
    mode: Literal["form", "url"]
    message: str
    schema: Mapping[str, Any] | None = None
    url: str | None = None


@dataclass(frozen=True, slots=True)
class UserInputResponse:
    """The user's answer.

    Attributes:
        action: ``accept`` (form submitted / URL visit agreed to), ``decline``
            (explicit refusal) or ``cancel`` (dismissed without choosing).
        content: ``form`` mode with ``accept``: the field values.
    """

    action: Literal["accept", "decline", "cancel"]
    content: Mapping[str, InputValue] = field(default_factory=dict)


class UserInputHandler(Protocol):
    """Implemented by the UI to put a server's question in front of the user.

    When no handler is configured the client does not advertise the capability,
    so well-behaved servers do not ask.
    """

    async def request_input(self, request: UserInputRequest) -> UserInputResponse:
        """Ask the user and return their answer.

        The call may take as long as the user needs; the MCP client pauses the
        time limit of the pending request while it waits (up to its own
        ``input_timeout_s``). Raising is treated as ``cancel``.
        """
        ...
