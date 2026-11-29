"""Exceptions of the MCP client.

Everything a caller of the MCP layer can catch is a subclass of :class:`McpError`.
The tool adapter turns them into error results; they never reach the model as
exceptions.
"""

from atrox.core.errors import AtroxError

__all__ = [
    "McpAuthorizationError",
    "McpCallError",
    "McpConnectionLost",
    "McpError",
    "McpTimeout",
    "McpUnavailable",
]


class McpError(AtroxError):
    """Base class of every MCP client failure."""


class McpUnavailable(McpError):  # noqa: N818 - reads as a condition
    """The server is not connected (connecting, reconnecting, failed, closed or unknown)."""


class McpConnectionLost(McpUnavailable):
    """The connection ended while a request was in flight or before it could be sent."""


class McpAuthorizationError(McpUnavailable):
    """The user's authorization of a server was refused, abandoned or could not be run.

    Unlike other connection failures this one is not retried: asking again would
    send the user back to the browser without their having asked for it. The
    connection goes to ``FAILED`` until it is restarted by hand.
    """


class McpTimeout(McpError):  # noqa: N818 - reads as a condition
    """A request did not finish within its time limit.

    Attributes:
        timeout_s: The limit that was exceeded, in seconds.
    """

    def __init__(self, message: str, *, timeout_s: float) -> None:
        """Build the error with the limit that was exceeded."""
        super().__init__(message)
        self.timeout_s = timeout_s


class McpCallError(McpError):
    """The server answered a request with a protocol-level error.

    Attributes:
        code: The JSON-RPC error code, if the failure had one.
    """

    def __init__(self, message: str, *, code: int | None = None) -> None:
        """Build the error with its JSON-RPC ``code``."""
        super().__init__(message)
        self.code = code
