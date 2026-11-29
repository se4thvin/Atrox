"""The approval responder of the terminal UI: puts a request on screen and waits.

The session is built (and its policy gate wired) before the application exists, so
the responder is created first and the application attaches its handler when it is
mounted (:meth:`TuiResponder.attach`). A request that arrives while no handler is
attached (the UI is starting or has closed) is denied with a message that says so:
nothing runs without a person having seen it.

Cancellation is how the engine withdraws a question (Esc, the approval timeout):
the handler's card is removed in its own ``finally`` and the cancellation goes on to
the engine.
"""

from collections.abc import Awaitable, Callable

from atrox.safety import ApprovalChoice, ApprovalOrigin, ApprovalPrompt, ApprovalResponse

__all__ = ["ApprovalHandler", "TuiResponder"]

ApprovalHandler = Callable[[ApprovalPrompt], Awaitable[ApprovalResponse]]
"""Shows one approval request and returns the person's answer."""

_NOT_READY = (
    "this action needs a person's approval and the terminal UI could not ask (it was not ready)"
)


class TuiResponder:
    """An :class:`~atrox.safety.ApprovalResponder` that asks through the terminal UI."""

    def __init__(self) -> None:
        """Create a responder with no handler attached yet."""
        self._handler: ApprovalHandler | None = None

    @property
    def attached(self) -> bool:
        """Whether a handler is attached."""
        return self._handler is not None

    def attach(self, handler: ApprovalHandler | None) -> None:
        """Attach the handler that shows requests; ``None`` detaches it."""
        self._handler = handler

    async def respond(self, prompt: ApprovalPrompt) -> ApprovalResponse:
        """Return the person's answer to ``prompt``, or a denial if nobody can be asked."""
        handler = self._handler
        if handler is None:
            # Nobody saw the request: not a person's answer, whatever it says.
            return ApprovalResponse(
                ApprovalChoice.DENY, ApprovalOrigin.EXTENSION, feedback=_NOT_READY, approver="tui"
            )
        return await handler(prompt)
