"""Plugs ``atrox.context.ContextManager`` into the loop's compaction and mask hooks.

The context layer (L3) cannot name the engine's hook types, and the engine's
hooks do not know the context layer's. :class:`ContextHooks` translates between
the two, and is the only place where they meet. The composition root builds one
per session::

    manager = ContextManager(provider, bus, clock, config.context, hook=progress_writer)
    hooks = ContextHooks(manager)
    deps = AgentDeps(..., compactor=hooks, masker=hooks, sizer=hooks)

The manager must be given the same provider, bus and context configuration as
the agent.
"""

from typing import Final

from atrox.context import CompactionJob, ContextManager
from atrox.core import Message
from atrox.engine.compaction import CompactionRequest, CompactionResult, MaskResult

__all__ = ["ContextHooks"]


class ContextHooks:
    """A ``Compactor``, a ``Masker`` and a ``HistorySizer`` backed by one ``ContextManager``."""

    def __init__(self, manager: ContextManager) -> None:
        """Wrap ``manager``."""
        self._manager: Final[ContextManager] = manager

    @property
    def manager(self) -> ContextManager:
        """The context manager behind the hooks."""
        return self._manager

    def mask(
        self, history: tuple[Message, ...], history_tokens: int, history_budget_tokens: int
    ) -> MaskResult | None:
        """Mask old tool results if the manager finds it worth a cache break."""
        outcome = self._manager.mask(history, history_tokens, history_budget_tokens)
        if outcome is None:
            return None
        return MaskResult(messages=outcome.messages, masked_results=outcome.masked_results)

    def used_tokens(self, estimated_tokens: int) -> int:
        """Scale an estimate by the prompt sizes the server has reported."""
        self._manager.poll()
        return self._manager.used_tokens(estimated_tokens)

    def due(self, history_tokens: int, history_budget_tokens: int) -> bool:
        """Say whether the history has reached the compaction threshold."""
        return self._manager.compaction_due(history_tokens, history_budget_tokens)

    def precheck(self, history: tuple[Message, ...], history_budget_tokens: int) -> str | None:
        """Say why compacting ``history`` cannot help (no model call)."""
        return self._manager.precheck(history, history_budget_tokens)

    async def compact(self, request: CompactionRequest) -> CompactionResult | None:
        """Compact through the manager.

        Raises:
            CompactionError: The compaction failed; the loop reports it and keeps
                the history it had.
        """
        outcome = await self._manager.compact(
            CompactionJob(
                trigger=request.trigger,
                system=request.prefix.system,
                tools=request.prefix.tools,
                history=request.history,
                history_budget_tokens=request.history_budget_tokens,
            )
        )
        return CompactionResult(messages=outcome.messages, summary_tokens=outcome.summary_tokens)
