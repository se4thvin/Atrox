"""Exceptions of the evaluation runner."""

from atrox.core import AtroxError

__all__ = ["EvalError"]


class EvalError(AtroxError):
    """A task directory, a results file or a run request cannot be used."""
