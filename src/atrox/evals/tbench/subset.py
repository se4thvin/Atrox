"""Which Terminal-Bench tasks a run covers: the deterministic ranking and the weekly subset.

A full Terminal-Bench run takes many hours on a local model (``docs/DESIGN.md``
section 11), so the weekly run covers 20 tasks. They are chosen by a rule, not by
hand, so nobody can pick the easy ones:

1. take the names of every task in the dataset (the last part of the name:
   ``fix-git`` for ``terminal-bench/fix-git``);
2. order them by the SHA-256 of ``"atrox-tbench-weekly-v1/" + name`` (hex digest,
   ties broken by the name);
3. take the first *N*.

The order does not depend on the order the registry lists the tasks in, and a task
keeps its place when others are added or removed, so the subset of an updated
dataset changes as little as possible. ``--subset N`` takes the first *N* of the
same order, so a 5-task run is the first quarter of the weekly one.

:data:`WEEKLY_SUBSET` is the rule applied to :data:`WEEKLY_DATASET`, kept here so
the weekly runs stay comparable even if the registry changes. Only task *names*
are kept in this repository, never task content (the tasks carry a canary string
and must not end up in training data).
"""

import hashlib
from collections.abc import Iterable, Sequence
from typing import Final

__all__ = [
    "RANKING_SALT",
    "WEEKLY_DATASET",
    "WEEKLY_SIZE",
    "WEEKLY_SUBSET",
    "rank_tasks",
    "select_subset",
    "short_name",
]

RANKING_SALT: Final[str] = "atrox-tbench-weekly-v1/"
"""Prefix of the hashed text. A new salt is a new subset; bump the version for it."""

WEEKLY_DATASET: Final[str] = "terminal-bench/terminal-bench-2-1@6"
"""The dataset of the weekly run: Terminal-Bench 2.1 (89 tasks), registry revision 6."""

WEEKLY_SIZE: Final[int] = 20
"""Tasks in the weekly run."""

WEEKLY_SUBSET: Final[tuple[str, ...]] = (
    "pytorch-model-cli",
    "path-tracing",
    "build-pmars",
    "gpt2-codegolf",
    "merge-diff-arc-agi-task",
    "modernize-scientific-stack",
    "llm-inference-batching-scheduler",
    "cobol-modernization",
    "pytorch-model-recovery",
    "nginx-request-logging",
    "schemelike-metacircular-eval",
    "distribution-search",
    "gcode-to-text",
    "query-optimize",
    "password-recovery",
    "sqlite-db-truncate",
    "dna-assembly",
    "sqlite-with-gcov",
    "crack-7z-hash",
    "chess-best-move",
)
"""The first :data:`WEEKLY_SIZE` tasks of :data:`WEEKLY_DATASET` in ranking order."""


def short_name(name: str) -> str:
    """Return the task name without its organisation: ``terminal-bench/x`` -> ``x``."""
    return name.rstrip("/").rsplit("/", 1)[-1]


def _key(name: str) -> tuple[str, str]:
    short = short_name(name)
    return hashlib.sha256((RANKING_SALT + short).encode("utf-8")).hexdigest(), short


def rank_tasks(names: Iterable[str]) -> tuple[str, ...]:
    """Return ``names`` (duplicates removed) in ranking order; the names are kept as given."""
    return tuple(sorted(set(names), key=_key))


def select_subset(names: Sequence[str], size: int) -> tuple[str, ...]:
    """Return the first ``size`` of ``names`` in ranking order.

    Raises:
        ValueError: If ``size`` is below 1.
    """
    if size < 1:
        raise ValueError("a subset needs at least one task")
    return rank_tasks(names)[:size]
