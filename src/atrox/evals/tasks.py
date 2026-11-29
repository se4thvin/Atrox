"""The on-disk format of an evaluation task, and loading tasks from a directory.

A task is a directory ``<root>/<suite>/<task-id>/`` holding:

``task.md``
    The prompt, given to the agent as the user message, word for word.
``verify.sh``
    Run with ``bash`` in the sandbox after the agent has finished, with
    ``/workspace`` as the working directory. Exit status 0 means the task passed.
    It must be deterministic and must not need the network. The agent never sees
    it: once the turn is over it is copied from the task directory into a new
    directory outside the workspace whose name the agent could not know
    (``$EVAL_DIR``, ``/tmp/atrox-eval-<random>``), and run from there.
``fixture/`` (optional)
    Copied into the fresh workspace before the agent starts.
``verify/`` (optional)
    Files only the verifier may see (pristine tests, expected output). Copied to
    ``$EVAL_DIR`` next to ``verify.sh`` when the turn is over, so the agent can
    neither read nor edit them.
    The runner adds ``$EVAL_DIR/run.json`` there: ``end_reason`` and ``tool_calls``
    (``name`` and parsed ``arguments`` of every call the agent made), for the few
    tasks that judge *how* the agent worked (it used ``todo``, it started a
    background job) and not only what it left behind.
``meta.toml`` (optional)
    ``tags``, ``timeout_s``, ``max_steps``, ``difficulty`` and
    ``verify_timeout_s``; see :class:`TaskMeta`.
``replay.json`` (optional)
    A scripted solution for runs without a model; see :class:`Replay`.

Suite and task names are lower-case words joined by ``-``. A task is addressed as
``<suite>/<task-id>``, or by its id alone where that is unambiguous.
"""

import json
import re
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from atrox.evals.errors import EvalError

__all__ = [
    "EVAL_DIR_PREFIX",
    "EvalTask",
    "Expectation",
    "Replay",
    "ReplayCall",
    "ReplayStep",
    "TaskMeta",
    "load_task",
    "load_tasks",
]

EVAL_DIR_PREFIX: Final[str] = "/tmp/atrox-eval-"
"""Start of the sandbox directory that receives ``verify.sh`` and ``verify/``; the
runner appends a random token. It is outside the workspace and does not exist while
the agent works."""

_NAME: Final[re.Pattern[str]] = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_TASK_FILE: Final[str] = "task.md"
_VERIFY_FILE: Final[str] = "verify.sh"
_META_FILE: Final[str] = "meta.toml"
_REPLAY_FILE: Final[str] = "replay.json"
_FIXTURE_DIR: Final[str] = "fixture"
_VERIFY_DIR: Final[str] = "verify"


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class TaskMeta(_Model):
    """The budget and labels of a task (``meta.toml``).

    Attributes:
        tags: Free labels, e.g. the tools or failure paths the task exercises.
        timeout_s: Most seconds the agent's turn may take.
        max_steps: Most model requests the agent may make.
        difficulty: How hard the task is expected to be for a local model.
        verify_timeout_s: Most seconds ``verify.sh`` may take.
    """

    tags: tuple[str, ...] = ()
    timeout_s: float = Field(default=600.0, gt=0, le=86_400, allow_inf_nan=False)
    max_steps: int = Field(default=40, gt=0)
    difficulty: Literal["easy", "medium", "hard"] = "easy"
    verify_timeout_s: float = Field(default=120.0, gt=0, le=3_600, allow_inf_nan=False)


class ReplayCall(_Model):
    """One tool call of a scripted solution.

    Attributes:
        name: The tool to call.
        arguments: Its arguments: an object, or the raw text a model would send (to
            exercise parsing and repair).
    """

    name: str = Field(min_length=1)
    arguments: dict[str, Any] | str = Field(default_factory=dict)


class ReplayStep(_Model):
    """One scripted model response: text, then tool calls.

    Attributes:
        text: The answer text; empty for none.
        tool_calls: The tool calls of the response, in order.
    """

    text: str = ""
    tool_calls: tuple[ReplayCall, ...] = ()


class Expectation(_Model):
    """What a workspace file must look like after a replay.

    Stands in for ``verify.sh``, which cannot run in the in-memory sandbox of a
    replay. Exactly one of ``equals``, ``contains`` and ``absent`` is given.

    Attributes:
        path: The file, relative to the workspace.
        equals: Its exact content.
        contains: Text it must contain.
        absent: True if the file must not exist.
    """

    path: str = Field(min_length=1)
    equals: str | None = None
    contains: str | None = None
    absent: bool = False

    @model_validator(mode="after")
    def _one_condition(self) -> "Expectation":
        given = (self.equals is not None) + (self.contains is not None) + self.absent
        if given != 1:
            raise ValueError("give exactly one of equals, contains and absent")
        return self


class Replay(_Model):
    """A scripted solution of a task (``replay.json``), for runs without a model.

    Replays keep the runner itself tested in CI: the scripted model's tool calls
    run for real against an in-memory sandbox, and ``expect`` decides the verdict.

    Attributes:
        steps: The model responses, one per request.
        expect: What the workspace must hold afterwards.
    """

    steps: tuple[ReplayStep, ...] = Field(min_length=1)
    expect: tuple[Expectation, ...] = Field(min_length=1)


@dataclass(frozen=True, slots=True)
class EvalTask:
    """One loaded task.

    Attributes:
        suite: Name of the suite (the parent directory).
        task_id: Name of the task (its directory).
        directory: The task directory.
        prompt: The text of ``task.md``.
        verify_script: The text of ``verify.sh``, with LF line endings.
        meta: The task's budget and labels.
        fixture: The ``fixture/`` directory, if the task has one.
        verify_files: The ``verify/`` directory, if the task has one.
        replay: The scripted solution, if the task has one.
    """

    suite: str
    task_id: str
    directory: Path
    prompt: str
    verify_script: str
    meta: TaskMeta
    fixture: Path | None = None
    verify_files: Path | None = None
    replay: Replay | None = None

    @property
    def key(self) -> str:
        """The task's full name, ``<suite>/<task-id>``."""
        return f"{self.suite}/{self.task_id}"

    def read_verify_script(self) -> str:
        """Read ``verify.sh`` from the task directory again, with LF line endings.

        The runner calls this after the agent's turn, so the verifier that runs is
        the one in the task source at that moment, never a copy held since before.

        Raises:
            EvalError: If the file is missing, unreadable or empty.
        """
        script = _read(self.directory / _VERIFY_FILE).replace("\r\n", "\n")
        if not script.strip():
            raise EvalError(f"{self.key}: {_VERIFY_FILE} is empty")
        return script


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise EvalError(f"{path.parent.name}: missing {path.name} ({path})") from None
    except (OSError, UnicodeDecodeError) as exc:
        raise EvalError(f"cannot read {path}: {exc}") from exc


def load_task(directory: Path) -> EvalTask:
    """Load the task in ``directory`` (``<root>/<suite>/<task-id>``).

    Raises:
        EvalError: If a required file is missing or empty, or ``meta.toml`` or
            ``replay.json`` is not valid.
    """
    suite, task_id = directory.parent.name, directory.name
    for name in (suite, task_id):
        if not _NAME.fullmatch(name):
            raise EvalError(
                f"{directory}: {name!r} is not a valid name (lower-case words joined by '-')"
            )
    prompt = _read(directory / _TASK_FILE).strip()
    if not prompt:
        raise EvalError(f"{suite}/{task_id}: {_TASK_FILE} is empty")
    script = _read(directory / _VERIFY_FILE).replace("\r\n", "\n")
    if not script.strip():
        raise EvalError(f"{suite}/{task_id}: {_VERIFY_FILE} is empty")
    meta_path, replay_path = directory / _META_FILE, directory / _REPLAY_FILE
    try:
        meta = (
            TaskMeta.model_validate(tomllib.loads(_read(meta_path)))
            if meta_path.is_file()
            else TaskMeta()
        )
        replay = (
            Replay.model_validate(json.loads(_read(replay_path))) if replay_path.is_file() else None
        )
    except (tomllib.TOMLDecodeError, ValidationError, ValueError) as exc:
        raise EvalError(
            f"{suite}/{task_id}: invalid {_META_FILE} or {_REPLAY_FILE}: {exc}"
        ) from exc
    fixture, verify_files = directory / _FIXTURE_DIR, directory / _VERIFY_DIR
    return EvalTask(
        suite=suite,
        task_id=task_id,
        directory=directory,
        prompt=prompt,
        verify_script=script,
        meta=meta,
        fixture=fixture if fixture.is_dir() else None,
        verify_files=verify_files if verify_files.is_dir() else None,
        replay=replay,
    )


def load_tasks(
    root: Path, *, suites: Sequence[str] = (), names: Sequence[str] = ()
) -> tuple[EvalTask, ...]:
    """Load the tasks under ``root``, ordered by suite and task id.

    Args:
        root: The directory holding one directory per suite.
        suites: Only these suites; empty means all.
        names: Only these tasks, each ``<suite>/<task-id>`` or a task id; empty
            means all (of the chosen suites).

    Raises:
        EvalError: If ``root`` is not a directory, a suite or task that was asked
            for does not exist, a task id is ambiguous, a task is not valid, or
            nothing is left to run.
    """
    if not root.is_dir():
        raise EvalError(f"no task directory at {root} (give one with --tasks-dir)")
    found = sorted(p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))
    unknown = [suite for suite in suites if suite not in found]
    if unknown:
        raise EvalError(
            f"unknown suite: {', '.join(unknown)} (found: {', '.join(found) or 'none'})"
        )
    tasks: list[EvalTask] = []
    for suite in found:
        if suites and suite not in suites:
            continue
        for directory in sorted((root / suite).iterdir()):
            if directory.is_dir() and not directory.name.startswith("."):
                tasks.append(load_task(directory))
    if names:
        tasks = _select(tasks, names)
    if not tasks:
        raise EvalError(f"no tasks to run under {root}")
    return tuple(tasks)


def _select(tasks: Sequence[EvalTask], names: Sequence[str]) -> list[EvalTask]:
    """Return the tasks ``names`` refer to, in the order of ``tasks``."""
    wanted: set[str] = set()
    for name in names:
        matches = [task.key for task in tasks if name in (task.key, task.task_id)]
        if not matches:
            raise EvalError(f"unknown task: {name}")
        if len(matches) > 1:
            raise EvalError(f"task {name!r} is ambiguous: {', '.join(matches)}")
        wanted.add(matches[0])
    return [task for task in tasks if task.key in wanted]
