"""Where a task runs: the real sandbox with a model, or an in-memory replay.

The runner asks an :class:`EvalEnvironment` for the session of a task run and tells
it when the run's workspace is no longer needed. Two environments exist:

* :class:`SandboxEnvironment`: the session ``atrox -p`` would build, from the
  configuration: the configured model server and the Docker sandbox (one container
  per workspace, removed again with its volume when the run is over).
* :class:`ReplayEnvironment`: the task's scripted solution (``replay.json``) played
  by ``ScriptedProvider`` against the in-memory ``FakeSandbox``. No model, no
  Docker, no network: it exists so that CI exercises the whole runner on every pull
  request. The built-in tools really run; ``verify.sh`` cannot (there is no
  shell), so the replay's ``expect`` list decides the verdict in its place.

The two command lines the runner sends to the sandbox for the verifier are built
here (:func:`install_command`, :func:`verify_command`), so a fake sandbox can
recognise them (:func:`is_verify_command`).
"""

import contextlib
import json
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Final, Protocol

from atrox.app import Session, Wiring, build_session, sandbox_down
from atrox.app.testing import fake_wiring
from atrox.core import AtroxConfig, SandboxError
from atrox.evals.errors import EvalError
from atrox.evals.tasks import EVAL_DIR_PREFIX, EvalTask, Expectation
from atrox.providers.fake import RawToolCall, ScriptStep, response
from atrox.sandbox import WORKSPACE_ROOT, ExecResult
from atrox.sandbox.fake import FakeCall, fake_result

__all__ = [
    "EvalEnvironment",
    "ReplayEnvironment",
    "SandboxEnvironment",
    "install_command",
    "is_verify_command",
    "verify_command",
]

_VERIFY_COMMAND: Final[re.Pattern[str]] = re.compile(
    rf"bash {re.escape(EVAL_DIR_PREFIX)}[0-9a-f]+/verify\.sh"
)


def install_command(eval_dir: str) -> str:
    """Return the command that unpacks a tar archive from standard input into ``eval_dir``.

    ``mkdir`` without ``-p``: a directory that already exists is a failure, so the
    verifier never lands in a directory somebody else made.
    """
    return f"mkdir -m 700 {eval_dir} && tar -xf - -C {eval_dir}"


def verify_command(eval_dir: str) -> str:
    """Return the command line that runs the verifier installed in ``eval_dir``."""
    return f"bash {eval_dir}/verify.sh"


def is_verify_command(command: object) -> bool:
    """Return whether ``command`` is a :func:`verify_command` line."""
    return isinstance(command, str) and _VERIFY_COMMAND.fullmatch(command) is not None


class EvalEnvironment(Protocol):
    """Builds the session of a task run and cleans up after it."""

    @property
    def name(self) -> str:
        """``sandbox`` or ``replay``; recorded in the results."""
        ...

    def session(self, task: EvalTask, workspace: Path, config: AtroxConfig) -> Session:
        """Return an unstarted session for ``task`` working on ``workspace``.

        Raises:
            EvalError: If the task cannot run in this environment.
        """
        ...

    async def dispose(self, workspace: Path, config: AtroxConfig) -> None:
        """Release what the run left outside the workspace directory. Never raises."""
        ...


class SandboxEnvironment:
    """Runs tasks with the configured model in the configured sandbox."""

    def __init__(
        self, *, env: Mapping[str, str] | None = None, wiring: Wiring | None = None
    ) -> None:
        """Create the environment.

        Args:
            env: The environment API keys are read from (default: ``os.environ``).
            wiring: Replacements for what the composition root would construct.
        """
        self._env: Final[Mapping[str, str] | None] = env
        self._wiring: Final[Wiring | None] = wiring

    @property
    def name(self) -> str:
        """``sandbox``."""
        return "sandbox"

    def session(self, task: EvalTask, workspace: Path, config: AtroxConfig) -> Session:
        """Return the session ``atrox -p`` would build for ``workspace``."""
        del task
        env = isolated_env(self._env if self._env is not None else os.environ, config)
        return build_session(own_fixture(config), workspace=workspace, env=env, wiring=self._wiring)

    async def dispose(self, workspace: Path, config: AtroxConfig) -> None:
        """Remove the workspace's sandbox container and its package volume."""
        if config.sandbox.backend != "docker" or (
            self._wiring is not None and self._wiring.backend is not None
        ):
            return
        sandbox = config.sandbox.model_copy(update={"workspace": workspace})
        runner = self._wiring.runner if self._wiring is not None else None
        # Nothing to remove, or Docker went away: the run's verdict stands either way.
        with contextlib.suppress(SandboxError):
            await sandbox_down(sandbox, runner, remove_volumes=True)


class _ReplayShell:
    """Answers the shell commands of a replay; the verifier by checking ``expect``."""

    def __init__(self, expect: tuple[Expectation, ...]) -> None:
        self._expect: Final[tuple[Expectation, ...]] = expect
        self.files: Mapping[str, bytes] = {}

    def __call__(self, call: FakeCall) -> ExecResult:
        if not is_verify_command(call.cmd):
            return fake_result()
        problems = [problem for item in self._expect if (problem := self._check(item))]
        if problems:
            return fake_result(stdout="\n".join(problems) + "\n", exit_code=1)
        return fake_result(stdout="replay: all expectations hold\n")

    def _check(self, item: Expectation) -> str | None:
        """Return what is wrong with ``item``'s file, or ``None``."""
        data = self.files.get(str(WORKSPACE_ROOT / item.path))
        if item.absent:
            return None if data is None else f"{item.path}: exists but must not"
        if data is None:
            return f"{item.path}: missing"
        text = data.decode("utf-8", errors="replace")
        if item.equals is not None and text != item.equals:
            return f"{item.path}: content differs from the expected text"
        if item.contains is not None and item.contains not in text:
            return f"{item.path}: does not contain {item.contains!r}"
        return None


USER_HOME_DIR: Final[str] = "user"
"""The directory under the eval home that sessions see as the user's home."""

_HOME_VARIABLES: Final[tuple[str, ...]] = ("USERPROFILE", "HOME")


def own_fixture(config: AtroxConfig) -> AtroxConfig:
    """Return ``config`` for a workspace copied from the suite's own fixture.

    The fixture is the harness's own, not someone else's repository: it does not
    start the session tainted (``permissions.workspace``), while project skills and
    the trust store stay out of an evaluation.
    """
    permissions = config.permissions.model_copy(update={"workspace": "trusted"})
    return config.model_copy(update={"permissions": permissions})


def isolated_env(env: Mapping[str, str], config: AtroxConfig) -> dict[str, str]:
    """Return ``env`` with the user's home moved to ``<eval home>/user``.

    A session reads the user's own skills (``~/.agents/skills``, ``~/.claude/skills``)
    from the home directory its environment names. An eval run must not depend on
    what the machine's user has installed, so its sessions see an empty home
    directory inside the eval home (``paths.home``) instead; put skills there to
    evaluate with them. Everything else (``PATH``, API keys) is kept.
    """
    user = config.paths.home / USER_HOME_DIR
    user.mkdir(parents=True, exist_ok=True)
    isolated = {name: value for name, value in env.items() if name not in _HOME_VARIABLES}
    isolated.update(dict.fromkeys(_HOME_VARIABLES, str(user)))
    return isolated


class ReplayEnvironment:
    """Plays each task's ``replay.json`` against an in-memory sandbox."""

    @property
    def name(self) -> str:
        """``replay``."""
        return "replay"

    def session(self, task: EvalTask, workspace: Path, config: AtroxConfig) -> Session:
        """Return a session over fakes that plays the task's scripted solution.

        Raises:
            EvalError: If the task has no ``replay.json``.
        """
        replay = task.replay
        if replay is None:
            raise EvalError(f"{task.key} has no replay.json; it cannot run with --replay")
        scripts: list[tuple[ScriptStep, ...]] = [
            response(
                step.text,
                tool_calls=[
                    RawToolCall(
                        call.name,
                        call.arguments
                        if isinstance(call.arguments, str)
                        else json.dumps(call.arguments),
                    )
                    for call in step.tool_calls
                ],
            )
            for step in replay.steps
        ]
        shell = _ReplayShell(replay.expect)
        fakes = fake_wiring(*scripts, files=_fixture_files(task.fixture), shell=shell)
        shell.files = fakes.sandbox.backend.files
        env = isolated_env({}, config)
        return build_session(own_fixture(config), workspace=workspace, env=env, wiring=fakes.wiring)

    async def dispose(self, workspace: Path, config: AtroxConfig) -> None:
        """Nothing lives outside the process."""
        del workspace, config


def _fixture_files(fixture: Path | None) -> dict[str, bytes]:
    """Return the files of a fixture directory: workspace-relative POSIX path -> bytes."""
    if fixture is None:
        return {}
    return {
        path.relative_to(fixture).as_posix(): path.read_bytes()
        for path in sorted(fixture.rglob("*"))
        if path.is_file()
    }
