"""Test helpers: a session wired over fakes, with no model, Docker or network.

Imported from here by the tests of ``app`` and of the front ends, like
``atrox.core.testing`` and ``atrox.tools.testing``.

Example::

    fakes = fake_wiring(
        response(tool_calls=[RawToolCall("write", '{"path": "a.txt", "content": "hi"}')]),
        response("Done."),
    )
    session = build_session(config, workspace=tmp_path, wiring=fakes.wiring)
    async with session:
        result = await session.run("write a.txt")
    assert fakes.sandbox.text("a.txt") == "hi"

:class:`FakeDocker` answers the ``docker`` commands of the checks and of the
sandbox layer, for tests of the Docker path without Docker::

    docker = FakeDocker(daemon=False)
    wiring = Wiring(provider=..., runner=ScriptedProcessRunner(docker))
"""

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from atrox.app.session import ServerProber, Wiring
from atrox.context import MemoryOutputSink
from atrox.core import Clock, ProviderConfig, SandboxError, SystemClock
from atrox.providers.fake import ScriptedProvider, ScriptStep
from atrox.providers.health import ModelInfo, ServerProbe
from atrox.sandbox import WORKSPACE_ROOT, ExecResult, ProcessResult
from atrox.sandbox.fake import FakeCall, ProcessCall, ScriptedProcessRunner
from atrox.sandbox.isolated import READY_MARK
from atrox.tools.testing import FakeSandbox

__all__ = ["FAKE_IMAGE_ID", "FakeDocker", "FakeWiring", "fake_wiring", "fixed_prober"]


@dataclass(frozen=True, slots=True)
class FakeWiring:
    """A :class:`~atrox.app.session.Wiring` made of fakes, and the fakes themselves.

    Attributes:
        wiring: What to pass to ``build_session``.
        provider: The scripted model; ``provider.calls`` records every request.
        sandbox: The in-memory sandbox the built-in tools really work on.
        sink: Where spilled tool output went.
        runner: Records every host process the session asks for (with a fake
            backend there should be none); starts nothing.
    """

    wiring: Wiring
    provider: ScriptedProvider
    sandbox: FakeSandbox
    sink: MemoryOutputSink
    runner: ScriptedProcessRunner


def fake_wiring(
    *scripts: Sequence[ScriptStep],
    files: Mapping[str, str | bytes] | None = None,
    clock: Clock | None = None,
    shell: Callable[[FakeCall], ExecResult] | None = None,
) -> FakeWiring:
    """Return a wiring whose model plays ``scripts`` and whose sandbox is in memory.

    Args:
        scripts: One script per model request, in order (see
            ``atrox.providers.fake``).
        files: The initial workspace of the sandbox (relative path -> content).
        clock: The clock of the session; default is the system clock. Pass a
            ``FakeClock`` to drive ``Delay`` steps and timeouts by hand.
        shell: Answers the ``bash`` tool's command lines; without one they
            succeed with no output.
    """
    clock = clock if clock is not None else SystemClock()
    provider = ScriptedProvider(scripts, clock=clock)
    sandbox = FakeSandbox(files, clock=clock, shell=shell)
    sink = MemoryOutputSink(f"{WORKSPACE_ROOT}/.agent/logs/out")
    runner = ScriptedProcessRunner()
    return FakeWiring(
        wiring=Wiring(
            provider=provider, backend=sandbox.backend, clock=clock, runner=runner, sink=sink
        ),
        provider=provider,
        sandbox=sandbox,
        sink=sink,
        runner=runner,
    )


def fixed_prober(*models: ModelInfo, reachable: bool = True, detail: str = "") -> ServerProber:
    """Return a prober that answers every probe with ``models``.

    Args:
        models: The models the "server" lists.
        reachable: Whether the server counts as reachable.
        detail: Why it is not, when it is not.
    """

    async def prober(config: ProviderConfig) -> ServerProbe:
        return ServerProbe(
            url=config.base_url.rstrip("/") + "/models",
            reachable=reachable,
            models=tuple(models),
            detail=detail,
        )

    return prober


FAKE_IMAGE_ID: Final[str] = "sha256:" + "ab" * 32
"""The image ID :class:`FakeDocker` reports for the sandbox image."""


class FakeDocker:
    """Answers the ``docker`` commands the app and the sandbox layer run.

    Use it as the handler of a ``ScriptedProcessRunner``. It keeps one container:
    ``compose up`` creates it, ``compose down`` removes it and ``inspect`` reports
    it. A verifier container (``docker run --rm``) passes. ``nvidia-smi`` is
    reported as not installed.

    Attributes:
        installed: Whether the ``docker`` program exists.
        daemon: Whether the daemon answers.
        compose: Whether the compose plugin exists.
        image: Whether the sandbox image has been built.
        up_fails: Whether ``compose up`` fails.
        container: The container's ``status``, ``project``, ``image`` and
            ``workspace``, or ``None`` if there is none.
        commands: Every command line received, in order.
    """

    def __init__(
        self,
        *,
        installed: bool = True,
        daemon: bool = True,
        compose: bool = True,
        image: bool = True,
        up_fails: bool = False,
    ) -> None:
        """Create a fake Docker in the given condition."""
        self.installed: Final[bool] = installed
        self.daemon: Final[bool] = daemon
        self.compose: Final[bool] = compose
        self.image: Final[bool] = image
        self.up_fails: Final[bool] = up_fails
        self.container: dict[str, str] | None = None
        self.commands: Final[list[tuple[str, ...]]] = []

    def __call__(self, call: ProcessCall) -> ProcessResult:  # noqa: PLR0911 - one per command
        """Answer one command."""
        argv = call.argv
        self.commands.append(argv)
        if argv[0] == "nvidia-smi":
            raise SandboxError("cannot start 'nvidia-smi': not found")
        if not self.installed:
            raise SandboxError("cannot start 'docker': [WinError 2] not found")
        if argv[1] == "version":
            if not self.daemon:
                return ProcessResult(
                    exit_code=1, stderr=b"Cannot connect to the Docker daemon at unix:///x\n"
                )
            return ProcessResult(exit_code=0, stdout=b"29.9.3\n")
        if argv[1:3] == ("compose", "version"):
            return ProcessResult(exit_code=0 if self.compose else 1, stdout=b"5.7.0\n")
        if argv[1] == "image":
            if not self.image:
                return ProcessResult(exit_code=1)
            return ProcessResult(exit_code=0, stdout=FAKE_IMAGE_ID.encode() + b"\n")
        if argv[1] == "inspect":
            return self._inspect()
        if argv[1:3] == ("run", "--rm"):
            # A verifier container: the wrapper staged the script and it passed.
            return ProcessResult(exit_code=0, stderr=READY_MARK.encode() + b"\n")
        if argv[1] == "compose" and "up" in argv:
            if self.up_fails:
                return ProcessResult(exit_code=1, stderr=b"pull access denied\n")
            env = call.env or {}
            override = json.loads(call.stdin or b"{}")
            labels = override.get("services", {}).get("sandbox", {}).get("labels", {})
            self.container = {
                "status": "running",
                "project": argv[argv.index("-p") + 1],
                "image": env.get("ATROX_IMAGE", ""),
                "workspace": env.get("ATROX_WORKSPACE", ""),
                "id": "fake-container",
                "config": labels.get("atrox.config", ""),
            }
        elif argv[1] == "compose" and "down" in argv:
            self.container = None
        return ProcessResult(exit_code=0)

    def _inspect(self) -> ProcessResult:
        if self.container is None:
            return ProcessResult(exit_code=1, stderr=b"Error: No such container: x\n")
        fields = "\t".join(
            self.container[key]
            for key in ("status", "project", "image", "workspace", "id", "config")
        )
        return ProcessResult(exit_code=0, stdout=fields.encode() + b"\n")
