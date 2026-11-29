"""A fake Terminal-Bench task container for the tests of ``atrox.evals.tbench``.

It plays the part of Harbor's environment (``exec``, ``upload_file``,
``download_file``): commands are recorded and answered by a handler, files live
in a dictionary. The backend's own control scripts that move files (``mkdir``,
``mv``, ``rm``) are interpreted just enough to keep the dictionary right.
"""

import asyncio
import re
import shlex
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

PROBE_OUTPUT = "atrox-probe:/app\nhas-timeout\nhas-setsid\n"


@dataclass(frozen=True)
class Out:
    """What ``exec`` returns (the shape of Harbor's ``ExecResult``)."""

    return_code: int = 0
    stdout: str | None = None
    stderr: str | None = None


@dataclass(frozen=True)
class Call:
    """One ``exec`` call."""

    command: str
    cwd: str | None
    env: dict[str, str] | None
    timeout_sec: int | None


Handler = Callable[[Call], Out | None]


@dataclass
class FakeContainer:
    """An in-memory task container. ``handler`` answers commands it recognises."""

    handler: Handler | None = None
    files: dict[str, bytes] = field(default_factory=dict)
    calls: list[Call] = field(default_factory=list)
    uploads: list[str] = field(default_factory=list)
    probe: str = PROBE_OUTPUT
    fail_with: Exception | None = None

    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
    ) -> Out:
        call = Call(command, cwd, env, timeout_sec)
        self.calls.append(call)
        if self.fail_with is not None:
            raise self.fail_with
        if command.startswith("printf 'atrox-probe:"):
            return Out(stdout=self.probe)
        if self.handler is not None and (answer := self.handler(call)) is not None:
            return answer
        return self._builtin(command)

    async def upload_file(self, source_path: Path | str, target_path: str) -> None:
        self.files[target_path] = await asyncio.to_thread(Path(source_path).read_bytes)
        self.uploads.append(target_path)

    async def download_file(self, source_path: str, target_path: Path | str) -> None:
        await asyncio.to_thread(Path(target_path).write_bytes, self.files[source_path])

    def commands(self) -> list[str]:
        return [call.command for call in self.calls]

    def _builtin(self, command: str) -> Out:
        """Interpret the file commands of the backend's control scripts."""
        if match := re.fullmatch(r"mv -f (\S+) (\S+)", command):
            source, target = (shlex.split(part)[0] for part in match.groups())
            self.files[target] = self.files.pop(source)
            return Out()
        if match := re.fullmatch(r"\[ -f (\S+) \] \|\| exit 44; wc -c < \S+", command):
            path = shlex.split(match.group(1))[0]
            if path not in self.files:
                return Out(return_code=44)
            return Out(stdout=f"{len(self.files[path])}\n")
        if command.startswith("rm -f "):
            for path in shlex.split(command.split(";", maxsplit=1)[0])[2:]:
                self.files.pop(path, None)
            return Out()
        return Out()
