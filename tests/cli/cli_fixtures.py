"""Shared helpers for the CLI tests: in-memory streams and a runtime in a temp dir."""

import io
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

from atrox.app import InteractiveLauncher, Wiring
from atrox.cli.args import parse
from atrox.cli.console import Console
from atrox.cli.main import run
from atrox.cli.runtime import Runtime
from atrox.providers.fake import RawToolCall


class Stream(io.StringIO):
    """A text stream that says whether it is a terminal."""

    def __init__(self, *, terminal: bool = False, initial: str = "") -> None:
        super().__init__(initial)
        self._terminal = terminal

    def isatty(self) -> bool:
        return self._terminal


@dataclass
class Cli:
    """One command line environment: a workspace, a home, streams and the last result."""

    tmp_path: Path
    wiring: Wiring | None = None
    terminal: bool = False
    stdin: str = ""
    stdin_stream: TextIO | None = None
    env: dict[str, str] = field(default_factory=dict)
    interrupt_installer: Callable[[Callable[[], None]], Callable[[], None]] | None = None
    interactive: InteractiveLauncher | None = None
    out: str = ""
    err: str = ""

    @property
    def workspace(self) -> Path:
        path = self.tmp_path / "project"
        path.mkdir(exist_ok=True)
        return path

    @property
    def home(self) -> Path:
        return self.tmp_path / "home"

    def runtime(self) -> Runtime:
        env = {
            "ATROX_PATHS__HOME": str(self.home),
            "ATROX_PROVIDER__MODEL": "qwen3-test",
            # Tests of other things run in a trusted workspace; the taint tests say so.
            "ATROX_PERMISSIONS__WORKSPACE": "trusted",
            # Off unless a test turns them on: both change the prompt and the tool
            # list, and skills are also read from the user's home directory.
            "ATROX_MEMORY__ENABLED": "false",
            "ATROX_SKILLS__ENABLED": "false",
        }
        env.update(self.env)
        return Runtime(
            env=env,
            cwd=self.workspace,
            stdin=(
                self.stdin_stream
                if self.stdin_stream is not None
                else Stream(terminal=self.terminal, initial=self.stdin)
            ),
            user_config=self.tmp_path / "user" / "config.toml",
            wiring=self.wiring,
            on_interrupt=self.interrupt_installer or (lambda callback: lambda: None),
            interactive=self.interactive,
        )

    def __call__(self, *argv: str) -> int:
        """Run ``atrox ARGV`` and keep what it wrote in ``out`` and ``err``."""
        stdout, stderr = Stream(terminal=self.terminal), Stream(terminal=self.terminal)
        code = run(parse(argv), self.runtime(), Console(stdout, stderr))
        self.out, self.err = stdout.getvalue(), stderr.getvalue()
        return code

    def events(self) -> list[dict[str, Any]]:
        """The JSONL lines of the last command's standard output."""
        return [json.loads(line) for line in self.out.splitlines()]

    def event_types(self) -> list[str]:
        return [event["type"] for event in self.events()]

    def write_user_config(self, text: str) -> None:
        path = self.tmp_path / "user" / "config.toml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def write_project_config(self, text: str) -> None:
        path = self.workspace / ".atrox" / "config.toml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def call(name: str, **arguments: object) -> RawToolCall:
    return RawToolCall(name, json.dumps(arguments))


def lines(text: str) -> Sequence[str]:
    return text.splitlines()
