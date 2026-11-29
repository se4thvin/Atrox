r"""``FakeSandbox``: a ``FakeBackend`` that answers the built-in tools' helper commands.

The file and search tools run a few short commands in the sandbox (a path check,
``rg``, ``chmod``). A bare ``FakeBackend`` answers every command with empty output,
which the tools rightly treat as a broken sandbox. ``FakeSandbox`` emulates those
commands over the fake's in-memory files, so the tools can be exercised in unit
tests of any layer without Docker::

    sandbox = FakeSandbox({"src/app.py": "print('hi')\\n"})
    ctx = ToolContext(backend=sandbox.backend, clock=FakeClock())
    result = await ReadTool().run({"path": "src/app.py"}, ctx)

    sandbox.backend.on("pytest -q", fake_result(stdout="2 passed"))   # for bash

Shell commands (what ``bash`` runs) that no ``on``/``queue`` entry matches give
empty output, unless a ``shell`` function is passed: it receives the call and
returns the result, which lets a test emulate the few commands it expects.

The emulation is deliberately small: ``rg`` understands only the flags the tools
pass, patterns are Python regular expressions, and ``.gitignore`` is not read. The
real behaviour is covered by the Docker integration tests.
"""

import posixpath
import re
from collections.abc import Callable, Mapping
from typing import Final

from atrox.core.clock import Clock
from atrox.sandbox.backend import WORKSPACE_ROOT, ExecResult
from atrox.sandbox.fake import FakeBackend, FakeCall
from atrox.tools._paths import PROBE_SCRIPT

__all__ = ["FakeSandbox"]

_ROOT: Final[str] = str(WORKSPACE_ROOT)
_DEFAULT_MODE: Final[int] = 0o644
_MAX_LINK_HOPS: Final[int] = 8
_RG_VALUE_FLAGS: Final[frozenset[str]] = frozenset(
    {"--color", "--sort", "--sortr", "--max-columns", "--glob", "--regexp"}
)
_RG_NOT_FOUND: Final[int] = 127


def _result(stdout: str | bytes = b"", stderr: str = "", exit_code: int = 0) -> ExecResult:
    data = stdout.encode("utf-8") if isinstance(stdout, str) else stdout
    return ExecResult(exit_code=exit_code, stdout=data, stderr=stderr.encode("utf-8"))


def _glob_to_regex(glob: str) -> re.Pattern[str]:
    """Translate a gitignore-style glob (as ripgrep's ``--glob``) to a regex."""
    directory_only = glob.endswith("/")
    body = glob.rstrip("/")
    anchored = "/" in body
    body = body.lstrip("/")
    out: list[str] = []
    index, depth = 0, 0
    while index < len(body):
        char = body[index]
        if body.startswith("**/", index):
            out.append("(?:.*/)?")
            index += 3
            continue
        if body.startswith("**", index):
            out.append(".*")
            index += 2
            continue
        if char == "*":
            out.append("[^/]*")
        elif char == "?":
            out.append("[^/]")
        elif char == "{":
            out.append("(?:")
            depth += 1
        elif char == "}" and depth:
            out.append(")")
            depth -= 1
        elif char == "," and depth:
            out.append("|")
        elif char == "[" and "]" in body[index:]:
            end = body.index("]", index)
            out.append(body[index : end + 1])
            index = end
        else:
            out.append(re.escape(char))
        index += 1
    prefix = "" if anchored else "(?:.*/)?"
    suffix = "/.*" if directory_only else "(?:/.*)?"
    return re.compile(prefix + "".join(out) + suffix)


class FakeSandbox:
    """An in-memory sandbox for testing the built-in tools.

    Attributes:
        backend: The ``FakeBackend`` to put in a ``ToolContext``. Its ``files`` dict
            is the workspace; ``on``/``queue`` script ``bash`` commands as usual.
        dirs: Absolute paths of directories that exist although they hold no file.
        links: Symbolic links: absolute workspace path -> absolute target path
            (which may be outside the workspace).
        modes: Permission bits per absolute file path (default ``0o644``); updated
            by the emulated ``chmod``.
        mtimes: Modification time per absolute file path (default 0).
        has_ripgrep: Set to False to emulate a sandbox without ``rg``.
    """

    def __init__(
        self,
        files: Mapping[str, str | bytes] | None = None,
        *,
        clock: Clock | None = None,
        shell: Callable[[FakeCall], ExecResult] | None = None,
    ) -> None:
        """Create a sandbox holding ``files`` (workspace-relative path -> content).

        Args:
            files: The initial workspace.
            clock: Time source of the backend.
            shell: Answers shell command lines (string commands) that no
                scripted result matches; ``None`` answers them with empty output.
        """
        self._shell: Final[Callable[[FakeCall], ExecResult] | None] = shell
        self.backend: Final[FakeBackend] = FakeBackend(clock=clock, handler=self._handle)
        self.dirs: Final[set[str]] = set()
        self.links: Final[dict[str, str]] = {}
        self.modes: Final[dict[str, int]] = {}
        self.mtimes: Final[dict[str, float]] = {}
        self.has_ripgrep = True
        for path, content in (files or {}).items():
            self.write(path, content)

    def write(self, path: str, content: str | bytes, *, mtime: float | None = None) -> None:
        """Put a file into the workspace (``path`` relative to the root)."""
        key = self.absolute(path)
        self.backend.files[key] = content.encode("utf-8") if isinstance(content, str) else content
        if mtime is not None:
            self.mtimes[key] = mtime

    def read(self, path: str) -> bytes:
        """Return the bytes of a workspace file (``path`` relative to the root)."""
        return self.backend.files[self.absolute(path)]

    def text(self, path: str) -> str:
        """Return a workspace file decoded as UTF-8."""
        return self.read(path).decode("utf-8")

    @staticmethod
    def absolute(path: str) -> str:
        """Return ``path`` as a normalised absolute sandbox path."""
        return posixpath.normpath(posixpath.join(_ROOT, path))

    # --- command emulation -----------------------------------------------------------

    def _handle(self, call: FakeCall) -> ExecResult:
        if isinstance(call.cmd, str):
            return _result() if self._shell is None else self._shell(call)
        argv = list(call.cmd)
        if argv[:3] == ["sh", "-c", PROBE_SCRIPT]:
            return self._probe(call.cwd, argv[4])
        if argv[:4] == ["realpath", "-z", "-m", "--"]:
            # What the policy's path resolver asks: the real location of each path.
            reals = (self._real(posixpath.join(call.cwd, argument)) for argument in argv[4:])
            return _result("".join(real + "\0" for real in reals))
        if argv[0] == "rg":
            if not self.has_ripgrep:
                return _result(
                    stderr="timeout: failed to run command 'rg'", exit_code=_RG_NOT_FOUND
                )
            return self._ripgrep(call.cwd, argv[1:])
        if argv[0] == "chmod":
            self.modes[self._real(posixpath.join(call.cwd, argv[-1]))] = int(argv[1], 8)
        return _result()

    def _real(self, path: str) -> str:
        """Resolve symbolic links in ``path`` (an absolute or root-relative path)."""
        real = self.absolute(path)
        for _ in range(_MAX_LINK_HOPS):
            for link in sorted(self.links, key=len, reverse=True):
                if real == link or real.startswith(link + "/"):
                    real = posixpath.normpath(self.links[link] + real[len(link) :])
                    break
            else:
                return real
        return real

    def _is_dir(self, real: str) -> bool:
        if real == _ROOT or real in self.dirs:
            return True
        below = real + "/"
        return any(name.startswith(below) for name in (*self.backend.files, *self.dirs))

    def _probe(self, cwd: str, argument: str) -> ExecResult:
        real = self._real(posixpath.join(cwd, argument))
        files = self.backend.files
        if real in files:
            mode = self.modes.get(real, _DEFAULT_MODE)
            tail = f"f\0{mode:o} {len(files[real])}\n"
        elif self._is_dir(real):
            tail = "d\0"
        else:
            tail = "m\0"
        return _result(f"{_ROOT}\0{real}\0{tail}")

    def _ripgrep(self, cwd: str, args: list[str]) -> ExecResult:  # noqa: PLR0912, PLR0915
        flags: set[str] = set()
        values: dict[str, list[str]] = {}
        paths: list[str] = []
        index = 0
        while index < len(args):
            arg = args[index]
            if arg == "--":
                paths = args[index + 1 :]
                break
            if arg in _RG_VALUE_FLAGS:
                values.setdefault(arg, []).append(args[index + 1])
                index += 1
            else:
                flags.add(arg)
            index += 1

        start = paths[0] if paths else "."
        root = self._real(posixpath.join(cwd, start))
        globs = values.get("--glob", [])
        wanted = [_glob_to_regex(glob) for glob in globs if not glob.startswith("!")]
        unwanted = [_glob_to_regex(glob[1:]) for glob in globs if glob.startswith("!")]

        found: list[tuple[str, str]] = []  # (printed path, absolute path)
        for name in self.backend.files:
            if name == root:
                found.append((start, name))
                continue
            if not name.startswith(root.rstrip("/") + "/"):
                continue
            inner = name[len(root.rstrip("/")) + 1 :]
            if "--hidden" not in flags and any(part.startswith(".") for part in inner.split("/")):
                continue
            # Globs are matched relative to the working directory, as ripgrep does.
            relative = posixpath.relpath(name, cwd)
            if wanted and not any(regex.fullmatch(relative) for regex in wanted):
                continue
            if any(regex.fullmatch(relative) for regex in unwanted):
                continue
            found.append((inner if not paths else posixpath.join(start, inner), name))

        if "--files" in flags:
            if values.get("--sortr") == ["modified"]:
                found.sort(key=lambda item: (-self.mtimes.get(item[1], 0.0), item[0]))
            else:
                found.sort()
            end = "\0" if "--null" in flags else "\n"
            listing = "".join(printed + end for printed, _ in found)
            return _result(listing, exit_code=0 if found else 1)

        pattern = values.get("--regexp", [""])[0]
        try:
            regex = re.compile(pattern, re.IGNORECASE if "--ignore-case" in flags else 0)
        except re.error as exc:
            return _result(stderr=f"regex parse error:\n    {pattern}\nerror: {exc}", exit_code=2)
        max_columns = int(values.get("--max-columns", ["0"])[0])
        out: list[str] = []
        for printed, name in sorted(found):
            data = self.backend.files[name]
            if b"\0" in data:
                continue
            lines = data.decode("utf-8", "replace").split("\n")
            hits = [(number, line) for number, line in enumerate(lines, 1) if regex.search(line)]
            if not hits:
                continue
            if "--files-with-matches" in flags:
                out.append(printed)
            elif "--count" in flags:
                out.append(f"{printed}:{len(hits)}")
            else:
                for number, line in hits:
                    text = line.removesuffix("\r")
                    if max_columns and len(text) > max_columns:
                        text = f"{text[:max_columns]} [... omitted end of long line]"
                    out.append(f"{printed}:{number}:{text}")
        return _result("".join(line + "\n" for line in out), exit_code=0 if out else 1)
