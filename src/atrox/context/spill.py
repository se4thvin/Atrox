"""Where the full, raw output of a tool call is kept (the spill).

The pipeline writes through the :class:`OutputSink` protocol and shows the model
whatever path the sink returns; it does not know whether that is a host path or a
path inside a sandbox. The engine chooses the sink.
"""

import re
from pathlib import Path, PurePosixPath
from typing import Final, Protocol

from atrox.core import atomic_write_bytes

__all__ = ["DEFAULT_SPILL_DIR", "FileOutputSink", "MemoryOutputSink", "OutputSink"]

DEFAULT_SPILL_DIR: Final[str] = ".agent/logs/out"
"""Directory of spilled output, relative to the workspace root."""

_SAFE_ID: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]{0,127}")


class OutputSink(Protocol):
    """Stores the raw output of one tool call."""

    def write(self, output_id: str, data: bytes) -> str:
        """Store ``data`` and return the path to show to the model.

        The path must be one the model's tools can read, and must depend on
        ``output_id`` only, so the same call always yields the same text.

        Args:
            output_id: Unique id of the output, e.g. the tool call id.
            data: The complete raw output.

        Raises:
            OSError: If the output cannot be stored.
            ValueError: If ``output_id`` cannot be used as a file name.
        """
        ...


class FileOutputSink:
    """Writes each output to ``<root>/.agent/logs/out/<id>.log``, atomically.

    ``write`` blocks (it calls ``fsync``); from async code call the pipeline
    through ``asyncio.to_thread``.

    Args:
        root: The workspace root on the machine the harness runs on.
        directory: Directory of the log files, relative to ``root``, in POSIX form.
        shown_directory: The same directory as the model's tools see it. Defaults
            to ``directory``, which is right when tools run with the workspace
            root as their working directory. Give an absolute path if the
            workspace is mounted elsewhere in a sandbox.

    Raises:
        ValueError: If ``directory`` is absolute or leaves ``root``.
    """

    def __init__(
        self,
        root: Path,
        *,
        directory: str = DEFAULT_SPILL_DIR,
        shown_directory: str | None = None,
    ) -> None:
        """Create a sink; see the class docstring for the arguments."""
        relative = PurePosixPath(directory)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"spill directory must be relative to the root: {directory!r}")
        self._directory: Final[Path] = root.joinpath(*relative.parts)
        self._shown: Final[PurePosixPath] = PurePosixPath(
            directory if shown_directory is None else shown_directory
        )

    def write(self, output_id: str, data: bytes) -> str:
        """Write ``data`` to ``<id>.log`` and return its path as the model sees it."""
        if _SAFE_ID.fullmatch(output_id) is None:
            raise ValueError(f"output id is not a safe file name: {output_id!r}")
        name = f"{output_id}.log"
        atomic_write_bytes(self._directory / name, data)
        return str(self._shown / name)


class MemoryOutputSink:
    """Keeps outputs in memory; for tests and for sessions without a workspace.

    Args:
        shown_directory: Directory used in the returned paths.
    """

    def __init__(self, shown_directory: str = DEFAULT_SPILL_DIR) -> None:
        """Create an empty sink."""
        self._shown: Final[PurePosixPath] = PurePosixPath(shown_directory)
        self._outputs: Final[dict[str, bytes]] = {}

    @property
    def outputs(self) -> dict[str, bytes]:
        """A copy of everything written so far, by path."""
        return dict(self._outputs)

    def write(self, output_id: str, data: bytes) -> str:
        """Remember ``data`` and return the path it would have on disk."""
        path = str(self._shown / f"{output_id}.log")
        self._outputs[path] = data
        return path
