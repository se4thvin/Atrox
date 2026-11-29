"""Facts about commands and background jobs shared by ``bash`` and ``read``."""

from pathlib import PurePosixPath
from typing import Final

__all__ = ["JOBS_DIR", "SIGPIPE_EXIT_CODE", "SIGPIPE_NOTE", "job_exit_note"]

JOBS_DIR: Final[str] = ".agent/jobs"
"""Where the backends keep a job's files, relative to the workspace root."""
SIGPIPE_EXIT_CODE: Final[int] = 141
"""128 + SIGPIPE: with ``pipefail``, a command whose reader stopped early (``| head``)."""
SIGPIPE_NOTE: Final[str] = (
    "[141 = a command in a pipeline was stopped because the next one "
    "(e.g. `head`) stopped reading; usually not a failure]"
)
"""The line that explains an exit code of 141 to the model."""
_EXIT_CODE_FILE: Final[str] = "exit_code"


def job_exit_note(display: str, text: str) -> str | None:
    """Return the note that explains a background job's exit code, if it needs one.

    Args:
        display: The workspace-relative path of a file that was read.
        text: The file's content.

    Returns:
        :data:`SIGPIPE_NOTE` when the file is a job's ``exit_code`` file holding
        141, else ``None``.
    """
    path = PurePosixPath(display)
    if path.name != _EXIT_CODE_FILE or path.parent.parent != PurePosixPath(JOBS_DIR):
        return None
    return SIGPIPE_NOTE if text.strip() == str(SIGPIPE_EXIT_CODE) else None
