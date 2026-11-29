"""Layer L3: ``atrox.tools``.

Built-in tools (bash, read, edit, write, grep, glob, todo). Independent of
the other L3 packages.

* :mod:`~atrox.tools.base` - the ``Tool`` protocol, ``ToolContext``, ``ToolLimits``.
* :mod:`~atrox.tools.registry` - ``ToolRegistry`` (fixed order, stable serialisation).
* one module per tool: ``bash``, ``read``, ``edit``, ``write``, ``grep``, ``glob``,
  ``todo``.
* :mod:`~atrox.tools.testing` - a fake sandbox that answers the tools' helper
  commands, for the tests of other layers (imported from there).

Every tool executes through the ``ExecBackend`` in its ``ToolContext``, so it behaves
the same in the Docker sandbox and on a host backend. Requirements inside the
sandbox: a POSIX ``sh`` with GNU coreutils for the file tools, and ripgrep (``rg``)
for ``grep``/``glob``. The sandbox image has all of them. With a host backend,
Linux and WSL are supported, macOS is best-effort (GNU coreutils and ripgrep must
be on ``PATH``) and native Windows is not supported: there the file and search
tools return a clear error and only ``bash`` works. Tool output is returned raw:
shortening it is the job of the output pipeline (``atrox.context``), which the engine
applies to every result. Permissions are the safety layer's job; a tool only refuses
paths outside the workspace.
"""

from atrox.tools.base import (
    ERROR_COMMAND_FAILED,
    ERROR_INVALID_ARGUMENTS,
    ERROR_IO,
    ERROR_MULTIPLE_MATCHES,
    ERROR_NO_MATCH,
    ERROR_NOT_FOUND,
    ERROR_OUTSIDE_WORKSPACE,
    ERROR_SANDBOX,
    ERROR_UNSUPPORTED,
    BaseTool,
    EditFailures,
    JobObserver,
    PathLocks,
    SubagentLauncher,
    Tool,
    ToolContext,
    ToolFailure,
    ToolLimits,
)
from atrox.tools.bash import BashTool
from atrox.tools.edit import EditTool
from atrox.tools.glob import GlobTool
from atrox.tools.grep import GrepTool
from atrox.tools.read import ReadTool
from atrox.tools.registry import (
    BUILTIN_TOOL_NAMES,
    ToolRegistry,
    builtin_tools,
    default_registry,
)
from atrox.tools.todo import TODO_FILE, TODO_FORMAT_VERSION, TodoTool
from atrox.tools.write import WriteTool

__all__ = [
    "BUILTIN_TOOL_NAMES",
    "ERROR_COMMAND_FAILED",
    "ERROR_INVALID_ARGUMENTS",
    "ERROR_IO",
    "ERROR_MULTIPLE_MATCHES",
    "ERROR_NOT_FOUND",
    "ERROR_NO_MATCH",
    "ERROR_OUTSIDE_WORKSPACE",
    "ERROR_SANDBOX",
    "ERROR_UNSUPPORTED",
    "TODO_FILE",
    "TODO_FORMAT_VERSION",
    "BaseTool",
    "BashTool",
    "EditFailures",
    "EditTool",
    "GlobTool",
    "GrepTool",
    "JobObserver",
    "PathLocks",
    "ReadTool",
    "SubagentLauncher",
    "TodoTool",
    "Tool",
    "ToolContext",
    "ToolFailure",
    "ToolLimits",
    "ToolRegistry",
    "WriteTool",
    "builtin_tools",
    "default_registry",
]
