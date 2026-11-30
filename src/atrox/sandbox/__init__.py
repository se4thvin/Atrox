"""Layer L2: ``atrox.sandbox``.

Execution backends (Docker, host) behind one ``ExecBackend`` protocol.

* :mod:`~atrox.sandbox.backend` - the protocol and its value types.
* :mod:`~atrox.sandbox.docker` - ``DockerBackend``: the hardened container.
* :mod:`~atrox.sandbox.host` - ``HostBackend``: the host itself, opt-in, no isolation.
* :mod:`~atrox.sandbox.fake` - ``FakeBackend`` for the tests of other layers
  (imported from there, like ``atrox.core.testing``).
* :mod:`~atrox.sandbox.compose` - ``compose_up`` / ``compose_down`` /
  ``compose_status``, the functions behind ``atrox sandbox ...``.
* :mod:`~atrox.sandbox.lifecycle` - the container state machine.
* :mod:`~atrox.sandbox.protected` - the host-executed and memory files mounted
  read-only while guardrails are on, and the host-side write path for them.
* :mod:`~atrox.sandbox.process` - runs host processes and captures their output.
* :mod:`~atrox.sandbox.interactive` - a shell attached to the terminal, for
  ``atrox sandbox shell``. These two are the only places that start host processes.

The image and compose files live in the repository's ``sandbox/`` directory.
"""

from atrox.sandbox.backend import (
    DEFAULT_JOB_OUTPUT_BYTES,
    TIMEOUT_EXIT_CODE,
    WORKSPACE_ROOT,
    Command,
    ExecBackend,
    ExecEvent,
    ExecResult,
    HealthReport,
    JobId,
    JobIdentity,
    JobNotFound,
    JobOutput,
    JobState,
    JobStatus,
    OutputChunk,
    SandboxFileNotFound,
)
from atrox.sandbox.compose import (
    ComposeProject,
    ContainerInfo,
    assets_dir,
    compose_build,
    compose_down,
    compose_project,
    compose_status,
    compose_stop,
    compose_up,
    container_name_for,
    inspect_container,
    mount_depth_problem,
)
from atrox.sandbox.docker import DockerBackend, DockerOptions, StaleKeep
from atrox.sandbox.host import HostBackend, HostOptions
from atrox.sandbox.lifecycle import CONTAINER_TRANSITIONS, ContainerState, new_container_machine
from atrox.sandbox.process import AsyncioProcessRunner, ProcessResult, ProcessRunner

__all__ = [
    "CONTAINER_TRANSITIONS",
    "DEFAULT_JOB_OUTPUT_BYTES",
    "TIMEOUT_EXIT_CODE",
    "WORKSPACE_ROOT",
    "AsyncioProcessRunner",
    "Command",
    "ComposeProject",
    "ContainerInfo",
    "ContainerState",
    "DockerBackend",
    "DockerOptions",
    "ExecBackend",
    "ExecEvent",
    "ExecResult",
    "HealthReport",
    "HostBackend",
    "HostOptions",
    "JobId",
    "JobIdentity",
    "JobNotFound",
    "JobOutput",
    "JobState",
    "JobStatus",
    "OutputChunk",
    "ProcessResult",
    "ProcessRunner",
    "SandboxFileNotFound",
    "StaleKeep",
    "assets_dir",
    "compose_build",
    "compose_down",
    "compose_project",
    "compose_status",
    "compose_stop",
    "compose_up",
    "container_name_for",
    "inspect_container",
    "mount_depth_problem",
    "new_container_machine",
]
