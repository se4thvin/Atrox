"""The sandbox container lifecycle as an explicit state machine.

::

    ABSENT --> CREATING --> RUNNING --> STOPPING --> STOPPED
                  |            |            |           |
                  v            v            v           |
                FAILED <-------+------------+           |
                  |                                     |
                  +--------> CREATING <-----------------+

``ABSENT`` means "this backend has not looked yet": a new backend always starts
there, and ``CREATING`` covers both adopting a container that is already running
(after a harness restart) and creating a new one. ``FAILED`` and ``STOPPED`` can be
retried through ``CREATING``.
"""

from collections.abc import Mapping
from enum import Enum
from typing import Final

from atrox.core.statemachine import StateMachine

__all__ = ["CONTAINER_TRANSITIONS", "ContainerState", "new_container_machine"]


class ContainerState(Enum):
    """What a backend knows about its container."""

    ABSENT = "absent"
    CREATING = "creating"
    RUNNING = "running"
    STOPPING = "stopping"
    STOPPED = "stopped"
    FAILED = "failed"


CONTAINER_TRANSITIONS: Final[Mapping[ContainerState, frozenset[ContainerState]]] = {
    ContainerState.ABSENT: frozenset({ContainerState.CREATING}),
    ContainerState.CREATING: frozenset({ContainerState.RUNNING, ContainerState.FAILED}),
    ContainerState.RUNNING: frozenset({ContainerState.STOPPING, ContainerState.FAILED}),
    ContainerState.STOPPING: frozenset({ContainerState.STOPPED, ContainerState.FAILED}),
    ContainerState.STOPPED: frozenset({ContainerState.CREATING}),
    ContainerState.FAILED: frozenset({ContainerState.CREATING}),
}


def new_container_machine() -> StateMachine[ContainerState]:
    """Return a container state machine in ``ABSENT``."""
    return StateMachine(ContainerState.ABSENT, CONTAINER_TRANSITIONS, name="sandbox-container")
