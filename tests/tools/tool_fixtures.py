"""Fixtures for the tool tests: an in-memory sandbox and a context over it."""

import pytest

from atrox.core import FakeClock
from atrox.tools import ToolContext
from atrox.tools.testing import FakeSandbox


@pytest.fixture
def sandbox() -> FakeSandbox:
    return FakeSandbox()


@pytest.fixture
def ctx(sandbox: FakeSandbox) -> ToolContext:
    return ToolContext(backend=sandbox.backend, clock=FakeClock())
