"""Shared pytest configuration.

Integration tests are opt-in. A test marked ``docker``, ``llm`` or ``anthropic`` is
skipped unless its flag (``--run-docker`` / ``--run-llm`` / ``--run-anthropic``) is
passed or its environment variable (``ATROX_RUN_DOCKER`` / ``ATROX_RUN_LLM`` /
``ATROX_RUN_ANTHROPIC``) is set to a true value. The ``anthropic`` tests also need
``ANTHROPIC_API_KEY`` (they skip themselves without it).
"""

import os
from typing import Final

import pytest

# `pytester` runs pytest inside a test; used to test the opt-in logic below.
pytest_plugins: Final[tuple[str, ...]] = ("pytester",)

OPT_IN_MARKERS: Final[tuple[str, ...]] = ("docker", "llm", "anthropic")
_TRUE_VALUES: Final[frozenset[str]] = frozenset({"1", "true", "yes", "on"})


def _env_var(marker: str) -> str:
    return f"ATROX_RUN_{marker.upper()}"


def _enabled(config: pytest.Config, marker: str) -> bool:
    if config.getoption(f"--run-{marker}"):
        return True
    return os.environ.get(_env_var(marker), "").strip().lower() in _TRUE_VALUES


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("atrox", "ATROX integration tests")
    for marker in OPT_IN_MARKERS:
        group.addoption(
            f"--run-{marker}",
            action="store_true",
            default=False,
            help=f"run tests marked '{marker}' (or set {_env_var(marker)}=1)",
        )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    for marker in OPT_IN_MARKERS:
        if _enabled(config, marker):
            continue
        skip = pytest.mark.skip(reason=f"needs --run-{marker} or {_env_var(marker)}=1")
        for item in items:
            if marker in item.keywords:
                item.add_marker(skip)
