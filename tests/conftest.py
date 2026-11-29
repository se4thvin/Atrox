"""Shared pytest configuration.

Integration tests are opt-in. A test marked ``docker``, ``llm`` or ``anthropic`` is
skipped unless its flag (``--run-docker`` / ``--run-llm`` / ``--run-anthropic``) is
passed or its environment variable (``ATROX_RUN_DOCKER`` / ``ATROX_RUN_LLM`` /
``ATROX_RUN_ANTHROPIC``) is set to a true value. The ``anthropic`` tests also need
``ANTHROPIC_API_KEY`` (they skip themselves without it).

Every ``llm`` test runs under a watchdog and, when it fails, its report lists its
failure artefacts: the event trace, the thread stacks if it hung, the time it took
(``tests/llm_artefacts.py``; ask for the ``llm_artefacts`` fixture to add to them).
"""

import faulthandler
import os
from collections.abc import AsyncIterator, Generator, Iterator
from pathlib import Path
from typing import Final

import pytest

from llm_artefacts import LlmArtefacts, artefacts_dir, llm_timeout_s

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


_ARTEFACTS: Final[pytest.StashKey[LlmArtefacts]] = pytest.StashKey()
_WATCHDOG_GRACE_S: Final[float] = 60.0


@pytest.fixture
async def llm_artefacts(
    request: pytest.FixtureRequest, tmp_path: Path
) -> AsyncIterator[LlmArtefacts]:
    """The failure artefacts of this ``llm`` test (see ``tests/llm_artefacts.py``).

    Its tracers are stopped when the test ends, whether or not the test did so.
    """
    item = request.node
    artefacts = LlmArtefacts(artefacts_dir(item.nodeid, tmp_path), timeout_s=llm_timeout_s())
    artefacts.add(tmp_path / "home" / "traces")  # where a full session writes its trace
    item.stash[_ARTEFACTS] = artefacts
    try:
        yield artefacts
    finally:
        await artefacts.aclose()


@pytest.fixture(autouse=True)
def _llm_watchdog(request: pytest.FixtureRequest) -> Iterator[None]:
    """Dump every thread's stack if an ``llm`` test runs past its time limit."""
    if "llm" not in request.node.keywords:
        yield
        return
    artefacts: LlmArtefacts = request.getfixturevalue("llm_artefacts")
    stacks = artefacts.dir / "stacks.txt"
    with stacks.open("w", encoding="utf-8") as handle:
        faulthandler.dump_traceback_later(artefacts.timeout_s + _WATCHDOG_GRACE_S, file=handle)
        try:
            yield
        finally:
            faulthandler.cancel_dump_traceback_later()
    if stacks.stat().st_size == 0:
        stacks.unlink()


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(
    item: pytest.Item, call: pytest.CallInfo[None]
) -> Generator[None, pytest.TestReport, pytest.TestReport]:
    report = yield
    artefacts = item.stash.get(_ARTEFACTS, None)
    if artefacts is not None and report.failed:
        report.sections.append((f"failure artefacts ({report.when})", artefacts.summary()))
    return report
