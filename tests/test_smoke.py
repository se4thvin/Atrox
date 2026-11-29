"""Scaffold smoke tests: every package imports and the CLI reports its version."""

import importlib
import os
import subprocess
import sysconfig
import time
from importlib.metadata import version
from pathlib import Path
from typing import Final

import pytest

import atrox
from atrox.cli.main import main
from llm_artefacts import ARTEFACTS_ENV, KEEP_DAYS, artefacts_dir

PACKAGES: Final[tuple[str, ...]] = (
    "core",
    "events",
    "tracing",
    "providers",
    "sandbox",
    "safety",
    "tools",
    "context",
    "memory",
    "extensions",
    "engine",
    "goals",
    "app",
    "evals",
    "tui",
    "cli",
)


def test_package_list_matches_source_tree() -> None:
    root = Path(atrox.__file__).parent
    on_disk = {p.name for p in root.iterdir() if (p / "__init__.py").is_file()}
    assert on_disk == set(PACKAGES)


@pytest.mark.parametrize("name", PACKAGES)
def test_package_imports_and_states_its_layer(name: str) -> None:
    module = importlib.import_module(f"atrox.{name}")
    assert module.__doc__ is not None
    assert module.__doc__.startswith("Layer L")


def test_package_is_typed() -> None:
    assert (Path(atrox.__file__).parent / "py.typed").is_file()


def test_version_matches_distribution_metadata() -> None:
    assert atrox.__version__ == version("atrox")


def test_main_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["--version"])
    assert excinfo.value.code == 0
    assert capsys.readouterr().out.strip() == f"atrox {atrox.__version__}"


def test_main_help(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["--help"])
    assert excinfo.value.code == 0
    assert "usage: atrox" in capsys.readouterr().out


def test_main_without_arguments_asks_for_a_task(capsys: pytest.CaptureFixture[str]) -> None:
    # Not a terminal (output is captured): there is nothing to run and nobody to talk to.
    assert main([]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "give a task with -p" in captured.err


def test_main_rejects_unknown_option(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["--no-such-option"])
    assert excinfo.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err


def test_console_script_reports_version() -> None:
    scripts = Path(sysconfig.get_path("scripts"))
    candidates = [scripts / "atrox.exe", scripts / "atrox"]
    script = next((c for c in candidates if c.is_file()), None)
    assert script is not None, f"console script 'atrox' is not installed in {scripts}"
    result = subprocess.run(
        [str(script), "--version"], capture_output=True, text=True, check=True, timeout=60
    )
    assert result.stdout.strip() == f"atrox {atrox.__version__}"


def _copy_conftest(pytester: pytest.Pytester) -> None:
    here = Path(__file__).parent
    pytester.makeconftest((here / "conftest.py").read_text(encoding="utf-8"))
    pytester.makepyfile(llm_artefacts=(here / "llm_artefacts.py").read_text(encoding="utf-8"))
    pytester.makeini(
        "[pytest]\n"
        "asyncio_mode = auto\n"
        "asyncio_default_fixture_loop_scope = function\n"
        "markers =\n    docker: needs Docker\n    llm: needs a model\n"
    )


def test_opt_in_markers_are_skipped_by_default(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    _copy_conftest(pytester)
    pytester.makepyfile(
        """
        import pytest

        @pytest.mark.docker
        def test_docker(): pass

        @pytest.mark.llm
        def test_llm(): pass

        def test_plain(): pass
        """
    )
    for name in ("ATROX_RUN_DOCKER", "ATROX_RUN_LLM"):
        monkeypatch.delenv(name, raising=False)

    pytester.runpytest().assert_outcomes(passed=1, skipped=2)
    pytester.runpytest("--run-docker").assert_outcomes(passed=2, skipped=1)
    pytester.runpytest("--run-docker", "--run-llm").assert_outcomes(passed=3)

    monkeypatch.setenv("ATROX_RUN_LLM", "1")
    pytester.runpytest().assert_outcomes(passed=2, skipped=1)


def test_a_failing_llm_test_reports_its_artefacts_and_a_clear_timeout(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Issue #67: an llm test failed after 553 s with nothing to say why.
    _copy_conftest(pytester)
    pytester.makepyfile(
        test_model="""
        import asyncio

        import pytest

        from atrox.core import SessionId, SystemClock
        from atrox.events import ErrorEvent, EventBus

        pytestmark = pytest.mark.llm

        async def test_wrong_answer(llm_artefacts):
            bus = EventBus(SessionId("ses_artefacts"), SystemClock())
            llm_artefacts.trace(bus)
            bus.publish(ErrorEvent(code="x", message="the model said something odd"))
            await asyncio.sleep(0.05)
            await llm_artefacts.aclose()
            assert False, "wrong answer"

        async def test_slow_model(llm_artefacts):
            async with llm_artefacts.deadline("the turn", seconds=0.5):
                await asyncio.sleep(30)

        async def test_inner_timeout_is_not_ours(llm_artefacts):
            async with llm_artefacts.deadline("the turn", seconds=60):
                raise TimeoutError("read timed out")

        async def test_tracer_left_running(llm_artefacts):
            bus = EventBus(SessionId("ses_left_open"), SystemClock())
            llm_artefacts.trace(bus)
            bus.publish(ErrorEvent(code="y", message="still traced"))
            await asyncio.sleep(0.05)

        def test_fine(llm_artefacts):
            pass
        """
    )
    monkeypatch.setenv("ATROX_RUN_LLM", "1")
    monkeypatch.delenv("ATROX_TEST_LLM_TIMEOUT_S", raising=False)
    monkeypatch.setenv("ATROX_TEST_ARTEFACTS", str(pytester.path / "artefacts"))
    result = pytester.runpytest("-p", "no:cacheprovider")
    result.assert_outcomes(passed=2, failed=3)
    result.stdout.fnmatch_lines(
        [
            "*failure artefacts (call)*",
            "ran for *s (limit 1800s)",
            "*ses_artefacts.jsonl",
            "*the turn did not finish within 0.5s (its limit; it ran 0.5s)*",
            "*TimeoutError: read timed out*",
        ],
        consecutive=False,
    )
    assert "Task was destroyed" not in result.stdout.str() + result.stderr.str()
    (left_open,) = (pytester.path / "artefacts").rglob("ses_left_open.jsonl")
    assert "still traced" in left_open.read_text(encoding="utf-8")
    (trace,) = (pytester.path / "artefacts").rglob("ses_artefacts.jsonl")
    assert "the model said something odd" in trace.read_text(encoding="utf-8")


def test_old_llm_artefacts_are_pruned(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "collected"
    monkeypatch.setenv(ARTEFACTS_ENV, str(root))
    own = artefacts_dir("tests/x.py::test_a", tmp_path)
    (own / "stale.jsonl").parent.mkdir(parents=True)
    (own / "stale.jsonl").write_text("from the last run", encoding="utf-8")
    old, recent = root / "old_test", root / "recent_test"
    old.mkdir()
    recent.mkdir()
    long_ago = time.time() - (KEEP_DAYS + 1) * 86_400
    os.utime(old, (long_ago, long_ago))

    assert artefacts_dir("tests/x.py::test_a", tmp_path) == own
    assert not own.exists()  # the earlier run's files are not this run's
    assert not old.exists()
    assert recent.is_dir()
