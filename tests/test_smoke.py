"""Scaffold smoke tests: every package imports and the CLI reports its version."""

import importlib
import subprocess
import sysconfig
from importlib.metadata import version
from pathlib import Path
from typing import Final

import pytest

import atrox
from atrox.cli.main import main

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


def test_opt_in_markers_are_skipped_by_default(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytester.makeconftest(Path(__file__).with_name("conftest.py").read_text(encoding="utf-8"))
    pytester.makeini(
        "[pytest]\n"
        "asyncio_default_fixture_loop_scope = function\n"
        "markers =\n    docker: needs Docker\n    llm: needs a model\n"
    )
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
