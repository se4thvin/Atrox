"""`atrox` on a terminal hands over to the interactive front end (the terminal UI)."""

from pathlib import Path

from cli_fixtures import Cli

from atrox.app import InteractiveRequest
from atrox.app.testing import fake_wiring
from atrox.cli.headless import EXIT_OK, EXIT_USAGE
from atrox.core import ConfigError
from atrox.providers.fake import response


class Recorder:
    """An interactive front end that records what it was asked to open."""

    def __init__(self, code: int = 0, error: Exception | None = None) -> None:
        self.requests: list[InteractiveRequest] = []
        self.code = code
        self.error = error

    def __call__(self, request: InteractiveRequest) -> int:
        self.requests.append(request)
        if self.error is not None:
            raise self.error
        return self.code


def test_no_arguments_on_a_terminal_opens_the_ui(tmp_path: Path) -> None:
    front = Recorder()
    cli = Cli(tmp_path, terminal=True, interactive=front)
    assert cli() == EXIT_OK
    (opened,) = front.requests
    assert opened.resume is None
    assert opened.workspace == cli.workspace.resolve()
    assert opened.loaded.config.provider.model == "qwen3-test"


def test_resume_and_continue_open_the_ui_on_that_session(tmp_path: Path) -> None:
    fakes = fake_wiring(response("done"))
    headless = Cli(tmp_path, wiring=fakes.wiring)
    assert headless("-p", "first") == EXIT_OK
    front = Recorder()
    cli = Cli(tmp_path, terminal=True, interactive=front)
    assert cli("--continue") == EXIT_OK
    (opened,) = front.requests
    assert opened.resume is not None
    assert cli("--resume", str(opened.resume)) == EXIT_OK
    assert front.requests[1].resume == opened.resume


def test_a_task_with_p_stays_headless_on_a_terminal(tmp_path: Path) -> None:
    front = Recorder()
    cli = Cli(tmp_path, terminal=True, interactive=front, wiring=fake_wiring(response("ok")).wiring)
    assert cli("-p", "hello") == EXIT_OK
    assert front.requests == []


def test_piped_input_does_not_open_the_ui(tmp_path: Path) -> None:
    front = Recorder()
    cli = Cli(tmp_path, interactive=front)
    assert cli() == EXIT_USAGE
    assert front.requests == []


def test_a_startup_failure_of_the_ui_is_reported_like_any_other(tmp_path: Path) -> None:
    front = Recorder(error=ConfigError("no model server at http://localhost:1234/v1"))
    cli = Cli(tmp_path, terminal=True, interactive=front)
    assert cli() == EXIT_USAGE
    assert "no model server" in cli.err


def test_an_unknown_session_is_reported_before_the_ui_opens(tmp_path: Path) -> None:
    front = Recorder()
    cli = Cli(tmp_path, terminal=True, interactive=front)
    assert cli("--resume", "ses_nope") == EXIT_USAGE
    assert front.requests == []
