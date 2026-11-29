"""Starting the terminal UI: the entry point, the launcher, switching sessions."""

import asyncio
from dataclasses import replace
from pathlib import Path

from textual.pilot import Pilot

from atrox.app import InteractiveRequest, find_interactive_launcher
from atrox.app.testing import fake_wiring
from atrox.core import load_config
from atrox.providers.fake import response
from atrox.tui.app import AtroxApp
from atrox.tui.approval import QUIET_S
from atrox.tui.launch import launch, run_tui
from atrox.tui.trust import TrustCard


def request(tmp_path: Path, messages: list[str]) -> InteractiveRequest:
    workspace = tmp_path / "project"
    workspace.mkdir(exist_ok=True)
    env = {"ATROX_PATHS__HOME": str(tmp_path / "home"), "ATROX_PROVIDER__MODEL": "qwen3-test"}
    loaded = load_config(project_dir=workspace, user_config=tmp_path / "none.toml", env=env)
    fakes = fake_wiring(response("ok"))
    return InteractiveRequest(
        loaded=loaded, workspace=workspace, env=env, status=messages.append, wiring=fakes.wiring
    )


def test_the_terminal_ui_is_the_registered_interactive_front_end() -> None:
    assert find_interactive_launcher() is launch


async def test_the_launcher_runs_the_app_and_says_how_to_resume(tmp_path: Path) -> None:
    messages: list[str] = []

    async def pilot(driver: Pilot[object]) -> None:
        await driver.pause()
        await driver.press("ctrl+d")

    code = await run_tui(request(tmp_path, messages), headless=True, auto_pilot=pilot)
    assert code == 0
    assert any("continue it with: atrox --resume ses_" in message for message in messages)


async def test_a_fork_is_opened_after_the_app_exits(tmp_path: Path) -> None:
    messages: list[str] = []
    opened: list[str] = []

    async def pilot(driver: Pilot[object]) -> None:
        app = driver.app
        assert isinstance(app, AtroxApp)
        opened.append(str(app.session.session_id))
        await driver.pause()
        if len(opened) == 1:
            app.prompt.insert("/sessions fork")
            await driver.press("enter")
        else:
            await driver.press("ctrl+d")

    code = await run_tui(request(tmp_path, messages), headless=True, auto_pilot=pilot)
    assert code == 0
    assert len(opened) == 2
    assert opened[0] != opened[1]
    assert sum("continue it with" in message for message in messages) == 2


async def test_trusting_from_the_prompt_reopens_the_session_trusted(tmp_path: Path) -> None:
    messages: list[str] = []
    first = request(tmp_path, messages)
    reloads: list[bool] = []

    def reload() -> InteractiveRequest:
        reloads.append(True)
        return replace(first, project_trusted=True, reload=None)

    untrusted = replace(first, reload=reload)
    seen: list[tuple[bool | None, int]] = []

    async def pilot(driver: Pilot[object]) -> None:
        app = driver.app
        assert isinstance(app, AtroxApp)
        await driver.pause()
        cards = list(app.query(TrustCard))
        seen.append((app.status.tainted, len(cards)))
        if cards:
            await asyncio.sleep(QUIET_S + 0.1)
            await driver.press("t")
            await asyncio.sleep(QUIET_S + 0.1)
            await driver.press("y")
        else:
            await driver.press("ctrl+d")

    code = await run_tui(untrusted, headless=True, auto_pilot=pilot)
    assert code == 0
    assert reloads == [True]
    assert seen == [(True, 1), (None, 0)]
    assert any("project trusted" in message for message in messages)
