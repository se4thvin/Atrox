"""The prompt and the slash commands: completion, mentions, history, commands."""

from pathlib import Path

from tui_fixtures import make_config, running

from atrox.app import build_session
from atrox.app.goalctl import Goals
from atrox.app.testing import fake_wiring
from atrox.goals import GoalState
from atrox.providers.fake import response
from atrox.tui.blocks import UserBlock
from atrox.tui.theme import DARK, LIGHT


async def test_slash_completes_command_names(tmp_path: Path) -> None:
    async with running(tmp_path) as ui:
        await ui.type("/he")
        menu = ui.app.composer.menu
        assert menu.is_open
        assert [entry.label for entry in menu.entries] == ["/help"]
        await ui.pilot.press("tab")
        assert ui.app.prompt.text == "/help"
        assert not ui.app.composer.menu.is_open
        await ui.pilot.press("enter")
        await ui.pilot.pause()
        text = ui.screen_text()
        assert "/compact" in text
        assert "steer" in text


async def test_command_arguments_complete_from_their_choices(tmp_path: Path) -> None:
    async with running(tmp_path) as ui:
        await ui.type("/mode acc")
        menu = ui.app.composer.menu
        assert [entry.label for entry in menu.entries] == ["accept-edits"]
        await ui.pilot.press("enter")
        assert ui.app.prompt.text == "/mode accept-edits"
        await ui.pilot.press("enter")
        await ui.wait_for(lambda: ui.app.status.mode == "accept-edits")
        assert "accept-edits" in ui.screen_text().splitlines()[-1]


async def test_at_mentions_complete_workspace_paths(tmp_path: Path) -> None:
    workspace = tmp_path / "project"
    (workspace / "src").mkdir(parents=True)
    (workspace / "src" / "main.py").write_text("x = 1\n", encoding="utf-8")
    (workspace / "README.md").write_text("hi\n", encoding="utf-8")
    async with running(tmp_path) as ui:
        await ui.wait_for(lambda: bool(ui.app.index.entries))
        await ui.type("look at @mai")
        menu = ui.app.composer.menu
        assert [entry.label for entry in menu.entries] == ["src/main.py"]
        await ui.pilot.press("tab")
        assert ui.app.prompt.text == "look at @src/main.py "


async def test_up_and_down_walk_the_input_history(tmp_path: Path) -> None:
    async with running(tmp_path, response("one"), response("two")) as ui:
        await ui.send("first")
        await ui.settle()
        await ui.send("second")
        await ui.settle()
        await ui.type("draft")
        await ui.pilot.press("up")
        assert ui.app.prompt.text == "second"
        await ui.pilot.press("up")
        assert ui.app.prompt.text == "first"
        await ui.pilot.press("down", "down")
        assert ui.app.prompt.text == "draft"


async def test_newline_keys_do_not_send(tmp_path: Path) -> None:
    async with running(tmp_path) as ui:
        await ui.type("line one")
        await ui.pilot.press("ctrl+j")
        await ui.pilot.press(*"two")
        await ui.type("\\")
        await ui.pilot.press("enter")
        await ui.pilot.press(*"three")
        assert ui.app.prompt.text == "line one\ntwo\nthree"
        assert not list(ui.app.query(UserBlock))


async def test_a_paste_with_new_lines_is_not_sent(tmp_path: Path) -> None:
    async with running(tmp_path) as ui:
        ui.app.prompt.focus()
        await ui.pilot.pause()
        from textual.events import Paste  # noqa: PLC0415 - only here

        ui.app.post_message(Paste("a\nb\nc"))
        await ui.pilot.pause()
        assert ui.app.prompt.text == "a\nb\nc"
        assert not list(ui.app.query(UserBlock))


async def test_unknown_commands_are_not_sent_to_the_model(tmp_path: Path) -> None:
    async with running(tmp_path) as ui:
        await ui.send("/frobnicate now")
        await ui.pilot.pause()
        assert "no command /frobnicate" in ui.screen_text()
        assert ui.fakes.provider.calls == []


async def test_a_double_slash_sends_the_text(tmp_path: Path) -> None:
    async with running(tmp_path, response("ok")) as ui:
        await ui.send("//etc/hosts is wrong")
        await ui.settle()
        assert ui.fakes.provider.calls[0].messages[-1].text == "/etc/hosts is wrong"


async def test_goal_lists_defines_starts_and_pauses_goals(tmp_path: Path) -> None:
    async with running(tmp_path) as ui:
        await ui.send("/goal")
        await ui.pilot.pause()
        assert "no goals in this workspace" in ui.screen_text()
        await ui.send("/goal new Make the tests pass")
        await ui.wait_for(lambda: "as a draft" in ui.screen_text())
        session = ui.app.session
        goals = Goals(session.config, session.workspace)
        (goal_id,) = goals.store.ids()
        assert goals.store.load_record(goal_id).state is GoalState.DRAFT
        await ui.send(f"/goal start {goal_id}")
        await ui.wait_for(lambda: "atrox goal resume" in ui.screen_text())
        assert goals.store.load_record(goal_id).state is GoalState.ACTIVE
        await ui.send(f"/goal pause {goal_id[:14]}")
        await ui.wait_for(lambda: goals.store.load_record(goal_id).state is GoalState.PAUSED)
        await ui.send(f"/goal status {goal_id}")
        await ui.wait_for(lambda: "state: paused" in ui.screen_text())
        # The workspace files the UI wrote are this session's own: nothing undoes them.
        assert goals.store.workspace_file(goal_id, "goal.md").is_file()
        assert ui.fakes.provider.calls == []


async def test_guardrails_off_needs_a_confirmation(tmp_path: Path) -> None:
    async with running(tmp_path) as ui:
        await ui.send("/guardrails off")
        await ui.pilot.pause()
        assert ui.app.status.guardrails
        assert "/guardrails off confirm" in ui.screen_text()
        await ui.send("/guardrails off confirm")
        await ui.wait_for(lambda: not ui.app.status.guardrails)
        assert "GUARDRAILS OFF" in ui.screen_text().splitlines()[-1]
        await ui.send("/guardrails on")
        await ui.wait_for(lambda: ui.app.status.guardrails)


async def test_model_and_sessions_commands_list_facts(tmp_path: Path) -> None:
    async with running(tmp_path, response("ok")) as ui:
        await ui.send("hi")
        await ui.settle()
        await ui.send("/model")
        await ui.send("/sessions")
        await ui.pilot.pause()
        text = ui.screen_text()
        assert "profile" in text
        assert str(ui.app.session.session_id) in text
        assert "(this one)" in text


async def test_sessions_fork_ends_the_app_with_the_fork_to_open(tmp_path: Path) -> None:
    async with running(tmp_path, response("ok")) as ui:
        await ui.send("hi")
        await ui.settle()
        current = ui.app.session.session_id
        await ui.send("/sessions fork")
        await ui.pilot.pause()
        assert ui.app.switch_to is not None
        assert ui.app.switch_to != current


async def test_theme_switches_between_dark_and_light(tmp_path: Path) -> None:
    async with running(tmp_path) as ui:
        assert ui.app.theme == DARK.name
        await ui.send("/theme light")
        await ui.pilot.pause()
        assert ui.app.theme == LIGHT.name
        await ui.send("/theme")
        await ui.pilot.pause()
        assert ui.app.theme == DARK.name


async def test_the_theme_can_be_chosen_in_the_environment(tmp_path: Path) -> None:
    async with running(tmp_path, env={"ATROX_TUI_THEME": "light"}) as ui:
        assert ui.app.theme == LIGHT.name


async def test_clear_and_exit(tmp_path: Path) -> None:
    async with running(tmp_path) as ui:
        await ui.send("/clear")
        await ui.pilot.pause()
        assert not ui.app.conversation.children
        await ui.send("/exit")
        await ui.pilot.pause()
        assert ui.app.return_code == 0


async def test_a_resumed_session_shows_its_history(tmp_path: Path) -> None:
    first = fake_wiring(response("The answer is 42."))
    workspace = tmp_path / "project"
    workspace.mkdir()
    config = make_config(tmp_path)
    session = build_session(config, workspace=workspace, wiring=first.wiring)
    async with session:
        await session.run("what is the answer?")
    session_id = session.session_id
    async with running(tmp_path, response("ok"), resume=session_id) as ui:
        assert [block.tag for block in ui.app.query(UserBlock)] == ["earlier"]
        text = ui.screen_text()
        assert "what is the answer?" in text
        assert "The answer is 42." in text
        assert "(resumed)" in text
