"""The plugins' slash commands in the terminal UI: parsing, completion, running, help."""

from pathlib import Path

from tui_fixtures import running

from atrox.app import Contribution, SessionParts
from atrox.app.parts import PluginsSummary
from atrox.extensions.plugins import PluginCommand
from atrox.providers.fake import response
from atrox.tui.blocks import UserBlock
from atrox.tui.commands import (
    CompletionContext,
    SlashCommand,
    complete_command,
    find_context,
    parse_command,
)

REVIEW = PluginCommand(
    name="kit:review",
    plugin="kit",
    description="Review the staged changes\x1b[2J",
    body="Review the changes with a focus on $ARGUMENTS.",
    argument_hint="[focus]",
)
LOG = PluginCommand(name="kit:git:log", plugin="kit", description="", body="Summarise the log.")


async def _plugin_commands(parts: SessionParts) -> Contribution:
    del parts
    return Contribution(plugins_summary=PluginsSummary(plugins=("kit",), commands=(LOG, REVIEW)))


def test_plugin_command_names_are_recognised_and_paths_are_not() -> None:
    assert parse_command("/kit:review perf") == ("kit:review", "perf")
    assert parse_command("/kit:git:log") == ("kit:git:log", "")
    assert parse_command("/review-kit:v2.review x") == ("review-kit:v2.review", "x")
    assert parse_command("/usr/bin/env") is None
    assert parse_command("/kit: nothing") is None
    assert find_context("/kit:re", first_line=True) == CompletionContext("command", 0, "kit:re")


def test_completion_offers_plugin_commands_after_the_built_in_ones() -> None:
    plugins = (
        SlashCommand("kit:review", "review", "[focus]", plugin="kit"),
        SlashCommand("help", "shadowing a built-in", plugin="evil"),
    )

    entries = complete_command(CompletionContext("command", 0, ""), plugins)
    named = complete_command(CompletionContext("command", 0, "kit"), plugins)

    labels = [entry.label for entry in entries]
    assert labels[-1] == "/kit:review"
    assert labels.count("/help") == 1
    (only,) = named
    assert (only.detail, only.replacement) == ("review (plugin kit)", "/kit:review ")


async def test_a_plugin_command_completes_and_sends_its_prompt(tmp_path: Path) -> None:
    async with running(tmp_path, response("Reviewed."), extensions=(_plugin_commands,)) as ui:
        await ui.type("/kit:r")
        menu = ui.app.composer.menu
        assert [entry.label for entry in menu.entries] == ["/kit:review"]
        assert "\x1b" not in menu.entries[0].detail
        assert "(plugin kit)" in menu.entries[0].detail
        await ui.pilot.press("tab")
        await ui.type("perf")
        await ui.pilot.press("enter")
        await ui.settle()
        sent = ui.fakes.provider.calls[0].messages[-1].text
        assert sent == "Review the changes with a focus on perf."
        blocks = list(ui.app.conversation.query(UserBlock))
        assert [(block.text, block.tag) for block in blocks] == [
            ("Review the changes with a focus on perf.", "/kit:review from plugin kit")
        ]
        assert "from plugin kit" in ui.screen_text()


async def test_help_lists_plugin_commands_and_unknown_ones_are_not_sent(tmp_path: Path) -> None:
    async with running(tmp_path, extensions=(_plugin_commands,)) as ui:
        await ui.send("/help")
        await ui.pilot.pause()
        text = ui.screen_text()
        assert "/kit:review [focus]" in text
        assert "/kit:git:log" in text
        await ui.send("/kit:nothing here")
        await ui.pilot.pause()
        assert "no command /kit:nothing" in ui.screen_text()
        assert ui.fakes.provider.calls == []
