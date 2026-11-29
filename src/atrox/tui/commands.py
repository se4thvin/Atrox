"""The slash commands of the terminal UI, and completion in the prompt.

No Textual here. The application runs the commands
(``atrox.tui.app``); this module knows their names, what they take, how a line of
input is recognised as one, and what to offer while the user types:

* ``/he`` at the start of the prompt completes command names, the plugins'
  commands (``/review-kit:review``, given by the application) included;
* ``/mode `` completes the command's arguments, if it has a fixed set;
* ``@src/ma`` anywhere completes paths of the workspace
  (``atrox.tui.mentions``).
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal

__all__ = [
    "COMMANDS",
    "Completion",
    "CompletionContext",
    "SlashCommand",
    "complete_command",
    "find_command",
    "find_context",
    "parse_command",
]


@dataclass(frozen=True, slots=True)
class SlashCommand:
    """One slash command.

    Attributes:
        name: The name, without the slash.
        summary: One line for ``/help`` and the completion menu.
        usage: What follows the name, for ``/help``.
        choices: The fixed arguments it completes, if it has a fixed set.
        aliases: Other names it answers to.
        plugin: For a plugin's command: the plugin. Running it sends the
            command's prompt (``Session.render_command``) as a message.
    """

    name: str
    summary: str
    usage: str = ""
    choices: tuple[str, ...] = ()
    aliases: tuple[str, ...] = ()
    plugin: str = ""


COMMANDS: Final[tuple[SlashCommand, ...]] = (
    SlashCommand("help", "show the commands and the keys"),
    SlashCommand("compact", "summarise the conversation now to free context"),
    SlashCommand("undo", "take back the files changed by the last write step", "[force]"),
    SlashCommand("rewind", "take back the last N write steps", "N [force]"),
    SlashCommand("snapshots", "list the workspace snapshots /undo and /rewind restore"),
    SlashCommand(
        "queue", "list the queued messages; drop one or all", "[drop N | drop all]", ("drop",)
    ),
    SlashCommand("model", "show the model, its profile and the context window"),
    SlashCommand(
        "mcp", "show the MCP servers and what waits for approval", "[approve NAME]", ("approve",)
    ),
    SlashCommand("hooks", "show project hooks waiting for approval", "[approve ID]", ("approve",)),
    SlashCommand("memory", "show what the agent remembers about this project"),
    SlashCommand("skills", "show the skills the agent can load"),
    SlashCommand(
        "trust",
        "trust this project's settings and skills (next session on)",
        "[revoke]",
        ("revoke",),
    ),
    SlashCommand(
        "sessions",
        "list this project's sessions; resume or fork one",
        "[resume ID | fork [ID]]",
        ("resume", "fork"),
    ),
    SlashCommand(
        "mode",
        "show or set what runs without asking",
        "[default | accept-edits | plan]",
        ("default", "accept-edits", "plan"),
    ),
    SlashCommand(
        "guardrails", "show or turn the guardrails master switch", "[on | off]", ("on", "off")
    ),
    SlashCommand(
        "goal",
        "long-horizon goals: define, supervise here, watch, pause, wake, extend",
        "[status ID | new OBJECTIVE | start ID | resume ID | watch ID | pause ID | cancel ID]",
        (
            "list",
            "status",
            "new",
            "start",
            "resume",
            "watch",
            "pause",
            "cancel",
            "wake",
            "extend",
            "confirm",
        ),
    ),
    SlashCommand("continue", "carry on with a turn that was interrupted"),
    SlashCommand("theme", "switch the colours", "[dark | light]", ("dark", "light")),
    SlashCommand("clear", "clear the screen (the conversation itself is kept)"),
    SlashCommand("exit", "leave; the session is saved", aliases=("quit",)),
)
"""Every command, in the order ``/help`` lists them."""

# A command is a slash, a name, and then nothing or white space: `/usr/bin/env` and
# `/etc/hosts is wrong` are ordinary messages. A plugin's command is namespaced:
# `/review-kit:review`, `/kit:git:log` (a colon is never part of a built-in name).
_PLUGIN_NAME: Final[str] = r"[A-Za-z0-9][A-Za-z0-9._-]*(?::[A-Za-z0-9][A-Za-z0-9._-]*)+"
_COMMAND: Final[re.Pattern[str]] = re.compile(
    rf"/([a-z][a-z-]*|{_PLUGIN_NAME})(?:\s+(.*))?", re.DOTALL
)
_NAME_PREFIX: Final[re.Pattern[str]] = re.compile(r"/([A-Za-z0-9._:-]*)")
_ARGUMENT: Final[re.Pattern[str]] = re.compile(r"/([a-z][a-z-]*) +(\S*)")
_MENTION: Final[re.Pattern[str]] = re.compile(r"(?:^|(?<=\s))@(\S*)$")


@dataclass(frozen=True, slots=True)
class Completion:
    """One entry of the completion menu.

    Attributes:
        label: What the menu shows.
        detail: A dimmer note next to it.
        replacement: The text that takes the place of what was typed.
    """

    label: str
    detail: str
    replacement: str


@dataclass(frozen=True, slots=True)
class CompletionContext:
    """What the text before the cursor is in the middle of.

    Attributes:
        kind: A command name, a command's argument, or an ``@`` mention.
        start: Column where the text to replace begins.
        query: What was typed of it so far.
        command: For an argument: the command it belongs to.
    """

    kind: Literal["command", "argument", "mention"]
    start: int
    query: str
    command: str | None = None


def find_command(name: str) -> SlashCommand | None:
    """Return the command called ``name`` (or with that alias), if there is one."""
    for command in COMMANDS:
        if name == command.name or name in command.aliases:
            return command
    return None


def parse_command(text: str) -> tuple[str, str] | None:
    """Return ``(name, argument)`` if ``text`` is written as a slash command.

    The name need not exist: ``/frobnicate`` is recognised, so the caller can say
    that there is no such command instead of sending it to the model.
    """
    match = _COMMAND.fullmatch(text.strip())
    if match is None:
        return None
    return match.group(1), (match.group(2) or "").strip()


def find_context(line: str, *, first_line: bool) -> CompletionContext | None:
    """Return what the cursor is in the middle of, given the line's text before it.

    Args:
        line: The current line up to the cursor.
        first_line: Whether it is the first line of the prompt (commands start there).
    """
    if first_line:
        name = _NAME_PREFIX.fullmatch(line)
        if name is not None:
            return CompletionContext("command", 0, name.group(1))
        argument = _ARGUMENT.fullmatch(line)
        if argument is not None:
            command = find_command(argument.group(1))
            if command is not None and command.choices:
                return CompletionContext(
                    "argument", argument.start(2), argument.group(2), command.name
                )
    mention = _MENTION.search(line)
    if mention is not None:
        return CompletionContext("mention", mention.start(), mention.group(1))
    return None


def complete_command(
    context: CompletionContext, plugins: Sequence[SlashCommand] = ()
) -> Sequence[Completion]:
    """Return the completions of a command name or of a command's argument.

    ``plugins`` are the plugins' commands; they come after the built-in ones,
    their note says which plugin they are from, and a plugin command whose name
    is a built-in one's is left out.
    """
    if context.kind == "command":
        builtin = {command.name for command in COMMANDS}
        offered = (*COMMANDS, *(command for command in plugins if command.name not in builtin))
        matches = [
            command
            for command in offered
            if command.name.startswith(context.query)
            or any(alias.startswith(context.query) for alias in command.aliases)
        ]
        return [
            Completion(
                f"/{command.name}",
                f"{command.summary} (plugin {command.plugin})"
                if command.plugin
                else command.summary,
                f"/{command.name} " if command.usage or command.plugin else f"/{command.name}",
            )
            for command in matches
        ]
    if context.kind == "argument" and context.command is not None:
        command = find_command(context.command)
        if command is not None:
            return [
                Completion(choice, "", choice)
                for choice in command.choices
                if choice.startswith(context.query)
            ]
    return []
