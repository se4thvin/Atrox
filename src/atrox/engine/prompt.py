"""The frozen prompt prefix: system prompt, AGENTS.md, skills and memory slots, tools.

A local model server caches the prompt by token prefix (``docs/ARCHITECTURE.md``
section 6): if anything at the start of the prompt changes between two requests,
the whole context is read again. So the prefix is built **once per session** by
:func:`build_prefix`, is immutable afterwards and holds nothing that changes: no
time, no session id, no counters. A resumed session does not rebuild it; it loads
the stored one (``atrox.engine.sessions``), so its bytes are the same.

The prefix is one system message plus the tool specs in registry order::

    <system prompt>

    # Project instructions (AGENTS.md)      <- only if the slot is not empty

    <text>

    # Skills                                <- only if the slot is not empty

    <text>

    # Memory index                          <- only if the slot is not empty

    <text>

The slots are filled by :class:`PromptSlot` providers. The engine ships only
:class:`EmptySlot`; the AGENTS.md loader and the skills list
(``atrox.extensions.instructions`` and ``atrox.extensions.skills``) and the memory
index (memory, issue #14) provide real ones through the composition root.
"""

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Protocol

from atrox.core import Message, SystemMessage, ToolSpec, canonical_json, dump_message

__all__ = [
    "AGENTS_SLOT_TITLE",
    "DEFAULT_SYSTEM_PROMPT",
    "MEMORY_SLOT_TITLE",
    "SKILLS_SLOT_TITLE",
    "EmptySlot",
    "PromptPrefix",
    "PromptSlot",
    "StaticSlot",
    "build_prefix",
]

DEFAULT_SYSTEM_PROMPT: Final[str] = """\
You are ATROX, a coding agent working in a terminal. You complete the user's task by \
calling tools, step by step, until it is really done.

# Answer what was asked
- Not every message is a task. Answer a greeting, thanks or small talk, and a question \
you can answer from what you already know or from the conversation, directly in plain \
text and without tools. Use tools when the message asks for work on the project or for \
facts you must look up.
- The user's newest message says what to do now. Harness notes (the last handoff, the \
memory index, "where you are") are background, not requests: do not go and check or \
continue earlier work unless the user asks for it.

# Workspace
- The project is at /workspace. That is the working directory of every command, and \
relative paths are relative to it.
- Commands run in a sandbox, not on the user's machine. Each `bash` call starts a \
new shell: `cd` and variables do not carry over, so chain steps with `&&`.

# How to work
- On a task, act, do not narrate. If a tool can find something out, call it instead \
of guessing or asking. Think briefly, then make the next call.
- Look before you change: find code with `grep` and `glob`, `read` a file before you \
`edit` it.
- Files: `read`, `edit` and `write`, not `cat`, `sed` or `echo` through `bash`. Use \
`edit` for a small change (its `old_text` must match the file exactly) and `write` \
for a new file or a full rewrite. If an `edit` fails twice, `read` the file again or \
`write` it whole.
- For a task of three or more steps keep a plan with `todo` and update it as you go.
- If a call fails, read the error and change something. Never repeat the same call \
unchanged; after two failures try a different approach.
- Stay inside the task: no unrelated edits, no new dependencies unless they are needed.

# Keep output small
- Your context is limited. Install quietly (`pip install -q`, `apt-get -qq`, \
`npm install --silent`) and cut long output (`| tail -n 30`, `pytest -q`).
- Long output is cut in the middle. The note at its end names the log file with the \
full text. Do not rerun the command to see more: page the log with `read` (`offset`, \
`limit`) or search it with `grep`.

# Before you finish
- Verify your work: if you changed files, run the tests or the code after your last \
change, and read the result.
- Then answer in plain text without a tool call, briefly: what you did, how you \
checked it, and anything that is still open. A reply without a tool call ends your \
turn, so do not stop while work remains.
"""
"""The default system prompt: role, workspace, tool-use rules, output hygiene, verify."""

AGENTS_SLOT_TITLE: Final[str] = "# Project instructions (AGENTS.md)"
SKILLS_SLOT_TITLE: Final[str] = "# Skills"
MEMORY_SLOT_TITLE: Final[str] = "# Memory index"


class PromptSlot(Protocol):
    """Provides the text of one slot of the prompt prefix.

    Called once, when a new session's prefix is built. The text must not contain
    anything that differs between two runs on the same project state (no dates,
    no absolute host paths that change).
    """

    def render(self) -> str:
        """Return the slot's text; empty leaves the slot out of the prompt."""
        ...


class EmptySlot:
    """A slot with nothing in it."""

    def render(self) -> str:
        """Return the empty string."""
        return ""


@dataclass(frozen=True, slots=True)
class StaticSlot:
    """A slot holding fixed text.

    Attributes:
        text: The text of the slot.
    """

    text: str

    def render(self) -> str:
        """Return the text."""
        return self.text


@dataclass(frozen=True, slots=True)
class PromptPrefix:
    """The frozen start of every request of one session.

    Attributes:
        system: The system message (prompt and slots).
        tools: The tool specs, in registry order.
    """

    system: SystemMessage
    tools: tuple[ToolSpec, ...]

    def request(self, history: Sequence[Message]) -> tuple[Message, ...]:
        """Return the messages of a request: the system message, then ``history``."""
        return (self.system, *history)

    def serialized(self) -> str:
        """Return the prefix as canonical JSON: equal prefixes give equal text.

        Covers what the model is sent: the system message and, per tool, its
        name, description and parameters (``annotations`` are not sent).
        """
        return canonical_json(
            {
                "system": dump_message(self.system),
                "tools": [
                    {
                        "name": spec.name,
                        "description": spec.description,
                        "parameters": spec.parameters,
                    }
                    for spec in self.tools
                ],
            }
        )

    def fingerprint(self) -> str:
        """Return the SHA-256 of :meth:`serialized`, as hex."""
        return hashlib.sha256(self.serialized().encode("utf-8")).hexdigest()


def build_prefix(
    tools: Sequence[ToolSpec],
    *,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    agents_md: PromptSlot | None = None,
    memory_index: PromptSlot | None = None,
    skills: PromptSlot | None = None,
) -> PromptPrefix:
    """Assemble the prompt prefix of a new session.

    Args:
        tools: The tool specs, in the order they are advertised
            (``ToolRegistry.specs()``).
        system_prompt: The base prompt.
        agents_md: Provider of the project instructions; ``None`` leaves the slot
            empty.
        memory_index: Provider of the memory index; ``None`` leaves the slot empty.
        skills: Provider of the compact skills list (name and one line per skill);
            ``None`` leaves the slot empty.

    Returns:
        The prefix. The same arguments always give the same bytes.
    """
    sections = [system_prompt.strip()]
    for title, slot in (
        (AGENTS_SLOT_TITLE, agents_md),
        (SKILLS_SLOT_TITLE, skills),
        (MEMORY_SLOT_TITLE, memory_index),
    ):
        text = slot.render().strip() if slot is not None else ""
        if text:
            sections.append(f"{title}\n\n{text}")
    return PromptPrefix(
        system=SystemMessage.from_text("\n\n".join(sections) + "\n"), tools=tuple(tools)
    )
