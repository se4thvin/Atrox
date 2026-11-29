"""Facts the harness tracks itself, because summarisers lose them.

``docs/DESIGN.md`` section 6: a handoff summary written by a model is bad at exact
lists (which files were changed, what was installed, where the todo list stands).
These are read from the tool calls in the history instead and put next to the
summary when the history is rebuilt:

* **files changed**: the ``path`` argument of successful ``write`` / ``edit``
  calls;
* **files already inspected**: the ``path`` of successful ``read`` calls, with
  the note a mask stub keeps (:func:`atrox.context.masking.output_note`: the lines
  shown and an outline with line numbers), and files a successful shell command
  printed (``cat``, ``head``, ``tail``, ``nl``, ``sed -n``). After a compaction a
  model that is not told what it has already read reads everything again; with
  the list and the outlines it can page to what it needs;
* **packages installed**: parsed from successful shell commands
  (``pip install``, ``uv add``, ``apt-get install``, ``npm install``, ...);
* **todo list**: the list of the last successful ``todo`` call;
* **saved tool outputs**: the spill files the history still points to.

A compaction removes the calls the facts were read from, so the facts of the
previous compaction are carried forward: :meth:`HarnessFacts.render` writes them
into the handoff, :meth:`HarnessFacts.parse` reads them back from it, and
:meth:`HarnessFacts.merged` adds what happened since.

Everything here is deterministic: the same history gives the same text. Lists are
kept in order of last use and capped (:class:`FactRules`), the newest entries
staying.
"""

import re
import shlex
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Final

from atrox.context.masking import (
    ToolOutputLedger,
    call_label,
    output_facts,
    output_note,
)
from atrox.core import AssistantMessage, Message, ToolCallPart, ToolMessage

__all__ = ["FactRules", "HarnessFacts", "extract_facts", "installed_packages", "printed_files"]

_CHANGED_TITLE: Final[str] = "Files changed (written or edited), most recent last:"
_READ_TITLE: Final[str] = (
    "Files already inspected, most recent last (path | what was seen). Do not read them "
    "again in full: read only the lines you need (read with offset and limit, or grep):"
)
# The title before #81; still read back from the handoff of an older session.
_OLD_READ_TITLE: Final[str] = "Files read, most recent last:"
_NOTE_SEPARATOR: Final[str] = " | "
# Programs that print the files they are given, and their options that take a value.
_PRINTERS: Final[frozenset[str]] = frozenset({"cat", "head", "tail", "nl", "less", "more", "sed"})
_PRINTER_VALUE_FLAGS: Final[frozenset[str]] = frozenset({"-n", "-c", "--lines", "--bytes"})
# Paths that are not workspace files: spilled outputs (listed separately), devices.
_NOT_INSPECTED: Final[tuple[str, ...]] = ("/dev/", "/proc/", ".agent/logs/")
_PACKAGES_TITLE: Final[str] = "Packages installed:"
_TODOS_TITLE: Final[str] = "Todo list (as last set with the todo tool):"
_OUTPUTS_TITLE: Final[str] = (
    "Saved tool outputs (read or grep these files instead of rerunning the command):"
)
_ITEM: Final[str] = "- "
_TODO_MARKS: Final[dict[str, str]] = {
    "pending": "[ ]",
    "in_progress": "[>]",
    "completed": "[x]",
}
_PROJECT_DEPENDENCIES: Final[str] = "(project dependencies)"

# Shell syntax between two commands of one line.
_SEPARATOR: Final[re.Pattern[str]] = re.compile(r"&&|\|\||[;\n|&]")
_ASSIGNMENT: Final[re.Pattern[str]] = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=.*")
_REDIRECT: Final[re.Pattern[str]] = re.compile(r"\d*[<>].*")
# Words in front of a command that do not change what is installed.
_WRAPPERS: Final[frozenset[str]] = frozenset({"sudo", "env", "command", "time", "nohup", "exec"})


@dataclass(frozen=True, slots=True)
class _Installer:
    """How one package manager's install command looks.

    Attributes:
        manager: Name shown in the facts.
        program: The command words up to and including the install verb, in
            every accepted spelling.
        value_flags: Flags followed by a value that is not a package.
        kept_flags: Flags whose value says *what* is installed (a requirements
            file); they are kept, with the value.
        bare_means_project: Whether the command without a package installs the
            project's own dependencies.
    """

    manager: str
    program: tuple[tuple[str, ...], ...]
    value_flags: frozenset[str] = frozenset()
    kept_flags: frozenset[str] = frozenset()
    bare_means_project: bool = False


_PIP_VALUE_FLAGS: Final[frozenset[str]] = frozenset(
    {
        "-i",
        "--index-url",
        "--extra-index-url",
        "-f",
        "--find-links",
        "-t",
        "--target",
        "--prefix",
        "--root",
        "--python",
        "-p",
        "--platform",
        "--python-version",
        "--implementation",
        "--abi",
        "--cache-dir",
        "--progress-bar",
        "--upgrade-strategy",
        "--index",
        "--default-index",
    }
)
_PIP_KEPT_FLAGS: Final[frozenset[str]] = frozenset(
    {"-r", "--requirement", "-c", "--constraint", "-e", "--editable"}
)
_INSTALLERS: Final[tuple[_Installer, ...]] = (
    _Installer(
        "pip",
        (
            ("pip", "install"),
            ("pip3", "install"),
            ("python", "-m", "pip", "install"),
            ("python3", "-m", "pip", "install"),
            ("uv", "pip", "install"),
        ),
        _PIP_VALUE_FLAGS,
        _PIP_KEPT_FLAGS,
    ),
    _Installer(
        "uv",
        (("uv", "add"), ("uv", "tool", "install")),
        _PIP_VALUE_FLAGS | {"--group", "--optional", "--extra"},
        _PIP_KEPT_FLAGS,
    ),
    _Installer("pipx", (("pipx", "install"),), _PIP_VALUE_FLAGS),
    _Installer("poetry", (("poetry", "add"),), frozenset({"--group", "-G", "--source"})),
    _Installer("conda", (("conda", "install"), ("mamba", "install")), frozenset({"-n", "-c"})),
    _Installer(
        "apt",
        (("apt-get", "install"), ("apt", "install")),
        frozenset({"-o", "-t", "--target-release"}),
    ),
    _Installer("apk", (("apk", "add"),), frozenset({"--repository", "-X"})),
    _Installer("dnf", (("dnf", "install"), ("yum", "install"))),
    _Installer("brew", (("brew", "install"),)),
    _Installer(
        "npm",
        (("npm", "install"), ("npm", "i"), ("npm", "add")),
        frozenset({"--prefix", "--registry"}),
        bare_means_project=True,
    ),
    _Installer("pnpm", (("pnpm", "add"), ("pnpm", "install")), bare_means_project=True),
    _Installer("yarn", (("yarn", "add"),)),
    _Installer("bun", (("bun", "add"), ("bun", "install")), bare_means_project=True),
    _Installer(
        "cargo",
        (("cargo", "add"), ("cargo", "install")),
        frozenset({"--version", "--features", "-F", "--git", "--branch", "--tag", "--rev"}),
    ),
    _Installer("go", (("go", "get"), ("go", "install"))),
    _Installer("gem", (("gem", "install"),), frozenset({"-v", "--version"})),
)


@dataclass(frozen=True, slots=True)
class FactRules:
    """Which tool calls the facts are read from, and how long the lists may get.

    Attributes:
        write_tools: Tools that change the file named by their path argument.
        read_tools: Tools that read the file named by their path argument.
        shell_tools: Tools that run a command line.
        todo_tools: Tools whose ``todos`` argument is the whole task list.
        path_keys: Argument names that hold the path.
        command_keys: Argument names that hold the command line.
        max_files_changed: Most changed files listed.
        max_files_read: Most inspected files listed.
        max_packages: Most packages listed.
        max_todos: Most todo items listed.
        max_outputs: Most saved outputs listed.
    """

    write_tools: frozenset[str] = frozenset({"write", "edit"})
    read_tools: frozenset[str] = frozenset({"read"})
    shell_tools: frozenset[str] = frozenset({"bash"})
    todo_tools: frozenset[str] = frozenset({"todo"})
    path_keys: tuple[str, ...] = ("path", "file_path")
    command_keys: tuple[str, ...] = ("command", "cmd")
    max_files_changed: int = 60
    max_files_read: int = 30
    max_packages: int = 80
    max_todos: int = 30
    max_outputs: int = 12


def _latest(items: Iterable[str], most: int) -> tuple[str, ...]:
    """Drop duplicates keeping the last occurrence, then keep the ``most`` newest."""
    ordered: dict[str, None] = {}
    for item in items:
        ordered.pop(item, None)
        ordered[item] = None
    kept = tuple(ordered)
    return kept[-most:] if most > 0 else ()


def _path_of(entry: str) -> str:
    """The path of a ``path | note`` entry."""
    return entry.split(_NOTE_SEPARATOR, 1)[0]


def _latest_files(items: Iterable[str], most: int) -> tuple[str, ...]:
    """Like :func:`_latest`, but one entry per path: the newest, with its note.

    An entry without a note does not replace the note of an earlier one for the
    same path (a ``cat`` after a ``read`` keeps the outline).
    """
    ordered: dict[str, str] = {}
    for item in items:
        path = _path_of(item)
        earlier = ordered.pop(path, None)
        if earlier is not None and _NOTE_SEPARATOR not in item:
            item = earlier  # noqa: PLW2901 - the earlier entry keeps its note
        ordered[path] = item
    kept = tuple(ordered.values())
    return kept[-most:] if most > 0 else ()


def _first_seen(items: Iterable[str], most: int) -> tuple[str, ...]:
    kept = tuple(dict.fromkeys(items))
    return kept[-most:] if most > 0 else ()


def _one_line(text: str) -> str:
    return " ".join(text.split())


@dataclass(frozen=True, slots=True)
class HarnessFacts:
    """The facts of one session so far.

    Attributes:
        files_changed: Paths written or edited, most recent last.
        files_read: Files inspected and not changed, most recent last, as
            ``path`` or ``path | note`` (what the harness kept of the output:
            lines shown and an outline).
        packages: Installed packages as ``manager: package``, in install order.
        todos: The task list, one rendered item per entry (``[x] text``).
        outputs: Saved tool outputs as ``path (tool and arguments)``, most
            recent last.
    """

    files_changed: tuple[str, ...] = ()
    files_read: tuple[str, ...] = ()
    packages: tuple[str, ...] = ()
    todos: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()

    @property
    def empty(self) -> bool:
        """Whether there is nothing to report."""
        return not (
            self.files_changed or self.files_read or self.packages or self.todos or self.outputs
        )

    def merged(self, newer: "HarnessFacts", rules: FactRules | None = None) -> "HarnessFacts":
        """Return these facts brought up to date with ``newer``.

        Lists are joined (a file touched again moves to the end); a newer todo
        list replaces the old one, an absent one keeps it.
        """
        rules = rules if rules is not None else FactRules()
        changed = _latest((*self.files_changed, *newer.files_changed), rules.max_files_changed)
        written = set(changed)
        return HarnessFacts(
            files_changed=changed,
            files_read=_latest_files(
                (
                    entry
                    for entry in (*self.files_read, *newer.files_read)
                    if _path_of(entry) not in written
                ),
                rules.max_files_read,
            ),
            packages=_first_seen((*self.packages, *newer.packages), rules.max_packages),
            todos=newer.todos if newer.todos else self.todos,
            outputs=_latest((*self.outputs, *newer.outputs), rules.max_outputs),
        )

    def render(self) -> str:
        """Render the facts as text for the handoff; empty if there are none.

        Each list has a fixed title line followed by ``- `` items; packages are
        grouped by manager. :meth:`parse` reads this text back.
        """
        blocks: list[str] = []
        for title, items in (
            (_CHANGED_TITLE, self.files_changed),
            (_READ_TITLE, self.files_read),
            (_PACKAGES_TITLE, self._package_lines()),
            (_TODOS_TITLE, self.todos),
            (_OUTPUTS_TITLE, self.outputs),
        ):
            if items:
                blocks.append("\n".join([title, *(f"{_ITEM}{item}" for item in items)]))
        return "\n".join(blocks)

    def _package_lines(self) -> tuple[str, ...]:
        grouped: dict[str, list[str]] = {}
        for entry in self.packages:
            manager, _, package = entry.partition(": ")
            grouped.setdefault(manager, []).append(package)
        return tuple(f"{manager}: {', '.join(names)}" for manager, names in grouped.items())

    @classmethod
    def parse(cls, text: str) -> "HarnessFacts":
        """Read facts back from text written by :meth:`render`.

        Lines that are not a known title or an item under one are ignored, so a
        damaged block gives fewer facts, never an error.
        """
        read: list[str] = []
        lists: dict[str, list[str]] = {
            _CHANGED_TITLE: [],
            _READ_TITLE: read,
            _OLD_READ_TITLE: read,
            _PACKAGES_TITLE: [],
            _TODOS_TITLE: [],
            _OUTPUTS_TITLE: [],
        }
        current: list[str] | None = None
        for line in text.splitlines():
            if line in lists:
                current = lists[line]
            elif current is not None and line.startswith(_ITEM):
                current.append(line[len(_ITEM) :])
            elif line.strip():
                current = None
        packages: list[str] = []
        for line in lists[_PACKAGES_TITLE]:
            manager, separator, names = line.partition(": ")
            if separator:
                packages.extend(f"{manager}: {name}" for name in names.split(", ") if name)
        return cls(
            files_changed=tuple(lists[_CHANGED_TITLE]),
            files_read=tuple(lists[_READ_TITLE]),
            packages=tuple(packages),
            todos=tuple(lists[_TODOS_TITLE]),
            outputs=tuple(lists[_OUTPUTS_TITLE]),
        )


def _words(segment: str) -> list[str]:
    try:
        return shlex.split(segment, comments=False, posix=True)
    except ValueError:
        # Unbalanced quotes: still better to look at the words than to skip it.
        return segment.split()


def _packages_of(words: Sequence[str], installer: _Installer) -> list[str]:
    found: list[str] = []
    index = 0
    while index < len(words):
        word = words[index]
        index += 1
        if _REDIRECT.fullmatch(word):
            break
        if word in installer.kept_flags:
            if index < len(words):
                found.append(f"{word} {words[index]}")
                index += 1
        elif word in installer.value_flags:
            index += 1
        elif word.startswith("-"):
            continue
        else:
            found.append(word)
    return found


def _commands(command: str) -> Iterable[list[str]]:
    """The words of each command of a line, without wrappers and assignments in front."""
    for segment in _SEPARATOR.split(command):
        words = _words(segment)
        while words and (words[0] in _WRAPPERS or _ASSIGNMENT.fullmatch(words[0])):
            words = words[1:]
        if words:
            words[0] = words[0].rsplit("/", 1)[-1]
            yield words


def printed_files(command: str) -> tuple[str, ...]:
    """Return the files a shell command line prints: ``cat a.py``, ``sed -n 1,80p b.py``.

    Only ``cat``, ``head``, ``tail``, ``nl``, ``less``, ``more`` and ``sed -n``
    count; option values, redirections, devices and the spilled outputs under
    ``.agent/logs/`` are left out. Words with shell expansions are skipped.
    """
    found: list[str] = []
    for words in _commands(command):
        name, args = words[0], words[1:]
        if name not in _PRINTERS or (name == "sed" and "-n" not in args):
            continue
        script_pending = name == "sed"
        index = 0
        while index < len(args):
            word = args[index]
            index += 1
            if _REDIRECT.fullmatch(word):
                break
            if word in _PRINTER_VALUE_FLAGS and name != "sed":
                index += 1
                continue
            if name == "sed" and word in ("-e", "--expression", "-f", "--file"):
                index += 1
                script_pending = False
                continue
            if word.startswith(("-", "+")):
                continue
            if script_pending:
                script_pending = False  # sed's script: `1,80p`
                continue
            if any(char in word for char in "$`*?[{") or any(
                marker in word for marker in _NOT_INSPECTED
            ):
                continue
            found.append(word)
    return tuple(dict.fromkeys(found))


def installed_packages(command: str) -> tuple[str, ...]:
    """Return what a shell command line installs, as ``manager: package`` entries.

    Looks at every command of the line (split at ``&&``, ``;``, ``|`` and
    newlines), skips ``sudo`` and variable assignments in front, and reads the
    packages after a known install command. Flags are dropped, except the ones
    that say what is installed (``-r requirements.txt``).

    Args:
        command: The command line as given to the shell tool.

    Returns:
        The entries in the order they appear; empty if nothing is installed.
    """
    entries: list[str] = []
    for words in _commands(command):
        for installer in _INSTALLERS:
            program = next(
                (p for p in installer.program if tuple(words[: len(p)]) == p),
                None,
            )
            if program is None:
                continue
            packages = _packages_of(words[len(program) :], installer)
            if not packages and installer.bare_means_project:
                packages = [_PROJECT_DEPENDENCIES]
            entries.extend(f"{installer.manager}: {_one_line(name)}" for name in packages)
            break
    return tuple(dict.fromkeys(entries))


def _todo_lines(call: ToolCallPart, most: int) -> tuple[str, ...] | None:
    """Render the list of a todo call; ``None`` if the arguments are not a list."""
    todos = (call.parsed or {}).get("todos")
    if not isinstance(todos, list):
        return None
    lines: list[str] = []
    for item in todos:
        if not isinstance(item, dict):
            continue
        content, status = item.get("content"), item.get("status")
        if isinstance(content, str) and content.strip():
            mark = _TODO_MARKS.get(status if isinstance(status, str) else "", "[ ]")
            lines.append(f"{mark} {_one_line(content)}")
    if len(lines) > most:
        hidden = len(lines) - most
        lines = [*lines[:most], f"(and {hidden} more)"]
    return tuple(lines) if lines else ("(the list was cleared)",)


def _argument(call: ToolCallPart, keys: Sequence[str]) -> str | None:
    args = call.parsed or {}
    for key in keys:
        value = args.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def extract_facts(
    messages: Sequence[Message],
    *,
    rules: FactRules | None = None,
    ledger: ToolOutputLedger | None = None,
) -> HarnessFacts:
    """Read the facts from the tool calls of ``messages``.

    Only calls with a result count, and only successful ones for files, packages
    and todos (a failed ``pip install`` installed nothing). A shell result that
    starts with ``[exit N]``, or a masked one whose stub says so, is a failure.

    Args:
        messages: The history, oldest first.
        rules: Which tools and arguments to look at; the defaults if ``None``.
        ledger: Exit codes and spill paths recorded while the tools ran.

    Returns:
        The facts of this history alone; merge them into earlier ones with
        :meth:`HarnessFacts.merged`.
    """
    rules = rules if rules is not None else FactRules()
    outputs: list[str] = []
    successful: list[ToolCallPart] = []
    notes: dict[str, str] = {}
    for message, call in _answered_calls(messages):
        facts = output_facts(message, call, ledger=ledger, shell_tools=rules.shell_tools)
        if facts.spill_path is not None:
            outputs.append(f"{facts.spill_path} ({call_label(call)})")
        if not message.is_error and facts.exit_code in (None, 0):
            successful.append(call)
            note = facts.note or output_note(
                call, message.text, shell_tools=rules.shell_tools, read_tools=rules.read_tools
            )
            if note and call.name in rules.read_tools:
                notes[call.id] = note
    paths = {
        call.id: _argument(call, rules.path_keys)
        for call in successful
        if call.name in rules.write_tools | rules.read_tools
    }
    todo_lists = [
        rendered
        for call in successful
        if call.name in rules.todo_tools
        and (rendered := _todo_lines(call, rules.max_todos)) is not None
    ]
    return HarnessFacts().merged(
        HarnessFacts(
            files_changed=tuple(
                path
                for call in successful
                if call.name in rules.write_tools and (path := paths[call.id]) is not None
            ),
            files_read=tuple(
                entry
                for call in successful
                for entry in _inspected(call, paths.get(call.id), notes.get(call.id), rules)
            ),
            packages=tuple(
                package
                for call in successful
                if call.name in rules.shell_tools
                and (command := _argument(call, rules.command_keys)) is not None
                for package in installed_packages(command)
            ),
            todos=todo_lists[-1] if todo_lists else (),
            outputs=tuple(outputs),
        ),
        rules,
    )


def _inspected(
    call: ToolCallPart, path: str | None, note: str | None, rules: FactRules
) -> tuple[str, ...]:
    """The ``path`` or ``path | note`` entries a successful call adds to the files inspected."""
    if call.name in rules.read_tools:
        if path is None:
            return ()
        return (f"{path}{_NOTE_SEPARATOR}{note}" if note else path,)
    if call.name in rules.shell_tools:
        command = _argument(call, rules.command_keys)
        return printed_files(command) if command is not None else ()
    return ()


def _answered_calls(messages: Sequence[Message]) -> list[tuple[ToolMessage, ToolCallPart]]:
    """Pair every tool result with the call it answers, in history order."""
    pairs: list[tuple[ToolMessage, ToolCallPart]] = []
    open_calls: dict[str, ToolCallPart] = {}
    for message in messages:
        if isinstance(message, AssistantMessage):
            open_calls = {call.id: call for call in message.tool_calls}
        elif isinstance(message, ToolMessage):
            call = open_calls.get(message.tool_call_id)
            if call is not None:
                pairs.append((message, call))
    return pairs
