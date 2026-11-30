"""A conservative reader for shell command lines.

The policy engine has to decide about ``bash`` calls from their text alone. This
module turns a command line into the *simple commands* it would run, so rules can
match on real words (``git`` ``push``) instead of substrings.

What it understands:

* quoting: ``'...'``, ``"..."``, ``$'...'``, backslash escapes, line continuations;
* separators and grouping: ``;`` ``&`` ``&&`` ``||`` ``|`` ``|&``, newlines, ``( )``,
  ``{ }``, and the keywords ``if``/``then``/``while``/``do``/``!``/``time`` ... in
  front of a command;
* redirections (``>``, ``>>``, ``>|``, ``&>``, ``<``, ``<<<``, here-documents);
* variable assignments in front of a command (``FOO=1 git push``);
* command and process substitution (``$(...)``, backticks, ``<(...)``), also inside
  double quotes and ``${...}``: the inner command lines are read too;
* code handed to another shell: ``bash -c '...'``, ``sh -lc``, ``eval``, ``su -c``,
  a here-document or here-string fed to a shell;
* wrappers that run another command: ``sudo``, ``env``, ``timeout``, ``xargs``,
  ``nohup``, ``find -exec``, ``python -m``, ``uv run``, ``npx`` and the like.

What it reports as a *problem* instead of guessing. A line with problems is not
understood, and the policy asks about it:

* syntax it cannot split (unbalanced quotes, nesting too deep);
* constructs that hide what runs: a function definition, ``coproc``, ``trap`` with
  code, ``eval``, ``env -S``, ``script -c``, a here-document whose body contains a
  command substitution, text piped into a shell or an interpreter (also behind
  ``sudo`` and the like);
* code that is only known at run time: ``bash -c "$X"``, ``bash <(...)``,
  ``source "$F"``.

What it cannot do (so nothing here is a security boundary; the sandbox is):

* Values are not known. ``$CMD push`` or ``"$(which git)" push`` give a word this
  module cannot name. Such words are marked ``dynamic``; the classifier asks when
  one stands where it matters.
* Code in other languages is opaque: ``python -c``, ``node -e``, ``perl -e``,
  ``awk``, a script file, ``make``.
* Aliases are not followed, and ``cd`` is not tracked.
* Globs and brace expansion are not expanded here (the classifier treats them as
  unknown values where they matter).

Where a wrapper's own options cannot be told from the wrapped command, every
plausible start of the wrapped command is reported as a *derived* invocation, so
``sudo -u root git push`` yields ``root git push`` and ``git push``. Derived
invocations may only make a decision stricter.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

__all__ = [
    "INTERPRETERS",
    "STDIN_ARGUMENTS",
    "Invocation",
    "Redirect",
    "ShellAnalysis",
    "analyse",
    "command_name",
    "is_interpreter",
    "split_words",
]

MAX_DEPTH: Final[int] = 6
"""Deepest nesting of ``$(...)`` / ``bash -c`` that is still read."""
MAX_INVOCATIONS: Final[int] = 500
"""Most invocations reported for one command line; more counts as unreadable."""
TOO_MANY_COMMANDS: Final[str] = "too many commands in one line"
MAX_SOURCE_CHARS: Final[int] = 16_384
"""Longest command line that is analysed at all; a longer one counts as unreadable.

Together with :data:`MAX_DEPTH` and :data:`MAX_INVOCATIONS` this bounds the work of
one analysis by the size of its input, not by a clock, so the same line always gets
the same answer."""

_OPERATORS: Final[tuple[str, ...]] = (";;&", ";;", ";&", "&&", "||", "|&", ";", "&", "|", "(", ")")
_REDIRECTS: Final[tuple[str, ...]] = (
    "&>>",
    "&>",
    "<<<",
    "<<-",
    "<<",
    "<>",
    "<&",
    ">>",
    ">&",
    ">|",
    ">",
    "<",
)
_WRITE_REDIRECTS: Final[frozenset[str]] = frozenset({">", ">>", ">|", "&>", "&>>", "<>", ">&"})
_WORD_END: Final[frozenset[str]] = frozenset(" \t\n;&|()<>")
_DQ_ESCAPABLE: Final[frozenset[str]] = frozenset('$`"\\\n')
_ASSIGNMENT: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\[[^\]]*\])?\+?=")
_SKIP_KEYWORDS: Final[frozenset[str]] = frozenset(
    {"if", "then", "else", "elif", "fi", "do", "done", "while", "until", "!", "time", "{", "}"}
)
_DATA_KEYWORDS: Final[frozenset[str]] = frozenset({"for", "select", "case", "esac"})
_ANSI_ESCAPES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "n": "\n",
        "t": "\t",
        "r": "\r",
        "a": "\a",
        "b": "\b",
        "e": "\x1b",
        "E": "\x1b",
        "f": "\f",
        "v": "\v",
        "\\": "\\",
        "'": "'",
        '"': '"',
        "?": "?",
    }
)
_OCTAL_DIGITS: Final[int] = 3
_GLOB_START: Final[frozenset[str]] = frozenset("*?[")

SHELLS: Final[frozenset[str]] = frozenset({"bash", "sh", "zsh", "dash", "ksh", "ash", "fish"})
"""Programs whose ``-c`` argument, here-document or here-string is shell code."""
_SHELL_VALUE_OPTIONS: Final[frozenset[str]] = frozenset({"-o", "+o", "-O", "+O", "--rcfile"})
_SHELL_VALUE_LONG: Final[frozenset[str]] = frozenset({"--init-file"})
WRAPPERS: Final[frozenset[str]] = frozenset(
    {
        "sudo",
        "doas",
        "env",
        "command",
        "builtin",
        "exec",
        "nohup",
        "time",
        "nice",
        "ionice",
        "timeout",
        "stdbuf",
        "setsid",
        "xargs",
        "parallel",
        "unbuffer",
        "chronic",
        "flock",
        "strace",
        "ltrace",
        "watch",
        "busybox",
        "npx",
        "bunx",
        "uvx",
        "pipx",
        "uv",
        "poetry",
        "pdm",
        "hatch",
        "rye",
        "pnpm",
        "yarn",
        "bun",
        "conda",
        "mamba",
        "micromamba",
        "direnv",
        "dotenv",
        "caffeinate",
        "script",
        "taskset",
        "chrt",
        "unshare",
        "nsenter",
        "chroot",
        "runuser",
        "fakeroot",
        "faketime",
        "proxychains",
        "proxychains4",
        "torsocks",
        "ssh-agent",
        "dbus-run-session",
        "xvfb-run",
        "systemd-run",
        "bundle",
        "pixi",
        "mise",
        "asdf",
        "nix",
        "nix-shell",
        "numactl",
        "cpulimit",
        "firejail",
        "bwrap",
    }
)
"""Programs that run the command given in their arguments."""
_FIND_EXEC: Final[frozenset[str]] = frozenset({"-exec", "-execdir", "-ok", "-okdir"})
INTERPRETERS: Final[frozenset[str]] = frozenset(
    {"node", "nodejs", "deno", "perl", "ruby", "php", "lua", "Rscript", "osascript"}
)
"""Programs (besides the shells and ``python``) that run code from standard input."""
_STDIN_ARGS: Final[frozenset[str]] = frozenset({"xargs", "parallel"})
STDIN_ARGUMENTS: Final[str] = "<arguments from standard input>"
"""Stands for the arguments ``xargs`` appends to a command; always marked dynamic."""
_PYTHON: Final[re.Pattern[str]] = re.compile(r"^(python|pypy)[0-9.]*$")


class _Unreadable(Exception):  # noqa: N818 - internal control flow
    """The text is not something this reader can split (unbalanced quote ...)."""


@dataclass(frozen=True, slots=True)
class Redirect:
    """One redirection of a command.

    Attributes:
        op: The operator without a file-descriptor number (``>``, ``>>``, ``<<`` ...).
        target: The word after the operator, quotes removed.
        dynamic: Whether ``target`` contains an expansion whose value is unknown.
        body: The text of a here-document (``<<``), else ``None``.
    """

    op: str
    target: str
    dynamic: bool = False
    body: str | None = None

    @property
    def writes(self) -> bool:
        """Whether the redirection creates or changes the file named by ``target``."""
        if self.op not in _WRITE_REDIRECTS:
            return False
        # ``2>&1`` and ``>&-`` duplicate or close a descriptor; they name no file.
        return not (self.op == ">&" and (self.target.isdigit() or self.target == "-"))


@dataclass(frozen=True, slots=True)
class Invocation:
    """One command the line would run, as far as the text shows.

    Attributes:
        argv: The command and its arguments, quotes removed. Expansions are left
            as written (``$HOME``). Empty for a bare redirection or assignment.
        dynamic: For each word of ``argv``, whether its value is not fully known.
        globbing: For each word of ``argv``, whether a glob character stands
            unquoted in it, so that the shell would expand it; empty when not
            known (then every glob character counts).
        assignments: ``NAME=value`` words in front of the command.
        redirects: The command's redirections.
        piped: Whether the command reads the output of the command before it.
        derived: ``False`` for a command written in the line itself (also inside
            ``$(...)``). ``True`` for one found by looking inside another: the
            code of ``bash -c``, the command after ``sudo``, a guess at where a
            wrapper's options end.
    """

    argv: tuple[str, ...]
    dynamic: tuple[bool, ...] = ()
    globbing: tuple[bool, ...] = ()
    assignments: tuple[str, ...] = ()
    redirects: tuple[Redirect, ...] = ()
    piped: bool = False
    derived: bool = False

    @property
    def name(self) -> str:
        """The command's name without its directory (``/usr/bin/git`` -> ``git``)."""
        return command_name(self.argv[0]) if self.argv else ""

    @property
    def args(self) -> tuple[str, ...]:
        """The arguments after the command word."""
        return self.argv[1:]


@dataclass(frozen=True, slots=True)
class ShellAnalysis:
    """What a command line would run.

    Attributes:
        invocations: Every command found, written ones first-to-last with the
            derived ones of each right after it.
        problems: Why the line could not be read completely (empty if it could).
            A line with problems must not be treated as understood.
    """

    invocations: tuple[Invocation, ...]
    problems: tuple[str, ...] = ()

    @property
    def readable(self) -> bool:
        """Whether the whole line was read."""
        return not self.problems

    @property
    def written(self) -> tuple[Invocation, ...]:
        """The commands written in the line itself (not derived)."""
        return tuple(inv for inv in self.invocations if not inv.derived)


def command_name(word: str) -> str:
    """Return the program name of a command word: its last path component."""
    return word.rsplit("/", 1)[-1]


def split_words(text: str) -> tuple[str, ...] | None:
    """Split ``text`` into shell words (quotes removed), or ``None`` if it is not one command.

    Used to read the patterns of rules: ``git push origin`` -> three words. Text with
    an operator, a redirection or an unbalanced quote gives ``None``.
    """
    try:
        tokens = _lex(text)
    except _Unreadable:
        return None
    if any(token.kind != "word" for token in tokens):
        return None
    return tuple(token.text for token in tokens)


def analyse(source: str) -> ShellAnalysis:
    """Read a command line; see the module docstring for what is and is not understood."""
    found: list[Invocation] = []
    problems: list[str] = []
    if len(source) > MAX_SOURCE_CHARS:
        return ShellAnalysis((), (f"the command is longer than {MAX_SOURCE_CHARS} characters",))
    try:
        _read(source, 0, False, found, problems)
    except RecursionError:
        problems.append("expansions nested too deeply")
    if len(found) > MAX_INVOCATIONS:
        problems.append(TOO_MANY_COMMANDS)
        del found[MAX_INVOCATIONS:]
    return ShellAnalysis(tuple(found), tuple(dict.fromkeys(problems)))


# --- lexer --------------------------------------------------------------------------


class _Token:
    """A word, an operator or a redirection operator."""

    __slots__ = ("assignment", "body", "dynamic", "globbing", "kind", "quoted", "subs", "text")

    def __init__(self, kind: str, text: str) -> None:
        self.kind = kind
        self.text = text
        self.dynamic = False
        self.quoted = False
        # Whether a glob character (`*`, `?`, `[`) stands unquoted in the word: only
        # then does the shell expand it (`'s/ = .*//'` is a literal sed script).
        self.globbing = False
        # Whether the word starts with an unquoted `NAME=`: only then is it an
        # assignment (`A='x y'` is one, `'A=1'` is a command word).
        self.assignment = False
        self.subs: list[str] = []
        self.body: str | None = None


def _lex(source: str) -> list[_Token]:
    tokens: list[_Token] = []
    pending: list[tuple[_Token, bool]] = []
    i, n = 0, len(source)
    while i < n:
        char = source[i]
        if char in " \t":
            i += 1
            continue
        if char == "\\" and source.startswith("\\\n", i):
            i += 2
            continue
        if char == "\n":
            tokens.append(_Token("op", "\n"))
            i += 1
            if pending:
                i = _read_heredocs(source, i, tokens, pending)
            continue
        if char == "#":
            end = source.find("\n", i)
            i = n if end < 0 else end
            continue
        if char in "<>" and source.startswith("(", i + 1):
            close = _matching_paren(source, i + 1)
            token = _Token("word", source[i : close + 1])
            token.dynamic = True
            token.subs.append(source[i + 2 : close])
            tokens.append(token)
            i = close + 1
            continue
        redirect, after = _redirect_at(source, i)
        if redirect is not None:
            tokens.append(_Token("redir", redirect))
            i = after
            continue
        operator = next((op for op in _OPERATORS if source.startswith(op, i)), None)
        if operator is not None:
            tokens.append(_Token("op", operator))
            i += len(operator)
            continue
        token, i = _word(source, i)
        if len(tokens) >= 1 and tokens[-1].kind == "redir" and tokens[-1].text in ("<<", "<<-"):
            pending.append((tokens[-1], tokens[-1].text == "<<-"))
            tokens[-1].body = ""
            tokens[-1].quoted = token.quoted  # a quoted delimiter: the body is literal
            tokens[-1].subs.append(token.text)  # the delimiter, kept for _read_heredocs
        tokens.append(token)
    if pending:
        raise _Unreadable("here-document without a body")
    return tokens


def _redirect_at(source: str, i: int) -> tuple[str | None, int]:
    """Return the redirection operator starting at ``i`` (after an fd number), if any."""
    j = i
    while j < len(source) and source[j].isdigit():
        j += 1
    if j > i and not (j < len(source) and source[j] in "<>"):
        return None, i
    for op in _REDIRECTS:
        if source.startswith(op, j):
            if op.startswith("&") and j > i:
                return None, i
            return op, j + len(op)
    return None, i


def _read_heredocs(
    source: str, i: int, tokens: list[_Token], pending: list[tuple[_Token, bool]]
) -> int:
    for token, strip_tabs in pending:
        delimiter = token.subs.pop()
        lines: list[str] = []
        while True:
            if i >= len(source):
                raise _Unreadable("unterminated here-document")
            end = source.find("\n", i)
            line = source[i:] if end < 0 else source[i:end]
            i = len(source) if end < 0 else end + 1
            if (line.lstrip("\t") if strip_tabs else line) == delimiter:
                break
            lines.append(line)
        token.body = "\n".join(lines)
    pending.clear()
    del tokens  # bodies are stored on the redirection tokens themselves
    return i


def _word(source: str, i: int) -> tuple[_Token, int]:  # noqa: PLR0912 - one branch per quoting form
    token = _Token("word", "")
    parts: list[str] = []
    n = len(source)
    plain = re.match(r"[A-Za-z0-9_+\[\]]*=", source[i:])
    token.assignment = plain is not None and _ASSIGNMENT.match(plain.group()) is not None
    while i < n:
        char = source[i]
        if char in _WORD_END:
            break
        if char == "'":
            end = source.find("'", i + 1)
            if end < 0:
                raise _Unreadable("unbalanced single quote")
            parts.append(source[i + 1 : end])
            token.quoted = True
            i = end + 1
        elif char == '"':
            i = _double_quoted(source, i + 1, parts, token)
            token.quoted = True
        elif char == "\\":
            if i + 1 >= n:
                raise _Unreadable("trailing backslash")
            if source[i + 1] != "\n":
                parts.append(source[i + 1])
                token.quoted = True
            i += 2
        elif char == "$":
            if source.startswith("$'", i):
                i = _ansi_quoted(source, i + 2, parts)
                token.quoted = True
            elif source.startswith('$"', i):
                i = _double_quoted(source, i + 2, parts, token)
                token.quoted = True
            else:
                i = _expansion(source, i, parts, token)
        elif char == "`":
            i = _backticks(source, i, parts, token)
        else:
            if char in _GLOB_START:
                token.globbing = True
            parts.append(char)
            i += 1
    token.text = "".join(parts)
    return token, i


def _double_quoted(source: str, i: int, parts: list[str], token: _Token) -> int:
    n = len(source)
    while i < n:
        char = source[i]
        if char == '"':
            return i + 1
        if char == "\\" and i + 1 < n and source[i + 1] in _DQ_ESCAPABLE:
            if source[i + 1] != "\n":
                parts.append(source[i + 1])
            i += 2
        elif char == "$":
            i = _expansion(source, i, parts, token)
        elif char == "`":
            i = _backticks(source, i, parts, token)
        else:
            parts.append(char)
            i += 1
    raise _Unreadable("unbalanced double quote")


def _ansi_quoted(source: str, i: int, parts: list[str]) -> int:
    n = len(source)
    while i < n:
        char = source[i]
        if char == "'":
            return i + 1
        if char != "\\":
            parts.append(char)
            i += 1
            continue
        if i + 1 >= n:
            break
        escape = source[i + 1]
        i += 2
        if escape in _ANSI_ESCAPES:
            parts.append(_ANSI_ESCAPES[escape])
        elif escape in "xuU":
            width = {"x": 2, "u": 4, "U": 8}[escape]
            digits = re.match(rf"[0-9A-Fa-f]{{1,{width}}}", source[i:])
            if digits is None:
                parts.append("\\" + escape)
            else:
                parts.append(_safe_chr(int(digits.group(), 16)))
                i += len(digits.group())
        elif escape in "01234567":
            octal = re.match(rf"[0-7]{{1,{_OCTAL_DIGITS}}}", source[i - 1 :])
            text = octal.group() if octal is not None else escape
            parts.append(_safe_chr(int(text, 8)))
            i += len(text) - 1
        elif escape == "c" and i < n:
            parts.append(_safe_chr(ord(source[i].upper()) ^ 0x40))
            i += 1
        else:
            parts.append("\\" + escape)
    raise _Unreadable("unbalanced $'...' quote")


def _safe_chr(code: int) -> str:
    try:
        return chr(code)
    except (ValueError, OverflowError):
        return "�"


def _expansion(source: str, i: int, parts: list[str], token: _Token) -> int:
    """Read the ``$...`` at ``i``; its text is kept as written and marked dynamic."""
    n = len(source)
    if source.startswith("$(", i):
        close = _matching_paren(source, i + 1)
        token.subs.append(source[i + 2 : close])
        end = close + 1
    elif source.startswith("${", i):
        end = _matching_brace(source, i + 1) + 1
        _collect_nested(source[i + 2 : end - 1], token)
    else:
        match = re.match(r"\$([A-Za-z_][A-Za-z0-9_]*|[0-9@*#?$!-])", source[i:])
        if match is None:
            # A lone dollar sign is an ordinary character.
            parts.append("$")
            return i + 1
        end = i + len(match.group())
    del n
    token.dynamic = True
    parts.append(source[i:end])
    return end


def _collect_nested(text: str, token: _Token) -> None:
    """Find the command substitutions inside the body of a ``${...}``."""
    scratch: list[str] = []
    probe = _Token("word", "")
    try:
        _double_quoted(text.replace('"', " ") + '"', 0, scratch, probe)
    except _Unreadable:
        return
    token.subs.extend(probe.subs)


def _backticks(source: str, i: int, parts: list[str], token: _Token) -> int:
    j = i + 1
    inner: list[str] = []
    while j < len(source):
        char = source[j]
        if char == "\\" and j + 1 < len(source) and source[j + 1] in "`\\$":
            inner.append(source[j + 1])
            j += 2
        elif char == "`":
            token.subs.append("".join(inner))
            token.dynamic = True
            parts.append(source[i : j + 1])
            return j + 1
        else:
            inner.append(char)
            j += 1
    raise _Unreadable("unbalanced backtick")


def _matching_paren(source: str, i: int) -> int:
    """Return the index of the ``)`` that closes the ``(`` at ``i``."""
    return _matching(source, i, "(", ")")


def _matching_brace(source: str, i: int) -> int:
    """Return the index of the ``}`` that closes the ``{`` at ``i``."""
    return _matching(source, i, "{", "}")


def _matching(source: str, i: int, opener: str, closer: str) -> int:
    depth = 0
    n = len(source)
    j = i
    while j < n:
        char = source[j]
        if char == "\\":
            j += 2
            continue
        if char == "'":
            end = source.find("'", j + 1)
            if end < 0:
                break
            j = end + 1
            continue
        if char == '"':
            j = _skip_double_quoted(source, j + 1)
            continue
        if char == "`":
            end = source.find("`", j + 1)
            if end < 0:
                break
            j = end + 1
            continue
        if char == opener:
            depth += 1
        elif char == closer:
            depth -= 1
            if depth == 0:
                return j
        j += 1
    raise _Unreadable(f"unbalanced {opener}")


def _skip_double_quoted(source: str, i: int) -> int:
    n = len(source)
    while i < n:
        char = source[i]
        if char == "\\":
            i += 2
        elif char == '"':
            return i + 1
        elif source.startswith("$(", i):
            i = _matching_paren(source, i + 1) + 1
        else:
            i += 1
    raise _Unreadable("unbalanced double quote")


# --- parser -------------------------------------------------------------------------


class _Pending:
    """The command being collected between two separators."""

    __slots__ = (
        "after_time",
        "assignments",
        "dynamic",
        "globbing",
        "redirects",
        "skip_name",
        "swallow",
        "words",
    )

    def __init__(self) -> None:
        self.assignments: list[str] = []
        self.words: list[str] = []
        self.dynamic: list[bool] = []
        self.globbing: list[bool] = []
        self.redirects: list[Redirect] = []
        self.swallow = False
        self.skip_name = False
        self.after_time = False

    @property
    def empty(self) -> bool:
        return not (self.assignments or self.words or self.redirects)


def _read(  # noqa: PLR0912, PLR0915 - one branch per token kind and word role
    source: str, depth: int, derived: bool, out: list[Invocation], problems: list[str]
) -> None:
    """Append the invocations of ``source`` (and of everything nested in it) to ``out``."""
    if depth > MAX_DEPTH:
        problems.append("commands nested too deeply")
        return
    if len(out) > MAX_INVOCATIONS:
        return
    try:
        tokens = _lex(source)
    except _Unreadable as exc:
        problems.append(str(exc))
        return
    current = _Pending()
    piped = False
    feeder: Invocation | None = None
    index = 0
    while index < len(tokens):
        token = tokens[index]
        index += 1
        if token.kind == "op":
            if (
                token.text == "("
                and len(current.words) == 1
                and not current.assignments
                and not current.redirects
                and index < len(tokens)
                and tokens[index].kind == "op"
                and tokens[index].text == ")"
            ):
                # `name() { ... }`: the name is not a command, and what the function
                # does when it is called later cannot be followed.
                problems.append(f"defines the function {current.words[0]}")
                current = _Pending()
                index += 1
                continue
            flushed = _flush(current, piped, feeder, depth, derived, out, problems)
            piped = token.text in ("|", "|&")
            feeder = flushed if piped else None
            current = _Pending()
            continue
        if token.kind == "redir":
            if index >= len(tokens) or tokens[index].kind != "word":
                problems.append("redirection without a target")
                continue
            target = tokens[index]
            index += 1
            current.redirects.append(
                Redirect(token.text, target.text, dynamic=target.dynamic, body=token.body)
            )
            for sub in target.subs:
                _read(sub, depth + 1, derived, out, problems)
            if token.body is not None and not token.quoted:
                # An unquoted delimiter: the shell expands `$(...)` in the body.
                for sub in _substitutions_in(token.body):
                    problems.append("a here-document runs commands in its body")
                    _read(sub, depth + 1, derived, out, problems)
            continue
        for sub in token.subs:
            _read(sub, depth + 1, derived, out, problems)
        if current.swallow:
            continue
        if current.skip_name:
            current.skip_name = False
            continue
        if not current.words:
            if not token.quoted and not token.dynamic:
                if token.text == "function":
                    problems.append("defines a function")
                    current.skip_name = True
                    continue
                if token.text == "coproc":
                    problems.append("starts a coprocess")
                    continue
                if token.text in _SKIP_KEYWORDS:
                    current.after_time = token.text == "time"
                    continue
                if current.after_time and token.text in ("-p", "--"):
                    # `time -p cmd`, `time -- cmd`: options of the keyword.
                    continue
                if token.text in _DATA_KEYWORDS:
                    current.swallow = True
                    continue
            if token.assignment:
                current.assignments.append(token.text)
                continue
        current.words.append(token.text)
        current.dynamic.append(token.dynamic)
        current.globbing.append(token.globbing)
    _flush(current, piped, feeder, depth, derived, out, problems)


def _substitutions_in(text: str) -> list[str]:
    """Return the command substitutions the shell would run inside expanded ``text``."""
    scratch: list[str] = []
    probe = _Token("word", "")
    try:
        _double_quoted(text.replace('"', " ") + '"', 0, scratch, probe)
    except _Unreadable:
        # Cannot tell: report one unreadable substitution, so the line asks.
        return ["'"] if ("$(" in text or "`" in text) else []
    return probe.subs


def _flush(  # noqa: PLR0913, PLR0917 - the parser's whole state
    current: _Pending,
    piped: bool,
    feeder: Invocation | None,
    depth: int,
    derived: bool,
    out: list[Invocation],
    problems: list[str],
) -> Invocation | None:
    if current.empty:
        return None
    invocation = Invocation(
        argv=tuple(current.words),
        dynamic=tuple(current.dynamic),
        globbing=tuple(current.globbing),
        assignments=tuple(current.assignments),
        redirects=tuple(current.redirects),
        piped=piped,
        derived=derived,
    )
    out.append(invocation)
    _expand(invocation, depth, out, problems)
    if piped and feeder is not None and invocation.name in SHELLS:
        # `echo 'git push' | sh` and `cat <<EOF | bash`: the text fed in is code.
        # (The line asks anyway; this names what the code would do.)
        if feeder.name in ("echo", "printf"):
            _read(" ".join(feeder.args), depth + 1, True, out, problems)
        for redirect in feeder.redirects:
            if redirect.body is not None:
                _read(redirect.body, depth + 1, True, out, problems)
            elif redirect.op == "<<<":
                _read(redirect.target, depth + 1, True, out, problems)
    return invocation


# --- looking inside shells and wrappers ------------------------------------------------


def is_interpreter(name: str) -> bool:
    """Whether ``name`` is a program that runs code given on standard input."""
    return name in SHELLS or name in INTERPRETERS or _PYTHON.match(name) is not None


def _expand(  # noqa: PLR0912, PLR0915 - one branch per kind of wrapper
    inv: Invocation, depth: int, out: list[Invocation], problems: list[str]
) -> None:
    """Append what ``inv`` would run in turn: code for a shell, a wrapped command.

    Constructs whose effect cannot be read from the text (code computed at run
    time, code piped into an interpreter, ``eval``, ``trap``) are added to
    ``problems``: a line with problems is never treated as understood.
    """
    if not inv.argv or len(out) > MAX_INVOCATIONS:
        return
    if depth > MAX_DEPTH:
        problems.append("commands nested too deeply")
        return
    name = inv.name
    args = inv.args
    dynamic = inv.dynamic[1:]

    def code(position: int, what: str) -> None:
        """Read ``args[position]`` as shell code handed to ``what``."""
        if position >= len(args):
            return
        if position < len(dynamic) and dynamic[position]:
            problems.append(f"the code for {what} is only known at run time")
        _read(args[position], depth + 1, True, out, problems)

    if inv.piped and is_interpreter(name) and _reads_program_from_stdin(inv):
        problems.append(f"pipes text into {name}, which runs it as code")
    if name in SHELLS:
        _expand_shell(inv, depth, out, problems)
    elif name == "eval":
        problems.append("eval runs text as code")
        _read(" ".join(args), depth + 1, True, out, problems)
    elif name in ("source", "."):
        if args and dynamic and dynamic[0]:
            problems.append("sources a file that is only known at run time")
    elif name == "trap":
        words = [position for position, arg in enumerate(args) if not arg.startswith("-")]
        if len(words) > 1 and args[words[0]] not in ("", "-"):
            problems.append("trap runs code later")
            code(words[0], "trap")
    elif name == "su":
        for position, arg in enumerate(args[:-1]):
            if arg in ("-c", "--command"):
                code(position + 1, "su")
    elif name == "find":
        for position, arg in enumerate(args):
            if arg in _FIND_EXEC:
                end = position + 1
                while end < len(args) and args[end] not in (";", "+"):
                    end += 1
                _derive(inv, position + 2, end + 1, depth, out, problems)
    elif _PYTHON.match(name):
        if "-m" in args:
            _derive(inv, args.index("-m") + 2, len(inv.argv), depth, out, problems)
    elif name in WRAPPERS:
        for position, arg in enumerate(args):
            if name == "env" and arg in ("-S", "--split-string"):
                problems.append("env -S runs a string as a command")
                code(position + 1, "env -S")
            elif name == "env" and arg.startswith(("--split-string=", "-S")):
                problems.append("env -S runs a string as a command")
                _read(
                    arg.split("=", 1)[1] if "=" in arg else arg[2:], depth + 1, True, out, problems
                )
            elif name == "script" and arg in ("-c", "--command"):
                problems.append("script -c runs a string as a command")
                code(position + 1, "script -c")
        for start in range(1, len(inv.argv)):
            if len(out) > MAX_INVOCATIONS:
                break
            word = inv.argv[start]
            if word.startswith("-") or _ASSIGNMENT.match(word):
                continue
            _derive(inv, start, len(inv.argv), depth, out, problems, from_stdin=name in _STDIN_ARGS)


def _reads_program_from_stdin(inv: Invocation) -> bool:
    """Whether an interpreter is called so that its program comes from standard input."""
    if inv.name in SHELLS:
        kind, _ = _shell_code(inv)
        return kind is None
    return all(arg.startswith("-") for arg in inv.args)


def _derive(  # noqa: PLR0913, PLR0917 - a slice of an invocation plus the parser's state
    inv: Invocation,
    start: int,
    end: int,
    depth: int,
    out: list[Invocation],
    problems: list[str],
    *,
    from_stdin: bool = False,
) -> None:
    argv = inv.argv[start:end]
    if not argv or len(out) > MAX_INVOCATIONS:
        return
    flags = inv.dynamic[start:end]
    globbing = inv.globbing[start:end] if len(inv.globbing) == len(inv.argv) else ()
    if from_stdin:
        # `xargs cmd`: further arguments come from standard input.
        argv = (*argv, STDIN_ARGUMENTS)
        flags = (*flags, True)
    inner = Invocation(
        argv=argv,
        dynamic=flags,
        globbing=globbing if len(globbing) == len(argv) else (),
        redirects=inv.redirects,
        piped=inv.piped,
        derived=True,
    )
    out.append(inner)
    _expand(inner, depth + 1, out, problems)


def _shell_code(inv: Invocation) -> tuple[str | None, int]:
    """Say where a shell's program comes from: ``("code"|"file", index into args)``.

    ``(None, 0)`` when neither ``-c`` nor a script file is given: the shell then
    reads its program from standard input.
    """
    args = inv.args
    position = 0
    while position < len(args):
        arg = args[position]
        if arg == "--":
            position += 1
            break
        if arg in _SHELL_VALUE_OPTIONS or arg in _SHELL_VALUE_LONG:
            position += 2
            continue
        if arg.startswith("--"):
            position += 1
            continue
        if arg.startswith(("-", "+")) and len(arg) > 1:
            if arg.startswith("-") and "c" in arg[1:]:
                return "code", position + 1
            position += 1
            continue
        return "file", position
    if position < len(args):
        return "file", position
    return None, 0


def _expand_shell(inv: Invocation, depth: int, out: list[Invocation], problems: list[str]) -> None:
    args = inv.args
    dynamic = inv.dynamic[1:]
    kind, position = _shell_code(inv)
    if kind == "code":
        if position < len(args):
            if dynamic[position]:
                problems.append(f"the code for {inv.name} -c is only known at run time")
            _read(args[position], depth + 1, True, out, problems)
        return
    if kind == "file":
        if dynamic[position]:
            problems.append(f"{inv.name} runs a script that is only known at run time")
        # A literal script file: its content is not visible here.
        return
    for redirect in inv.redirects:
        if redirect.op in ("<<", "<<-") and redirect.body is not None:
            _read(redirect.body, depth + 1, True, out, problems)
        elif redirect.op == "<<<":
            if redirect.dynamic:
                problems.append(f"the code for {inv.name} is only known at run time")
            _read(redirect.target, depth + 1, True, out, problems)
