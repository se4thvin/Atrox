"""Inline code handed to an interpreter: where it is, and its usual outward forms.

Agents check and transform files with short programs written straight into the
command line, most often ``python3 - <<'EOF' ... EOF``, ``python -c '...'`` or
``node -e '...'``. Such a program runs inside the container like any other
command. The shell classifier (:mod:`atrox.safety.commands`) is a tripwire for
the usual forms of outward-facing and host-executed actions (``docs/PERMISSIONS.md``),
and in inline code those forms are few and easy to see:

* a **command line handed to a process API**: ``subprocess.run(['git', 'push'])``,
  ``os.system("curl -X POST ...")``, ``child_process.execSync('npm publish')``,
  ``system("git push")`` (Perl, Ruby, PHP, R), backticks and ``qx``/``%x`` (Perl,
  Ruby, PHP), ``os.execute`` (Lua), ``do shell script`` (AppleScript). A command
  given as literals (a string, several strings, or a list of strings) is returned
  as a command line and classified like one; a command built at run time (a
  variable, an f-string, a concatenation) cannot be read and is reported as such,
  so the line asks;
* an **HTTP request with a mutating method** through a client library
  (``requests.post``, ``httpx.put``, ``fetch(..., {method: 'POST'})``,
  ``urlopen(..., data=...)``), with the URLs the code names, so that requests to
  loopback or trusted hosts stay allowed;
* **mail** (``smtplib``, ``nodemailer``, ``Net::SMTP``) and **remote shells or file
  transfer** (``paramiko``, ``ftplib``, ``telnetlib``, ``Net::SSH``);
* a **git push through a library** (GitPython, pygit2, dulwich, simple-git, nodegit).

What a program says is read as program text, not as shell words: a regular
expression such as ``(.*)`` or a ``glob('*')`` pattern is no shell glob, so path
mentions in inline code are matched literally
(:func:`atrox.safety.paths.host_executed_in_text` with ``globs=False``), and
``.*`` no longer reads as "could be ``.atrox``".

Like the rest of the classifier this is a tripwire, not a boundary: code that
assembles its strings (``'gi' + 't'``), imports a module under another name, or
uses a library this module has no pattern for gets past it. The sandbox is the
boundary. Everything here is a pure function of the text.
"""

import re
import shlex
from dataclasses import dataclass, field
from typing import Final

from atrox.safety.shell import SHELLS, Invocation, is_interpreter

__all__ = ["InlineCode", "OutwardUse", "inline_code", "outward_uses"]

_PYTHON: Final[re.Pattern[str]] = re.compile(r"^(?:python|pypy)[0-9.]*$")
_LANGUAGES: Final[dict[str, str]] = {
    "node": "js",
    "nodejs": "js",
    "deno": "js",
    "perl": "perl",
    "ruby": "ruby",
    "php": "php",
    "lua": "lua",
    "Rscript": "r",
    "osascript": "applescript",
}
# Options after which the next argument is the program text, per language. A
# cluster that ends in the letter counts too for Perl and Ruby (`-ne`, `-lne`).
_CODE_OPTIONS: Final[dict[str, frozenset[str]]] = {
    "python": frozenset({"-c"}),
    "js": frozenset({"-e", "--eval", "-p", "--print"}),
    "perl": frozenset({"-e", "-E"}),
    "ruby": frozenset({"-e"}),
    "php": frozenset({"-r"}),
    "lua": frozenset({"-e"}),
    "r": frozenset({"-e"}),
    "applescript": frozenset({"-e"}),
}
_CLUSTER_CODE_LETTERS: Final[dict[str, str]] = {"perl": "eE", "ruby": "e"}
# Options of an interpreter that take a value (so the value is not a script name).
_VALUE_OPTIONS: Final[dict[str, frozenset[str]]] = {
    "python": frozenset({"-W", "-X", "-Q", "--check-hash-based-pycs"}),
    "js": frozenset({"-r", "--require", "--import", "--loader", "--conditions", "-C"}),
    "perl": frozenset({"-I", "-M", "-m"}),
    "ruby": frozenset({"-I", "-r", "-C", "-E"}),
    "php": frozenset({"-c", "-d", "-z"}),
    "lua": frozenset({"-l"}),
    "r": frozenset(),
    "applescript": frozenset({"-l"}),
}
_PYTHON_ATTACHED_CODE: Final[int] = 2  # `-cprint(1)`: the code after the two characters

_STRING: Final[str] = (
    r"(?:\"\"\"(?:\\.|[^\\])*?\"\"\"|'''(?:\\.|[^\\])*?'''"
    r"|\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*'|`(?:\\.|[^`\\])*`)"
)
_STRING_AT: Final[re.Pattern[str]] = re.compile(r"\s*(?:[rbuRBU]{0,2})(" + _STRING + r")")
_LIST_AT: Final[re.Pattern[str]] = re.compile(r"\s*[\[(]")
_COMMA: Final[re.Pattern[str]] = re.compile(r"\s*,")
_NO_ARGUMENT: Final[re.Pattern[str]] = re.compile(r"\s*\)")
_ESCAPE: Final[re.Pattern[str]] = re.compile(r"\\(.)")
_URL: Final[re.Pattern[str]] = re.compile(r"""\b(?:https?|wss?)://[^\s'"`<>)\]}]+""")

# Process APIs: the program they run is in their first argument (for `spawn` and
# `execFile` the arguments follow as a list, for Ruby's `system` as more strings).
_PROCESS_CALLS: Final[dict[str, re.Pattern[str]]] = {
    "python": re.compile(
        r"\b(?:subprocess\s*\.\s*(?:run|call|check_call|check_output|Popen|getoutput"
        r"|getstatusoutput)|os\s*\.\s*(?:exec[lv]p?e?|spawn[lv]p?e?|posix_spawnp?))\s*\("
        r"|(?<![\w.])(?:Popen|check_output|check_call|getoutput|getstatusoutput)\s*\("
        r"|(?:\b\w+\s*)?\.\s*(?:system|popen)\s*\("
    ),
    "js": re.compile(
        r"(?<![\w.$])(?:execSync|exec|execFileSync|execFile|spawnSync|spawn|fork)\s*\("
        r"|\b(?:child_process|childProcess|cp)\s*\.\s*(?:exec\w*|spawn\w*|fork)\s*\("
        r"|\brequire\s*\(\s*['\"](?:node:)?child_process['\"]\s*\)\s*\.\s*\w+\s*\("
        r"|\.\s*(?:execSync|execFileSync|spawnSync)\s*\("
        r"|\bBun\s*\.\s*spawn(?:Sync)?\s*\(|\bDeno\s*\.\s*run\s*\("
        r"|\bnew\s+Deno\s*\.\s*Command\s*\("
    ),
    "perl": re.compile(r"\b(?:system|exec)\b\s*\(?|\bqx\s*[({\[/|!]"),
    "ruby": re.compile(
        r"\b(?:system|exec|spawn)\b\s*\(?|%x\s*[({\[|!]|\bIO\s*\.\s*popen\s*\("
        r"|\bOpen3\s*\.\s*\w+\s*\("
    ),
    "php": re.compile(r"\b(?:system|exec|shell_exec|passthru|proc_open|popen|pcntl_exec)\s*\("),
    "lua": re.compile(r"\b(?:os\s*\.\s*execute|io\s*\.\s*popen)\s*\(?"),
    "r": re.compile(r"\b(?:system2?|shell)\s*\("),
    "applescript": re.compile(r"\bdo\s+shell\s+script\b"),
}
# `qx(...)` and `%x(...)`: the command is the text up to the closing delimiter.
_QUOTE_OPERATOR: Final[re.Pattern[str]] = re.compile(r"(?:qx|%x)\s*(?P<open>[({\[/|!])$")
_CLOSERS: Final[dict[str, str]] = {"(": ")", "{": "}", "[": "]", "/": "/", "|": "|", "!": "!"}
# Backticks run a command in these languages (in JavaScript they are templates).
_BACKTICK_LANGUAGES: Final[frozenset[str]] = frozenset({"perl", "ruby", "php"})
_BACKTICK: Final[re.Pattern[str]] = re.compile(r"`((?:\\.|[^`\\])*)`")
# JS: is child_process in the program at all? Without it `exec(` is something else.
_JS_CHILD_PROCESS: Final[re.Pattern[str]] = re.compile(
    r"child_process|\bBun\s*\.\s*spawn|\bDeno\s*\.\s*(?:run|Command)"
)

# An HTTP client in the program, and a call or option that changes data.
_HTTP_LIBRARY: Final[re.Pattern[str]] = re.compile(
    r"\b(?:requests|httpx|aiohttp|urllib3?|http\.client|axios|fetch|got|superagent|node-fetch"
    r"|undici|ky|HTTParty|Faraday|RestClient|Net::HTTP|LWP::UserAgent|HTTP::Tiny|curl_init"
    r"|Guzzle|file_get_contents|urlopen|httplib2|treq)\b"
)
_HTTP_WRITE: Final[re.Pattern[str]] = re.compile(
    r"\.\s*(?:post|put|patch|delete|post_form)\s*\("
    r"|->\s*(?:post|put|patch|delete)\b"
    r"|\bmethod\s*[=:]>?\s*['\"](?:POST|PUT|PATCH|DELETE)['\"]"
    r"|\.\s*request\s*\(\s*['\"](?:POST|PUT|PATCH|DELETE)['\"]"
    r"|\burlopen\s*\([^)\n]*\bdata\s*="
    r"|\bRequest\s*\([^)\n]*\b(?:data|method)\s*="
    r"|\bCURLOPT_(?:POST|POSTFIELDS|CUSTOMREQUEST|UPLOAD)\b",
    re.IGNORECASE,
)
_MAIL: Final[re.Pattern[str]] = re.compile(
    r"\bsmtplib\b|\bnodemailer\b|\bNet::SMTP\b|\bMail::Sendmail\b|\bPHPMailer\b|\bmb_send_mail\b"
)
_PHP_MAIL: Final[re.Pattern[str]] = re.compile(r"(?<![\w>$:])mail\s*\(")
_REMOTE: Final[re.Pattern[str]] = re.compile(
    r"\bparamiko\b|\bftplib\b|\btelnetlib\b|\bNet::(?:SSH2?|FTP|Telnet|SFTP)\b|\bssh2\b"
    r"|\bnode-ssh\b|\basyncssh\b|\bpysftp\b|\bfrom\s+fabric\b|\bimport\s+fabric\b"
)
_GIT_LIBRARY: Final[re.Pattern[str]] = re.compile(
    r"\bimport\s+git\b|\bfrom\s+git\s+import\b|\bpygit2\b|\bdulwich\b|simple-git|nodegit"
    r"|isomorphic-git|\bRugged\b"
)
_GIT_PUSH: Final[re.Pattern[str]] = re.compile(r"\.\s*push\s*\(|\bporcelain\s*\.\s*push\b")


@dataclass(frozen=True, slots=True)
class InlineCode:
    """The program text an interpreter call carries in the command line.

    Attributes:
        language: ``python``, ``js``, ``perl``, ``ruby``, ``php``, ``lua``, ``r``
            or ``applescript``.
        texts: The program texts: the argument of ``-c``/``-e``/... or, when the
            program comes from standard input, the here-document bodies and
            here-strings.
        positions: Indices into ``Invocation.args`` of the arguments that are
            program text (read as code, not as shell words).
        stdin_data: Here-documents and here-strings that are *data* for a
            program given otherwise (``python -c '...' <<EOF``, ``python x.py
            <<EOF``).
    """

    language: str
    texts: tuple[str, ...] = ()
    positions: frozenset[int] = field(default_factory=frozenset)
    stdin_data: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class OutwardUse:
    """One outward-facing action found in inline code.

    Attributes:
        kind: ``command`` (``command`` holds the command line it runs),
            ``dynamic-command`` (a process API with a command built at run
            time), ``http-write``, ``mail``, ``remote`` or ``git-push``.
        detail: A few words for the person asked.
        command: The command line, for ``command``.
        urls: The URLs the program names, for ``http-write``.
    """

    kind: str
    detail: str
    command: str | None = None
    urls: tuple[str, ...] = ()


def _language(name: str) -> str | None:
    if _PYTHON.match(name):
        return "python"
    return _LANGUAGES.get(name)


def _is_code_option(arg: str, language: str) -> bool:
    if arg in _CODE_OPTIONS[language]:
        return True
    letters = _CLUSTER_CODE_LETTERS.get(language)
    return (
        letters is not None
        and len(arg) > 2  # noqa: PLR2004 - a cluster such as `-ne`
        and arg[0] == "-"
        and arg[1] != "-"
        and arg[-1] in letters
    )


def _scan(
    name: str, language: str, args: tuple[str, ...]
) -> tuple[int | None, str | None, bool] | None:
    """Find where an interpreter's program is: ``(code position, attached code, script)``.

    ``None`` for ``python -m``. The code position is the index of the argument
    holding the program text; the attached code is that text when it is glued
    to its option (``-cprint(1)``); ``script`` says a script file is run.
    """
    position = 0
    while position < len(args):
        arg = args[position]
        if (name == "deno" and position == 0 and arg == "eval") or _is_code_option(arg, language):
            return position + 1, None, False  # what follows the program are its arguments
        if language == "python" and arg.startswith("-c") and len(arg) > _PYTHON_ATTACHED_CODE:
            return position, arg[_PYTHON_ATTACHED_CODE:], False
        if language == "python" and arg == "-m":
            return None
        if arg in _VALUE_OPTIONS[language]:
            position += 2
            continue
        if arg != "-" and not arg.startswith("-"):
            return None, None, True
        position += 1
    return None, None, False


def inline_code(inv: Invocation) -> InlineCode | None:
    """Return the program text an interpreter call carries, or ``None``.

    ``None`` for anything but an interpreter (shells are read by
    :mod:`atrox.safety.shell` itself) and for ``python -m``, which is read as a
    wrapper. An interpreter that runs a script file (``python check.py``) has
    no inline program: its here-documents are data, and the script is opaque.

    Args:
        inv: One invocation of an analysed command line.
    """
    name = inv.name
    if name in SHELLS or not is_interpreter(name):
        return None
    language = _language(name)
    if language is None:
        return None
    args = inv.args
    scanned = _scan(name, language, args)
    if scanned is None:
        return None
    position_of_code, attached, script = scanned
    stdin = tuple(
        redirect.body if redirect.body is not None else redirect.target
        for redirect in inv.redirects
        if redirect.body is not None or redirect.op == "<<<"
    )
    if position_of_code is not None:
        if attached is not None:
            texts: tuple[str, ...] = (attached,)
        elif position_of_code < len(args):
            texts = (args[position_of_code],)
        else:
            texts = ()
        return InlineCode(language, texts, frozenset({position_of_code}), stdin)
    if script:
        return InlineCode(language, (), frozenset(), stdin)
    return InlineCode(language, stdin, frozenset())


def _unescape(body: str) -> str:
    return _ESCAPE.sub(lambda match: match.group(1), body)


def _literal(text: str, at: int) -> tuple[str | None, int]:
    """Read a string literal starting at ``at`` (after spaces); ``(None, at)`` if there is none."""
    match = _STRING_AT.match(text, at)
    if match is None:
        return None, at
    literal = match.group(1)
    quote = 3 if literal[:3] in ('"""', "'''") else 1
    body = literal[quote:-quote]
    if literal.startswith("`") and "${" in body:
        return None, at  # a template with substitutions
    return _unescape(body), match.end()


def _list_literal(text: str, at: int) -> tuple[list[str] | None, int]:
    """Read a list (or tuple) of string literals starting at ``at``."""
    opened = _LIST_AT.match(text, at)
    if opened is None:
        return None, at
    closing = "]" if text[opened.end() - 1] == "[" else ")"
    items: list[str] = []
    position = opened.end()
    while True:
        while position < len(text) and text[position] in " \t\r\n,":
            position += 1
        if position < len(text) and text[position] == closing:
            return items, position + 1
        item, after = _literal(text, position)
        if item is None:
            return None, at
        items.append(item)
        position = after


def _command_at(text: str, at: int) -> str | None:
    """The command line of a process call whose arguments start at ``at``; ``None`` if dynamic.

    A string literal, possibly followed by more string literals or a list of
    them (``spawn('git', ['push'])``, Ruby's ``system("git", "push")``), or a
    list of string literals (``subprocess.run(['git', 'push'])``).
    """
    first, position = _literal(text, at)
    if first is None:
        items, _ = _list_literal(text, at)
        return shlex.join(items) if items else None
    words = [first]
    while (comma := _COMMA.match(text, position)) is not None:
        more, end = _literal(text, comma.end())
        if more is not None:
            words.append(more)
            position = end
            continue
        listed, _ = _list_literal(text, comma.end())
        if listed is not None:
            words.extend(listed)
        break
    return first if len(words) == 1 else shlex.join(words)


def _process_uses(code: str, language: str) -> list[OutwardUse]:
    """The command lines the program hands to process APIs (and those it builds)."""
    uses: list[OutwardUse] = []
    pattern: re.Pattern[str] | None = _PROCESS_CALLS[language]
    if language == "js" and not _JS_CHILD_PROCESS.search(code):
        pattern = None  # `exec(` and `fork(` mean other things without child_process
    for match in pattern.finditer(code) if pattern is not None else ():
        written = match.group(0).rstrip()
        api = " ".join(written.split()).rstrip("( ")
        if _NO_ARGUMENT.match(code, match.end()):
            continue  # no argument: `platform.system()`
        operator = _QUOTE_OPERATOR.search(written)
        command: str | None
        if operator is not None:
            end = code.find(_CLOSERS[operator.group("open")], match.end())
            command = code[match.end() : end] if end >= 0 else None
            api = operator.group(0)[:2]
        else:
            command = _command_at(code, match.end())
        uses.append(
            OutwardUse("command", f"{api} runs `{command}`", command=command)
            if command is not None
            else OutwardUse("dynamic-command", f"{api} runs a command only known at run time")
        )
    if language in _BACKTICK_LANGUAGES:
        for found in _BACKTICK.finditer(code):
            command = _unescape(found.group(1))
            uses.append(OutwardUse("command", f"backticks run `{command}`", command=command))
    return uses


def outward_uses(code: str, language: str) -> tuple[OutwardUse, ...]:
    """Find the usual forms of outward-facing actions in a program text.

    Args:
        code: The program text.
        language: As in :attr:`InlineCode.language`.

    Returns:
        One entry per finding, in the order of the checks; empty for a program
        that shows none of the forms (which says nothing about what it really
        does: this is a tripwire).
    """
    uses = _process_uses(code, language)
    if _HTTP_LIBRARY.search(code) and _HTTP_WRITE.search(code):
        urls = tuple(dict.fromkeys(_URL.findall(code)))
        uses.append(OutwardUse("http-write", "sends an HTTP request that changes data", urls=urls))
    if _MAIL.search(code) or (language == "php" and _PHP_MAIL.search(code)):
        uses.append(OutwardUse("mail", "sends mail"))
    if _REMOTE.search(code):
        uses.append(OutwardUse("remote", "connects to another machine (SSH, FTP, telnet)"))
    if _GIT_LIBRARY.search(code) and _GIT_PUSH.search(code):
        uses.append(OutwardUse("git-push", "pushes to a git remote through a library"))
    return tuple(uses)
