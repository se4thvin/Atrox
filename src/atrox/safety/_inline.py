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
  The APIs are also found under the names a program imports them as
  (``from subprocess import run``, ``import subprocess as sp``, a destructured
  ``child_process``); ``getattr`` on a process module names the API at run time;
* an **HTTP request with a mutating method** through a client library
  (``requests.post``, ``httpx.put``, ``fetch(..., {method: 'POST'})``,
  ``urlopen(url, data)`` by name or position, ``.request(method, ...)`` with a
  method only known at run time), one finding per call with the URLs *of that
  call*: literals in its arguments, and variables it uses that are only ever set
  to a URL literal (#109: a loopback URL anywhere in the program used to exempt
  every write). Requests to loopback or trusted hosts stay allowed; a URL whose
  host is completed at run time counts as none;
* a **raw socket connection** (``socket.create_connection``, ``.connect``,
  ``.sendto``, Node ``net``/``tls``, Ruby ``TCPSocket``, Perl ``IO::Socket``,
  PHP ``fsockopen``), with the string literals of the call as the address;
* **mail** (``smtplib``, ``nodemailer``, ``Net::SMTP``) and **remote shells or file
  transfer** (``paramiko``, ``ftplib``, ``telnetlib``, ``Net::SSH``);
* a **git push through a library** (GitPython, pygit2, dulwich, simple-git, nodegit).

What a program says is read as program text, not as shell words: a regular
expression such as ``(.*)`` or a ``glob('*')`` pattern is no shell glob, so path
mentions in inline code are matched literally
(:func:`atrox.safety.paths.host_executed_in_text` with ``globs=False``), and
``.*`` no longer reads as "could be ``.atrox``".

Like the rest of the classifier this is a tripwire, not a boundary: code that
assembles its strings (``'gi' + 't'``, ``import_module('sub' + 'process')``),
passes a value through a function or a data structure, or uses a library this
module has no pattern for gets past it. The sandbox is the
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
        r"|\bpty\s*\.\s*spawn\s*\(|\bcreate_subprocess_(?:exec|shell)\s*\("
        r"|\bsubprocess_(?:exec|shell)\s*\("
        r"|\b(?:__import__|import_module)\s*\(\s*['\"](?:subprocess|pty|os)['\"]\s*\)"
        r"\s*\.\s*(?:run|call|check_call|check_output|Popen|getoutput|getstatusoutput|spawn"
        r"|exec[lv]p?e?|spawn[lv]p?e?)\s*\("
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
# The process APIs of the modules that have them, for the names a program gives
# them on import (`import subprocess as sp`, `from subprocess import run as r`).
_PY_PROCESS_APIS: Final[dict[str, str]] = {
    "subprocess": r"run|call|check_call|check_output|Popen|getoutput|getstatusoutput",
    "os": r"system|popen|exec[lv]p?e?|spawn[lv]p?e?|posix_spawnp?",
    "pty": r"spawn",
    "commands": r"getoutput|getstatusoutput",
}
_PY_IMPORT_AS: Final[re.Pattern[str]] = re.compile(r"\bimport[ \t]+(?P<names>[\w \t.,]+)")
_PY_FROM_IMPORT: Final[re.Pattern[str]] = re.compile(
    r"\bfrom\s+(?P<module>subprocess|os|pty|commands)\s+import\s+"
    r"(?P<names>\([^)]*\)|[^\n;]+)"
)
_IDENTIFIER: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z_]\w*$")
# `getattr(os, 'system')`: the API is named at run time (also under an import name).
_PY_GETATTR: Final[str] = r"\bgetattr\s*\(\s*(?:{modules})\s*,"
# JavaScript: names child_process is bound to, and the functions destructured from it.
_JS_CHILD_PROCESS_MODULE: Final[str] = r"""['"](?:node:)?child_process['"]"""
_JS_MODULE_BINDING: Final[re.Pattern[str]] = re.compile(
    r"\b(?P<name>[A-Za-z_$][\w$]*)\s*=\s*require\s*\(\s*"
    + _JS_CHILD_PROCESS_MODULE
    + r"|\bimport\s+(?:\*\s+as\s+)?(?P<imported>[A-Za-z_$][\w$]*)\s+from\s+"
    + _JS_CHILD_PROCESS_MODULE
)
_JS_DESTRUCTURED: Final[re.Pattern[str]] = re.compile(
    r"\{(?P<names>[^}]*)\}\s*=\s*require\s*\(\s*"
    + _JS_CHILD_PROCESS_MODULE
    + r"|\bimport\s*\{(?P<imported>[^}]*)\}\s*from\s*"
    + _JS_CHILD_PROCESS_MODULE
)
_JS_PROCESS_API: Final[str] = r"exec\w*|spawn\w*|fork"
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
    r"|\brequire\s*\(\s*['\"](?:node:)?https?['\"]\s*\)|\bfrom\s+['\"](?:node:)?https?['\"]"
)
# Calls that send data, judged on their own arguments (#109): the URLs that decide
# whether a write is exempt are the ones in the call, not anywhere in the program.
_HTTP_WRITE_CALL: Final[re.Pattern[str]] = re.compile(
    r"\.\s*(?P<verb>post|put|patch|delete|post_form)\s*\("
    r"|\.\s*(?P<request>(?-i:request))\s*\("
    r"|\b(?P<urlopen>urlopen)\s*\("
    r"|\b(?P<constructor>(?-i:Request))\s*\(",
    re.IGNORECASE,
)
# Options that make a request write, inside the call they belong to.
_HTTP_WRITE_OPTION: Final[re.Pattern[str]] = re.compile(
    r"->\s*(?:post|put|patch|delete)\b"
    r"|\bmethod\s*[=:]>?\s*['\"](?:POST|PUT|PATCH|DELETE)['\"]"
    r"|\bmethod\s*:\s*(?![\s'\"])[A-Za-z_$]"
    r"|\bCURLOPT_(?:POST|POSTFIELDS|CUSTOMREQUEST|UPLOAD)\b",
    re.IGNORECASE,
)
_MUTATING_METHOD: Final[re.Pattern[str]] = re.compile(
    r"\s*[rbuRBU]{0,2}['\"](?:POST|PUT|PATCH|DELETE)['\"]", re.IGNORECASE
)
_LITERAL_START: Final[re.Pattern[str]] = re.compile(r"\s*[rbuRBUf]{0,2}['\"`]")
_KEYWORD_ARGUMENT: Final[re.Pattern[str]] = re.compile(r"\s*\*{0,2}[A-Za-z_]\w*\s*=(?!=)")
_DATA_ARGUMENT: Final[re.Pattern[str]] = re.compile(r"\b(?:data|method)\s*=(?!=)")
# Where PHP's curl gets its URL.
_CURL_URL_CALL: Final[re.Pattern[str]] = re.compile(r"\bcurl_init\s*\(|\bCURLOPT_URL\b")
# A URL whose host the program completes at run time: `'https://' + host`,
# `'http://127.0.0.1' + '.evil.test'`, two literals side by side. A URL literal
# that ends before its path, followed by more text that is not a path.
_URL_HOST_END: Final[re.Pattern[str]] = re.compile(r"""(?:https?|wss?)://[^\s'"`/<>)\]}?#]*['"`]""")
_CONTINUED: Final[re.Pattern[str]] = re.compile(
    r"""\s*(?:\+|\.\s*(?:concat|join)\b|%|\.\s*format\b|[rbufRBUF]{0,2}['"`])"""
)
_PATH_CONTINUED: Final[re.Pattern[str]] = re.compile(r"""\s*(?:\+\s*)?[rbufRBUF]{0,2}['"`][/?#]""")
# How a variable holding a URL without a path may be used without changing its host:
# as a whole argument, followed by a path literal, or in an f-string before a `/`.
_WHOLE_USE: Final[re.Pattern[str]] = re.compile(
    r"""\s*(?:[,)\]]|$)|\s*\+\s*[rbufRBUF]{0,2}['"`][/?#]|\}[/?#'"`]"""
)
# Raw network connections, and the calls that open one or send to an address.
_SOCKET_LIBRARY: Final[re.Pattern[str]] = re.compile(
    r"\bimport\s+[\w, ]*\bsocket\b|\bfrom\s+socket\s+import\b|\bsocket\s*\.\s*socket\s*\("
    r"|\brequire\s*\(\s*['\"](?:node:)?(?:net|tls|dgram)['\"]\s*\)"
    r"|\bfrom\s+['\"](?:node:)?(?:net|tls|dgram)['\"]"
    r"|\b(?:TCPSocket|UDPSocket)\b|\bSocket\s*\.\s*tcp\b|\bIO::Socket\b"
    r"|\b(?:fsockopen|pfsockopen|stream_socket_client|socket_connect)\s*\("
)
_SOCKET_CONNECT: Final[re.Pattern[str]] = re.compile(
    r"\.\s*(?:connect|connect_ex|sendto|createConnection)\s*\("
    r"|\bcreate_connection\s*\("
    r"|\b(?:TCPSocket|UDPSocket)\s*\.\s*(?:new|open)\s*\(|\bSocket\s*\.\s*tcp\s*\("
    r"|\bIO::Socket::\w+\s*->\s*new\s*\("
    r"|\b(?:fsockopen|pfsockopen|stream_socket_client|socket_connect)\s*\("
)
_SOCKET_SCHEME: Final[re.Pattern[str]] = re.compile(r"^(?:tcp|udp|ssl|tls|unix)://")
_PORT: Final[re.Pattern[str]] = re.compile(r":\d*$")
_STRING_ANY: Final[re.Pattern[str]] = re.compile(_STRING)
_WORD: Final[re.Pattern[str]] = re.compile(r"(?<![\w.])[A-Za-z_]\w*")
_ASSIGNMENT: Final[str] = r"(?<![\w.]){name}\s*(?::[^=\n]+)?=(?![=>])\s*(?P<value>[^\n]+)"
_ASSEMBLED_MARK: Final[str] = "(a URL completed at run time)"
_CLOSING: Final[dict[str, str]] = {"(": ")", "[": "]", "{": "}"}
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
            <<EOF``). The classifier reads them for outward forms too: the
            program may run them (``exec(open('/dev/stdin').read())``).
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
            time), ``http-write``, ``mail``, ``remote``, ``socket`` (a raw
            network connection) or ``git-push``.
        detail: A few words for the person asked.
        command: The command line, for ``command``.
        urls: For ``http-write``: the URLs the call names, in its arguments or
            in the variables it uses that are set to a URL literal. A URL
            completed at run time, or a variable also set otherwise, adds a
            marker that is no URL, so the write is not exempt.
        hosts: For ``socket``: the string literals of the call (and of the
            variables it uses), the candidates for the address it connects to.
    """

    kind: str
    detail: str
    command: str | None = None
    urls: tuple[str, ...] = ()
    hosts: tuple[str, ...] = ()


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


def _python_module_names(code: str) -> dict[str, str]:
    """The names this program imported a module with process APIs as: ``{"sp": "subprocess"}``."""
    names: dict[str, str] = {}
    for match in _PY_IMPORT_AS.finditer(code):
        for item in match.group("names").split(","):
            words = item.split()
            if len(words) == 3 and words[1] == "as" and words[0] in _PY_PROCESS_APIS:  # noqa: PLR2004 - `module as name`
                names[words[2]] = words[0]
    return names


def _python_getattr(code: str) -> bool:
    """Whether the program fetches an attribute of a process module by a run-time name."""
    modules = "|".join(re.escape(name) for name in (*_PY_PROCESS_APIS, *_python_module_names(code)))
    return re.search(_PY_GETATTR.format(modules=modules), code) is not None


def _python_aliases(code: str) -> list[str]:
    """Patterns for the process APIs under the names this program imported them as.

    ``import subprocess as sp`` gives ``sp.run(``; ``from subprocess import run``
    gives a bare ``run(`` (and ``from subprocess import *`` every API bare).
    """
    patterns: list[str] = []
    for local, module in _python_module_names(code).items():
        apis = _PY_PROCESS_APIS[module]
        patterns.append(rf"\b{re.escape(local)}\s*\.\s*(?:{apis})\s*\(")
    for match in _PY_FROM_IMPORT.finditer(code):
        apis = _PY_PROCESS_APIS[match.group("module")]
        names = match.group("names").strip("() \t\n")
        if names == "*":
            patterns.append(rf"(?<![\w.])(?:{apis})\s*\(")
            continue
        for item in names.split(","):
            words = item.split()
            if not words or re.fullmatch(apis, words[0]) is None:
                continue
            local = words[2] if len(words) == 3 and words[1] == "as" else words[0]  # noqa: PLR2004 - `name as alias`
            if _IDENTIFIER.match(local):
                patterns.append(rf"(?<![\w.]){re.escape(local)}\s*\(")
    return patterns


def _js_aliases(code: str) -> list[str]:
    """Patterns for child_process under the names this program bound it or its functions to."""
    patterns: list[str] = []
    for match in _JS_MODULE_BINDING.finditer(code):
        name = match.group("name") or match.group("imported")
        patterns.append(rf"(?<![\w$.]){re.escape(name)}\s*\.\s*(?:{_JS_PROCESS_API})\s*\(")
    for match in _JS_DESTRUCTURED.finditer(code):
        for item in (match.group("names") or match.group("imported") or "").split(","):
            parts = re.split(r"\s*:\s*|\s+as\s+", item.strip())
            if parts and re.fullmatch(_JS_PROCESS_API, parts[0]) and len(parts) <= 2:  # noqa: PLR2004 - `name: alias`
                local = parts[-1]
                if re.fullmatch(r"[A-Za-z_$][\w$]*", local):
                    patterns.append(rf"(?<![\w$.]){re.escape(local)}\s*\(")
    return patterns


def _process_pattern(code: str, language: str) -> re.Pattern[str] | None:
    """The process calls to look for in this program, its own import names included."""
    base = _PROCESS_CALLS[language]
    if language == "js" and not _JS_CHILD_PROCESS.search(code):
        return None  # `exec(` and `fork(` mean other things without child_process
    extra = (
        _python_aliases(code)
        if language == "python"
        else _js_aliases(code)
        if language == "js"
        else []
    )
    if not extra:
        return base
    return re.compile("|".join([base.pattern, *extra]))


def _process_uses(code: str, language: str) -> list[OutwardUse]:
    """The command lines the program hands to process APIs (and those it builds)."""
    uses: list[OutwardUse] = []
    pattern = _process_pattern(code, language)
    if language == "python" and _python_getattr(code):
        uses.append(OutwardUse("dynamic-command", "getattr names a process API at run time"))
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


def _past_string(code: str, at: int) -> int:
    """The index after the string literal that starts at ``at`` (a quote), or ``at + 1``."""
    match = _STRING_ANY.match(code, at)
    return match.end() if match is not None else at + 1


def _call_span(code: str, opening: int) -> tuple[int, int]:
    """The arguments of the call whose ``(`` is at ``opening``: ``(start, end)`` indices.

    Strings are skipped, so a bracket inside one does not count. A call that is
    never closed runs to the end of the code.
    """
    depth = 0
    index = opening
    while index < len(code):
        char = code[index]
        if char in "'\"`":
            index = _past_string(code, index)
            continue
        if char in _CLOSING:
            depth += 1
        elif char in ")]}":
            depth -= 1
            if depth == 0:
                return opening + 1, index
        index += 1
    return opening + 1, len(code)


def _enclosing_call(code: str, at: int) -> tuple[int, int] | None:
    """The arguments of the innermost call around index ``at``, if it is inside one."""
    stack: list[int] = []
    index = 0
    while index < at:
        char = code[index]
        if char in "'\"`":
            index = _past_string(code, index)
            continue
        if char in _CLOSING:
            stack.append(index)
        elif char in ")]}" and stack:
            stack.pop()
        index += 1
    calls = [opening for opening in stack if code[opening] == "("]
    return _call_span(code, calls[-1]) if calls else None


def _arguments(span: str) -> list[str]:
    """The top-level arguments of a call, split at the commas outside brackets and strings."""
    parts: list[str] = []
    depth = 0
    start = index = 0
    while index < len(span):
        char = span[index]
        if char in "'\"`":
            index = _past_string(span, index)
            continue
        if char in _CLOSING:
            depth += 1
        elif char in ")]}":
            depth -= 1
        elif char == "," and depth == 0:
            parts.append(span[start:index])
            start = index + 1
        index += 1
    parts.append(span[start:])
    return [part for part in parts if part.strip()]


def _positional(arguments: list[str]) -> list[str]:
    return [argument for argument in arguments if not _KEYWORD_ARGUMENT.match(argument)]


def _assigned_values(code: str, name: str) -> list[str]:
    """The right-hand sides of the program's assignments to ``name`` (one line each)."""
    pattern = re.compile(_ASSIGNMENT.format(name=re.escape(name)))
    return [match.group("value") for match in pattern.finditer(code)]


def _assembled(text: str) -> bool:
    """Whether ``text`` has a URL literal whose host more text completes at run time."""
    for match in _URL_HOST_END.finditer(text):
        rest = match.end()
        if _CONTINUED.match(text, rest) and not _PATH_CONTINUED.match(text, rest):
            return True
    return False


def _span_urls(code: str, span: str) -> tuple[str, ...]:
    """The URLs a call names: literal in its arguments or set in a variable it uses.

    A variable counts only if every assignment to it holds a URL literal. A
    variable also set otherwise, a URL completed at run time, or a variable
    holding a URL without a path that the call extends with something other
    than a path adds :data:`_ASSEMBLED_MARK` (no URL, so the call is not exempt).
    """
    urls = list(_URL.findall(span))
    assembled = _assembled(span)
    for name in dict.fromkeys(_WORD.findall(span)):
        values = _assigned_values(code, name)
        with_url = [value for value in values if _URL.search(value)]
        if not with_url:
            continue
        if len(with_url) != len(values) or any(_assembled(value) for value in with_url):
            assembled = True
        elif any(_URL_HOST_END.search(value) for value in with_url):
            uses = re.finditer(rf"(?<![\w.]){re.escape(name)}(?!\w)", span)
            assembled = assembled or any(_WHOLE_USE.match(span, use.end()) is None for use in uses)
        urls.extend(url for value in with_url for url in _URL.findall(value))
    if assembled:
        urls.append(_ASSEMBLED_MARK)
    return tuple(dict.fromkeys(urls))


def _writes(match: re.Match[str], code: str, span: str) -> bool:
    """Whether an HTTP call found by :data:`_HTTP_WRITE_CALL` sends data."""
    if match.group("verb"):
        return True
    arguments = _arguments(span)
    first = arguments[0] if arguments else ""
    if match.group("request"):
        # `.request('POST', ...)`; a method only known at run time counts too.
        return _MUTATING_METHOD.match(first) is not None or (
            bool(first.strip())
            and _LITERAL_START.match(first) is None
            and _KEYWORD_ARGUMENT.match(first) is None
        )
    if match.group("urlopen"):
        return _DATA_ARGUMENT.search(span) is not None or len(_positional(arguments)) > 1
    return (
        _DATA_ARGUMENT.search(span) is not None
        or len(_positional(arguments)) > 1
        or _MUTATING_METHOD.match(first) is not None
    )


def _curl_url_text(code: str) -> str:
    """The arguments of PHP's ``curl_init(...)`` calls and ``CURLOPT_URL`` settings."""
    parts: list[str] = []
    for call in _CURL_URL_CALL.finditer(code):
        if call.group(0).endswith("("):
            span: tuple[int, int] | None = _call_span(code, call.end() - 1)
        else:
            span = _enclosing_call(code, call.start())
        if span is not None:
            parts.append(code[span[0] : span[1]])
    return "\n".join(parts)


def _http_writes(code: str) -> list[OutwardUse]:
    """One finding per HTTP call that sends data, with the URLs of that call."""
    spans: dict[int, tuple[int, int]] = {}
    for match in _HTTP_WRITE_CALL.finditer(code):
        start, end = _call_span(code, match.end() - 1)
        if _writes(match, code, code[start:end]):
            spans.setdefault(start, (start, end))
    for match in _HTTP_WRITE_OPTION.finditer(code):
        rest = code[match.end() :]
        if match.group(0).startswith("->"):
            opening = match.end() + len(rest) - len(rest.lstrip())
            if code[opening : opening + 1] == "(":
                found: tuple[int, int] | None = _call_span(code, opening)
            else:
                line_end = code.find("\n", match.end())
                found = (match.end(), line_end if line_end >= 0 else len(code))
        else:
            found = _enclosing_call(code, match.start())
        span = found if found is not None else (0, len(code))
        spans.setdefault(span[0], span)
    uses: list[OutwardUse] = []
    for start, end in spans.values():
        text = code[start:end]
        if "CURLOPT_" in text:  # PHP: the URL is set in another call
            text += _curl_url_text(code)
        uses.append(
            OutwardUse(
                "http-write",
                "sends an HTTP request that changes data",
                urls=_span_urls(code, text),
            )
        )
    return uses


def _literal_hosts(text: str) -> list[str]:
    """The string literals of ``text`` read as addresses: scheme and port dropped."""
    hosts: list[str] = []
    for match in _STRING_ANY.finditer(text):
        literal = match.group(0)
        quote = 3 if literal[:3] in ('"""', "'''") else 1
        body = _SOCKET_SCHEME.sub("", literal[quote:-quote].strip())
        if body.startswith("[") and "]" in body:
            body = body[1 : body.index("]")]  # `[::1]:80`
        elif body.count(":") == 1:
            body = _PORT.sub("", body)
        hosts.append(body.lower())
    return hosts


def _socket_uses(code: str) -> list[OutwardUse]:
    """One finding per call that opens a raw connection, with its address candidates."""
    if _SOCKET_LIBRARY.search(code) is None:
        return []
    uses: list[OutwardUse] = []
    for match in _SOCKET_CONNECT.finditer(code):
        start, end = _call_span(code, match.end() - 1)
        span = code[start:end]
        hosts = _literal_hosts(span)
        for name in dict.fromkeys(_WORD.findall(span)):
            values = _assigned_values(code, name)
            literal = [value for value in values if _LITERAL_START.match(value)]
            if literal and len(literal) == len(values):
                hosts.extend(host for value in literal for host in _literal_hosts(value))
            elif literal:
                hosts.append(_ASSEMBLED_MARK)
        uses.append(
            OutwardUse(
                "socket",
                "opens a network connection (socket)",
                hosts=tuple(dict.fromkeys(hosts)),
            )
        )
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
    if _HTTP_LIBRARY.search(code):
        uses.extend(_http_writes(code))
    uses.extend(_socket_uses(code))
    if _MAIL.search(code) or (language == "php" and _PHP_MAIL.search(code)):
        uses.append(OutwardUse("mail", "sends mail"))
    if _REMOTE.search(code):
        uses.append(OutwardUse("remote", "connects to another machine (SSH, FTP, telnet)"))
    if _GIT_LIBRARY.search(code) and _GIT_PUSH.search(code):
        uses.append(OutwardUse("git-push", "pushes to a git remote through a library"))
    return tuple(uses)
