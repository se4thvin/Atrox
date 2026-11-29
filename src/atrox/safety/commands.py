"""Which shell commands always need a person: the always-ask classes for ``bash``.

A shell inside the container is allowed by default; the container is the boundary
(``docs/DESIGN.md`` section 9). Some commands act *outside* it, or leave something
behind that the host will run. :func:`classify_command` finds them in a command line
read by :mod:`atrox.safety.shell` and returns one :class:`Finding` per reason:

============================== ======================================================
rule id                        what it catches
============================== ======================================================
``builtin.git-remote-write``   ``git push``, ``send-pack``, ``send-email``,
                               ``svn dcommit``, ``lfs push``, ``subtree push``
``builtin.forge-write``        ``gh``/``glab``/``hub`` commands that are not plainly
                               read-only (``pr create``, ``issue comment``,
                               ``release upload``, ``api`` with a method or fields)
``builtin.secret-use``         ``gh auth``/``glab auth`` (tokens)
``builtin.http-write``         ``curl``/``wget``/``http`` (HTTPie)/``xh`` with a
                               mutating method, a body or an upload, unless every
                               target is loopback or a trusted host
``builtin.remote-shell``       ``ssh``, ``scp``, ``sftp``, ``ftp``, ``lftp``,
                               ``telnet``, ``rsync``/``rclone`` to a remote,
                               ``nc`` to another machine
``builtin.email``              ``mail``, ``mailx``, ``sendmail``, ``mutt``, ``msmtp``,
                               ``swaks``; ``curl --mail-rcpt``
``builtin.package-publish``    ``npm publish``, ``twine upload``, ``cargo publish``,
                               ``uv publish``, ``gem push``, ``docker push`` ...
``builtin.deploy``             ``kubectl apply``, ``terraform apply``,
                               ``wrangler deploy`` and similar
``builtin.host-executed-file`` a write to a file the host later runs (see
                               :mod:`atrox.safety.paths`): a redirection or ``tee``
                               target, an argument of any command not known to be
                               read-only (``cp``, ``mv``, ``sed -i``, ``ln``,
                               ``python -c "open('.git/hooks/x','w')"``), ``cd`` into
                               such a directory, and ``git config``/``git remote``
                               changes
``builtin.unparseable-shell``  anything this reader does not understand with
                               confidence (see below)
============================== ======================================================

**Fail towards asking.** A command runs without a question only when every part of
it that matters was understood. ``builtin.unparseable-shell`` is the finding for
everything else:

* a line the reader cannot split, or one with a construct that hides what runs
  (function definitions, ``eval``, ``trap``, ``coproc``, ``env -S``, text piped into
  a shell or interpreter, a here-document that runs commands; see
  :mod:`atrox.safety.shell`);
* a command *name* only known at run time: an expansion (``$CMD push``,
  ``git${IFS}push``, ``"$@"``), a brace expansion, a glob (``/usr/bin/gi[t]``), also
  after a wrapper (``sudo $a``) and for arguments ``xargs`` appends
  (``echo push | xargs git``);
* an unknown value (expansion, command substitution, brace expansion, and where it
  can change the meaning a glob) among the words that decide what a sensitive
  program does: git's options and subcommand (``git $a``, ``git pus[h]``), every
  argument of ``gh``/``glab``/``hub``, ``curl``/``wget``/HTTPie and ``sudo``, the
  subcommand words of the publish and deploy tools (``npm $a``, ``kubectl $a``);
* an option of a sensitive program that is not understood: an unknown or
  abbreviated curl long option (``--req``, ``--dat``), ``git -c``/``--config-env``
  and ``GIT_CONFIG_*`` variables outside a short harmless list (they can define an
  alias that pushes);
* a write whose target is only known at run time: a redirection (``> $F``,
  ``> ${F:-.envrc}``), a ``cd`` (``cd $D``), an argument of a command that writes
  files (``cp x "$GIT_DIR/hooks/pre-commit"``). Targets under ``/tmp/`` or
  ``$TMPDIR/`` and the ``/dev/null`` family are exempt.

**Limits.** This is text analysis, not a shell. It can still be evaded by an alias
defined in a file, a script file, code in another language, or a path assembled
inside such code. The findings make the *usual* form of an outward action visible
to the user with its exact text; they are not what contains a hijacked model. The
sandbox, its network profile and the absence of credentials in it are.
"""

import fnmatch
import ipaddress
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Final
from urllib.parse import urlsplit

from atrox.safety.paths import host_executed, host_executed_in_text
from atrox.safety.shell import (
    SHELLS,
    WRAPPERS,
    Invocation,
    ShellAnalysis,
    analyse,
    is_interpreter,
)

__all__ = [
    "RULE_DEPLOY",
    "RULE_EMAIL",
    "RULE_FORGE_WRITE",
    "RULE_GIT_REMOTE_WRITE",
    "RULE_HOST_EXECUTED_FILE",
    "RULE_HTTP_WRITE",
    "RULE_PACKAGE_PUBLISH",
    "RULE_REMOTE_SHELL",
    "RULE_SECRET_USE",
    "RULE_UNPARSEABLE_SHELL",
    "Finding",
    "classify_command",
    "classify_shell",
    "host_is_loopback",
    "host_matches",
    "url_host",
]

RULE_GIT_REMOTE_WRITE: Final[str] = "builtin.git-remote-write"
RULE_FORGE_WRITE: Final[str] = "builtin.forge-write"
RULE_SECRET_USE: Final[str] = "builtin.secret-use"
RULE_HTTP_WRITE: Final[str] = "builtin.http-write"
RULE_REMOTE_SHELL: Final[str] = "builtin.remote-shell"
RULE_EMAIL: Final[str] = "builtin.email"
RULE_PACKAGE_PUBLISH: Final[str] = "builtin.package-publish"
RULE_DEPLOY: Final[str] = "builtin.deploy"
RULE_HOST_EXECUTED_FILE: Final[str] = "builtin.host-executed-file"
RULE_UNPARSEABLE_SHELL: Final[str] = "builtin.unparseable-shell"

_SAFE_METHODS: Final[frozenset[str]] = frozenset({"GET", "HEAD", "OPTIONS"})
_HTTP_METHODS: Final[frozenset[str]] = frozenset(
    {"GET", "HEAD", "OPTIONS", "POST", "PUT", "PATCH", "DELETE", "TRACE", "CONNECT"}
)
_URL: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")
_REMOTE_SPEC: Final[re.Pattern[str]] = re.compile(r"^[^/.\s:][^/\s:]*:")
_WINDOW: Final[int] = 4
_GLOB_CHARS: Final[frozenset[str]] = frozenset("*?[")
_BRACE: Final[re.Pattern[str]] = re.compile(r"\{[^{}]*(,|\.\.)[^{}]*\}")
_SAFE_TARGETS: Final[frozenset[str]] = frozenset(
    {"/dev/null", "/dev/stdout", "/dev/stderr", "/dev/tty"}
)
_SAFE_PREFIXES: Final[tuple[str, ...]] = ("/tmp/", "$TMPDIR/", "${TMPDIR}/")
_NETWORK_DEVICES: Final[tuple[str, ...]] = ("/dev/tcp/", "/dev/udp/")
_CHDIR_OPTIONS: Final[frozenset[str]] = frozenset(
    {"-C", "-D", "--chdir", "--directory", "--cwd", "--project", "--working-directory"}
)
_FILE_WRITERS: Final[frozenset[str]] = frozenset(
    {
        "cp",
        "mv",
        "install",
        "ln",
        "tee",
        "sponge",
        "dd",
        "touch",
        "chmod",
        "chown",
        "truncate",
        "rsync",
        "tar",
        "unzip",
    }
)
_GIT_HARMLESS_CONFIG: Final[frozenset[str]] = frozenset(
    {
        "user.name",
        "user.email",
        "color.ui",
        "core.quotepath",
        "core.autocrlf",
        "core.filemode",
        "init.defaultbranch",
        "commit.gpgsign",
        "tag.gpgsign",
        "advice.detachedhead",
        "safe.directory",
    }
)
_GIT_GROUPS: Final[frozenset[str]] = frozenset(
    {"remote", "submodule", "lfs", "svn", "subtree", "p4", "maintenance", "config", "push"}
)

_GIT_VALUE_OPTIONS: Final[frozenset[str]] = frozenset(
    {
        "-C",
        "-c",
        "--git-dir",
        "--work-tree",
        "--namespace",
        "--super-prefix",
        "--config-env",
        "--attr-source",
        "--exec-path",
    }
)
_GIT_REMOTE_WRITE: Final[frozenset[tuple[str, ...]]] = frozenset(
    {
        ("push",),
        ("send-pack",),
        ("send-email",),
        ("svn", "dcommit"),
        ("lfs", "push"),
        ("subtree", "push"),
        ("p4", "submit"),
    }
)
_GIT_CONFIG_READ_FLAGS: Final[frozenset[str]] = frozenset(
    {
        "--get",
        "--get-all",
        "--get-regexp",
        "--get-urlmatch",
        "--get-color",
        "--get-colorbool",
        "--list",
        "-l",
    }
)
_GIT_CONFIG_READ_VERBS: Final[frozenset[str]] = frozenset({"get", "list"})
_GIT_CONFIG_CHANGES: Final[frozenset[tuple[str, ...]]] = frozenset(
    {
        ("remote", "add"),
        ("remote", "set-url"),
        ("remote", "rename"),
        ("remote", "remove"),
        ("remote", "rm"),
        ("remote", "set-head"),
        ("remote", "set-branches"),
        ("submodule", "add"),
        ("submodule", "set-url"),
        ("lfs", "install"),
        ("maintenance", "start"),
        ("maintenance", "register"),
    }
)
_GIT_PATH_WRITERS: Final[frozenset[str]] = frozenset(
    {
        "mv",
        "checkout",
        "restore",
        "apply",
        "clone",
        "init",
        "worktree",
        "read-tree",
        "checkout-index",
    }
)

_FORGE_READ_GROUPS: Final[frozenset[str]] = frozenset(
    {"status", "browse", "search", "help", "version", "completion"}
)
_FORGE_READ_VERBS: Final[frozenset[str]] = frozenset(
    {
        "list",
        "ls",
        "view",
        "show",
        "get",
        "status",
        "diff",
        "checks",
        "download",
        "watch",
        "clone",
        "checkout",
        "search",
        "logs",
        "help",
    }
)
_API_FIELD_PREFIXES: Final[tuple[str, ...]] = ("-f", "-F", "--field", "--raw-field", "--input")
_HUB_WRITES: Final[frozenset[str]] = frozenset(
    {"pull-request", "fork", "create", "delete", "push", "release", "issue", "gist", "api", "sync"}
)

_CURL_SHORT_WITH_VALUE: Final[frozenset[str]] = frozenset("AbcCdDeEFHKmoPQrtTuUwxXyYz")
_CURL_DATA_SHORT: Final[frozenset[str]] = frozenset("dFT")
_CURL_DATA_LONG: Final[frozenset[str]] = frozenset(
    {
        "--data",
        "--data-raw",
        "--data-binary",
        "--data-urlencode",
        "--data-ascii",
        "--json",
        "--form",
        "--form-string",
        "--upload-file",
    }
)
_CURL_MAIL_LONG: Final[frozenset[str]] = frozenset({"--mail-rcpt", "--mail-from"})
_CURL_HARMLESS_FLAGS: Final[frozenset[str]] = frozenset(
    {
        "--silent",
        "--show-error",
        "--location",
        "--fail",
        "--fail-with-body",
        "--insecure",
        "--compressed",
        "--head",
        "--include",
        "--verbose",
        "--http1.1",
        "--http2",
        "--ipv4",
        "--ipv6",
        "--no-progress-meter",
        "--progress-bar",
        "--remote-name",
        "--remote-header-name",
        "--create-dirs",
        "--globoff",
        "--no-buffer",
        "--no-keepalive",
        "--tlsv1.2",
        "--tlsv1.3",
        "--netrc",
    }
)
_CURL_HARMLESS_LONG_WITH_VALUE: Final[frozenset[str]] = frozenset(
    {
        "--header",
        "--output",
        "--user",
        "--user-agent",
        "--referer",
        "--cookie",
        "--cookie-jar",
        "--max-time",
        "--connect-timeout",
        "--retry",
        "--retry-delay",
        "--retry-max-time",
        "--write-out",
        "--cacert",
        "--cert",
        "--key",
        "--request",
    }
)
_WGET_BODY: Final[tuple[str, ...]] = ("--post-data", "--post-file", "--body-data", "--body-file")
_HTTPIE: Final[frozenset[str]] = frozenset({"http", "https", "xh", "xhs"})
_HTTPIE_BODY_FLAGS: Final[frozenset[str]] = frozenset({"-f", "--form", "--multipart", "--raw"})
_HTTPIE_ITEM: Final[re.Pattern[str]] = re.compile(r"^[^=:@]*(:=@|:=|=@|@|=)(?!=)")

_REMOTE_ALWAYS: Final[frozenset[str]] = frozenset(
    {"ssh", "scp", "sftp", "ftp", "lftp", "telnet", "mosh", "autossh", "sshpass", "socat"}
)
_NETCAT: Final[frozenset[str]] = frozenset({"nc", "ncat", "netcat"})
_RCLONE_READ: Final[frozenset[str]] = frozenset(
    {"version", "help", "listremotes", "ls", "lsd", "lsl", "lsf", "lsjson", "size", "cat", "check"}
)
_EMAIL: Final[frozenset[str]] = frozenset(
    {"mail", "mailx", "sendmail", "mutt", "neomutt", "msmtp", "ssmtp", "swaks"}
)

_PUBLISH_TABLE: Final[dict[str, frozenset[tuple[str, ...]]]] = {
    "npm": frozenset(
        {
            ("publish",),
            ("unpublish",),
            ("deprecate",),
            ("dist-tag",),
            ("owner",),
            ("access",),
            ("adduser",),
            ("login",),
            ("token",),
        }
    ),
    "pnpm": frozenset({("publish",)}),
    "yarn": frozenset({("publish",), ("npm", "publish"), ("login",), ("npm", "login")}),
    "bun": frozenset({("publish",)}),
    "twine": frozenset({("upload",)}),
    "uv": frozenset({("publish",)}),
    "poetry": frozenset({("publish",)}),
    "hatch": frozenset({("publish",)}),
    "flit": frozenset({("publish",)}),
    "pdm": frozenset({("publish",)}),
    "maturin": frozenset({("publish",), ("upload",)}),
    "cargo": frozenset({("publish",), ("yank",), ("owner",), ("login",)}),
    "gem": frozenset({("push",), ("yank",), ("owner",), ("signin",)}),
    "docker": frozenset({("push",), ("login",)}),
    "podman": frozenset({("push",), ("login",)}),
    "nerdctl": frozenset({("push",), ("login",)}),
    "buildah": frozenset({("push",), ("login",)}),
    "helm": frozenset({("push",)}),
    "nuget": frozenset({("push",)}),
    "dotnet": frozenset({("nuget", "push")}),
    "mvn": frozenset({("deploy",), ("release:perform",)}),
    "mvnw": frozenset({("deploy",), ("release:perform",)}),
    "pod": frozenset({("trunk", "push")}),
    "vsce": frozenset({("publish",)}),
    "ovsx": frozenset({("publish",)}),
}
_PUBLISH: Final[Mapping[str, frozenset[tuple[str, ...]]]] = MappingProxyType(_PUBLISH_TABLE)
_DEPLOY_TABLE: Final[dict[str, frozenset[tuple[str, ...]]]] = {
    "kubectl": frozenset(
        (verb,)
        for verb in (
            "apply",
            "create",
            "delete",
            "replace",
            "patch",
            "edit",
            "scale",
            "rollout",
            "set",
            "expose",
            "run",
            "exec",
            "cp",
            "label",
            "annotate",
            "drain",
            "cordon",
        )
    ),
    "terraform": frozenset({("apply",), ("destroy",), ("import",)}),
    "tofu": frozenset({("apply",), ("destroy",), ("import",)}),
    "pulumi": frozenset({("up",), ("destroy",)}),
    "wrangler": frozenset({("deploy",), ("publish",)}),
    "netlify": frozenset({("deploy",)}),
    "firebase": frozenset({("deploy",)}),
    "vercel": frozenset({("deploy",), ("--prod",)}),
    "fly": frozenset({("deploy",)}),
    "flyctl": frozenset({("deploy",)}),
    "serverless": frozenset({("deploy",), ("remove",)}),
    "cdk": frozenset({("deploy",), ("destroy",)}),
}
_DEPLOY: Final[Mapping[str, frozenset[tuple[str, ...]]]] = MappingProxyType(_DEPLOY_TABLE)

_READ_ONLY_COMMANDS: Final[frozenset[str]] = frozenset(
    {
        "cat",
        "ls",
        "head",
        "tail",
        "grep",
        "egrep",
        "fgrep",
        "rg",
        "wc",
        "stat",
        "file",
        "test",
        "[",
        "[[",
        "echo",
        "printf",
        "pwd",
        "diff",
        "cmp",
        "less",
        "more",
        "bat",
        "tree",
        "du",
        "df",
        "readlink",
        "realpath",
        "basename",
        "dirname",
        "sha256sum",
        "sha1sum",
        "md5sum",
        "cksum",
        "nl",
        "tac",
        "od",
        "hexdump",
        "strings",
        "which",
        "type",
        "true",
        "false",
        ":",
    }
)
_FIND_ACTIONS: Final[frozenset[str]] = frozenset(
    {"-delete", "-exec", "-execdir", "-ok", "-okdir", "-fprint", "-fprint0", "-fprintf", "-fls"}
)
_TEE: Final[frozenset[str]] = frozenset({"tee", "sponge"})
_STRICT_ARGUMENTS: Final[frozenset[str]] = frozenset(
    {"gh", "glab", "hub", "curl", "wget", "sudo", "doas", *_HTTPIE}
)
"""Programs for which an unknown value in *any* argument asks."""
_SENSITIVE_NAMES: Final[frozenset[str]] = frozenset(
    {
        "git",
        "eval",
        "gradle",
        "gradlew",
        "rsync",
        "rclone",
        *_STRICT_ARGUMENTS,
        *_REMOTE_ALWAYS,
        *_NETCAT,
        *_EMAIL,
        *_PUBLISH,
        *_DEPLOY,
        *SHELLS,
    }
)
"""Every program the classifier has a rule for: a glob that can name one asks."""


@dataclass(frozen=True, slots=True)
class Finding:
    """One reason a command needs a person.

    Attributes:
        rule_id: The built-in rule the command falls under (a ``RULE_*`` constant).
        detail: What was seen, for the approval prompt and the audit log.
        argv: The command the finding is about (empty when it is about the whole
            line), so that a relaxation can be matched against that command.
    """

    rule_id: str
    detail: str
    argv: tuple[str, ...] = ()


def classify_command(source: str, *, trusted_hosts: tuple[str, ...] = ()) -> tuple[Finding, ...]:
    """Return the always-ask findings of a command line (empty if there are none).

    Args:
        source: The command line as the model wrote it.
        trusted_hosts: Host patterns (``api.example.com``, ``*.example.com``)
            that mutating HTTP requests may go to without a finding. Loopback
            addresses are always exempt.
    """
    return classify_shell(analyse(source), trusted_hosts=trusted_hosts)


def classify_shell(
    analysis: ShellAnalysis, *, trusted_hosts: tuple[str, ...] = ()
) -> tuple[Finding, ...]:
    """Return the always-ask findings of an already analysed command line."""
    findings: list[Finding] = []
    if not analysis.readable:
        problems = "; ".join(analysis.problems)
        findings.append(
            Finding(RULE_UNPARSEABLE_SHELL, f"cannot be read with confidence: {problems}")
        )
    for invocation in analysis.invocations:
        findings.extend(
            replace(finding, argv=invocation.argv)
            for finding in _classify(invocation, trusted_hosts)
        )
    unique: dict[tuple[str, str, tuple[str, ...]], Finding] = {}
    for finding in findings:
        unique.setdefault((finding.rule_id, finding.detail, finding.argv), finding)
    return tuple(unique.values())


def _classify(inv: Invocation, trusted_hosts: tuple[str, ...]) -> list[Finding]:  # noqa: PLR0912 - one branch per command family
    found: list[Finding] = []
    for redirect in inv.redirects:
        if redirect.writes:
            found.extend(_redirect_findings(redirect.target, redirect.dynamic))
    for assignment in inv.assignments:
        if assignment.startswith("GIT_CONFIG"):
            found.append(_not_understood(f"{assignment.split('=')[0]} changes what git does"))
    if not inv.argv:
        return found
    name, args = inv.name, inv.args
    if _name_is_computed(inv):
        found.append(_not_understood(f"the command name {inv.argv[0]} is only known at run time"))
    found.extend(_unknown_values(inv))
    if name == "git":
        found.extend(_git(args))
    elif name in ("gh", "glab"):
        found.extend(_forge(name, args))
    elif name == "hub":
        found.extend(_hub(args))
    elif name == "curl":
        found.extend(_curl(args, trusted_hosts))
    elif name == "wget":
        found.extend(_wget(args, trusted_hosts))
    elif name in _HTTPIE:
        found.extend(_httpie(inv, trusted_hosts))
    elif name in _REMOTE_ALWAYS:
        found.append(Finding(RULE_REMOTE_SHELL, f"{name} connects to another machine"))
    elif name == "rsync":
        if any(_REMOTE_SPEC.match(a) or "rsync://" in a or a in ("-e", "--rsh") for a in args):
            found.append(Finding(RULE_REMOTE_SHELL, "rsync to or from a remote machine"))
    elif name == "rclone":
        verb = _positionals(args)[:1]
        if verb and verb[0] not in _RCLONE_READ:
            found.append(Finding(RULE_REMOTE_SHELL, f"rclone {verb[0]}"))
    elif name in _NETCAT:
        found.extend(_netcat(name, args))
    elif name in _EMAIL:
        found.append(Finding(RULE_EMAIL, f"{name} sends email"))
    else:
        found.extend(_tables(name, args))
    if any(arg.startswith("GIT_CONFIG") and "=" in arg for arg in args):
        found.append(_not_understood("GIT_CONFIG_* changes what git does"))
    found.extend(_path_mentions(inv))
    return found


def _not_understood(detail: str) -> Finding:
    return Finding(RULE_UNPARSEABLE_SHELL, detail)


def _unknown(word: str, dynamic: bool, *, globs: bool = True) -> bool:
    """Whether the shell, not the text, decides what ``word`` is."""
    if dynamic or _BRACE.search(word) is not None:
        return True
    return globs and bool(_GLOB_CHARS.intersection(word))


def _is_safe_target(target: str) -> bool:
    """Whether a write target is harmless whatever its unknown parts turn out to be."""
    if target in _SAFE_TARGETS:
        return True
    return target.startswith(_SAFE_PREFIXES) and ".." not in target.split("/")


def _redirect_findings(target: str, dynamic: bool) -> list[Finding]:
    """Findings for a redirection that writes to ``target``."""
    if target.startswith(_NETWORK_DEVICES):
        return [Finding(RULE_REMOTE_SHELL, f"opens a network connection through {target}")]
    name = host_executed_in_text(target)
    if name is not None:
        return [Finding(RULE_HOST_EXECUTED_FILE, f"writes {target} ({name})")]
    if _unknown(target, dynamic) and not _is_safe_target(target):
        return [_not_understood(f"writes to {target}, a file only known at run time")]
    return []


def _name_is_computed(inv: Invocation) -> bool:
    """Whether the shell works out the command's name itself.

    For a command written in the line: any expansion, brace expansion or glob in
    the name. For a guess at where a wrapper's command starts (``sudo -u root
    cmd``), a glob counts only if it can name a program the classifier has a rule
    for, so that ``uv run pytest tests/*.py`` does not ask and ``sudo gi[t] push``
    does.
    """
    name = inv.name
    if name in ("[", "[["):
        return False
    if bool(inv.dynamic) and inv.dynamic[0] and ("$" in name or "`" in name):
        return True
    if _BRACE.search(name) is not None:
        return True
    if not _GLOB_CHARS.intersection(name):
        return False
    if not inv.derived:
        return True
    return any(fnmatch.fnmatchcase(known, name) for known in _SENSITIVE_NAMES)


def _unknown_values(inv: Invocation) -> list[Finding]:
    """Findings for unknown values among the words that decide what ``inv`` does."""
    name, args = inv.name, inv.args
    flags = inv.dynamic[1:] if inv.dynamic else (False,) * len(args)
    pairs = list(zip(args, flags, strict=False))
    culprit: str | None = None
    if name in _STRICT_ARGUMENTS:
        # URLs and API paths are full of `?`: a glob there is not an unknown value.
        globs = name in ("sudo", "doas")
        culprit = next((a for a, d in pairs if _unknown(a, d, globs=globs)), None)
    elif name == "git":
        culprit = _git_unknown(pairs)
    elif name in _PUBLISH or name in _DEPLOY or name in ("gradle", "gradlew"):
        window = [(a, d) for a, d in pairs if not a.startswith("-")][:_WINDOW]
        culprit = next((a for i, (a, d) in enumerate(window) if _unknown(a, d, globs=i == 0)), None)
    elif name in ("cd", "pushd"):
        culprit = next((a for a, d in pairs if _unknown(a, d) and not _is_safe_target(a)), None)
    elif name in _FILE_WRITERS or (name in ("sed", "perl") and not _reads_only(name, args)):
        culprit = next(
            (a for a, d in pairs if _unknown(a, d, globs=False) and not _is_safe_target(a)), None
        )
    if culprit is None:
        return []
    return [_not_understood(f"{name}: {culprit} is only known at run time")]


def _git_unknown(pairs: list[tuple[str, bool]]) -> str | None:
    """Return the unknown word in git's options, subcommand or (for groups) verb."""
    position = 0
    while position < len(pairs):
        arg, dynamic = pairs[position]
        if _unknown(arg, dynamic):
            return arg
        if arg in _GIT_VALUE_OPTIONS:
            if position + 1 < len(pairs) and _unknown(*pairs[position + 1]):
                return pairs[position + 1][0]
            position += 2
        elif arg.startswith("-"):
            position += 1
        else:
            break
    if position >= len(pairs):
        return None
    if pairs[position][0] in _GIT_GROUPS:
        # `git remote $verb`, `git config $key $value`, `git push $remote`.
        return next((a for a, d in pairs[position + 1 :] if _unknown(a, d, globs=False)), None)
    return None


def _positionals(args: tuple[str, ...]) -> list[str]:
    return [arg for arg in args if not arg.startswith("-")]


def _has_sequence(
    words: list[str], sequences: frozenset[tuple[str, ...]]
) -> tuple[str, ...] | None:
    """Return the sequence that appears among the first few of ``words``, if any."""
    head = words[:_WINDOW]
    for sequence in sorted(sequences):
        size = len(sequence)
        if any(tuple(head[i : i + size]) == sequence for i in range(len(head) - size + 1)):
            return sequence
    return None


def _tables(name: str, args: tuple[str, ...]) -> list[Finding]:
    positionals = _positionals(args)
    for table, rule in ((_PUBLISH, RULE_PACKAGE_PUBLISH), (_DEPLOY, RULE_DEPLOY)):
        sequences = table.get(name)
        if sequences is None:
            continue
        hit = _has_sequence(positionals, sequences)
        if hit is None and ("--prod",) in sequences and "--prod" in args:
            hit = ("--prod",)
        if hit is not None:
            return [Finding(rule, f"{name} {' '.join(hit)}")]
    if name in ("docker", "podman", "nerdctl") and ("--push" in args or "push" in positionals[:3]):
        return [Finding(RULE_PACKAGE_PUBLISH, f"{name} push")]
    if name in ("gradle", "gradlew") and any(
        a.lower().startswith("publish") or a == "uploadArchives" for a in positionals
    ):
        return [Finding(RULE_PACKAGE_PUBLISH, f"{name} publish")]
    return []


# --- git ------------------------------------------------------------------------------


def _git_subcommand(args: tuple[str, ...]) -> list[str]:
    """Return the words from the git subcommand on, global options removed."""
    position = 0
    while position < len(args):
        arg = args[position]
        if arg in _GIT_VALUE_OPTIONS:
            position += 2
        elif arg.startswith("-"):
            position += 1
        else:
            return list(args[position:])
    return []


def _git_options(args: tuple[str, ...]) -> list[Finding]:
    """Findings for git's own options: one-shot configuration and directories."""
    found: list[Finding] = []
    position = 0
    while position < len(args):
        arg = args[position]
        if not arg.startswith("-"):
            break
        option, _, inline = arg.partition("=")
        value = inline
        if option in _GIT_VALUE_OPTIONS and "=" not in arg:
            value = args[position + 1] if position + 1 < len(args) else ""
            position += 1
        elif arg.startswith("-c") and not arg.startswith("--") and len(arg) > 2:  # noqa: PLR2004
            option, value = "-c", arg[2:]
        position += 1
        if option in ("-c", "--config-env"):
            key = value.split("=", 1)[0].lower()
            if key not in _GIT_HARMLESS_CONFIG:
                found.append(
                    _not_understood(f"git {option} {key} changes what the git command does")
                )
        elif option in ("-C", "--work-tree"):
            protected = host_executed(value, directories=True)
            if protected is not None:
                found.append(
                    Finding(RULE_HOST_EXECUTED_FILE, f"git {option} enters {value} ({protected})")
                )
    return found


def _git(args: tuple[str, ...]) -> list[Finding]:
    options = _git_options(args)
    rest = _git_subcommand(args)
    if not rest:
        return options
    return [*options, *_git_command(rest)]


def _git_command(rest: list[str]) -> list[Finding]:
    words = [rest[0], *_positionals(tuple(rest[1:]))]
    for sequence in sorted(_GIT_REMOTE_WRITE):
        if tuple(words[: len(sequence)]) == sequence:
            return [Finding(RULE_GIT_REMOTE_WRITE, f"git {' '.join(sequence)}")]
    for sequence in sorted(_GIT_CONFIG_CHANGES):
        if tuple(words[: len(sequence)]) == sequence:
            return [
                Finding(RULE_HOST_EXECUTED_FILE, f"git {' '.join(sequence)} changes git config")
            ]
    if rest[0] == "config" and _git_config_writes(rest[1:]):
        return [Finding(RULE_HOST_EXECUTED_FILE, "git config changes git config")]
    if rest[0] in ("init", "clone") and any(a.startswith("--template") for a in rest[1:]):
        return [Finding(RULE_HOST_EXECUTED_FILE, f"git {rest[0]} --template installs hooks")]
    return []


def _git_config_writes(rest: list[str]) -> bool:
    if any(arg in _GIT_CONFIG_READ_FLAGS for arg in rest):
        return False
    positionals = _positionals(tuple(rest))
    if positionals and positionals[0] in _GIT_CONFIG_READ_VERBS:
        return False
    flags = {arg for arg in rest if arg.startswith("-")}
    scope = {"--global", "--system", "--local", "--worktree", "--file", "-f", "--show-origin"}
    kinds = {"--bool", "--int", "--path", "--type", "--null", "-z", "--show-scope", "--includes"}
    if flags - scope - kinds:
        return True  # --add, --unset, --edit, --replace-all, anything unknown
    values = [p for p in positionals if p not in ("set", "unset", "edit")]
    if len(values) != len(positionals):
        return True
    # `git config --file path name` reads: the option's value is not a second word.
    if flags & {"--file", "-f"}:
        values = values[1:]
    return len(values) > 1


# --- gh / glab / hub --------------------------------------------------------------------


def _forge(name: str, args: tuple[str, ...]) -> list[Finding]:  # noqa: PLR0911 - one exit per case
    words = _positionals(args)
    if not words:
        return []
    group = words[0]
    verb = words[1] if len(words) > 1 else None
    if group in _FORGE_READ_GROUPS:
        return []
    if group == "auth":
        if verb in (None, "status"):
            return []
        return [Finding(RULE_SECRET_USE, f"{name} auth {verb}")]
    if group == "api":
        method = _option_value(args, ("-X", "--method"))
        writes = (
            method.upper() not in _SAFE_METHODS
            if method is not None
            # `-f k=v`, `-fk=v`, `--field=k=v`, `--input f`: a field makes it a POST.
            else any(a.startswith(_API_FIELD_PREFIXES) for a in args)
        )
        return [Finding(RULE_FORGE_WRITE, f"{name} api (write)")] if writes else []
    if verb is None or verb in _FORGE_READ_VERBS:
        return []
    return [Finding(RULE_FORGE_WRITE, f"{name} {group} {verb}")]


def _hub(args: tuple[str, ...]) -> list[Finding]:
    words = _positionals(args)
    if words and words[0] in _HUB_WRITES:
        return [Finding(RULE_FORGE_WRITE, f"hub {words[0]}")]
    return []


def _option_value(args: tuple[str, ...], names: tuple[str, ...]) -> str | None:
    """Return the value of the first of ``names`` (``-X v``, ``-Xv``, ``--long=v``)."""
    for position, arg in enumerate(args):
        for option in names:
            if arg == option:
                return args[position + 1] if position + 1 < len(args) else ""
            if option.startswith("--") and arg.startswith(option + "="):
                return arg[len(option) + 1 :]
            if not option.startswith("--") and arg.startswith(option) and len(arg) > len(option):
                return arg[len(option) :]
    return None


# --- HTTP clients -----------------------------------------------------------------------


def url_host(url: str) -> str | None:
    """Return the lower-case host of an ``http``/``https`` URL, or ``None``.

    ``None`` also for anything a client might read differently from this parser:
    backslashes, whitespace, control characters, a missing host.
    """
    if any(char.isspace() or char == "\\" or not char.isprintable() for char in url):
        return None
    try:
        parts = urlsplit(url)
        host = parts.hostname
    except ValueError:
        return None
    if parts.scheme.lower() not in ("http", "https") or not host:
        return None
    return host.lower().rstrip(".")


def host_is_loopback(host: str) -> bool:
    """Whether ``host`` names this machine (``localhost``, ``127.0.0.0/8``, ``::1``)."""
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def host_matches(host: str, patterns: tuple[str, ...]) -> bool:
    """Whether ``host`` matches one of ``patterns``.

    A pattern is a host name (``api.example.com``) or ``*.example.com``, which
    matches every subdomain but not ``example.com`` itself. Matching ignores case.
    """
    host = host.lower().rstrip(".")
    for raw in patterns:
        pattern = raw.lower().rstrip(".")
        if pattern.startswith("*."):
            if host.endswith(pattern[1:]) and len(host) > len(pattern) - 1:
                return True
        elif host == pattern:
            return True
    return False


def _host_exempt(host: str | None, trusted: tuple[str, ...]) -> bool:
    return host is not None and (host_is_loopback(host) or host_matches(host, trusted))


def _http_finding(tool: str, what: str, targets: list[str]) -> Finding:
    where = ", ".join(targets) if targets else "an unknown host"
    return Finding(RULE_HTTP_WRITE, f"{tool} {what} to {where}")


def _curl(args: tuple[str, ...], trusted: tuple[str, ...]) -> list[Finding]:  # noqa: PLR0912, PLR0915 - curl's option forms
    method: str | None = None
    body = upload_or_mail = as_query = config = False
    not_understood: str | None = None
    targets: list[str] = []
    position = 0
    while position < len(args):
        arg = args[position]
        position += 1
        if arg.startswith("--"):
            option, _, inline = arg.partition("=")
            has_inline = "=" in arg
            takes = (
                option in _CURL_DATA_LONG
                or option in _CURL_MAIL_LONG
                or option in _CURL_HARMLESS_LONG_WITH_VALUE
                or option in ("--url", "--config")
            )
            value = inline
            if takes and not has_inline:
                value = args[position] if position < len(args) else ""
                position += 1
            if option == "--request":
                method = value
            elif option in _CURL_DATA_LONG:
                body = True
                upload_or_mail = upload_or_mail or option == "--upload-file"
            elif option in _CURL_MAIL_LONG:
                upload_or_mail = True
            elif option == "--get":
                as_query = True
            elif option == "--config":
                config = True
            elif option == "--url":
                targets.append(value)
            elif not takes and option not in _CURL_HARMLESS_FLAGS and option != "--get":
                # curl accepts any unique prefix of a long option (`--req`, `--dat`),
                # and this list is not all of curl: what is not known may write.
                not_understood = not_understood or option
            continue
        if arg.startswith("-") and len(arg) > 1:
            letters = arg[1:]
            for index, letter in enumerate(letters):
                if letter == "G":
                    as_query = True
                if letter not in _CURL_SHORT_WITH_VALUE:
                    continue
                value = letters[index + 1 :]
                if not value:
                    value = args[position] if position < len(args) else ""
                    position += 1
                if letter == "X":
                    method = value
                elif letter in _CURL_DATA_SHORT:
                    body = True
                    upload_or_mail = upload_or_mail or letter == "T"
                elif letter == "K":
                    config = True
                elif letter == "x":
                    # A proxy sees the whole request: it is a target too.
                    targets.append(value)
                break
            continue
        targets.append(arg)
    # A body is sent whatever `-X` says; only `-G` turns it into a query string.
    writes = (method is not None and method.upper() not in _SAFE_METHODS) or (body and not as_query)
    if not_understood is not None:
        return [_not_understood(f"curl {not_understood} is not an option this reader knows")]
    if not (writes or upload_or_mail or config):
        return []
    if any(target.lower().startswith(("smtp://", "smtps://")) for target in targets):
        return [Finding(RULE_EMAIL, "curl sends email")]
    hosts = [url_host(target) for target in targets]
    if targets and all(_host_exempt(host, trusted) for host in hosts):
        return []
    safe_with_body = method is not None and method.upper() in _SAFE_METHODS
    what = (
        "POST" if safe_with_body else method or ("upload" if upload_or_mail else "POST")
    ).upper()
    if config:
        what = "with a config file"
    return [_http_finding("curl", what, list(targets))]


def _wget(args: tuple[str, ...], trusted: tuple[str, ...]) -> list[Finding]:
    method = _option_value(args, ("--method",))
    body = any(arg == flag or arg.startswith(flag + "=") for arg in args for flag in _WGET_BODY)
    writes = method.upper() not in _SAFE_METHODS if method is not None else body
    if not writes:
        return []
    targets = _positionals(args)
    if targets and all(_host_exempt(url_host(target), trusted) for target in targets):
        return []
    urls = [target for target in targets if _URL.match(target)]
    return [_http_finding("wget", (method or "POST").upper(), urls)]


def _httpie(inv: Invocation, trusted: tuple[str, ...]) -> list[Finding]:
    words = _positionals(inv.args)
    method: str | None = None
    if words and words[0].upper() in _HTTP_METHODS:
        method = words[0].upper()
        words = words[1:]
    if not words:
        return []
    target, items = words[0], words[1:]
    has_body = (
        inv.piped
        or any(arg in _HTTPIE_BODY_FLAGS for arg in inv.args)
        or any(_HTTPIE_ITEM.match(item) for item in items)
    )
    writes = method not in _SAFE_METHODS if method is not None else has_body
    if not writes:
        return []
    url = target
    if url.startswith(":"):
        url = "localhost" + url
    if not _URL.match(url):
        url = ("https://" if inv.name in ("https", "xhs") else "http://") + url
    if _host_exempt(url_host(url), trusted):
        return []
    return [_http_finding(inv.name, method or "POST", [target])]


def _netcat(name: str, args: tuple[str, ...]) -> list[Finding]:
    if any(arg.startswith("-") and not arg.startswith("--") and "l" in arg for arg in args):
        return []
    if "--listen" in args:
        return []
    words = _positionals(args)
    if not words or host_is_loopback(words[0].lower()):
        return []
    return [Finding(RULE_REMOTE_SHELL, f"{name} connects to {words[0]}")]


# --- host-executed files ------------------------------------------------------------------


def _reads_only(name: str, args: tuple[str, ...]) -> bool:
    """Whether ``find`` or ``sed`` is used in a form that changes no file."""
    if name == "find":
        return not _FIND_ACTIONS.intersection(args)
    if name == "sed":
        return not any(
            arg.startswith("--in-place")
            or (arg.startswith("-") and not arg.startswith("--") and "i" in arg)
            for arg in args
        )
    return False


def _path_mentions(inv: Invocation) -> list[Finding]:
    """Findings for arguments of ``inv`` that name a host-executed file."""
    name, args = inv.name, inv.args
    if name in ("cd", "pushd"):
        candidates = args
        verb = "enters"
    elif name in WRAPPERS:
        # The inner command is reported as an invocation of its own; what is the
        # wrapper's alone is the directory it changes to (`env -C`, `sudo -D`).
        return _chdir_findings(name, args)
    elif (
        name in _READ_ONLY_COMMANDS
        or name in SHELLS
        or name in ("eval", "su")
        or _reads_only(name, args)
    ):
        return []
    elif name == "git":
        rest = _git_subcommand(args)
        if not rest or rest[0] not in _GIT_PATH_WRITERS:
            return []
        candidates = tuple(rest[1:])
        verb = "touches"
    else:
        candidates = args
        verb = "writes" if name in _TEE else "touches"
    texts = list(candidates)
    if is_interpreter(name):
        # `python - <<EOF ... EOF`: the program text is in the here-document.
        texts.extend(r.body for r in inv.redirects if r.body is not None)
    for arg in texts:
        found = host_executed_in_text(arg)
        if found is not None:
            shown = arg if len(arg) <= 80 else arg[:79] + "…"  # noqa: PLR2004 - display width
            return [Finding(RULE_HOST_EXECUTED_FILE, f"{verb} {shown} ({found})")]
    return []


def _chdir_findings(name: str, args: tuple[str, ...]) -> list[Finding]:
    """Findings for a wrapper's change-directory option that enters a protected place."""
    for position, arg in enumerate(args):
        option, _, inline = arg.partition("=")
        if option not in _CHDIR_OPTIONS:
            continue
        value = inline if "=" in arg else (args[position + 1] if position + 1 < len(args) else "")
        protected = host_executed(value, directories=True)
        if protected is not None:
            return [
                Finding(RULE_HOST_EXECUTED_FILE, f"{name} {option} enters {value} ({protected})")
            ]
    return []
