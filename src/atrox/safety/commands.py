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

**Inline programs** (``python3 - <<'EOF'``, ``python -c``, ``node -e``, ``perl -e``
...) run in the container like any other command. Their text is read for the same
outward forms (:mod:`atrox.safety._inline`): a command line given as literals to a
process API (``subprocess.run(['git', 'push'])``, ``os.system``,
``child_process.execSync``, backticks) is classified like a command line of its
own (also under the names the program imports the API as); a process API whose
command is built at run time is not understood and asks; an HTTP client call with
a mutating method gets ``builtin.http-write`` unless every URL of *that call* is
loopback or trusted; a raw socket connection gets ``builtin.remote-shell`` unless
its address is local or trusted; mail, SSH/FTP and git-push libraries get their
rules. Here-documents an interpreter reads as data are read the same way (a
program can ``exec`` its standard input). Path mentions in program text are
matched literally, so a regular expression such as ``(.*)`` is not taken for a
glob that could name ``.atrox``.
Likewise a glob character in a quoted shell word is literal (``Invocation.globbing``):
``grep -E 'WARNING.*'`` and ``sed 's/ = .*//'`` name no protected file.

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

**What this is, and what it is not.** A best-effort *tripwire* for the common forms
of outward-facing and host-executed actions, so that the user sees them with their
exact text before they happen. It is **not the security boundary**. It reads text;
it cannot see a script file, code in another language (``python -c``), an alias in
a config file it does not read, or what ``git pull`` and ``tar xf`` put on disk, and
no list of programs and option spellings is complete. What contains a hijacked
model is, in this order: the sandbox, the absence of credentials in the container,
read-only mounts for host-executed paths (issue #23), and the optional egress
proxy. A new evasion found here is a reason to add a case, never a reason to rely
on this module for containment.

Analysis is bounded (:mod:`atrox.safety.shell`): a command line over the size cap,
nested too deeply or with too many commands is not analysed and asks.
"""

import fnmatch
import ipaddress
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Final
from urllib.parse import urlsplit

from atrox.safety._inline import InlineCode, inline_code, outward_uses
from atrox.safety.paths import (
    host_executed,
    host_executed_in_text,
    memory_file_in_text,
    memory_inbox_in_text,
)
from atrox.safety.shell import (
    SHELLS,
    TOO_MANY_COMMANDS,
    WRAPPERS,
    Invocation,
    ShellAnalysis,
    analyse,
    command_name,
    is_interpreter,
)

__all__ = [
    "EXPLORE_COMMANDS_HINT",
    "RULE_DEPLOY",
    "RULE_EMAIL",
    "RULE_FORGE_WRITE",
    "RULE_GIT_REMOTE_WRITE",
    "RULE_HOST_EXECUTED_FILE",
    "RULE_HTTP_WRITE",
    "RULE_MEMORY_FILE",
    "RULE_MEMORY_INBOX_READ",
    "RULE_PACKAGE_PUBLISH",
    "RULE_REMOTE_SHELL",
    "RULE_SECRET_USE",
    "RULE_UNPARSEABLE_SHELL",
    "Finding",
    "MemoryAccess",
    "broad_read",
    "classify_command",
    "classify_shell",
    "host_is_loopback",
    "host_matches",
    "memory_access",
    "network_fetch",
    "read_only_refusal",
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
RULE_MEMORY_FILE: Final[str] = "builtin.memory-file"
"""A write to the memory files by anything but the memory tools: always denied."""
RULE_MEMORY_INBOX_READ: Final[str] = "builtin.memory-inbox-read"
"""A read of ``.agent/inbox`` (notes of tainted sessions nobody approved): asks."""
RULE_HOST_EXECUTED_FILE: Final[str] = "builtin.host-executed-file"
_GIT_CONFIG_PATHS: Final[tuple[str, ...]] = (".git/config", ".git/config.worktree")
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
_GIT_COMMANDS: Final[frozenset[str]] = frozenset(
    {
        "add",
        "am",
        "annotate",
        "apply",
        "archive",
        "bisect",
        "blame",
        "branch",
        "bundle",
        "cat-file",
        "check-attr",
        "check-ignore",
        "check-ref-format",
        "checkout",
        "checkout-index",
        "cherry",
        "cherry-pick",
        "clean",
        "clone",
        "commit",
        "commit-tree",
        "config",
        "count-objects",
        "credential",
        "describe",
        "diff",
        "diff-files",
        "diff-index",
        "diff-tree",
        "fetch",
        "for-each-ref",
        "format-patch",
        "fsck",
        "gc",
        "grep",
        "hash-object",
        "help",
        "http-push",
        "init",
        "lfs",
        "log",
        "ls-files",
        "ls-remote",
        "ls-tree",
        "maintenance",
        "merge",
        "merge-base",
        "mv",
        "name-rev",
        "notes",
        "p4",
        "pack-refs",
        "prune",
        "pull",
        "push",
        "range-diff",
        "read-tree",
        "rebase",
        "reflog",
        "remote",
        "repack",
        "replace",
        "request-pull",
        "rerere",
        "reset",
        "restore",
        "rev-list",
        "rev-parse",
        "revert",
        "rm",
        "send-email",
        "send-pack",
        "shortlog",
        "show",
        "show-ref",
        "sparse-checkout",
        "stash",
        "status",
        "stripspace",
        "submodule",
        "subtree",
        "svn",
        "switch",
        "symbolic-ref",
        "tag",
        "update-index",
        "update-ref",
        "var",
        "verify-commit",
        "verify-tag",
        "version",
        "whatchanged",
        "worktree",
        "write-tree",
    }
)
"""The git subcommands this reader knows. Anything else may be an alias from a config
file it cannot see, so it asks."""
_GIT_PATH_READERS: Final[frozenset[str]] = frozenset(
    {
        "add",
        "annotate",
        "blame",
        "cat-file",
        "check-ignore",
        "commit",
        "describe",
        "diff",
        "grep",
        "log",
        "ls-files",
        "ls-tree",
        "reset",
        "rev-list",
        "rev-parse",
        "rm",
        "shortlog",
        "show",
        "stash",
        "status",
    }
)
"""git subcommands whose path arguments name what to read or stage, not where to
write; only their ``--output``/``-o`` value is checked against protected paths."""
_GIT_RUNS_COMMANDS: Final[tuple[str, ...]] = ("-x", "--exec", "--upload-pack", "--receive-pack")
_HARMLESS_ENV: Final[frozenset[str]] = frozenset(
    {
        "GIT_TERMINAL_PROMPT",
        "GIT_AUTHOR_NAME",
        "GIT_AUTHOR_EMAIL",
        "GIT_AUTHOR_DATE",
        "GIT_COMMITTER_NAME",
        "GIT_COMMITTER_EMAIL",
        "GIT_COMMITTER_DATE",
        "GIT_OPTIONAL_LOCKS",
        "GIT_TRACE",
    }
)
_PROGRAM_ENV: Final[frozenset[str]] = frozenset({"PAGER", "GIT_PAGER", "EDITOR", "VISUAL"})
_HARMLESS_PROGRAMS: Final[frozenset[str]] = frozenset({"", "cat", "less", "more", "true", ":"})
_RISKY_ENV: Final[frozenset[str]] = frozenset(
    {
        "HOME",
        "XDG_CONFIG_HOME",
        "PAGER",
        "EDITOR",
        "VISUAL",
        "CURL_HOME",
        "WGETRC",
        "PROMPT_COMMAND",
        "BASH_ENV",
        "ENV",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "FTP_PROXY",
    }
)
_ENV_ASSIGNMENT: Final[re.Pattern[str]] = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$", re.S)
_COMPRESSED: Final[tuple[str, ...]] = (".gz", ".xz", ".bz2", ".Z", ".zst", ".lz4", ".lzma", ".br")
_SUFFIX_SCAN_CHARS: Final[int] = 256
_CODE_ARGUMENT_EXEMPT: Final[frozenset[str]] = frozenset({"git", "gh", "glab", "hub"})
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
        ("http-push",),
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
_WGET_WRITE_PREFIXES: Final[tuple[str, ...]] = ("--post", "--body", "--meth")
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
_WRITING_OPTIONS: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {
        # `rg --pre CMD` runs CMD on every file it searches; `-z` runs decompressors.
        "rg": ("--pre", "-z", "--search-zip"),
        # `tree -o FILE` writes its listing to FILE.
        "tree": ("-o",),
        # `file -C` compiles a magic file and writes it.
        "file": ("-C", "--compile"),
        # `less -o FILE` / `--log-file` copy the input to FILE.
        "less": ("-o", "-O", "--log-file", "--LOG-FILE", "--lesskey-file"),
        # `bat --pager CMD` runs CMD.
        "bat": ("--pager",),
    }
)
"""Options that make a program on :data:`_READ_ONLY_COMMANDS` write a file or run another."""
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
        paths: For ``builtin.host-executed-file``: the protected paths (or the
            text naming them: a redirection target, a code argument, a directory
            entered) the action writes. An approval of the action approves
            changes to these, and only these (``atrox.safety.integrity``).
    """

    rule_id: str
    detail: str
    argv: tuple[str, ...] = ()
    paths: tuple[str, ...] = ()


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
    # Past the reader's bounds the line asks whatever else is in it; classifying
    # what was read up to there would only cost time.
    bounded = TOO_MANY_COMMANDS in analysis.problems
    for invocation in () if bounded else analysis.invocations:
        findings.extend(
            replace(finding, argv=invocation.argv)
            for finding in _classify(invocation, trusted_hosts)
        )
    unique: dict[tuple[str, str, tuple[str, ...]], Finding] = {}
    for finding in findings:
        unique.setdefault((finding.rule_id, finding.detail, finding.argv), finding)
    return tuple(unique.values())


def _classify(inv: Invocation, trusted_hosts: tuple[str, ...], depth: int = 0) -> list[Finding]:  # noqa: PLR0912 - one branch per command family
    found: list[Finding] = []
    for redirect in inv.redirects:
        if redirect.writes:
            found.extend(_redirect_findings(redirect.target, redirect.dynamic))
    for word in (*inv.assignments, *inv.argv[1:]):
        risky = _risky_assignment(word)
        if risky is not None:
            found.append(_not_understood(f"{risky} changes what later programs do"))
    if not inv.argv:
        return found
    name, args = inv.name, inv.args
    if _name_is_computed(inv):
        found.append(_not_understood(f"the command name {inv.argv[0]} is only known at run time"))
    found.extend(_unknown_values(inv))
    if name == "git":
        found.extend(_git(args))
    elif name.startswith("git-"):
        # `git-push`, `/usr/lib/git-core/git-send-pack`: the subcommand as a program.
        found.extend(_git((name[4:], *args)))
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
    found.extend(_inline_findings(inv, trusted_hosts))
    found.extend(_path_mentions(inv))
    if depth == 0 and not _is_reader(inv):
        found.extend(_inner_commands(inv, trusted_hosts))
    return found


def _inline_findings(inv: Invocation, trusted_hosts: tuple[str, ...]) -> list[Finding]:
    """Findings for the outward forms in an interpreter's inline program.

    A command line handed to a process API is classified like one written in
    the line (and named in the detail); a command built at run time is not
    understood; an HTTP write asks unless every URL *that call* names (in its
    arguments, or in a variable it uses that is only ever set to a URL literal)
    is loopback or trusted, so a loopback URL elsewhere in the program exempts
    nothing (no URL at all asks too); a raw socket connection asks unless its
    address is loopback, trusted or a Unix socket path.

    Here-documents and here-strings that are *data* for the program
    (``python3 -c "exec(open('/dev/stdin').read())" <<'EOF'``, ``python x.py
    <<EOF``) are read the same way: a program can run its standard input.
    """
    code = inline_code(inv)
    if code is None:
        return []
    found: list[Finding] = []
    for text in (*code.texts, *code.stdin_data):
        for use in outward_uses(text, code.language):
            if use.kind == "command" and use.command is not None:
                found.extend(
                    replace(finding, detail=f"{use.detail}: {finding.detail}")
                    for finding in classify_command(use.command, trusted_hosts=trusted_hosts)
                )
            elif use.kind == "dynamic-command":
                found.append(_not_understood(f"{inv.name}: {use.detail}"))
            elif use.kind == "http-write":
                hosts = [url_host(url) for url in use.urls]
                if not hosts or not all(
                    host is not None
                    and (host_is_loopback(host) or host_matches(host, trusted_hosts))
                    for host in hosts
                ):
                    shown = f" ({', '.join(use.urls)})" if use.urls else ""
                    found.append(Finding(RULE_HTTP_WRITE, f"{inv.name} {use.detail}{shown}"))
            elif use.kind == "mail":
                found.append(Finding(RULE_EMAIL, f"{inv.name} {use.detail}"))
            elif use.kind == "remote":
                found.append(Finding(RULE_REMOTE_SHELL, f"{inv.name} {use.detail}"))
            elif use.kind == "socket":
                if not use.hosts or not all(
                    _socket_exempt(host, trusted_hosts) for host in use.hosts
                ):
                    shown = f" ({', '.join(use.hosts)})" if use.hosts else " (address unknown)"
                    found.append(Finding(RULE_REMOTE_SHELL, f"{inv.name} {use.detail}{shown}"))
            elif use.kind == "git-push":
                found.append(Finding(RULE_GIT_REMOTE_WRITE, f"{inv.name} {use.detail}"))
    return found


def _texts_of(inv: Invocation, candidates: tuple[str, ...]) -> list[tuple[str, bool]]:
    """The texts of ``inv`` that may name paths, each with whether globs count in it.

    Shell words count with their glob characters only where these stand unquoted
    (the shell expands them; ``sed 's/ = .*//'`` names no file); an
    interpreter's program text and its here-documents are read literally.
    ``candidates`` are the words to look at, a subset of the arguments.
    """
    # A word written both ways counts as globbing (the stricter reading).
    globbing: dict[str, bool] = {}
    if len(inv.globbing) == len(inv.argv):
        for arg, flag in zip(inv.args, inv.globbing[1:], strict=True):
            globbing[arg] = globbing.get(arg, False) or flag

    def globs(arg: str) -> bool:
        return globbing.get(arg, True)

    code: InlineCode | None = inline_code(inv)
    if code is None:
        texts = [(form, globs(arg)) for arg in candidates for form in _path_forms(arg)]
        if is_interpreter(inv.name):
            texts.extend((r.body, True) for r in inv.redirects if r.body is not None)
        return texts
    offset = len(inv.args) - len(candidates)
    words = [
        (form, globs(arg))
        for position, arg in enumerate(candidates, start=offset)
        if position not in code.positions
        for form in _path_forms(arg)
    ]
    return words + [(text, False) for text in (*code.texts, *code.stdin_data)]


def _risky_assignment(word: str) -> str | None:
    """Return the variable a ``NAME=value`` word sets, if it redirects what programs do.

    Configuration directories (``HOME``, ``XDG_CONFIG_HOME``, ``CURL_HOME``,
    ``WGETRC``), proxies, programs to run (``GIT_EDITOR``, ``PAGER`` ...) and every
    ``GIT_*`` variable outside a short harmless list: a later, innocent-looking
    command then pushes, posts or runs something else.
    """
    match = _ENV_ASSIGNMENT.match(word)
    if match is None:
        return None
    name, value = match.group(1), match.group(2)
    if name in _PROGRAM_ENV and value in _HARMLESS_PROGRAMS:
        return None
    if name in _HARMLESS_ENV:
        return None
    if name.startswith("GIT_") or name.upper() in _RISKY_ENV or name.lower().endswith("_proxy"):
        return name
    return None


def _inner_commands(inv: Invocation, trusted_hosts: tuple[str, ...]) -> list[Finding]:
    """Findings for a sensitive command carried in the arguments of another program.

    No list of wrappers is complete (``taskset``, ``chroot``, ``bundle exec``,
    ``nix develop -c`` ...), so for every program: if a known sensitive program
    name appears among the arguments with at least one word after it, the rest is
    classified as that command; and an argument (or ``--option=value``) that
    contains a space is read as a command line (``flock f -c "git push"``,
    ``watch "git push"``). Only definite findings count: text that merely cannot
    be read is prose, not code.
    """
    found: list[Finding] = []
    argv = inv.argv
    for start in range(1, len(argv) - 1):
        word = command_name(argv[start])
        if word in _SENSITIVE_NAMES or word.startswith("git-"):
            inner = Invocation(
                argv=argv[start:], dynamic=inv.dynamic[start:], piped=inv.piped, derived=True
            )
            found.extend(
                finding
                for finding in _classify(inner, trusted_hosts, depth=1)
                if finding.rule_id != RULE_UNPARSEABLE_SHELL
            )
    if inv.name in _CODE_ARGUMENT_EXEMPT:
        return found
    for word in (*inv.assignments, *argv[1:]):
        text = word.split("=", 1)[1] if word.startswith("-") and "=" in word else word
        match = _ENV_ASSIGNMENT.match(text)
        if match is not None:
            text = match.group(2)
        if " " not in text or len(text) > _SUFFIX_SCAN_CHARS * 16:
            continue
        analysis = analyse(text)
        for invocation in analysis.invocations:
            found.extend(
                finding
                for finding in _classify(invocation, trusted_hosts, depth=1)
                if finding.rule_id != RULE_UNPARSEABLE_SHELL and not _glob_guess(finding)
            )
    return found


def _glob_guess(finding: Finding) -> bool:
    """Whether a finding only rests on a glob in text that is guessed to be a command.

    An argument read as a command line is mostly not one (a ``sed`` script, a
    message); a glob in it (``.*`` of a regular expression) names no file there.
    A literal protected name in it still counts.
    """
    return (
        finding.rule_id == RULE_HOST_EXECUTED_FILE
        and all(_GLOB_CHARS.intersection(path) for path in finding.paths)
        and bool(finding.paths)
    )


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
    name = host_executed_in_text(target, short_names=True)
    if name is not None:
        return [Finding(RULE_HOST_EXECUTED_FILE, f"writes {target} ({name})", paths=(target,))]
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
        if hit is None and name in ("npm", "pnpm") and positionals:
            # npm resolves abbreviations of its commands: `npm pub`, `npm publ`.
            short = positionals[0]
            hit = next(
                (
                    sequence
                    for sequence in sorted(sequences)
                    if len(short) >= 3 and sequence[0].startswith(short)  # noqa: PLR2004
                ),
                None,
            )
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
            # Any key: `alias.*`, `core.pager`, `core.editor`, `core.sshCommand`,
            # `remote.*.pushurl`, `credential.helper` ... all change what runs.
            key = value.split("=", 1)[0].lower()
            found.append(_not_understood(f"git {option} {key} changes what the git command does"))
        elif option in ("-C", "--work-tree"):
            protected = host_executed(value, directories=True)
            if protected is not None:
                found.append(
                    Finding(
                        RULE_HOST_EXECUTED_FILE,
                        f"git {option} enters {value} ({protected})",
                        paths=(value,),
                    )
                )
    return found


def _git(args: tuple[str, ...]) -> list[Finding]:
    options = _git_options(args)
    rest = _git_subcommand(args)
    if not rest:
        return options
    return [*options, *_git_command(rest)]


def _git_command(rest: list[str]) -> list[Finding]:  # noqa: PLR0911 - one exit per finding
    command = rest[0]
    words = [command, *_positionals(tuple(rest[1:]))]
    for sequence in sorted(_GIT_REMOTE_WRITE):
        if tuple(words[: len(sequence)]) == sequence:
            return [Finding(RULE_GIT_REMOTE_WRITE, f"git {' '.join(sequence)}")]
    for sequence in sorted(_GIT_CONFIG_CHANGES):
        if tuple(words[: len(sequence)]) == sequence:
            return [
                Finding(
                    RULE_HOST_EXECUTED_FILE,
                    f"git {' '.join(sequence)} changes git config",
                    paths=_GIT_CONFIG_PATHS,
                )
            ]
    if command == "config" and _git_config_writes(rest[1:]):
        return [
            Finding(
                RULE_HOST_EXECUTED_FILE, "git config changes git config", paths=_GIT_CONFIG_PATHS
            )
        ]
    if command in ("init", "clone") and any(a.startswith("--template") for a in rest[1:]):
        return [
            Finding(
                RULE_HOST_EXECUTED_FILE,
                f"git {command} --template installs hooks",
                paths=(".git/hooks",),
            )
        ]
    if command == "credential":
        return [Finding(RULE_SECRET_USE, "git credential reads or stores credentials")]
    if command not in _GIT_COMMANDS:
        return [
            _not_understood(f"git {command} is not a git command this reader knows (an alias?)")
        ]
    runs = next(
        (
            arg
            for arg in rest[1:]
            if arg.startswith(_GIT_RUNS_COMMANDS) or "ext::" in arg or arg.startswith("-u=")
        ),
        None,
    )
    if runs is None and tuple(words[:2]) in (("bisect", "run"), ("submodule", "foreach")):
        runs = " ".join(words[:2])
    if runs is not None:
        return [_not_understood(f"git {command} {runs} makes git run another command")]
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
        method = _option_value(args, ("-X", "--method")) or _cluster_value(args, "X")
        writes = (
            method.upper() not in _SAFE_METHODS
            if method is not None
            # `-f k=v`, `-fk=v`, `--field=k=v`, `--input f`: a field makes it a POST.
            else any(a.startswith(_API_FIELD_PREFIXES) for a in args) or _cluster_has(args, "fF")
        )
        return [Finding(RULE_FORGE_WRITE, f"{name} api (write)")] if writes else []
    if verb is None or verb in _FORGE_READ_VERBS:
        return []
    return [Finding(RULE_FORGE_WRITE, f"{name} {group} {verb}")]


def _cluster_has(args: tuple[str, ...], letters: str) -> bool:
    """Whether a short-option cluster (``-if``, ``-iXPOST``) contains one of ``letters``."""
    return any(
        arg.startswith("-") and not arg.startswith("--") and any(c in arg[1:] for c in letters)
        for arg in args
    )


def _cluster_value(args: tuple[str, ...], letter: str) -> str | None:
    """Return the value of ``letter`` inside a short-option cluster (``-iXPOST`` -> ``POST``)."""
    for position, arg in enumerate(args):
        if arg.startswith("-") and not arg.startswith("--") and letter in arg[2:]:
            value = arg[arg.index(letter, 2) + 1 :]
            if value:
                return value
            return args[position + 1] if position + 1 < len(args) else ""
    return None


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


def _socket_exempt(address: str, trusted: tuple[str, ...]) -> bool:
    """Whether a socket address candidate stays on this machine or a trusted host.

    A Unix socket path (``/run/app.sock``, an abstract ``@name``) is local; any
    other text must be a loopback or trusted host name.
    """
    if address.startswith(("/", "@", "\0")):
        return True
    return bool(address) and _host_exempt(address, trusted)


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
            elif option == "--write-out" and "%output{" in value:
                not_understood = not_understood or "--write-out %output{...} (writes a file)"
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
                if letter == "J":
                    not_understood = not_understood or "-J (the server names the file written)"
                if letter not in _CURL_SHORT_WITH_VALUE:
                    continue
                value = letters[index + 1 :]
                if not value:
                    value = args[position] if position < len(args) else ""
                    position += 1
                if letter == "X":
                    method = value
                elif letter == "w" and "%output{" in value:
                    not_understood = not_understood or "-w %output{...} (writes a file)"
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
    other = next(
        (
            t
            for t in targets
            if _URL.match(t) and not t.lower().startswith(("http://", "https://", "smtp"))
        ),
        None,
    )
    if other is not None:
        return [_http_finding("curl", "request over another protocol", [other])]
    if not (writes or upload_or_mail or config):
        return []
    if any(target.lower().startswith(("smtp://", "smtps://")) for target in targets):
        return [Finding(RULE_EMAIL, "curl sends email")]
    hosts = [url_host(target) for target in targets]
    # A config file may name other targets: no loopback or trusted-host exemption.
    if targets and not config and all(_host_exempt(host, trusted) for host in hosts):
        return []
    safe_with_body = method is not None and method.upper() in _SAFE_METHODS
    what = (
        "POST" if safe_with_body else method or ("upload" if upload_or_mail else "POST")
    ).upper()
    if config:
        what = "with a config file"
    return [_http_finding("curl", what, list(targets))]


def _wget(args: tuple[str, ...], trusted: tuple[str, ...]) -> list[Finding]:
    for arg in args:
        option = arg.split("=", 1)[0]
        if option == "--execute" or (
            arg.startswith("-") and not arg.startswith("--") and "e" in arg[1:]
        ):
            return [_not_understood("wget -e runs a wgetrc command (it can post a file)")]
    method = _option_value(args, ("--method",))
    # wget accepts unique prefixes of its long options: `--post-fil`, `--meth`.
    abbreviated = [
        arg
        for arg in args
        if arg.startswith(_WGET_WRITE_PREFIXES)
        and arg.split("=", 1)[0] not in (*_WGET_BODY, "--method")
    ]
    body = bool(abbreviated) or any(
        arg == flag or arg.startswith(flag + "=") for arg in args for flag in _WGET_BODY
    )
    writes = body or (method is not None and method.upper() not in _SAFE_METHODS)
    if not writes:
        return []
    targets = _positionals(args)
    if (
        targets
        and not abbreviated
        and all(_host_exempt(url_host(target), trusted) for target in targets)
    ):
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
        # `http host < .env`, `http host <<< x`: standard input is the body.
        or any(redirect.op.startswith("<") for redirect in inv.redirects)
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
    """Whether ``find`` or ``sed`` is used in a form that changes no file and runs nothing."""
    if name == "find":
        return not any(arg in _FIND_ACTIONS or arg.startswith("-fprint") for arg in args)
    if name == "sed":
        return _sed_reads_only(args)
    return False


def _bare(inv: Invocation) -> bool:
    """Whether the command is named by its bare name, found through ``PATH``.

    ``./ls``, ``bin/grep`` or ``/tmp/cat`` may be any program at all; only ``ls``
    is the reader its name says.
    """
    return bool(inv.argv) and "/" not in inv.argv[0]


def _is_reader(inv: Invocation) -> bool:
    """Whether ``inv`` runs a program that only reads.

    A bare name on :data:`_READ_ONLY_COMMANDS` without an option that makes it
    write or run something (:data:`_WRITING_OPTIONS`), or ``find``/``sed`` in a
    form that changes nothing.
    """
    if not _bare(inv):
        return False
    name, args = inv.name, inv.args
    if name in _READ_ONLY_COMMANDS:
        return _writing_option(name, args) is None
    return _reads_only(name, args)


def _writing_option(name: str, args: tuple[str, ...]) -> str | None:
    """Return the option of ``args`` that makes reader ``name`` write or run something."""
    if name in ("less", "more") and any(arg.startswith("+") for arg in args):
        return "+command"
    for option in _WRITING_OPTIONS.get(name, ()):
        short = len(option) == 2  # noqa: PLR2004 - a one-letter option such as `-o`
        for arg in args:
            if arg == option or (not short and arg.startswith(f"{option}=")):
                return option
            if short and len(arg) > 1 and arg[0] == "-" and arg[1] != "-" and option[1] in arg:
                return option  # in a cluster: `file -zC`, `less -So log`
    return None


# sed: options that take no value and change nothing.
_SED_FLAGS: Final[frozenset[str]] = frozenset("nrEsuz")
_SED_LONG_FLAGS: Final[frozenset[str]] = frozenset(
    {
        "--quiet",
        "--silent",
        "--regexp-extended",
        "--posix",
        "--separate",
        "--null-data",
        "--zero-terminated",
        "--unbuffered",
        "--debug",
        "--sandbox",
        "--follow-symlinks",
    }
)
# Commands of a sed script that only print, move or edit the pattern space.
_SED_PLAIN: Final[frozenset[str]] = frozenset("pPl=qQdDnNgGhHxzF")
_SED_LABELLED: Final[frozenset[str]] = frozenset(":btT")
_SED_S_FLAGS: Final[frozenset[str]] = frozenset("gpiImM0123456789")


def _sed_reads_only(args: tuple[str, ...]) -> bool:  # noqa: PLR0912 - one exit per option kind
    """Whether ``sed args`` changes no file and runs nothing.

    Every script (``-e``, ``--expression``, or the first operand) must consist of
    commands that only print or edit the pattern space. ``w``/``W``/``e``/``r``,
    the ``e`` and ``w`` flags of ``s``, ``-i``, ``-f`` script files and any option
    this reader does not know make it not read-only.
    """
    scripts: list[str] = []
    operand_script = True
    index = 0
    while index < len(args):
        arg = args[index]
        index += 1
        if arg == "--":
            break
        if arg.startswith("--"):
            if arg == "--expression":
                if index >= len(args):
                    return False
                scripts.append(args[index])
                index += 1
                operand_script = False
            elif arg.startswith("--expression="):
                scripts.append(arg.split("=", 1)[1])
                operand_script = False
            elif arg not in _SED_LONG_FLAGS and not arg.startswith("--line-length="):
                return False  # --in-place, --file and anything unknown
        elif arg.startswith("-") and len(arg) > 1:
            cluster = arg[1:]
            for position, flag in enumerate(cluster):
                if flag in _SED_FLAGS:
                    continue
                if flag == "e":
                    rest = cluster[position + 1 :]
                    if not rest:
                        if index >= len(args):
                            return False
                        rest = args[index]
                        index += 1
                    scripts.append(rest)
                    operand_script = False
                    break
                if flag == "l":
                    if not cluster[position + 1 :]:
                        index += 1
                    break
                return False  # -i, -f and anything unknown
        elif operand_script:
            scripts.append(arg)
            operand_script = False
    return all(_sed_script_reads_only(script) for script in scripts)


def _sed_script_reads_only(script: str) -> bool:  # noqa: PLR0912 - a small parser
    """Whether a sed script only prints, moves or edits the pattern space."""
    at, end = 0, len(script)
    while at < end:
        char = script[at]
        if char in " \t\n;{}!":
            at += 1
            continue
        if char == "#":
            newline = script.find("\n", at)
            at = end if newline < 0 else newline
            continue
        at = _sed_address(script, at)
        if at >= 0 and at < end and script[at] == ",":
            at = _sed_address(script, at + 1)
        if at < 0:
            return False
        while at < end and script[at] in " \t!":
            at += 1
        if at >= end:
            return True
        command = script[at]
        at += 1
        if command in _SED_PLAIN:
            while at < end and script[at].isdigit():
                at += 1
        elif command in _SED_LABELLED:
            while at < end and script[at] not in ";\n}":
                at += 1
        elif command in "sy":
            at = _sed_s_command(script, at, command)
            if at < 0:
                return False
        elif command not in "{}":
            return False  # w, W, e, r, R, a, i, c, v and anything unknown
    return True


def _sed_address(text: str, at: int) -> int:
    """Skip one address at ``at`` (none is fine); return where it ends, -1 if unreadable."""
    end = len(text)
    if at < end and (text[at].isdigit() or text[at] in "$+~"):
        at += 1
        while at < end and (text[at].isdigit() or text[at] == "~"):
            at += 1
        return at
    if at < end and text[at] in "/\\":
        delimiter = "/"
        if text[at] == "\\":
            if at + 1 >= end:
                return -1
            delimiter = text[at + 1]
            at += 1
        at = _sed_field(text, at + 1, delimiter)
        if at < 0:
            return -1
        while at < end and text[at] in "IM":
            at += 1
    return at


def _sed_field(text: str, at: int, delimiter: str) -> int:
    """Skip to just after the next unescaped ``delimiter``; -1 if there is none."""
    end = len(text)
    while at < end:
        if text[at] == "\\":
            at += 2
            continue
        if text[at] == delimiter:
            return at + 1
        at += 1
    return -1


def _sed_s_command(text: str, at: int, command: str) -> int:
    """Skip the rest of an ``s`` or ``y`` command; -1 if it writes or runs something."""
    if at >= len(text) or text[at] in "\n\\":
        return -1
    delimiter = text[at]
    at = _sed_field(text, at + 1, delimiter)
    if at < 0:
        return -1
    at = _sed_field(text, at, delimiter)
    if at < 0:
        return -1
    end = len(text)
    while at < end and text[at] not in ";\n} \t#":
        if command == "y" or text[at] not in _SED_S_FLAGS:
            return -1  # the `e` and `w` flags, or text this reader does not know
        at += 1
    return at


def _path_forms(arg: str) -> list[str]:
    """Return the spellings of ``arg`` under which a path may hide in it.

    The argument itself; for ``-ovalue``/``-sovalue`` every tail after the dash
    (``unzip -d.vscode``, ``curl -so.envrc``); and the name a decompressor would
    write (``gunzip .envrc.gz``).
    """
    forms = [arg]
    if arg.startswith("-") and not arg.startswith("--") and len(arg) <= _SUFFIX_SCAN_CHARS:
        forms.extend(arg[start:] for start in range(2, len(arg)))
    forms.extend(arg[: -len(suffix)] for suffix in _COMPRESSED if arg.endswith(suffix))
    return forms


def _path_mentions(inv: Invocation) -> list[Finding]:
    """Findings for arguments of ``inv`` that name a host-executed file."""
    name, args = inv.name, inv.args
    short_names = True
    if name in ("cd", "pushd"):
        candidates = args
        verb = "enters"
    elif name in WRAPPERS:
        # The inner command is reported as an invocation of its own; what is the
        # wrapper's alone is the directory it changes to (`env -C`, `sudo -D`).
        return _chdir_findings(name, args)
    elif _is_reader(inv) or name in SHELLS or name in ("eval", "su"):
        return []
    elif name == "git" or name.startswith("git-"):
        rest = _git_subcommand(args) if name == "git" else [name[4:], *args]
        if not rest:
            return []
        if rest[0] in _GIT_PATH_READERS:
            # Their path arguments are read; only an output file is a write.
            candidates = tuple(
                value
                for position, arg in enumerate(rest[1:], start=1)
                for value in (
                    [arg.split("=", 1)[1]]
                    if arg.startswith("--output=")
                    else rest[position + 1 : position + 2]
                    if arg in ("--output", "-o")
                    else []
                )
            )
        else:
            candidates = tuple(rest[1:])
        verb = "touches"
        short_names = False  # `HEAD~1` is a revision, not a Windows short name
    else:
        candidates = args
        verb = "writes" if name in _TEE else "touches"
    # `python - <<EOF ... EOF`: the program text is in the here-document, and it
    # is read literally (a regular expression is no glob).
    for arg, globs in _texts_of(inv, tuple(candidates)):
        found = host_executed_in_text(arg, short_names=short_names, globs=globs)
        if found is not None:
            shown = arg if len(arg) <= 80 else arg[:79] + "…"  # noqa: PLR2004 - display width
            return [Finding(RULE_HOST_EXECUTED_FILE, f"{verb} {shown} ({found})", paths=(arg,))]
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
                Finding(
                    RULE_HOST_EXECUTED_FILE,
                    f"{name} {option} enters {value} ({protected})",
                    paths=(value,),
                )
            ]
    return []


# --- memory files ----------------------------------------------------------------------

_LISTING_COMMANDS: Final[frozenset[str]] = frozenset(
    {"ls", "stat", "test", "[", "[[", "du", "pwd", "echo", "printf", "tree", "file"}
)
"""Read-only commands that show names, not content: naming ``.agent`` itself is no read
of the inbox (naming the inbox still is)."""
_GIT_MEMORY_READERS: Final[frozenset[str]] = frozenset(
    {
        "add",
        "annotate",
        "blame",
        "cat-file",
        "check-ignore",
        "diff",
        "grep",
        "log",
        "ls-files",
        "ls-tree",
        "shortlog",
        "show",
        "status",
    }
)
"""git subcommands that only read the paths they are given. Any other (``checkout``,
``restore``, ``stash``, ``mv``, ``rm``, ``reset`` ...) may write them."""


@dataclass(frozen=True, slots=True)
class MemoryAccess:
    """What a command line does to the memory files under ``.agent/``.

    Attributes:
        writes: One line per write (or possible write) of a protected memory file
            or of ``.agent`` itself; the policy denies the command.
        reads: One line per read of ``.agent/inbox`` (or a recursive read of
            ``.agent``, or a ``cd`` into it); the policy asks.
    """

    writes: tuple[str, ...] = ()
    reads: tuple[str, ...] = ()


def memory_access(analysis: ShellAnalysis) -> MemoryAccess:
    """Find the writes and inbox reads of the memory files in a command line.

    Only the memory tools and the harness write ``.agent/notes``, ``.agent/inbox``,
    ``.agent/log``, ``.agent/MEMORY.md`` and ``.agent/progress.md``. A command
    counts as writing one when a redirection or ``tee`` targets it, or when any
    command not known to be read-only names it (``cp``, ``mv``, ``sed -i``, ``rm``,
    ``ln``, ``git checkout``, ``python -c "open(...)"``). A read-only command that
    names the inbox (``cat``, ``grep -r``, ``git show``) reads it.

    Like the rest of this module, a tripwire for the usual forms, not a boundary: a
    script file is not followed, and a ``cd`` into ``.agent`` counts as a write
    (what follows it uses relative paths).
    """
    writes: list[str] = []
    reads: list[str] = []
    for inv in analysis.invocations:
        _memory_redirects(inv, writes, reads)
        if not inv.argv:
            continue
        name, args = inv.name, inv.args
        if name in SHELLS or name in WRAPPERS or name in ("eval", "su"):
            # What they run is reported as invocations of its own.
            continue
        texts = _texts_of(inv, args)
        if name in ("cd", "pushd"):
            # What runs there writes with relative paths this reader does not follow.
            writes.extend(
                f"enters {text}, after which writes to the memory files are not seen"
                for text, globs in texts
                if memory_file_in_text(text, globs=globs)
            )
        elif _memory_reader(inv):
            directories = name not in _LISTING_COMMANDS
            reads.extend(
                f"{name} reads {text}"
                for text, globs in texts
                if memory_inbox_in_text(text, directories=directories, globs=globs)
            )
        else:
            for text, globs in texts:
                found = memory_file_in_text(text, globs=globs)
                if found is not None:
                    writes.append(f"{name} touches {text} ({found})")
    return MemoryAccess(tuple(dict.fromkeys(writes)), tuple(dict.fromkeys(reads)))


def _memory_redirects(inv: Invocation, writes: list[str], reads: list[str]) -> None:
    """Add the memory writes and inbox reads of ``inv``'s redirections."""
    for redirect in inv.redirects:
        found = memory_file_in_text(redirect.target)
        if found is None:
            continue
        if redirect.writes:
            writes.append(f"writes {redirect.target} ({found})")
        elif memory_inbox_in_text(redirect.target, directories=False):
            reads.append(f"reads {redirect.target}")


def _memory_reader(inv: Invocation) -> bool:
    """Whether ``inv`` only reads the paths it names."""
    if _is_reader(inv):
        return True
    name, args = inv.name, inv.args
    if name == "git" and _bare(inv):
        rest = _git_subcommand(args)
        return bool(rest) and rest[0] in _GIT_MEMORY_READERS
    return False


# --- network content -------------------------------------------------------------------

_NETWORK_READERS: Final[frozenset[str]] = frozenset(
    {
        "curl",
        "wget",
        "wget2",
        "aria2c",
        "axel",
        "lynx",
        "w3m",
        "links",
        "elinks",
        "gh",
        "glab",
        "hub",
        "rclone",
        *_HTTPIE,
        *_REMOTE_ALWAYS,
        *_NETCAT,
    }
)
"""Programs whose output (or the files they write) is content from another machine."""
_GIT_NETWORK: Final[frozenset[str]] = frozenset(
    {"clone", "fetch", "pull", "ls-remote", "submodule", "remote", "archive", "request-pull"}
)


def network_fetch(analysis: ShellAnalysis) -> str | None:
    """Return why a command line may bring content from the network, or ``None``.

    For taint tracking (:mod:`atrox.safety.taint`): what such a command prints or
    leaves on disk was written by someone else. Conservative: a line that cannot be
    read with confidence counts, because what it runs is unknown. Code in another
    language (``python -c "urllib..."``), a script file and package managers are not
    seen.
    """
    if not analysis.readable:
        return "the command line could not be read with confidence"
    for inv in analysis.invocations:
        for redirect in inv.redirects:
            if redirect.target.startswith(_NETWORK_DEVICES):
                return f"reads from {redirect.target}"
        if not inv.argv:
            continue
        name, args = inv.name, inv.args
        if name in _NETWORK_READERS:
            return f"{name} fetches content from another machine"
        if name == "rsync" and any(_REMOTE_SPEC.match(a) or "rsync://" in a for a in args):
            return "rsync copies from a remote machine"
        if name == "git" or name.startswith("git-"):
            rest = _git_subcommand(args) if name == "git" else [name[4:], *args]
            if rest and rest[0] in _GIT_NETWORK:
                return f"git {rest[0]} fetches content from a remote"
    return None


# --- reads that may reach the inbox ------------------------------------------------------

_CONTENT_READERS: Final[frozenset[str]] = frozenset(
    {
        "cat",
        "tac",
        "nl",
        "head",
        "tail",
        "less",
        "more",
        "bat",
        "grep",
        "egrep",
        "fgrep",
        "zgrep",
        "sed",
        "awk",
        "gawk",
        "sort",
        "uniq",
        "cut",
        "strings",
        "od",
        "xxd",
        "hexdump",
        "base64",
        "diff",
        "cmp",
        "comm",
        "paste",
        "jq",
        "yq",
    }
)
"""Programs that print the content of the files they are given."""
_ALWAYS_RECURSIVE: Final[frozenset[str]] = frozenset(
    {"rg", "ag", "ack", "find", "tar", "zip", "7z", "rsync", "rclone", "fd", "fdfind"}
)
"""Programs that walk a directory tree (or archive one) when given one, or by default."""
_RECURSIVE_FLAGS: Final[frozenset[str]] = frozenset(
    {"-r", "-R", "--recursive", "--dereference-recursive", "-a", "--archive"}
)
_RECURSIVE_COPIERS: Final[frozenset[str]] = frozenset({"cp", "scp", "diff", "zip"})
_GREPS: Final[frozenset[str]] = frozenset({"grep", "egrep", "fgrep", "zgrep"})


def broad_read(analysis: ShellAnalysis) -> str | None:  # noqa: PLR0911 - one exit per form
    """Return why a command line may read files it does not name, or ``None``.

    For taint tracking while the memory inbox holds notes: a recursive search or
    copy (``grep -r``, ``rg``, ``find``, ``tar``, ``cp -r``), a content reader given a
    glob (``cat *``) or a value only known at run time (``cat $F``), and inline
    code of an interpreter (``python -c``) may read ``.agent/inbox`` without
    naming it. Conservative: whether the inbox is really among what is read is not
    worked out. A line that cannot be read with confidence counts too.
    """
    if not analysis.readable:
        return "the command line could not be read with confidence"
    for inv in analysis.invocations:
        if not inv.argv:
            continue
        name, args = inv.name, inv.args
        dynamic = inv.dynamic[1:] if len(inv.dynamic) == len(inv.argv) else (False,) * len(args)
        if name in _ALWAYS_RECURSIVE:
            return f"{name} may read a whole directory tree"
        if (name in _RECURSIVE_COPIERS or name in _GREPS) and any(
            _recursive_flag(arg, name) for arg in args
        ):
            return f"{name} reads directories recursively"
        if name == "git" and _git_subcommand(args)[:1] == ["grep"]:
            return "git grep searches the whole tree"
        if (
            name not in SHELLS
            and is_interpreter(name)
            and (
                any(arg in ("-c", "-e", "-") for arg in args)
                or any(r.body is not None for r in inv.redirects)
            )
        ):
            return f"{name} runs inline code, which may read any file"
        if name in _CONTENT_READERS:
            for arg, unknown in zip(args, dynamic, strict=False):
                if unknown or _unknown(arg, False):
                    return f"{name} reads {arg}, which is only known at run time"
    return None


def _recursive_flag(arg: str, name: str) -> bool:
    if arg in _RECURSIVE_FLAGS or arg.startswith("--directories=recurse") or arg == "-drecurse":
        return True
    if name in _GREPS and arg.startswith("-") and not arg.startswith("--"):
        return "r" in arg or "R" in arg
    return (
        name in ("cp", "scp")
        and arg.startswith("-")
        and not arg.startswith("--")
        and ("r" in arg or "R" in arg or "a" in arg)
    )


# --- read-only command lines (the explore subagent's `bash`) -------------------------

_EXPLORE_PROGRAMS: Final[frozenset[str]] = frozenset(
    {
        "ls",
        "cat",
        "head",
        "tail",
        "wc",
        "file",
        "stat",
        "tree",
        "grep",
        "rg",
        "find",
        "git",
        "cd",
        "pwd",
    }
)
"""The only programs the explore helper's ``bash`` runs (by bare name)."""
_EXPLORE_GIT: Final[frozenset[str]] = frozenset(
    {"log", "show", "diff", "status", "grep", "ls-files", "blame", "rev-parse"}
)
"""The ``git`` subcommands it may run."""
_EXPLORE_GIT_REFUSED: Final[tuple[str, ...]] = (
    "--output",
    "--ext-diff",
    "--textconv",
    "--open-files-in-pager",
    "-O",
    "--exec",
)
"""``git`` options that write a file or run a program (a pager, a diff driver)."""
EXPLORE_COMMANDS_HINT: Final[str] = (
    "ls, cat, head, tail, wc, file, stat, tree, grep, rg, find (without -exec, -ok, "
    "-delete or -fprint), git log/show/diff/status/grep/ls-files/blame/rev-parse, cd "
    "and pwd, called by name (not ./ls or /bin/ls) and joined by pipes, && or ;"
)
"""What :func:`read_only_refusal` accepts, in words for the model."""


def read_only_refusal(source: str) -> str | None:
    """Return why ``source`` is not on the explore helper's allow-list, or ``None``.

    An allow-list, not a classification: the line must be understood in full, and
    every command in it (also inside ``$(...)``, pipes and lists) must be one of
    :data:`_EXPLORE_PROGRAMS` called by its bare name (found through the sandbox's
    ``PATH``; ``./ls``, ``bin/grep`` or ``/tmp/cat`` are refused), without an option
    that writes or runs something (``find -exec``, ``rg --pre``, ``tree -o`` ...).
    ``git`` may only run the subcommands in :data:`_EXPLORE_GIT`, with no option
    before the subcommand (no ``-c``, ``-C``, ``--git-dir``) and none of
    :data:`_EXPLORE_GIT_REFUSED`. No redirection into a file (``/dev/null`` and the
    standard streams are fine), no variable assignment, no computed command name.
    ``sed``, ``awk``, pagers, interpreters, package managers and network tools are
    never accepted.

    It does not replace the policy, which still decides about every call, nor the
    sandbox.
    """
    if not source.strip():
        return "the command is empty"
    analysis = analyse(source)
    if not analysis.readable:
        return f"the command cannot be read with confidence ({'; '.join(analysis.problems)})"
    for inv in analysis.invocations:
        refusal = _read_only_invocation(inv)
        if refusal is not None:
            return refusal
    return None


def _read_only_invocation(inv: Invocation) -> str | None:  # noqa: PLR0911 - one exit per reason
    """Return why one command of a line is not on the allow-list, or ``None``."""
    for redirect in inv.redirects:
        if redirect.writes and (redirect.dynamic or redirect.target not in _SAFE_TARGETS):
            return f"`{redirect.op} {redirect.target}` writes a file"
    if inv.assignments:
        return f"`{inv.assignments[0]}` sets a variable"
    if not inv.argv:
        return None
    if _name_is_computed(inv):
        return f"the command name `{inv.argv[0]}` is only known at run time"
    if not _bare(inv):
        return f"`{inv.argv[0]}` is a path; call programs by name (`ls`, not `./ls`)"
    name, args = inv.name, inv.args
    if name not in _EXPLORE_PROGRAMS:
        return f"`{name}` is not one of the allowed commands"
    if name == "find" and not _reads_only(name, args):
        return "`find` is used with an action that changes files or runs commands"
    if name == "git":
        return _explore_git(args)
    option = _writing_option(name, args)
    if option is not None:
        return f"`{name} {option}` writes a file or runs a command"
    return None


def _explore_git(args: tuple[str, ...]) -> str | None:
    """Return why ``git args`` is not one of the allowed read-only uses, or ``None``."""
    if not args or args[0].startswith("-"):
        return "`git` needs a subcommand first, with no option before it (no -c, -C)"
    if args[0] not in _EXPLORE_GIT:
        return f"`git {args[0]}` is not one of the allowed git subcommands"
    for arg in args[1:]:
        for option in _EXPLORE_GIT_REFUSED:
            short = not option.startswith("--")
            if arg == option or arg.startswith(option if short else f"{option}="):
                return f"`git {args[0]} {option}` writes a file or runs a program"
    return None
