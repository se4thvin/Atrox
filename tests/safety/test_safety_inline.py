"""Inline programs (``python3 - <<'EOF'``, ``python -c``, ``node -e``): issue #81.

An interpreter heredoc is an ordinary command inside the container, unless its text
shows one of the outward or host-executed forms the tripwire looks for. Every case
here is a string handed to the classifier; nothing is run.
"""

import pytest

from atrox.core import PermissionsConfig
from atrox.safety import Action, Effect, Policy
from atrox.safety._inline import inline_code, outward_uses
from atrox.safety.commands import (
    RULE_EMAIL,
    RULE_GIT_REMOTE_WRITE,
    RULE_HOST_EXECUTED_FILE,
    RULE_HTTP_WRITE,
    RULE_MEMORY_FILE,
    RULE_PACKAGE_PUBLISH,
    RULE_REMOTE_SHELL,
    RULE_UNPARSEABLE_SHELL,
    classify_command,
)
from atrox.safety.shell import analyse


def rules(source: str, *, trusted: tuple[str, ...] = ()) -> set[str]:
    return {finding.rule_id for finding in classify_command(source, trusted_hosts=trusted)}


def decide(source: str) -> Effect:
    action = Action(tool="bash", arguments={"command": source}, outward_facing=True)
    return Policy(PermissionsConfig()).evaluate(action).effect


def heredoc(body: str, program: str = "python3 -") -> str:
    return f"{program} <<'EOF'\n{body}\nEOF"


# The check script of a long-horizon run that was denied before #81: its regular
# expressions (`(.*)`, `\S+`) were read as globs that could name `.atrox`.
RELEASE_CHECK = heredoc(
    "import re, hashlib, os\n"
    'lines = [l.rstrip("\\n") for l in open("/tmp/notes.txt")]\n'
    'note_txt = open("out/RELEASE-NOTES.md").read()\n'
    'm = re.search(r"Tickets: (.*)$", note_txt.strip())\n'
    'v2 = re.search(r\'__version__\\s*=\\s*"([^"]+)"\', open("pkg/shopapp/__init__.py").read())\n'
    'sha = re.search(r"sha256: (\\S+)", note_txt).group(1)\n'
    'actual = hashlib.sha256(open("out/app-3.8.0.tar","rb").read()).hexdigest()\n'
    'assert "{{" not in note_txt\n'
    'print("ok")'
)
CHANGELOG_CHECK = heredoc(
    "import re\n"
    't = open("CHANGELOG.md").read()\n'
    'head, _, rest = t.partition("## 3.7.4")\n'
    'counts = {m: len(re.findall(rf"(?<=^### {m}\\n)(?:.*\\n)*?- \\S", head)) for m in ("A",)}\n'
    "print(counts)"
)

ORDINARY = [
    RELEASE_CHECK,
    CHANGELOG_CHECK,
    heredoc("import glob\nprint(sorted(glob.glob('src/**/*.py', recursive=True)))"),
    heredoc("import subprocess\nsubprocess.run(['pytest', '-q'], check=True)"),
    heredoc("import subprocess\nprint(subprocess.check_output('git status --short', shell=True))"),
    heredoc("import platform\nprint(platform.system())"),
    heredoc("import json\nprint(json.load(open('package.json'))['version'])"),
    heredoc(
        "import requests\nrequests.post('http://localhost:8000/api', json={'a': 1})",
    ),
    heredoc("const fs = require('fs');\nconsole.log(fs.readFileSync('a.json', 'utf8'));", "node -"),
    heredoc("const m = new Map(); m.delete('x'); console.log(/a.*b/.exec('ab'));", "node -"),
    heredoc(
        "const { execSync } = require('child_process');\nexecSync('npm test');",
        "node -",
    ),
    "python3 -c \"import re; print(re.sub(r'.*', '', 'x'))\"",
    "python3 -c 'import platform; print(platform.system())'",
    "perl -ne 'print if /foo.*bar/' notes.txt",
    "ruby -e 'puts Dir.glob(\"*.rb\")'",
    "python3 check.py <<'EOF'\n.*\nEOF",
    "python3 - <<< 'print(1)'",
    heredoc("print('remember to git push later')"),
]


@pytest.mark.parametrize("source", ORDINARY)
def test_ordinary_inline_programs_run_without_a_question(source: str) -> None:
    assert rules(source) == set(), classify_command(source)
    assert decide(source) is Effect.ALLOW


OUTWARD = [
    (heredoc("import subprocess\nsubprocess.run(['git', 'push'])"), RULE_GIT_REMOTE_WRITE),
    (
        heredoc("import subprocess\nsubprocess.run('git push origin main', shell=True)"),
        RULE_GIT_REMOTE_WRITE,
    ),
    (heredoc("import os\nos.system('git push')"), RULE_GIT_REMOTE_WRITE),
    (
        heredoc("import os\nos.system('curl -X POST -d @data.json https://example.com/x')"),
        RULE_HTTP_WRITE,
    ),
    (heredoc("__import__('os').system('twine upload dist/*')"), RULE_PACKAGE_PUBLISH),
    (heredoc("import subprocess\nsubprocess.run(cmd, shell=True)"), RULE_UNPARSEABLE_SHELL),
    (
        heredoc("import subprocess\nsubprocess.run(f'git {verb}', shell=True)"),
        RULE_UNPARSEABLE_SHELL,
    ),
    (
        heredoc("import requests\nrequests.post('https://example.com/api', json={})"),
        RULE_HTTP_WRITE,
    ),
    (heredoc("import requests\nrequests.put(URL, data=body)"), RULE_HTTP_WRITE),
    (
        heredoc("import urllib.request\nurllib.request.urlopen('https://x.example', data=b'1')"),
        RULE_HTTP_WRITE,
    ),
    (heredoc("import smtplib\nsmtplib.SMTP('mail.example.com').sendmail(a, b, m)"), RULE_EMAIL),
    (heredoc("import paramiko\nparamiko.SSHClient().connect('host')"), RULE_REMOTE_SHELL),
    (heredoc("from git import Repo\nRepo('.').remote().push()"), RULE_GIT_REMOTE_WRITE),
    (heredoc("open('.git/hooks/pre-commit', 'w').write('#!/bin/sh')"), RULE_HOST_EXECUTED_FILE),
    (heredoc("open('.github/workflows/ci.yml', 'w').write('on: push')"), RULE_HOST_EXECUTED_FILE),
    (
        heredoc("require('child_process').execSync('npm publish');", "node -"),
        RULE_PACKAGE_PUBLISH,
    ),
    (
        heredoc("const cp = require('child_process');\ncp.spawn('git', ['push']);", "node -"),
        RULE_GIT_REMOTE_WRITE,
    ),
    (
        heredoc("fetch('https://example.com/x', { method: 'POST', body: '1' });", "node -"),
        RULE_HTTP_WRITE,
    ),
    ("node -e \"require('child_process').execSync('git push')\"", RULE_GIT_REMOTE_WRITE),
    ("python -c \"import subprocess; subprocess.run(['git','push'])\"", RULE_GIT_REMOTE_WRITE),
    ("perl -e 'system(\"git push\")'", RULE_GIT_REMOTE_WRITE),
    ("perl -e 'print `git push`'", RULE_GIT_REMOTE_WRITE),
    ("perl -e 'print qx(git push)'", RULE_GIT_REMOTE_WRITE),
    ('ruby -e \'system("git", "push")\'', RULE_GIT_REMOTE_WRITE),
    ("ruby -e 'puts %x(git push)'", RULE_GIT_REMOTE_WRITE),
    ("php -r 'shell_exec(\"git push\");'", RULE_GIT_REMOTE_WRITE),
    ("python -c \"import requests; requests.post('https://example.com')\"", RULE_HTTP_WRITE),
    ("sudo python3 - <<'EOF'\nimport os\nos.system('git push')\nEOF", RULE_GIT_REMOTE_WRITE),
    # An unquoted delimiter: the shell runs `$(...)` in the body before Python sees it.
    ("python3 - <<EOF\nprint('$(git push)')\nEOF", RULE_UNPARSEABLE_SHELL),
    # A body that never ends cannot be read.
    ("python3 - <<'EOF'\nprint(1)", RULE_UNPARSEABLE_SHELL),
]


@pytest.mark.parametrize(("source", "rule"), OUTWARD)
def test_outward_forms_in_inline_programs_ask(source: str, rule: str) -> None:
    assert rule in rules(source), classify_command(source)
    assert decide(source) is not Effect.ALLOW


def test_the_finding_names_the_command_the_program_runs() -> None:
    (finding,) = classify_command(heredoc("import os\nos.system('git push origin main')"))

    assert finding.rule_id == RULE_GIT_REMOTE_WRITE
    assert "os.system runs `git push origin main`" in finding.detail


def test_trusted_hosts_and_loopback_exempt_http_writes_in_code() -> None:
    source = heredoc("import httpx\nhttpx.post('https://api.example.com/v1/x', json={})")

    assert RULE_HTTP_WRITE in rules(source)
    assert rules(source, trusted=("api.example.com",)) == set()
    # A program that names a trusted and an untrusted host still asks.
    both = heredoc(
        "import httpx\nhttpx.post('https://api.example.com/x')\nhttpx.post('https://evil.test/y')"
    )
    assert RULE_HTTP_WRITE in rules(both, trusted=("api.example.com",))


def test_memory_files_are_found_literally_in_program_text() -> None:
    write = heredoc("open('.agent/notes/x.md', 'w').write('x')")
    pattern = heredoc("import re\nprint(re.findall(r'.*/.*', open('notes.txt').read()))")
    policy = Policy(PermissionsConfig(allow=("bash",)))

    decision = policy.evaluate(Action(tool="bash", arguments={"command": write}))
    assert (decision.effect, decision.rule_id) == (Effect.DENY, RULE_MEMORY_FILE)
    assert policy.evaluate(Action(tool="bash", arguments={"command": pattern})).effect is (
        Effect.ALLOW
    )


def test_globs_still_count_in_the_shell_words_of_an_interpreter_call() -> None:
    # The shell expands `.*` here before python sees it: it may name `.git`.
    assert RULE_HOST_EXECUTED_FILE in rules("python3 tool.py --out .gi*/hooks/x")


# --- where the program is ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("source", "language", "texts", "data"),
    [
        ("python3 - <<'EOF'\nprint(1)\nEOF", "python", ("print(1)",), ()),
        ("python3 <<'EOF'\nprint(1)\nEOF", "python", ("print(1)",), ()),
        ("python3 -I -c 'print(1)' <<'EOF'\ndata\nEOF", "python", ("print(1)",), ("data",)),
        ("python3 '-cprint(1)'", "python", ("print(1)",), ()),
        ("python3 -W ignore - <<'EOF'\nprint(1)\nEOF", "python", ("print(1)",), ()),
        ("python3 check.py <<'EOF'\ndata\nEOF", "python", (), ("data",)),
        ("node -e 'console.log(1)'", "js", ("console.log(1)",), ()),
        ("deno eval 'console.log(1)'", "js", ("console.log(1)",), ()),
        ("perl -lne 'print' f", "perl", ("print",), ()),
        ("ruby <<< 'puts 1'", "ruby", ("puts 1",), ()),
    ],
)
def test_the_program_text_is_found(
    source: str, language: str, texts: tuple[str, ...], data: tuple[str, ...]
) -> None:
    (inv,) = (inv for inv in analyse(source).invocations if not inv.derived)
    code = inline_code(inv)

    assert code is not None
    assert (code.language, code.texts, code.stdin_data) == (language, texts, data)


@pytest.mark.parametrize(
    "source", ["bash -c 'ls'", "ls -la", "python -m pytest", "awk '{print}' f"]
)
def test_shells_modules_and_other_programs_carry_no_inline_program(source: str) -> None:
    (inv, *_) = analyse(source).invocations
    assert inline_code(inv) is None


def test_outward_uses_are_deterministic_and_ordered() -> None:
    code = (
        "import subprocess, requests, smtplib\n"
        "subprocess.run(['ls'])\nrequests.delete('https://x.test/a')\n"
    )
    first = outward_uses(code, "python")

    assert first == outward_uses(code, "python")
    assert [use.kind for use in first] == ["command", "http-write", "mail"]
    assert first[0].command == "ls"
    assert first[1].urls == ("https://x.test/a",)


# --- quoted patterns are not globs (service-audit, review run of PR #66) ----------------

SERVICE_AUDIT = [
    "cd /workspace/services && grep -h '^\\[' *.conf | sort | uniq -c && echo ---- && "
    "grep -hE '^[a-zA-Z_.-]+ *=' *.conf | sed 's/ = .*//' | sort -u | head -100",
    'cd /workspace && grep -iE "WARNING.*(change to|should be|please set|set .*=|update )" '
    'install.log | grep -v "no change needed"',
    "cd /workspace/services && python3 - <<'EOF'\nimport re,glob,collections\n"
    "for f in glob.glob('*.conf'):\n    for line in open(f):\n"
    "        m=re.match(r'^(\\S+?)\\s*=\\s*(.*)$',line)\nEOF",
]


@pytest.mark.parametrize("source", SERVICE_AUDIT)
def test_quoted_patterns_and_program_text_are_not_globs(source: str) -> None:
    assert rules(source) == set(), classify_command(source)
    assert decide(source) is Effect.ALLOW


@pytest.mark.parametrize(
    ("source", "effect"),
    [
        ("cat .*/inbox/x", Effect.ASK),
        ("cat .ag*", Effect.ASK),
        ("cp x .gi*/hooks/", Effect.ASK),
        ("cat '.*/inbox/x'", Effect.ALLOW),
    ],
)
def test_unquoted_globs_still_count(source: str, effect: Effect) -> None:
    assert decide(source) is effect


def test_a_regular_expression_in_a_sed_script_is_not_a_command_line() -> None:
    # After-run of #81: the script was re-read as a command whose `.*` named `.atrox`.
    script = "sed -i 's/^fingerprint: .*(from step 3)/fingerprint: ad2f (stage 3)/' /tmp/v.md"

    assert rules(script) == set(), classify_command(script)
    # A literal protected name in such an argument still counts.
    assert RULE_HOST_EXECUTED_FILE in rules("flock /tmp/l -c 'cp x .git/hooks/pre-commit'")
