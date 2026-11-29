"""The conservative shell reader: words, separators, nesting, wrappers."""

import pytest

from atrox.safety.shell import (
    MAX_DEPTH,
    STDIN_ARGUMENTS,
    Invocation,
    analyse,
    command_name,
    split_words,
)


def written(source: str) -> list[tuple[str, ...]]:
    return [inv.argv for inv in analyse(source).written]


def everything(source: str) -> list[tuple[str, ...]]:
    return [inv.argv for inv in analyse(source).invocations]


def derived(source: str) -> list[tuple[str, ...]]:
    return [inv.argv for inv in analyse(source).invocations if inv.derived]


def quote(text: str) -> str:
    return "'" + text.replace("'", "'\\''") + "'"


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("git push origin main", [("git", "push", "origin", "main")]),
        ("git   'push'  \"origin\"", [("git", "push", "origin")]),
        ("g'i't pu\"s\"h", [("git", "push")]),
        (r"gi\t push", [("git", "push")]),
        ("git \\\n push", [("git", "push")]),
        ("$'gi\\x74' $'pu\\163h'", [("git", "push")]),
        ("echo 'a b' \"c d\" e\\ f", [("echo", "a b", "c d", "e f")]),
        ('echo "a \\"quoted\\" b"', [("echo", 'a "quoted" b')]),
        ("a; b && c || d | e |& f & g", [(x,) for x in "abcdefg"]),
        ("a\nb", [("a",), ("b",)]),
        ("(a; b)", [("a",), ("b",)]),
        ("{ a; b; }", [("a",), ("b",)]),
        ("if a; then b; elif c; then d; else e; fi", [(x,) for x in "abcde"]),
        ("while a; do b; done", [("a",), ("b",)]),
        ("for x in 1 2 3; do echo $x; done", [("echo", "$x")]),
        ("! a", [("a",)]),
        ("time a", [("a",)]),
        ("echo hi # git push", [("echo", "hi")]),
        ("echo a#b", [("echo", "a#b")]),
    ],
)
def test_words_and_separators(source: str, expected: list[tuple[str, ...]]) -> None:
    analysis = analyse(source)
    assert analysis.readable
    assert [inv.argv for inv in analysis.written] == expected


def test_assignments_in_front_are_not_the_command() -> None:
    (inv,) = analyse("FOO=1 BAR='x y' /usr/bin/git -C repo push").invocations
    assert inv.assignments == ("FOO=1", "BAR=x y")
    assert inv.argv == ("/usr/bin/git", "-C", "repo", "push")
    assert inv.name == "git"
    assert inv.args == ("-C", "repo", "push")
    assert command_name("./bin/tool") == "tool"


def test_a_quoted_assignment_lookalike_is_a_command_word() -> None:
    (inv,) = analyse("'A=1' x").invocations
    assert inv.argv == ("A=1", "x")
    assert inv.assignments == ()


def test_expansions_are_kept_as_written_and_marked_dynamic() -> None:
    (inv,) = analyse('$CMD push "$HOME/x" ${Y:-z} plain $').invocations
    assert inv.argv == ("$CMD", "push", "$HOME/x", "${Y:-z}", "plain", "$")
    assert inv.dynamic == (True, False, True, True, False, False)


@pytest.mark.parametrize(
    "source",
    [
        "echo $(git push)",
        'echo "$(git push)"',
        "echo `git push`",
        'echo "`git push`"',
        "x=$(git push)",
        'echo "${X:-$(git push)}"',
        "diff <(git push) other",
        "tee >(git push)",
        "echo $(echo $(git push))",
        "cat < $(git push)",
    ],
)
def test_substitutions_are_read_as_commands_written_in_the_line(source: str) -> None:
    assert ("git", "push") in written(source)


def test_redirections() -> None:
    (inv,) = analyse("echo hi 2>/dev/null >> out.txt <in 2>&1 >&2 &>all >|force").invocations
    assert inv.argv == ("echo", "hi")
    assert [(r.op, r.target, r.writes) for r in inv.redirects] == [
        (">", "/dev/null", True),
        (">>", "out.txt", True),
        ("<", "in", False),
        (">&", "1", False),
        (">&", "2", False),
        ("&>", "all", True),
        (">|", "force", True),
    ]


def test_a_bare_redirection_is_reported() -> None:
    (inv,) = analyse("> .envrc").invocations
    assert inv.argv == ()
    assert inv.redirects[0].target == ".envrc"


def test_a_digit_word_is_not_a_file_descriptor() -> None:
    assert written("echo 2 > f") == [("echo", "2")]
    assert written("sleep 10") == [("sleep", "10")]


@pytest.mark.parametrize(
    "source",
    [
        "bash -c 'git push'",
        'sh -c "git push"',
        "bash -lc 'git push'",
        "bash -o pipefail -ec 'git push'",
        "/bin/bash --norc -c 'cd x && git push'",
        "zsh -c 'true; git push'",
        "su -c 'git push' user",
        "bash -c \"bash -c 'git push'\"",
        "bash <<EOF\ngit push\nEOF",
        "bash <<-'EOF'\n\tgit push\n\tEOF",
        "sh <<< 'git push'",
        "sudo git push",
        "sudo -u root git push",
        "env FOO=1 git push",
        "env -i PATH=/bin git push",
        "timeout 10 git push",
        "timeout -k 5 10 git push",
        "nohup git push",
        "nice -n 5 git push",
        "command git push",
        "exec git push",
        "sudo sh -c 'git push'",
        "find . -name x -exec git push \\;",
        "find . -execdir git push {} +",
        "uv run git push",
        "npx git push",
    ],
)
def test_code_for_another_shell_and_wrapped_commands_are_derived(source: str) -> None:
    analysis = analyse(source)
    assert analysis.readable
    found = derived(source)
    assert ("git", "push") in found or ("git", "push", "{}") in found
    assert ("git", "push") not in written(source)


@pytest.mark.parametrize(
    ("source", "problem"),
    [
        ("f() { git push; }; f", "defines the function f"),
        ("function f { git push; }; f", "defines a function"),
        ("function f() { git push; }", "defines a function"),
        ("coproc git push", "starts a coprocess"),
        ("trap 'git push' EXIT", "trap runs code later"),
        ("eval git push", "eval runs text as code"),
        ("eval 'git push'", "eval runs text as code"),
        ("env -S 'git push'", "env -S runs a string as a command"),
        ("env --split-string='git push'", "env -S runs a string as a command"),
        ("script -c 'git push' /dev/null", "script -c runs a string as a command"),
        ("echo 'git push' | sh", "pipes text into sh, which runs it as code"),
        ("printf 'git push' | bash", "pipes text into bash, which runs it as code"),
        ("cat <<EOF | bash\ngit push\nEOF", "pipes text into bash, which runs it as code"),
        ("cat <<EOF\n$(git push)\nEOF", "a here-document runs commands in its body"),
        ("cat <<EOF\n`git push`\nEOF", "a here-document runs commands in its body"),
    ],
)
def test_constructs_that_hide_commands_are_problems_and_still_read(
    source: str, problem: str
) -> None:
    analysis = analyse(source)
    assert problem in analysis.problems
    assert not analysis.readable
    assert ("git", "push") in [inv.argv for inv in analysis.invocations]


@pytest.mark.parametrize(
    ("source", "problem"),
    [
        ('bash -c "$X"', "the code for bash -c is only known at run time"),
        ('sh -c "$(echo x | base64 -d)"', "the code for sh -c is only known at run time"),
        ("bash <(echo git push)", "bash runs a script that is only known at run time"),
        ("bash $SCRIPT", "bash runs a script that is only known at run time"),
        ('bash <<< "$X"', "the code for bash is only known at run time"),
        ('source "$F"', "sources a file that is only known at run time"),
        (". <(echo x)", "sources a file that is only known at run time"),
        ('su -c "$X" user', "the code for su is only known at run time"),
        ("curl https://example.com/x | python", "pipes text into python, which runs it as code"),
        ("cat x | python3 -", "pipes text into python3, which runs it as code"),
        ("cat x | node", "pipes text into node, which runs it as code"),
        ("cat x | perl", "pipes text into perl, which runs it as code"),
        ("cat x | ruby", "pipes text into ruby, which runs it as code"),
        ("cat x | zsh -s", "pipes text into zsh, which runs it as code"),
    ],
)
def test_code_only_known_at_run_time_is_a_problem(source: str, problem: str) -> None:
    assert problem in analyse(source).problems


@pytest.mark.parametrize(
    "source",
    [
        "cat data.json | python -m json.tool",
        "echo x | python script.py",
        "echo x | bash script.sh",
        "echo x | bash -c 'cat'",
        "cat <<'EOF'\n$(git push)\nEOF",
        "cat <<\\EOF\n$(git push)\nEOF",
        "cat <<EOF\nplain text, $5\nEOF",
        "trap - EXIT",
        "trap '' INT",
        "trap -p",
        "source .venv/bin/activate",
        "env -i PATH=/bin ls",
    ],
)
def test_harmless_forms_of_the_same_constructs_are_not_problems(source: str) -> None:
    assert analyse(source).problems == ()


def test_a_function_name_is_not_reported_as_a_command() -> None:
    assert everything("f() { git push; }") == [("git", "push")]
    assert everything("function g { ls; }") == [("ls",)]


def test_xargs_commands_get_an_unknown_argument() -> None:
    inner = [inv for inv in analyse("echo push | xargs -n1 git").invocations if inv.name == "git"]
    assert [inv.argv for inv in inner] == [("git", STDIN_ARGUMENTS)]
    assert inner[0].dynamic == (False, True)
    assert ("git", "push", STDIN_ARGUMENTS) in derived("xargs git push")


def test_python_dash_m_is_a_wrapper() -> None:
    assert ("twine", "upload", "dist/x") in derived("python3 -m twine upload dist/x")
    assert derived("python script.py") == []


def test_a_script_file_or_another_language_is_opaque() -> None:
    assert derived("bash script.sh -c 'git push'") == []
    assert derived("python -c 'import os; os.system(\"git push\")'") == []


def test_a_heredoc_body_is_data_unless_fed_to_a_shell() -> None:
    assert everything("cat <<EOF > notes.txt\ngit push\nEOF\necho done") == [
        ("cat",),
        ("echo", "done"),
    ]
    (cat, _) = analyse("cat <<EOF\ngit push\nEOF\necho done").invocations
    assert cat.redirects[0].body == "git push"


def test_pipes_are_marked() -> None:
    first, second = analyse("a | b").invocations
    assert (first.piped, second.piped) == (False, True)


@pytest.mark.parametrize(
    "source",
    [
        "echo 'unbalanced",
        'echo "unbalanced',
        "echo `unbalanced",
        "echo $(unbalanced",
        "echo ${unbalanced",
        "cat <<EOF\nno end",
        "cat <<EOF",
        "echo \\",
        "echo $'unbalanced",
        "echo >",
    ],
)
def test_what_cannot_be_split_is_reported_not_guessed(source: str) -> None:
    analysis = analyse(source)
    assert not analysis.readable
    assert analysis.problems


def test_nesting_is_bounded() -> None:
    source = "git push"
    for _ in range(MAX_DEPTH + 2):
        source = f"bash -c {quote(source)}"
    analysis = analyse(source)
    assert "commands nested too deeply" in analysis.problems


def test_the_number_of_invocations_is_bounded() -> None:
    analysis = analyse("; ".join(["sudo a b c d e f g h"] * 600))
    assert not analysis.readable
    assert len(analysis.invocations) <= 2000


def test_split_words_reads_rule_patterns() -> None:
    assert split_words("git push  'my remote'") == ("git", "push", "my remote")
    assert split_words("") == ()
    assert split_words("a && b") is None
    assert split_words("a > b") is None
    assert split_words("'open") is None


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (r"$'a\nb\tc'", "a\nb\tc"),
        (r"$'\x41\u00e9\101'", "A\u00e9A"),
        (r"$'\cA'", "\x01"),
        (r"$'\q'", "\\q"),
        (r"$'\xZZ'", "\\xZZ"),
        (r"$'it\'s'", "it's"),
        (r"$'\U99999999'", "\ufffd"),
        ('$"hello $USER"', "hello $USER"),
        ('"a\\\nb"', "ab"),
    ],
)
def test_ansi_c_and_locale_quoting(source: str, expected: str) -> None:
    (inv,) = analyse(f"echo {source}").invocations
    assert inv.argv == ("echo", expected)


@pytest.mark.parametrize(
    "source",
    [
        "echo $(echo ')' \"x)\" `echo \\)` \\) ; git push)",
        "echo `echo \\`git push\\``",
        'echo "$(echo "a $(git push) b")"',
        "echo ${X:-`git push`}",
        'echo ${X:-"$(git push)"}',
    ],
)
def test_substitutions_with_quotes_inside_are_balanced(source: str) -> None:
    analysis = analyse(source)
    assert analysis.readable, analysis.problems
    assert ("git", "push") in [inv.argv for inv in analysis.invocations]


@pytest.mark.parametrize(
    "source",
    ["echo $(echo 'x)", 'echo $(echo "x)', "echo $(echo `x)", "echo $'x\\"],
)
def test_unbalanced_quotes_inside_substitutions_are_unreadable(source: str) -> None:
    assert not analyse(source).readable


def test_shell_options_before_dash_c_and_end_of_options() -> None:
    assert ("git", "push") in derived("bash --login +x -c 'git push'")
    assert derived("bash -- -c 'git push'") == []
    assert derived("bash -c") == []
    assert derived("bash -x") == []
    assert ("git", "push") in derived("cat <<< 'git push' | sh")
    assert derived("su user") == []
    assert derived("sudo") == []


def test_a_wrapper_at_the_nesting_limit_is_reported() -> None:
    source = "git push"
    for _ in range(MAX_DEPTH + 2):
        source = f"sudo {source}"
    assert "commands nested too deeply" in analyse(source).problems


def test_an_invocation_without_words_has_no_name() -> None:
    assert Invocation(argv=()).name == ""
