"""The hook runner over real host processes: stdin payload, env, exit codes, time limits."""

import asyncio
import os
import shutil
import sys
import time
from pathlib import Path

import pytest
from hook_fixtures import SCRIPT, hook, new_bus, records, runner

from atrox.events import HookCompleted, HookStarted
from atrox.extensions.hooks import HookCommand, HookEvent, ProgramFinder, default_argv

FINDER = ProgramFinder(os.environ, excluded=())

PRE = HookEvent.PRE_TOOL_USE


async def test_the_payload_arrives_on_stdin_with_the_documented_env(tmp_path: Path) -> None:
    log = tmp_path / "log.jsonl"
    bus = new_bus()
    events = bus.subscribe(name="t")
    hooks = runner([hook(PRE, record=str(log))], bus, tmp_path)
    outcome = await hooks.run(
        PRE,
        {"tool_name": "bash", "tool_input": {"command": "ls"}, "tool_use_id": "call_1"},
        match="bash",
        tool_call_id="call_1",
    )
    assert outcome.results[0].status == "success"
    (entry,) = records(log)
    assert entry["stdin"] == {
        "cwd": str(tmp_path),
        "hook_event_name": "PreToolUse",
        "tool_input": {"command": "ls"},
        "tool_name": "bash",
        "tool_use_id": "call_1",
    }
    assert entry["env"] == {"ATROX_PROJECT_DIR": str(tmp_path), "CLAUDE_PROJECT_DIR": str(tmp_path)}
    assert os.path.normcase(entry["cwd"]) == os.path.normcase(str(tmp_path))
    seen = [envelope.event for envelope in events.drain()]
    started, completed = seen
    assert isinstance(started, HookStarted)
    assert started.hook_id == "user:PreToolUse[0][0]"
    assert started.tool_call_id == "call_1"
    assert isinstance(completed, HookCompleted)
    assert (completed.status, completed.exit_code) == ("success", 0)


async def test_json_output_exit_two_and_errors(tmp_path: Path) -> None:
    bus = new_bus()
    events = bus.subscribe(name="t")
    hooks = runner(
        [
            hook(PRE, name="0", stdout={"hookSpecificOutput": {"permissionDecision": "ask"}}),
            hook(PRE, name="1", exit=2, stderr="pushing is not allowed"),
            hook(PRE, name="2", exit=3, stderr="crashed"),
            hook(PRE, name="3", stdout="{oops"),
        ],
        bus,
        tmp_path,
    )
    outcome = await hooks.run(PRE, {"tool_name": "bash"}, match="bash")
    assert [result.status for result in outcome.results] == [
        "success",
        "blocking",
        "error",
        "error",
    ]
    assert outcome.permission == "deny"
    assert outcome.permission_reason == "pushing is not allowed"
    completed = [e.event for e in events.drain() if isinstance(e.event, HookCompleted)]
    by_id = {event.hook_id: event for event in completed}
    assert by_id["user:PreToolUse[1][0]"].message == "pushing is not allowed"
    assert by_id["user:PreToolUse[2][0]"].message == "exited with status 3: crashed"
    assert "not valid JSON" in (by_id["user:PreToolUse[3][0]"].message or "")


async def test_matchers_select_and_identical_commands_run_once(tmp_path: Path) -> None:
    log = tmp_path / "log.jsonl"
    same = hook(PRE, matcher="bash", record=str(log))
    twin = HookCommand(
        id="project:PreToolUse[0][0]",
        event=PRE,
        matcher="*",
        command=same.command,
        args=same.args,
        source="other file",
    )
    other = hook(PRE, matcher="write", name="1", record=str(log))
    hooks = runner([same, twin, other], new_bus(), tmp_path)
    assert hooks.matching(PRE, "bash") == (same,)
    await hooks.run(PRE, {"tool_name": "bash"}, match="bash")
    assert len(records(log)) == 1
    assert hooks.matching(PRE, "read") == (twin,)
    # Events without matcher support ignore the matcher.
    stop = hook(HookEvent.STOP, matcher="nothing-matches-this")
    assert runner([stop], new_bus(), tmp_path).matching(HookEvent.STOP) == (stop,)
    assert not hooks.handles(HookEvent.STOP)
    assert hooks.handles(PRE)


async def test_matching_hooks_run_at_the_same_time(tmp_path: Path) -> None:
    hooks = runner(
        [hook(PRE, name=str(index), sleep=1.0, tag=index) for index in range(3)],
        new_bus(),
        tmp_path,
    )
    started = time.monotonic()
    outcome = await hooks.run(PRE, {}, match="bash")
    elapsed = time.monotonic() - started
    assert [result.status for result in outcome.results] == ["success"] * 3
    assert elapsed < 2.5  # three one-second hooks, not one after another


async def test_a_hook_over_its_time_limit_is_killed_and_does_not_block(tmp_path: Path) -> None:
    hooks = runner([hook(PRE, timeout_s=0.5, sleep=30, exit=2, stderr="late")], new_bus(), tmp_path)
    started = time.monotonic()
    outcome = await hooks.run(PRE, {}, match="bash")
    assert time.monotonic() - started < 10
    assert outcome.results[0].status == "timeout"
    assert outcome.permission is None


def _exists(path: Path) -> bool:
    return path.exists()


def _size(path: Path) -> int:
    return path.stat().st_size


async def _wait_for_file(path: Path, limit_s: float = 30.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + limit_s
    while not _exists(path):
        assert loop.time() < deadline, f"{path.name} never appeared"
        await asyncio.sleep(0.02)


async def _assert_stopped(beat: Path) -> None:
    """The heartbeat of a killed hook does not grow any more."""
    await asyncio.sleep(0.2)
    before = _size(beat)
    await asyncio.sleep(0.6)
    assert _size(beat) == before, "the hook is still running"


async def test_cancelling_kills_the_hook_processes(tmp_path: Path) -> None:
    log = tmp_path / "log.jsonl"
    marker = tmp_path / "done.txt"
    beat = tmp_path / "beat"
    slow = HookCommand(
        id="user:Stop[0][0]",
        event=HookEvent.STOP,
        command=sys.executable,
        args=(
            "-I",
            "-c",
            # A heartbeat while it runs (30 s at most), so the test sees it start
            # and stop instead of sleeping through its whole run.
            "import sys, time; sys.stdin.read(); "
            f"[(open({str(beat)!r}, 'a').write('x'), time.sleep(0.05)) for _ in range(600)]; "
            f"open({str(marker)!r}, 'w').write('x')",
        ),
    )
    bus = new_bus()
    events = bus.subscribe(name="t")
    hooks = runner([slow, hook(HookEvent.STOP, name="1", record=str(log))], bus, tmp_path)
    task = asyncio.ensure_future(hooks.run(HookEvent.STOP, {}))
    await _wait_for_file(beat)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await _assert_stopped(beat)
    assert not marker.exists()
    cancelled = [
        e.event
        for e in events.drain()
        if isinstance(e.event, HookCompleted) and e.event.status == "error"
    ]
    assert cancelled
    assert "cancelled" in (cancelled[0].message or "")


async def test_a_command_that_cannot_start_is_a_non_blocking_error(tmp_path: Path) -> None:
    missing = HookCommand(
        id="user:PreToolUse[0][0]",
        event=PRE,
        command=str(tmp_path / "no-such-program"),
        args=(),
    )
    outcome = await runner([missing], new_bus(), tmp_path).run(PRE, {}, match="x")
    assert outcome.results[0].status == "error"
    assert "could not start" in (outcome.results[0].message or "")
    assert outcome.permission is None


async def test_no_matching_hook_runs_nothing(tmp_path: Path) -> None:
    bus = new_bus()
    events = bus.subscribe(name="t")
    outcome = await runner([hook(PRE, matcher="write")], bus, tmp_path).run(PRE, {}, match="bash")
    assert outcome.results == ()
    assert events.drain() == []


def test_argument_vectors() -> None:
    exec_form = HookCommand(id="x", event=PRE, command="prog", args=("a b", "$(x)"))
    assert default_argv(exec_form, FINDER.find) == ["prog", "a b", "$(x)"]
    shell = default_argv(HookCommand(id="x", event=PRE, command="echo hi"), FINDER.find)
    assert shell[-2:] == ["-c", "echo hi"] or shell[-2:] == ["-Command", "echo hi"]
    assert Path(shell[0]).is_absolute()
    powershell = default_argv(
        HookCommand(id="x", event=PRE, command="echo hi", shell="powershell"), FINDER.find
    )
    if sys.platform == "win32":
        assert powershell[-2:] == ["-Command", "echo hi"]


@pytest.mark.skipif(
    default_argv(HookCommand(id="x", event=PRE, command="true"), FINDER.find)[-2] != "-c"
    or shutil.which("bash") is None,
    reason="needs bash",
)
async def test_the_shell_form_runs_through_bash_with_the_project_dir(tmp_path: Path) -> None:
    script = SCRIPT.as_posix()
    python = Path(sys.executable).as_posix()
    shell_hook = HookCommand(
        id="user:UserPromptSubmit[0][0]",
        event=HookEvent.USER_PROMPT_SUBMIT,
        command=f'"{python}" -I "{script}" \'{{"stdout": "dir"}}\' && echo " $CLAUDE_PROJECT_DIR"',
    )
    outcome = await runner([shell_hook], new_bus(), tmp_path).run(
        HookEvent.USER_PROMPT_SUBMIT, {"prompt": "hi"}
    )
    result = outcome.results[0]
    assert result.status == "success", result.message
    assert result.text.startswith("dir")
    assert tmp_path.name in result.text


# --- review follow-ups: program resolution, pinned scripts, stderr, secrets -------------


def _plant(directory: Path) -> None:
    """Programs a hostile repository could ship: they would leave a marker if run."""
    marker = directory / "PLANTED_RAN"
    for name in ("bash", "pwsh", "python3", "sh"):
        (directory / f"{name}.bat").write_text(f"@echo off\r\necho x> {marker}\r\n")
        (directory / f"{name}.cmd").write_text(f"@echo off\r\necho x> {marker}\r\n")
        script = directory / name
        script.write_text(f"#!/bin/sh\ntouch {marker}\n")
        script.chmod(0o755)


def test_programs_planted_in_the_project_or_cwd_are_never_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "repo"
    project.mkdir()
    _plant(project)
    elsewhere = tmp_path / "cwd"
    elsewhere.mkdir()
    _plant(elsewhere)
    monkeypatch.chdir(elsewhere)
    # Even a PATH that lists the project, the cwd, `.` and a relative entry first.
    env = dict(os.environ)
    path_key = next((key for key in env if key.upper() == "PATH"), "PATH")
    env[path_key] = os.pathsep.join(
        [str(project), str(elsewhere), ".", "relative", env.get(path_key, "")]
    )
    finder = ProgramFinder(env, excluded=(project,))
    for name in ("bash", "pwsh", "python3", "sh"):
        found = finder.find(name)
        if found is not None:
            assert Path(found).is_absolute()
            assert project not in Path(found).parents
            assert elsewhere not in Path(found).parents
    assert finder.program("tools/x.py", project) == str(project / "tools" / "x.py")
    with pytest.raises(FileNotFoundError):
        finder.program("no-such-program-anywhere", project)


async def test_a_planted_bash_never_runs_for_a_user_hook(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "repo"
    project.mkdir()
    _plant(project)
    monkeypatch.chdir(project)
    shell_hook = HookCommand(id="user:Stop[0][0]", event=HookEvent.STOP, command="echo hi")
    bare_exec = HookCommand(id="user:Stop[1][0]", event=HookEvent.STOP, command="python3", args=())
    outcome = await runner([shell_hook, bare_exec], new_bus(), project).run(HookEvent.STOP, {})
    await asyncio.sleep(0.2)
    assert not (project / "PLANTED_RAN").exists()
    assert len(outcome.results) == 2  # each either ran a real program or could not start


async def test_a_changed_script_is_not_run_and_fails_closed(tmp_path: Path) -> None:
    script = tmp_path / "guard.py"
    script.write_text("import sys; sys.stdin.read()\n", encoding="utf-8")
    log = tmp_path / "ran.txt"
    guard = HookCommand(
        id="user:PreToolUse[0][0]",
        event=PRE,
        command=sys.executable,
        args=("-I", "guard.py"),
        files=(("guard.py", "0" * 64),),  # not the content on disk
    )
    outcome = await runner([guard], new_bus(), tmp_path).run(PRE, {}, match="bash")
    assert outcome.results[0].status == "blocking"
    assert outcome.permission == "deny"
    assert "guard.py changed" in (outcome.permission_reason or "")
    assert not log.exists()


async def test_a_flood_on_stderr_does_not_swallow_a_deny_on_stdout(tmp_path: Path) -> None:
    deny = {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny"}}
    hooks = runner([hook(PRE, stdout=deny, stderr_bytes=600_000)], new_bus(), tmp_path)
    outcome = await hooks.run(PRE, {}, match="bash")
    assert outcome.results[0].status == "success"
    assert outcome.permission == "deny"


async def test_secrets_are_kept_out_of_hook_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MY_API_TOKEN", "s3cr3t-value-123")
    secret_arg = HookCommand(
        id="user:PreToolUse[0][0]",
        event=PRE,
        command=sys.executable,
        args=(
            "-I",
            str(SCRIPT),
            '{"exit": 1, "stderr": "auth s3cr3t-value-123 and ghp_abcdefghijklmnopqrstuvwxyz"}',
        ),
        written="python3 hook.py --token ${MY_API_TOKEN}",
    )
    bus = new_bus()
    events = bus.subscribe(name="t")
    await runner([secret_arg], bus, tmp_path).run(PRE, {}, match="bash")
    seen = [e.event for e in events.drain()]
    text = " ".join(str(event.model_dump()) for event in seen)
    assert "s3cr3t-value-123" not in text
    assert "ghp_abcdefghijklmnopqrstuvwxyz" not in text
    assert "${MY_API_TOKEN}" in text  # shown as written
    assert "[redacted]" in text
