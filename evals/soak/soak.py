"""Soak test: run goals for hours against a fake model server while injecting faults.

Run from the repository root (Docker and the ``atrox-sandbox`` image are needed)::

    uv run python evals/soak/soak.py run --hours 2          # compressed: ~2 hours
    uv run python evals/soak/soak.py run --hours 12         # the long run
    uv run python evals/soak/soak.py run --minutes 10       # a quick look

What runs (everything in a fresh directory, ``--dir``, default a temporary one; the
real ATROX home, the real model server and other containers are never touched):

* a **fake OpenAI-compatible model server** (``fake-server``; a separate process so
  it can be killed) that plays a goal: each work session appends a line to
  ``soak-<tag>.log`` with ``bash``, sometimes sleeps (the ``sleep`` tool) or prints a
  large output (spilled to ``.agent/logs/out``), and claims completion with
  ``goal_complete`` once the file has ``TARGET`` lines. It logs every response's
  token usage and every time two requests of one goal overlap (a duplicate
  supervisor would cause that);
* a **TCP proxy** between ATROX and the fake server, which can refuse connections
  or swallow them (a network drop, a hung server);
* the **service**: ``atrox goal resume --all --rescan 5s``, restarted 3 s after it
  dies, as ``Restart=on-failure`` would; and each goal is first started by a
  **foreground** ``atrox goal start``, as a person would, which the faults may kill;
* the watchdog's restart command is ``soak.py ensure-fake``, which starts the fake
  server again if it is not running (the stand-in for an ``lms`` invocation).

Faults, one at random every ``--fault-every`` seconds on average: the fake server
killed (restarted by the harness after a while, or left for the restart command),
the service or the foreground supervisor killed hard (``taskkill /F`` or
``SIGKILL``), the sandbox container killed (``docker kill``), the network refused or
blackholed for a while, a second service started next to the first, and "disk
pressure" (old junk traces, sessions and spilled output put in place for the
automatic clean-up to remove; limits are set low).

Invariants, checked every ``--check-every`` seconds and at the end:

* every state file parses, its ``revision``, ``tokens`` and ``sessions`` never go
  down, ``sessions`` stays within the budget, no session id appears twice in the
  history, and every event stream's ``seq`` only goes up;
* the tokens a goal counts are never more than the fake server handed out for it
  (none counted twice), and the gap is reported;
* two requests of one goal never overlap at the fake server (no duplicate
  supervisor), and at most one verifier container of the workspace exists;
* completed goals passed their verifier, and goals keep completing (liveness);
* traces, spilled output and goal event streams stay within their caps once the
  automatic clean-up has run after an injection;
* at the end, after everything is stopped: no container of the soak's workspace and
  no process started from the soak directory is left.

The report goes to ``<dir>/report.json`` and standard output; the exit code is 0
only if no invariant was broken.
"""

# A test harness, not library code: it reports by printing, drives processes from its
# event loop on purpose (the faults must happen when they are due), and its many small
# helpers explain themselves.
# ruff: noqa: T201, ASYNC110, ASYNC221, D101, D102, D103, D107, PLR2004

from __future__ import annotations

import argparse
import asyncio
import contextlib
import http.server
import json
import os
import random
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

MODEL = "soak-model"
TAG_RE = re.compile(r"SOAKTAG=(\w+) TARGET=(\d+)")
COUNT_RE = re.compile(r"COUNT=(\d+)")
WINDOWS = os.name == "nt"
SELF = Path(__file__).resolve()


# --- the fake model server ------------------------------------------------------------


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    return ""


class FakeState:
    """What the fake server remembers (one process lifetime) and logs to disk."""

    def __init__(self, directory: Path, seed: int, latency: float) -> None:
        self.directory = directory
        self.random = random.Random(seed)
        self.latency = latency
        self.lock = threading.Lock()
        self.in_flight: dict[str, int] = {}
        self.served = (directory / "served.jsonl").open("a", encoding="utf-8")
        self.violations = (directory / "violations.jsonl").open("a", encoding="utf-8")

    def log(self, handle: Any, record: dict[str, Any]) -> None:
        with self.lock:
            handle.write(json.dumps(record) + "\n")
            handle.flush()

    def enter(self, tag: str) -> None:
        with self.lock:
            count = self.in_flight.get(tag, 0) + 1
            self.in_flight[tag] = count
        if count > 1:
            self.log(self.violations, {"ts": time.time(), "tag": tag, "overlap": count})

    def leave(self, tag: str) -> None:
        with self.lock:
            self.in_flight[tag] = max(0, self.in_flight.get(tag, 1) - 1)


def plan_reply(  # noqa: PLR0911 - one answer per point of a session
    body: dict[str, Any], rnd: random.Random
) -> tuple[str | None, dict[str, Any] | None]:
    """The fake model: a text answer or one tool call (name and arguments)."""
    messages = body.get("messages") or []
    tools = {t.get("function", {}).get("name") for t in body.get("tools") or []}
    first = next((m for m in messages if m.get("role") == "user"), None)
    match = TAG_RE.search(_text(first.get("content")) if first else "")
    if match is None or "bash" not in tools:
        return "Nothing to add.", None
    tag, target = match.group(1), int(match.group(2))
    last = messages[-1] if messages else {}
    if last.get("role") == "user":
        command = f"echo tick >> soak-{tag}.log && echo COUNT=$(wc -l < soak-{tag}.log)"
        if rnd.random() < 0.08:
            command += " && head -c 400000 /dev/zero | tr '\\0' 'x' | fold -w 100"
        return None, {"name": "bash", "arguments": {"command": command}}
    if last.get("role") == "tool":
        found = COUNT_RE.search(_text(last.get("content")))
        if found is None:
            return "Done for this session.", None
        count = int(found.group(1))
        if count >= target and "goal_complete" in tools:
            summary = f"soak-{tag}.log has {count} lines (target {target})"
            return None, {"name": "goal_complete", "arguments": {"summary": summary}}
        if "sleep" in tools and rnd.random() < 0.07:
            nap = {"duration_s": rnd.randint(3, 20), "reason": "soak nap"}
            return None, {"name": "sleep", "arguments": nap}
        return f"Recorded tick {count} of {target}; stopping for this session.", None
    return "Done.", None


def make_handler(state: FakeState) -> type[http.server.BaseHTTPRequestHandler]:
    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, format: str, *args: Any) -> None:
            del format, args

        def _json(self, status: int, payload: dict[str, Any]) -> None:
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.path.rstrip("/").endswith("/models"):
                self._json(200, {"object": "list", "data": [{"id": MODEL, "object": "model"}]})
            else:
                self._json(404, {"error": {"message": "not found"}})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
            except ValueError:
                self._json(400, {"error": {"message": "bad json"}})
                return
            first = next((m for m in body.get("messages") or [] if m.get("role") == "user"), {})
            match = TAG_RE.search(_text(first.get("content")))
            tag = match.group(1) if match else "-"
            state.enter(tag)
            try:
                with state.lock:
                    text, call = plan_reply(body, state.random)
                time.sleep(state.latency * (0.5 + state.random.random()))
                prompt = max(1, len(json.dumps(body.get("messages"))) // 4)
                output = 12 if call is None else 30
                usage = {
                    "prompt_tokens": prompt,
                    "completion_tokens": output,
                    "total_tokens": prompt + output,
                }
                served = f"{os.getpid()}-{state.random.getrandbits(40):010x}"
                record = {"ts": time.time(), "tag": tag, "tokens": prompt + output, "id": served}
                state.log(state.served, record)
                if body.get("stream"):
                    self._stream(text, call, usage)
                else:
                    self._whole(text, call, usage)
                # A response without this line was cut short (killed, a broken pipe):
                # the client may have estimated its tokens instead.
                state.log(state.served, {"done": served})
            finally:
                state.leave(tag)

        def _whole(self, text: str | None, call: dict[str, Any] | None, usage: Any) -> None:
            message: dict[str, Any] = {"role": "assistant", "content": text}
            if call is not None:
                message["tool_calls"] = [_tool_call(call)]
            choice = {
                "index": 0,
                "message": message,
                "finish_reason": "stop" if call is None else "tool_calls",
            }
            self._json(
                200,
                {
                    "id": "soak",
                    "object": "chat.completion",
                    "model": MODEL,
                    "choices": [choice],
                    "usage": usage,
                },
            )

        def _stream(self, text: str | None, call: dict[str, Any] | None, usage: Any) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()

            def send(payload: dict[str, Any]) -> None:
                chunk = {"id": "soak", "object": "chat.completion.chunk", "model": MODEL, **payload}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.flush()

            if call is None:
                for word in (text or "").split(" "):
                    send({"choices": [{"index": 0, "delta": {"content": word + " "}}]})
                finish = "stop"
            else:
                delta = {"tool_calls": [{"index": 0, **_tool_call(call)}]}
                send({"choices": [{"index": 0, "delta": {"role": "assistant", **delta}}]})
                finish = "tool_calls"
            # The usage rides on the finish chunk: a kill cannot separate the two, so
            # every complete response has its true count (none is estimated).
            send({"choices": [{"index": 0, "delta": {}, "finish_reason": finish}], "usage": usage})
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    return Handler


def _tool_call(call: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": f"call_{random.getrandbits(48):012x}",
        "type": "function",
        "function": {"name": call["name"], "arguments": json.dumps(call["arguments"])},
    }


def serve_fake(directory: Path, port: int, seed: int, latency: float) -> None:
    state = FakeState(directory, seed, latency)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), make_handler(state))
    server.daemon_threads = True
    (directory / "fake.pid").write_text(str(os.getpid()))
    server.serve_forever()


# --- processes ------------------------------------------------------------------------


def spawn(
    argv: list[str], log: Path, env: dict[str, str] | None = None, cwd: Path | None = None
) -> subprocess.Popen[bytes]:
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if WINDOWS else 0
    handle = log.open("ab")
    return subprocess.Popen(
        argv,
        stdout=handle,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        env=env,
        cwd=cwd,
        creationflags=flags,
        start_new_session=not WINDOWS,
    )


def hard_kill(pid: int) -> None:
    """Kill like a crash: ``taskkill /F`` (no tree) or ``SIGKILL``."""
    if WINDOWS:
        subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True, check=False)
    else:
        with contextlib.suppress(OSError):
            os.kill(pid, signal.SIGKILL)


def alive(pid: int) -> bool:
    if WINDOWS:
        out = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True, check=False
        ).stdout
        return str(pid) in out
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def fake_up(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2) as answer:
            return bool(answer.status == 200)
    except OSError:
        return False


def start_fake(directory: Path) -> int:
    """Start the fake server unless it runs; return its pid."""
    settings = json.loads((directory / "fake.json").read_text())
    port = int(settings["port"])
    if fake_up(port):
        return int((directory / "fake.pid").read_text())
    argv = [
        sys.executable,
        str(SELF),
        "fake-server",
        "--dir",
        str(directory),
        "--port",
        str(port),
        "--seed",
        str(random.randrange(1 << 30)),
        "--latency",
        str(settings["latency"]),
    ]
    process = spawn(argv, directory / "logs" / "fake.log")
    for _ in range(100):
        if fake_up(port):
            return process.pid
        time.sleep(0.1)
    raise RuntimeError("the fake server did not come up")


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


# --- the proxy ------------------------------------------------------------------------


class Proxy:
    """Forwards to the fake server; ``mode`` ``pass``, ``refuse`` or ``blackhole``."""

    def __init__(self, target: int) -> None:
        self.target = target
        self.mode = "pass"
        self.port = 0
        self.cuts = 0  # connections cut while data flowed (the client may estimate)
        self.swallowed = 0  # connections refused or blackholed (charged an estimate)
        self._server: asyncio.base_events.Server | None = None

    async def start(self) -> None:
        self._server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        self.port = int(self._server.sockets[0].getsockname()[1])

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            if self.mode != "pass":
                # The request may have been sent: the client charges its estimate.
                self.swallowed += 1
            if self.mode == "refuse":
                return
            if self.mode == "blackhole":
                while self.mode == "blackhole":
                    await asyncio.sleep(0.5)
                return
            try:
                up_reader, up_writer = await asyncio.open_connection("127.0.0.1", self.target)
            except OSError:
                return

            cut = False

            async def pump(src: asyncio.StreamReader, dst: asyncio.StreamWriter) -> None:
                nonlocal cut
                with contextlib.suppress(OSError, asyncio.CancelledError):
                    while data := await src.read(65536):
                        if self.mode != "pass":
                            if not cut:
                                cut = True
                                self.cuts += 1
                            return
                        dst.write(data)
                        await dst.drain()
                with contextlib.suppress(OSError):
                    dst.close()

            await asyncio.gather(pump(reader, up_writer), pump(up_reader, writer))
        finally:
            with contextlib.suppress(OSError):
                writer.close()

    async def close(self) -> None:
        if self._server is not None:
            self._server.close()


# --- the harness ----------------------------------------------------------------------


@dataclass
class Report:
    started: float = field(default_factory=time.time)
    seconds: float = 0.0
    goals_created: int = 0
    goals_completed: int = 0
    sessions: int = 0
    outages: int = 0
    crashed_sessions: int = 0
    faults: dict[str, int] = field(default_factory=dict)
    violations: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    checks: int = 0
    restarts_by_hook: int = 0
    max_bytes: dict[str, int] = field(default_factory=dict)
    token_gap: int = 0
    completion_minutes: list[float] = field(default_factory=list)
    leaks: list[str] = field(default_factory=list)


@dataclass
class Observed:
    revision: int = 0
    tokens: int = 0
    sessions: int = 0
    last_seq: int = 0


def dir_bytes(path: Path) -> int:
    total = 0
    if path.is_dir():
        for root, _, files in os.walk(path):
            for name in files:
                with contextlib.suppress(OSError):
                    total += (Path(root) / name).stat().st_size
    return total


class Soak:
    """One soak run; see the module docstring."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.rnd = random.Random(args.seed)
        self.base = (
            Path(args.dir).resolve() if args.dir else Path(tempfile.mkdtemp(prefix="soak31-"))
        )
        self.home = self.base / "home"
        self.workspace = self.base / "ws"
        self.userhome = self.base / "userhome"
        self.logs = self.base / "logs"
        self.report = Report()
        self.observed: dict[str, Observed] = {}
        self.tags: dict[str, str] = {}  # goal id -> tag
        self.targets: dict[str, int] = {}
        self.goal_started: dict[str, float] = {}
        self.service: subprocess.Popen[bytes] | None = None
        self.duplicate: subprocess.Popen[bytes] | None = None
        self.foreground: subprocess.Popen[bytes] | None = None
        self.current: str | None = None
        self.counter = 0
        self.last_injection = 0.0
        self.service_runs = 0
        self.stopping = False
        self.fake_down_since: float | None = None
        self.spawned: list[subprocess.Popen[bytes]] = []
        self.restarted_drafts: set[str] = set()
        self.fake_port = free_port()
        self.proxy = Proxy(self.fake_port)
        self.caps = {
            "traces": 8 * 1024 * 1024,
            "spill": 4 * 1024 * 1024,
            "goal_events": 256 * 1024,
        }

    # --- set-up ---------------------------------------------------------------------

    def env(self) -> dict[str, str]:
        env = dict(os.environ)
        for key in list(env):
            if key.startswith("ATROX_"):
                del env[key]
        real_docker = Path.home() / ".docker"
        env.update(
            {"USERPROFILE": str(self.userhome), "HOME": str(self.userhome), "PYTHONUNBUFFERED": "1"}
        )
        if real_docker.is_dir():
            env["DOCKER_CONFIG"] = str(real_docker)
        return env

    def atrox(self, *argv: str) -> list[str]:
        # --workspace names the soak directory on the command line, so the leak
        # check at the end finds every ATROX process the soak started.
        return [sys.executable, "-m", "atrox.cli.main", *argv, "--workspace", str(self.workspace)]

    def spawn(self, argv: list[str], log: Path) -> subprocess.Popen[bytes]:
        """Start an ATROX process and remember it (all are stopped at the end)."""
        process = spawn(argv, log, env=self.env(), cwd=self.workspace)
        self.spawned.append(process)
        return process

    def write_config(self) -> None:
        def q(value: str) -> str:
            return json.dumps(value)

        restart = [sys.executable, str(SELF), "ensure-fake", "--dir", str(self.base)]
        text = f"""
[paths]
home = {q(str(self.home))}

[provider]
base_url = {q(f"http://127.0.0.1:{self.proxy.port}/v1")}
model = "{MODEL}"
max_retries = 1

[provider.timeouts]
connect_s = 5
read_s = 20
total_s = 120

[permissions]
mode = "accept-edits"
unattended = "allow"
workspace = "trusted"

[memory]
enabled = false

[skills]
enabled = false

[watchdog]
first_wait_s = 2
max_wait_s = 15
restart_command = {json.dumps(restart)}
restart_after = 2
restart_timeout_s = 60
restart_cooldown_s = 20
restart_grace_s = 3

[hygiene]
auto_interval_s = 120
traces_max_bytes = {self.caps["traces"]}
traces_max_age_days = 3
sessions_max_age_days = 3
spill_max_bytes = {self.caps["spill"]}
spill_max_age_days = 3
goal_events_max_bytes = {self.caps["goal_events"]}
verify_logs_kept = 5
temp_max_age_s = 60
"""
        path = self.userhome / ".atrox" / "config.toml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def names(self) -> tuple[str, str]:
        """The sandbox container's name and the workspace id (verifier label)."""
        from atrox.core import SandboxConfig  # noqa: PLC0415 - the harness's own process
        from atrox.safety import workspace_id_for  # noqa: PLC0415
        from atrox.sandbox import container_name_for  # noqa: PLC0415

        config = SandboxConfig(workspace=self.workspace)
        return container_name_for(config), workspace_id_for(self.workspace)

    # --- the processes ----------------------------------------------------------------

    def start_service(self, *, duplicate: bool = False) -> subprocess.Popen[bytes]:
        self.service_runs += 1
        name = "duplicate" if duplicate else f"service-{self.service_runs}"
        return self.spawn(
            self.atrox("goal", "resume", "--all", "--rescan", "5s"), self.logs / f"{name}.log"
        )

    def new_goal(self) -> None:
        self.counter += 1
        tag = f"g{self.counter}"
        target = self.rnd.randint(6, 14)
        script = self.workspace / f"verify-{tag}.sh"
        # LF line ends on every platform: the script runs in the Linux container.
        script.write_bytes(f'#!/bin/bash\ntest "$(wc -l < soak-{tag}.log)" -ge {target}\n'.encode())
        out = subprocess.run(
            self.atrox(
                "goal",
                "new",
                "--objective",
                f"Append ticks to a log. SOAKTAG={tag} TARGET={target}",
                "--criterion",
                f"soak-{tag}.log has {target} lines",
                "--verify",
                str(script),
                "--wall-clock",
                "4h",
                "--max-sessions",
                "300",
                "--no-progress",
                "60",
            ),
            capture_output=True,
            text=True,
            env=self.env(),
            cwd=self.workspace,
            check=False,
        )
        found = re.search(r"created (goal_[0-9A-Z]{26})", out.stdout)
        if found is None:
            self.report.notes.append(f"goal new failed: {out.stdout[-300:]} {out.stderr[-300:]}")
            return
        goal = found.group(1)
        self.tags[goal], self.targets[goal] = tag, target
        self.goal_started[goal] = time.time()
        self.current = goal
        self.report.goals_created += 1
        self.foreground = self.spawn(
            self.atrox("goal", "start", goal), self.logs / f"foreground-{tag}.log"
        )

    # --- faults -----------------------------------------------------------------------

    def count(self, fault: str) -> None:
        self.report.faults[fault] = self.report.faults.get(fault, 0) + 1

    async def fault(self) -> None:
        choices: list[tuple[str, float]] = [
            ("kill_fake", 0.18),
            ("kill_service", 0.2),
            ("kill_foreground", 0.08),
            ("kill_container", 0.15),
            ("network_refuse", 0.13),
            ("network_blackhole", 0.1),
            ("duplicate_service", 0.08),
            ("disk_pressure", 0.08),
        ]
        names, weights = zip(*choices, strict=True)
        fault = self.rnd.choices(names, weights)[0]
        self.count(fault)
        print(f"[{time.strftime('%H:%M:%S')}] fault: {fault}", flush=True)
        if fault == "kill_fake":
            with contextlib.suppress(OSError, ValueError):
                hard_kill(int((self.base / "fake.pid").read_text()))
            if self.rnd.random() < 0.5:
                await asyncio.sleep(self.rnd.uniform(5, 40))
                if not fake_up(self.fake_port):
                    await asyncio.to_thread(start_fake, self.base)
            # else: left for the watchdog's restart command (checked below)
        elif fault == "kill_service" and self.service is not None:
            hard_kill(self.service.pid)
        elif fault == "kill_foreground" and self.foreground is not None:
            hard_kill(self.foreground.pid)
        elif fault == "kill_container":
            container, _ = self.names()
            subprocess.run(["docker", "kill", container], capture_output=True, check=False)
        elif fault in ("network_refuse", "network_blackhole"):
            self.proxy.mode = "refuse" if fault == "network_refuse" else "blackhole"
            await asyncio.sleep(self.rnd.uniform(10, 45))
            self.proxy.mode = "pass"
        elif fault == "duplicate_service" and self.duplicate is None:
            self.duplicate = self.start_service(duplicate=True)
            await asyncio.sleep(30)
            if self.duplicate.poll() is None:
                hard_kill(self.duplicate.pid)
            self.duplicate = None
        elif fault == "disk_pressure":
            self.inject_junk()

    def inject_junk(self) -> None:
        """Old junk that the automatic clean-up must remove (disk pressure)."""
        from atrox.core import IdGenerator  # noqa: PLC0415

        old = time.time() - 10 * 86_400
        ids = IdGenerator(time_ms=lambda: int(old * 1000))
        junk = [self.home / "traces" / f"{ids.session_id()}.jsonl" for _ in range(12)]
        junk += [self.home / "sessions" / f"{ids.session_id()}.jsonl" for _ in range(6)]
        junk += [self.workspace / ".agent" / "logs" / "out" / f"junk_{i}.log" for i in range(6)]
        for path in junk:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"j" * 512 * 1024)
            os.utime(path, (old, old))
        self.last_injection = time.time()

    # --- invariants -------------------------------------------------------------------

    def violation(self, text: str) -> None:
        if text not in self.report.violations:
            print(f"VIOLATION: {text}", flush=True)
            self.report.violations.append(text)

    def served(self) -> tuple[dict[str, int], dict[str, int]]:
        """Per tag: the tokens the fake server handed out, and the allowance for cut-offs.

        A response cut short (the server killed mid-stream) reached the client without
        its usage, so the client estimated it; the allowance bounds that estimate.
        """
        totals: dict[str, int] = {}
        started: dict[str, tuple[str, int]] = {}
        done: set[str] = set()
        path = self.base / "served.jsonl"
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                with contextlib.suppress(ValueError, KeyError, TypeError):
                    item = json.loads(line)
                    if "done" in item:
                        done.add(str(item["done"]))
                        continue
                    totals[item["tag"]] = totals.get(item["tag"], 0) + int(item["tokens"])
                    started[str(item.get("id"))] = (item["tag"], int(item["tokens"]))
        allowance: dict[str, int] = {}
        for served_id, (tag, tokens) in started.items():
            if served_id not in done:
                allowance[tag] = allowance.get(tag, 0) + 2 * tokens + 8000
        return totals, allowance

    def check(self) -> None:  # noqa: PLR0912 - one branch per invariant
        from atrox.goals import GoalRecord, GoalState  # noqa: PLC0415

        self.report.checks += 1
        served, allowance = self.served()
        cut_by_proxy = (self.proxy.cuts + self.proxy.swallowed) * 12_000
        gap = 0
        for state_file in sorted(self.home.glob("goals/*/goal_*/state.json")):
            goal = state_file.parent.name
            try:
                record = GoalRecord.from_json(json.loads(state_file.read_bytes()))
            except (OSError, ValueError, KeyError) as exc:
                self.violation(f"{goal}: state file unreadable: {exc}")
                continue
            seen = self.observed.setdefault(goal, Observed())
            if record.revision < seen.revision:
                self.violation(f"{goal}: revision went down {seen.revision} -> {record.revision}")
            if record.tokens < seen.tokens:
                self.violation(f"{goal}: tokens went down {seen.tokens} -> {record.tokens}")
            if record.sessions < seen.sessions and record.outage is None:
                # An outage gives its session back; anything else must not.
                last = record.history[-1].ended if record.history else ""
                if last != "outage":
                    self.violation(f"{goal}: sessions went down without an outage")
            seen.revision, seen.tokens, seen.sessions = (
                record.revision,
                record.tokens,
                record.sessions,
            )
            if record.sessions > 300:
                self.violation(f"{goal}: {record.sessions} sessions, over the budget")
            ids = [e.session_id for e in record.history if e.session_id not in ("", "?")]
            if len(ids) != len(set(ids)):
                self.violation(f"{goal}: a session id appears twice in the history")
            tag = self.tags.get(goal)
            if tag is not None:
                allowed = allowance.get(tag, 0) + cut_by_proxy
                if record.tokens > served.get(tag, 0) + allowed:
                    self.violation(
                        f"{goal}: counts {record.tokens} tokens, the server handed out "
                        f"{served.get(tag, 0)} (+{allowed} for cut-offs)"
                    )
                gap += served.get(tag, 0) - record.tokens
            if record.state is GoalState.COMPLETED and (
                record.last_verify is None or not record.last_verify.passed
            ):
                self.violation(f"{goal}: completed without a passing verifier")
            self.check_events(goal, state_file.parent, seen)
        self.report.token_gap = gap
        violations = self.base / "violations.jsonl"
        if violations.exists() and violations.read_text().strip():
            self.violation("two requests of one goal overlapped at the model server")
        _, workspace_id = self.names()
        listed = subprocess.run(
            ["docker", "ps", "-aq", "--filter", f"label=atrox.verifier={workspace_id}"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.split()
        if len(listed) > 1:
            self.violation(f"{len(listed)} verifier containers at once")
        self.check_caps()

    def check_events(self, goal: str, home: Path, seen: Observed) -> None:
        last = 0
        for name in ("events.1.jsonl", "events.jsonl"):
            path = home / name
            if not path.exists():
                continue
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    seq = int(json.loads(line)["seq"])
                except (ValueError, KeyError, TypeError):
                    continue
                if seq <= last:
                    self.violation(f"{goal}: event seq {seq} after {last} in {name}")
                    return
                last = seq
        seen.last_seq = last

    def check_caps(self) -> None:
        sizes = {
            "traces": dir_bytes(self.home / "traces"),
            "spill": dir_bytes(self.workspace / ".agent" / "logs" / "out"),
            "goal_events": max(
                (p.stat().st_size for p in self.home.glob("goals/*/goal_*/events.jsonl")),
                default=0,
            ),
        }
        for key, value in sizes.items():
            self.report.max_bytes[key] = max(self.report.max_bytes.get(key, 0), value)
        stamp = self.home / "hygiene" / "last_run.json"
        try:
            ran = stamp.stat().st_mtime
        except OSError:
            return
        if ran < self.last_injection + 5 or time.time() - ran > 60:
            return  # judge sizes only shortly after a clean-up that followed the injection
        slack = {"traces": 8 * 1024 * 1024, "spill": 3 * 1024 * 1024, "goal_events": 64 * 1024}
        for key in ("traces", "spill"):
            if sizes[key] > self.caps[key] + slack[key]:
                self.violation(
                    f"{key} hold {sizes[key]} bytes after a clean-up (cap {self.caps[key]})"
                )
        if sizes["goal_events"] > self.caps["goal_events"] + slack["goal_events"]:
            self.violation(f"a goal event stream holds {sizes['goal_events']} bytes")

    def progress(self) -> None:
        """Follow the current goal; start the next when it completed."""
        from atrox.goals import GoalRecord, GoalState  # noqa: PLC0415

        goal = self.current
        if goal is None:
            self.new_goal()
            return
        paths = list(self.home.glob(f"goals/*/{goal}/state.json"))
        if not paths:
            return
        with contextlib.suppress(OSError, ValueError):
            record = GoalRecord.from_json(json.loads(paths[0].read_bytes()))
            foreground = self.foreground
            if record.state is GoalState.DRAFT and (
                foreground is None or foreground.poll() is not None
            ):
                # `goal start` was killed before it activated the goal: a draft waits
                # for a person (the service never starts drafts), so start it again,
                # once. A second time means `goal start` itself fails: say so.
                if goal in self.restarted_drafts:
                    code = foreground.returncode if foreground is not None else None
                    self.violation(f"{goal}: `goal start` failed twice (exit {code})")
                    self.current = None
                    return
                self.restarted_drafts.add(goal)
                self.report.notes.append(f"{goal}: started again (killed while a draft)")
                self.foreground = self.spawn(
                    self.atrox("goal", "start", goal),
                    self.logs / f"foreground-{self.tags[goal]}-again.log",
                )
                return
            if record.state is GoalState.COMPLETED:
                minutes = (time.time() - self.goal_started[goal]) / 60
                self.report.goals_completed += 1
                self.report.completion_minutes.append(round(minutes, 2))
                self.report.sessions += record.sessions
                self.report.outages += sum(1 for e in record.history if e.ended == "outage")
                self.report.crashed_sessions += sum(
                    1 for e in record.history if e.ended == "crashed"
                )
                print(
                    f"[{time.strftime('%H:%M:%S')}] {goal} completed after "
                    f"{record.sessions} sessions, {minutes:.1f} min",
                    flush=True,
                )
                self.current = None
            elif record.state not in (
                GoalState.DRAFT,
                GoalState.ACTIVE,
                GoalState.WORKING,
                GoalState.SLEEPING,
                GoalState.WAITING_ON_JOB,
                GoalState.VERIFYING,
            ):
                self.violation(f"{goal} stopped in {record.state.value}: {record.reason}")
                self.current = None
            elif time.time() - self.goal_started[goal] > self.args.stall_minutes * 60:
                self.violation(f"{goal} made no completion in {self.args.stall_minutes} min")
                self.current = None

    # --- running ----------------------------------------------------------------------

    async def run(self) -> int:
        for path in (self.home, self.workspace, self.userhome, self.logs):
            path.mkdir(parents=True, exist_ok=True)
        print(f"soak directory: {self.base}", flush=True)
        (self.base / "fake.json").write_text(
            json.dumps({"port": self.fake_port, "latency": self.args.latency})
        )
        await self.proxy.start()
        self.write_config()
        await asyncio.to_thread(start_fake, self.base)
        self.service = self.start_service()
        deadline = time.time() + self.args.seconds
        next_fault = time.time() + self.rnd.expovariate(1 / self.args.fault_every)
        next_check = time.time() + self.args.check_every
        fault_task: asyncio.Task[None] | None = None
        try:
            while time.time() < deadline:
                await asyncio.sleep(1)
                if self.service.poll() is not None:
                    await asyncio.sleep(3)  # Restart=on-failure, RestartSec=3
                    self.service = self.start_service()
                self.watch_fake(fault_task)
                await asyncio.to_thread(self.progress)
                if time.time() >= next_fault and (fault_task is None or fault_task.done()):
                    fault_task = asyncio.ensure_future(self.fault())
                    next_fault = time.time() + self.rnd.expovariate(1 / self.args.fault_every)
                if time.time() >= next_check:
                    await asyncio.to_thread(self.check)
                    next_check = time.time() + self.args.check_every
        finally:
            if fault_task is not None:
                fault_task.cancel()
            self.proxy.mode = "pass"
            await asyncio.to_thread(self.check)
            await self.shut_down()
        self.report.seconds = time.time() - self.report.started
        self.report.restarts_by_hook = self.restarts_by_hook()
        self.write_report()
        return 1 if self.report.violations or self.report.leaks else 0

    def watch_fake(self, fault_task: asyncio.Task[None] | None) -> None:
        """A fake server left down (for the restart command) must be back within 3 min."""
        if fault_task is not None and not fault_task.done():
            return
        if fake_up(self.fake_port):
            self.fake_down_since = None
            return
        now = time.time()
        if self.fake_down_since is None:
            self.fake_down_since = now
        elif now - self.fake_down_since > 180:
            self.violation("the model server stayed down 3 min: the restart command did not run")
            start_fake(self.base)
            self.fake_down_since = None

    def restarts_by_hook(self) -> int:
        count = 0
        for path in self.home.glob("audit/**/*.jsonl"):
            with contextlib.suppress(OSError):
                count += path.read_text(encoding="utf-8").count('"action":"watchdog.restart"')
        return count

    async def shut_down(self) -> None:
        for process in self.spawned:
            if process.poll() is None:
                hard_kill(process.pid)
        await asyncio.sleep(3)
        subprocess.run(
            self.atrox("sandbox", "down"),
            capture_output=True,
            env=self.env(),
            cwd=self.workspace,
            check=False,
            timeout=120,
        )
        container, workspace_id = self.names()
        with contextlib.suppress(OSError, ValueError):
            hard_kill(int((self.base / "fake.pid").read_text()))
        await self.proxy.close()
        await asyncio.sleep(2)
        left = subprocess.run(
            ["docker", "ps", "-aq", "--filter", f"name=^{container}$"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.split()
        left += subprocess.run(
            ["docker", "ps", "-aq", "--filter", f"label=atrox.verifier={workspace_id}"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.split()
        if left:
            self.report.leaks.append(f"containers left: {left}")
            subprocess.run(["docker", "rm", "-f", *left], capture_output=True, check=False)
        for line in self.processes():
            self.report.leaks.append(f"process left: {line}")

    def processes(self) -> list[str]:
        """Processes whose command line names the soak directory, but not this one.

        This process and its ancestors (``uv run``, the venv launcher) are left out:
        their command lines name the directory too when ``--dir`` is given.
        """
        marker = str(self.base)
        own = self.ancestry()
        if WINDOWS:
            script = (
                "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*"
                + marker.replace("'", "''")
                + '*\' } | ForEach-Object { "$($_.ProcessId) $($_.CommandLine)" }'
            )
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command", script],
                capture_output=True,
                text=True,
                check=False,
            ).stdout
        else:
            out = subprocess.run(
                ["ps", "-eo", "pid,args"], capture_output=True, text=True, check=False
            ).stdout
            out = "\n".join(line for line in out.splitlines() if marker in line)
        return [
            line.strip()
            for line in out.splitlines()
            if line.strip() and line.split()[0] not in own and "Get-CimInstance" not in line
        ]

    def ancestry(self) -> set[str]:
        """The ids of this process and of every process above it."""
        if WINDOWS:
            script = (
                f"$p = {os.getpid()}; while ($p) {{ $p; "
                '$p = (Get-CimInstance Win32_Process -Filter "ProcessId=$p").ParentProcessId }'
            )
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command", script],
                capture_output=True,
                text=True,
                check=False,
            ).stdout
            return {line.strip() for line in out.splitlines() if line.strip().isdigit()}
        own: set[str] = set()
        pid = os.getpid()
        while pid > 1 and str(pid) not in own:
            own.add(str(pid))
            try:
                stat = Path(f"/proc/{pid}/stat").read_text()
                pid = int(stat.rsplit(")", 1)[1].split()[1])
            except (OSError, ValueError, IndexError):
                break
        return own

    def write_report(self) -> None:
        data = asdict(self.report)
        data["directory"] = str(self.base)
        data["hours"] = round(self.report.seconds / 3600, 2)
        (self.base / "report.json").write_text(json.dumps(data, indent=2))
        print(json.dumps(data, indent=2), flush=True)


def ensure_fake(directory: Path) -> int:
    """The watchdog's restart command: start the fake server if it is not running."""
    settings = json.loads((directory / "fake.json").read_text())
    if fake_up(int(settings["port"])):
        print("the fake server is up")
        return 0
    start_fake(directory)
    print("started the fake server")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run the soak test")
    run.add_argument("--hours", type=float, default=None)
    run.add_argument("--minutes", type=float, default=None)
    run.add_argument("--dir", default=None, help="where everything goes (default: a temp dir)")
    run.add_argument("--seed", type=int, default=31)
    run.add_argument("--fault-every", type=float, default=60.0, help="mean seconds between faults")
    run.add_argument("--check-every", type=float, default=30.0)
    run.add_argument("--latency", type=float, default=0.15, help="fake model seconds per reply")
    run.add_argument("--stall-minutes", type=float, default=25.0)
    run.add_argument("--keep", action="store_true", help="keep the soak directory")
    fake = sub.add_parser("fake-server")
    fake.add_argument("--dir", required=True)
    fake.add_argument("--port", type=int, required=True)
    fake.add_argument("--seed", type=int, default=1)
    fake.add_argument("--latency", type=float, default=0.15)
    ensure = sub.add_parser("ensure-fake")
    ensure.add_argument("--dir", required=True)
    args = parser.parse_args(argv)
    if args.command == "fake-server":
        serve_fake(Path(args.dir), args.port, args.seed, args.latency)
        return 0
    if args.command == "ensure-fake":
        return ensure_fake(Path(args.dir))
    hours = args.hours if args.hours is not None else (args.minutes or 120) / 60
    args.seconds = hours * 3600
    soak = Soak(args)
    code = asyncio.run(soak.run())
    if not args.keep and code == 0 and args.dir is None:
        shutil.rmtree(soak.base, ignore_errors=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
