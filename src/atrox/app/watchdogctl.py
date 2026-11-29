"""The model-server watchdog wired to the real server, Docker and the restart command.

``atrox.goals.watchdog`` decides *when* to check and when to restart; this module
builds what it needs from the configuration:

* :class:`InfrastructureCheck` asks the model server (``GET /models``, no generation
  request, so a single-slot server is not kept busy) and Docker whether they answer.
* :class:`CommandRestarter` runs ``[watchdog] restart_command``, the user's own
  command (for LM Studio, an ``lms`` invocation that loads the model again). It is
  **never run unless configured**, only the user's configuration can set it (a
  project file cannot, ``USER_ONLY_KEYS``), it runs without a shell, with a timeout
  and a capped output, and at most once per ``restart_cooldown_s`` for the whole
  ATROX home: a lock (``<home>/watchdog/restart.lock``) keeps two processes (two
  goals) from restarting the server at the same time, and a time stamp
  (``last_restart.json``, written *before* the command runs, so a crash during a
  restart still counts) keeps the next from restarting it again right after. Every
  run is written to the audit log (``watchdog.restart``).
* :func:`model_watchdog` puts them together for a goal supervisor or a headless run.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from atrox.app.paths import AppPaths
from atrox.app.sandboxctl import check_docker
from atrox.app.session import Wiring
from atrox.core import (
    AtroxConfig,
    AtroxError,
    Clock,
    FileLock,
    FileLockedError,
    SandboxError,
    atomic_write_bytes,
    canonical_json,
)
from atrox.events import format_ts
from atrox.goals import MODEL_DOWN, RestartOutcome, RestartResult, Watchdog, WatchdogSettings
from atrox.goals.keeper import parse_ts
from atrox.goals.watchdog import Notify
from atrox.providers.health import probe_server
from atrox.safety import Actor, AuditLog
from atrox.sandbox import AsyncioProcessRunner, ProcessRunner

__all__ = [
    "RESTART_RULE_ID",
    "CommandRestarter",
    "InfrastructureCheck",
    "model_watchdog",
    "restarter_for",
    "watchdog_settings",
]

RESTART_RULE_ID: Final[str] = "watchdog.restart"
"""The audit ``action`` and ``rule_id`` of a run of the restart command."""

_LOCK: Final[str] = "restart.lock"
_STAMP: Final[str] = "last_restart.json"
_OUTPUT_BYTES: Final[int] = 16 * 1024
_TAIL_CHARS: Final[int] = 300


@dataclass(frozen=True, slots=True)
class InfrastructureCheck:
    """Asks the model server and Docker whether they answer (``HealthCheck``).

    Attributes:
        config: The configuration (provider, sandbox).
        env: The environment (API keys).
        wiring: Replacements: a provider or a backend handed in counts as there.
    """

    config: AtroxConfig
    env: Mapping[str, str]
    wiring: Wiring | None = None

    async def check(self, *, model: bool = True) -> str | None:
        """Return ``None`` when everything answers, else what does not."""
        wiring = self.wiring
        if model and (wiring is None or wiring.provider is None):
            prober = wiring.prober if wiring is not None and wiring.prober is not None else None
            try:
                probe = (
                    await prober(self.config.provider)
                    if prober is not None
                    else await probe_server(self.config.provider, env=self.env)
                )
            except (AtroxError, OSError) as exc:
                return f"{MODEL_DOWN}: {exc}"
            if not probe.reachable:
                return f"{MODEL_DOWN}: {probe.detail}"
        if self.config.sandbox.backend == "docker" and (wiring is None or wiring.backend is None):
            runner = wiring.runner if wiring is not None else None
            try:
                await check_docker(runner)
            except SandboxError as exc:
                return str(exc)
        return None


@dataclass(frozen=True, slots=True)
class CommandRestarter:
    """Runs the user's restart command, once per cool-down for the whole home.

    Attributes:
        command: The program and its arguments (never empty).
        directory: ``<home>/watchdog``: the lock and the time stamp.
        clock: Time source.
        runner: Runs the command on the host.
        timeout_s: How long it may run.
        cooldown_s: The shortest time between two runs.
        audit: Where each run is recorded; ``None`` records nothing.
        env: The command's environment; ``None`` inherits ATROX's.
    """

    command: tuple[str, ...]
    directory: Path
    clock: Clock
    runner: ProcessRunner
    timeout_s: float
    cooldown_s: float
    audit: AuditLog | None = None
    env: Mapping[str, str] | None = None

    async def restart(self, problem: str) -> RestartResult:
        """Run the command unless another process does or did a moment ago."""
        lock = FileLock(self.directory / _LOCK)
        try:
            lock.acquire()
        except FileLockedError:
            return RestartResult(
                RestartOutcome.DECLINED, "another ATROX process is restarting the server"
            )
        except OSError as exc:
            return RestartResult(RestartOutcome.DECLINED, f"cannot take the restart lock: {exc}")
        try:
            age = self._since_last()
            if age is not None and age < self.cooldown_s:
                return RestartResult(
                    RestartOutcome.DECLINED,
                    f"the server was restarted {age:.0f}s ago (cool-down {self.cooldown_s:g}s)",
                )
            now = format_ts(self.clock.now())
            stamp = canonical_json({"at": now, "command": list(self.command)})
            atomic_write_bytes(self.directory / _STAMP, stamp.encode("utf-8"))
            result = await self._run()
            self._record(problem, result)
            return result
        finally:
            lock.release()

    async def _run(self) -> RestartResult:
        try:
            done = await self.runner.run(
                self.command,
                timeout_s=self.timeout_s,
                env=self.env,
                max_output_bytes=_OUTPUT_BYTES,
            )
        except SandboxError as exc:
            return RestartResult(RestartOutcome.FAILED, f"could not start {self.command[0]}: {exc}")
        output = (done.stdout + b"\n" + done.stderr).decode("utf-8", errors="replace").strip()
        tail = " ".join(output.split())[-_TAIL_CHARS:]
        if done.timed_out:
            return RestartResult(
                RestartOutcome.FAILED, f"timed out after {self.timeout_s:g}s {tail}".strip()
            )
        how = f"exit {done.exit_code}" + (f": {tail}" if tail else "")
        outcome = RestartOutcome.RESTARTED if done.exit_code == 0 else RestartOutcome.FAILED
        return RestartResult(outcome, how)

    def _since_last(self) -> float | None:
        try:
            data = json.loads((self.directory / _STAMP).read_bytes())
            then = parse_ts(str(data["at"]))
        except (OSError, ValueError, KeyError, TypeError):
            return None
        return (self.clock.now() - then).total_seconds()

    def _record(self, problem: str, result: RestartResult) -> None:
        if self.audit is None:
            return
        try:
            self.audit.append(
                actor=Actor.RULE,
                action=RESTART_RULE_ID,
                target=self.command[0],
                rule_id=RESTART_RULE_ID,
                details={
                    "command": list(self.command),
                    "problem": problem[:500],
                    "ok": result.ok,
                    "detail": result.detail,
                },
            )
        except AtroxError:
            return  # the restart happened; a missing record is not a reason to fail


def watchdog_settings(config: AtroxConfig) -> WatchdogSettings:
    """The watchdog's pacing from ``[watchdog]``."""
    watchdog = config.watchdog
    return WatchdogSettings(
        first_wait_s=watchdog.first_wait_s,
        max_wait_s=watchdog.max_wait_s,
        restart_after=watchdog.restart_after,
        max_restarts=watchdog.max_restarts,
        restart_grace_s=watchdog.restart_grace_s,
    )


def restarter_for(
    config: AtroxConfig,
    clock: Clock,
    *,
    runner: ProcessRunner | None = None,
    audit: AuditLog | None = None,
    env: Mapping[str, str] | None = None,
) -> CommandRestarter | None:
    """The restarter of ``[watchdog] restart_command``; ``None`` when none is set."""
    watchdog = config.watchdog
    if not watchdog.restart_command:
        return None
    return CommandRestarter(
        command=watchdog.restart_command,
        directory=AppPaths.from_config(config).home / "watchdog",
        clock=clock,
        runner=runner if runner is not None else AsyncioProcessRunner(clock),
        timeout_s=watchdog.restart_timeout_s,
        cooldown_s=watchdog.restart_cooldown_s,
        audit=audit,
        env=env,
    )


def model_watchdog(  # noqa: PLR0913 - everything a watchdog is built from
    config: AtroxConfig,
    clock: Clock,
    *,
    env: Mapping[str, str],
    wiring: Wiring | None = None,
    audit: AuditLog | None = None,
    notify: Notify | None = None,
) -> Watchdog:
    """A watchdog over the configured model server (and Docker), with the restart command."""
    runner = wiring.runner if wiring is not None else None
    health = InfrastructureCheck(config, env, wiring)
    restarter = restarter_for(config, clock, runner=runner, audit=audit)
    if notify is None:
        return Watchdog(health, clock, restarter=restarter, settings=watchdog_settings(config))
    return Watchdog(
        health, clock, restarter=restarter, settings=watchdog_settings(config), notify=notify
    )
