"""The terminal UI waits for the model server like goals and ``atrox -p`` do (#94).

The model is ``ScriptedProvider`` (a ``Fail(ProviderUnavailable)`` step is the server
going away); the watchdog asks a fake health check the test turns on and off, so the
outage lasts exactly as long as the test wants and nothing real is stopped.
"""

import asyncio
from dataclasses import replace
from pathlib import Path

from textual.pilot import Pilot
from tui_fixtures import MODEL, Harness, call, running

from atrox.app import InteractiveRequest, Session
from atrox.app.testing import fake_wiring
from atrox.core import (
    AssistantMessage,
    ProviderConfig,
    ProviderUnavailable,
    RateLimited,
    SystemClock,
    ToolMessage,
    UserMessage,
    load_config,
)
from atrox.goals.watchdog import (
    MODEL_DOWN,
    NoticeKind,
    Notify,
    Watchdog,
    WatchdogNotice,
    WatchdogSettings,
)
from atrox.providers import TextDelta
from atrox.providers.fake import Fail, response
from atrox.providers.health import ModelInfo, ServerProbe
from atrox.tui.app import AtroxApp
from atrox.tui.blocks import AssistantBlock, UserBlock
from atrox.tui.launch import run_tui
from atrox.tui.model import StatusModel
from atrox.tui.state import UiState
from atrox.tui.statusbar import status_line
from atrox.tui.theme import DARK
from atrox.tui.waiting import (
    FIRST_WAIT_CAP_S,
    MAX_WAIT_CAP_S,
    ServerWait,
    WatchdogFactory,
    interactive_settings,
)

DOWN = Fail(ProviderUnavailable("connection refused"))


class FakeServer:
    """The health check's answer: down until the test brings it up."""

    def __init__(self) -> None:
        self.up = False
        self.checks = 0
        self.builds = 0
        self.waits: list[float] = []  # every wait the watchdog announced

    async def check(self, *, model: bool = True) -> str | None:
        del model
        self.checks += 1
        return None if self.up else f"{MODEL_DOWN}: connection refused"


def watchdog_over(
    server: FakeServer, wait_s: float = 30.0, max_wait_s: float | None = None
) -> WatchdogFactory:
    """A watchdog over ``server`` that waits ``wait_s`` between checks (Ctrl+R skips it)."""

    def build(session: Session, notify: Notify) -> Watchdog:
        del session
        server.builds += 1

        def told(step: WatchdogNotice) -> None:
            if step.kind is NoticeKind.WAITING:
                server.waits.append(step.wait_s)
            notify(step)

        settings = WatchdogSettings(
            first_wait_s=wait_s, max_wait_s=max_wait_s if max_wait_s is not None else wait_s
        )
        return Watchdog(server, SystemClock(), settings=settings, notify=told)

    return build


async def counting_down(ui: Harness) -> None:
    """Wait until the UI waits for the server and counts down to the next check."""

    def counting() -> bool:
        wait = ui.app.server_wait
        return ui.app.waiting and wait is not None and wait.remaining_s is not None

    await ui.wait_for(counting)


async def idle_with(ui: Harness, text: str) -> None:
    await ui.wait_for(
        lambda: ui.app.machine.state is UiState.IDLE and text in ui.screen_text(), limit_s=30
    )


def user_texts(ui: Harness) -> list[str]:
    return [
        m.text
        for m in ui.app.session.history
        if isinstance(m, UserMessage) and not m.text.startswith("[system note]")
    ]


async def test_a_turn_waits_for_the_server_and_carries_on_when_it_is_back(
    tmp_path: Path,
) -> None:
    server = FakeServer()
    async with running(
        tmp_path, [DOWN], response("All done."), watchdog=watchdog_over(server)
    ) as ui:
        await ui.send("fix the bug")
        await counting_down(ui)
        screen = ui.screen_text()
        last = screen.splitlines()[-1]
        assert "model server unavailable — retrying in" in last
        assert "Ctrl+R retry now" in last
        assert "Esc stop" in last
        assert "model server unavailable (" in screen  # the notice in the conversation
        assert not ui.app.busy

        # Ctrl+R checks at once; the server is still down, so the wait goes on.
        await ui.pilot.press("ctrl+r")
        await ui.wait_for(lambda: server.checks == 1)
        await counting_down(ui)
        assert ui.app.waiting

        server.up = True
        await ui.pilot.press("ctrl+r")
        await idle_with(ui, "All done.")
        assert "the model server is back: carrying the turn on" in ui.screen_text()
        assert "model server unavailable —" not in ui.screen_text().splitlines()[-1]
        result = ui.app.session.last_result
        assert result is not None
        assert result.reason == "completed"
        # The user's message was sent once and is in the history once.
        assert user_texts(ui) == ["fix the bug"]
        assert len(ui.app.query(UserBlock)) == 1
        calls = ui.fakes.provider.calls
        assert len(calls) == 2
        assert [m.text for m in calls[1].messages if isinstance(m, UserMessage)] == ["fix the bug"]


async def test_esc_stops_waiting_and_continue_carries_on_later(tmp_path: Path) -> None:
    server = FakeServer()
    async with running(
        tmp_path, [DOWN], response("Done later."), watchdog=watchdog_over(server)
    ) as ui:
        await ui.send("fix the bug")
        await counting_down(ui)
        await ui.pilot.press("escape")
        await idle_with(ui, "stopped waiting for the model server")
        assert ui.app.server_wait is None
        assert "model server unavailable —" not in ui.screen_text().splitlines()[-1]
        result = ui.app.session.last_result
        assert result is not None
        assert result.reason == "provider_unavailable"
        assert ui.fakes.provider.remaining == 1

        await ui.send("/continue")
        await idle_with(ui, "Done later.")
        assert user_texts(ui) == ["fix the bug"]


async def test_commands_work_while_waiting_and_messages_are_queued(tmp_path: Path) -> None:
    server = FakeServer()
    async with running(
        tmp_path,
        [DOWN],
        response("first answer"),
        response("second answer"),
        watchdog=watchdog_over(server),
        guardrails={"mode": "off"},
        project_trusted=False,
        permissions={"workspace": "auto"},
    ) as ui:
        await ui.send("first task")
        await counting_down(ui)
        last = ui.screen_text().splitlines()[-1]
        # The badges stay on screen next to the wait.
        assert "UNTRUSTED" in last
        assert "GUARDRAILS OFF" in last
        assert "model server unavailable" in last

        await ui.send("/help")
        await ui.wait_for(lambda: "interrupt the turn" in ui.screen_text())
        await ui.send("/model")
        await ui.wait_for(lambda: "compacts at" in ui.screen_text())
        await ui.send("/compact")
        await ui.wait_for(lambda: "/compact has to wait" in ui.screen_text())
        assert ui.app.waiting

        await ui.send("second task")
        await ui.wait_for(lambda: ui.app.queued == ["second task"])
        assert "queued: sent once the model server is back" in ui.screen_text()
        assert ui.app.waiting

        server.up = True
        await ui.pilot.press("ctrl+r")
        # Both answers came (the screen may have scrolled past the first; /help is long).
        await ui.wait_for(
            lambda: ui.app.machine.state is UiState.IDLE and ui.fakes.provider.remaining == 0,
            limit_s=30,
        )
        await ui.settle()
        assert user_texts(ui) == ["first task", "second task"]
        result = ui.app.session.last_result
        assert result is not None
        assert result.reason == "completed"
        answers = [block.text.strip() for block in ui.app.query(AssistantBlock)]
        assert answers == ["first answer", "second answer"]


async def test_the_server_coming_back_by_itself_resumes_the_turn(tmp_path: Path) -> None:
    server = FakeServer()
    server.up = True  # back by the first check, after a short wait
    async with running(
        tmp_path, [DOWN], response("All done."), watchdog=watchdog_over(server, 0.05)
    ) as ui:
        await ui.send("fix the bug")
        await idle_with(ui, "All done.")
        assert server.checks == 1
        assert user_texts(ui) == ["fix the bug"]


async def test_exiting_while_waiting_closes_cleanly(tmp_path: Path) -> None:
    server = FakeServer()
    async with running(tmp_path, [DOWN], watchdog=watchdog_over(server)) as ui:
        await ui.send("fix the bug")
        await counting_down(ui)
        await ui.send("/exit")
        await ui.wait_for(lambda: ui.app.machine.state is UiState.CLOSED)
        assert ui.app.server_wait is None


# --- one turn, several outages -----------------------------------------------------------

REFUSED = Fail(RateLimited("HTTP 429: the server is busy"))


async def test_a_server_that_answers_checks_but_refuses_chat_backs_off(tmp_path: Path) -> None:
    # The health check passes every time, the chat request fails twice (busy, then
    # down after send): one watchdog, and each outage waits twice as long as the last.
    server = FakeServer()
    server.up = True
    async with running(
        tmp_path,
        [REFUSED],
        [DOWN],
        response("All done."),
        watchdog=watchdog_over(server, 0.05, max_wait_s=10.0),
    ) as ui:
        await ui.send("fix the bug")
        await idle_with(ui, "All done.")
        assert server.builds == 1
        assert server.waits == [0.05, 0.1]
        assert user_texts(ui) == ["fix the bug"]
        result = ui.app.session.last_result
        assert result is not None
        assert result.reason == "completed"


async def test_waiting_is_capped_per_turn_and_the_turn_stays_resumable(tmp_path: Path) -> None:
    server = FakeServer()
    async with running(
        tmp_path,
        [DOWN],
        response("Done later."),
        watchdog=watchdog_over(server, 0.05),
        watchdog_section={"tui_wait_s": 0.3},
    ) as ui:
        await ui.send("fix the bug")
        await idle_with(ui, "gave up after waiting")
        assert "watchdog.tui_wait_s" in ui.screen_text()
        assert "/continue carries it on" in ui.screen_text()
        result = ui.app.session.last_result
        assert result is not None
        assert result.resumable
        assert server.checks >= 1
        server.up = True
        await ui.send("/continue")
        await idle_with(ui, "Done later.")


async def test_a_resumed_turn_keeps_its_step_budget(tmp_path: Path) -> None:
    # Two model requests per turn, both used before the turn can carry on (the tool
    # step and the failed one): the turn may not get two fresh ones after it.
    server = FakeServer()
    server.up = True
    async with running(
        tmp_path,
        response(tool_calls=[call("read", path="a.txt")]),
        [DOWN],
        response(tool_calls=[call("read", path="a.txt")]),
        response("never sent"),
        files={"a.txt": "x\n"},
        watchdog=watchdog_over(server, 0.05),
        engine={"max_steps": 2},
    ) as ui:
        await ui.send("read it")
        await ui.wait_for(
            lambda: ui.app.machine.state is UiState.IDLE and server.checks >= 1, limit_s=30
        )
        await ui.settle()
        result = ui.app.session.last_result
        assert result is not None
        assert result.reason == "step_limit"
        assert ui.fakes.provider.remaining >= 1  # "never sent" was not asked for


async def test_an_outage_after_a_tool_step_resumes_from_the_tool_result(tmp_path: Path) -> None:
    server = FakeServer()
    server.up = True
    async with running(
        tmp_path,
        response(tool_calls=[call("read", path="a.txt")]),
        [DOWN],
        response("It says x."),
        files={"a.txt": "x\n"},
        watchdog=watchdog_over(server, 0.05),
    ) as ui:
        await ui.send("read it")
        await idle_with(ui, "It says x.")
        calls = ui.fakes.provider.calls
        assert len(calls) == 3
        # The resumed request carries the tool step and its result, each once.
        resumed = calls[2].messages
        assert sum(isinstance(m, ToolMessage) for m in resumed) == 1
        assert sum(isinstance(m, AssistantMessage) for m in resumed) == 1
        assert user_texts(ui) == ["read it"]


async def test_an_outage_mid_stream_drops_the_partial_answer(tmp_path: Path) -> None:
    server = FakeServer()
    server.up = True
    async with running(
        tmp_path,
        [TextDelta("half an ans"), DOWN],
        response("The whole answer."),
        watchdog=watchdog_over(server, 0.05),
    ) as ui:
        await ui.send("explain")
        await idle_with(ui, "The whole answer.")
        answers = [
            m.text for m in ui.app.session.history if isinstance(m, AssistantMessage) and m.text
        ]
        assert answers == ["The whole answer."]
        resumed = ui.fakes.provider.calls[1].messages
        assert not any("half an ans" in m.text for m in resumed if isinstance(m, AssistantMessage))
        assert user_texts(ui) == ["explain"]


async def test_an_outage_after_an_approval_resumes_without_asking_again(tmp_path: Path) -> None:
    server = FakeServer()
    server.up = True
    async with running(
        tmp_path,
        response(tool_calls=[call("write", path="hello.py", content="print('hello')\n")]),
        [DOWN],
        response("Written."),
        watchdog=watchdog_over(server, 0.05),
    ) as ui:
        await ui.send("create hello.py")
        await ui.wait_for(lambda: bool(ui.app.approvals))
        await ui.pilot.press("1")
        await idle_with(ui, "Written.")
        assert ui.fakes.sandbox.text("hello.py") == "print('hello')\n"
        assert not ui.app.approvals
        assert ui.app.prompt.has_focus
        assert ui.screen_text().count("write: allowed once") == 1
        assert user_texts(ui) == ["create hello.py"]


# --- the pieces -------------------------------------------------------------------------


def checking(wait: ServerWait) -> bool:
    return wait.checking  # read again: not narrowed by an earlier assert


async def test_server_wait_counts_down_and_wakes_on_retry_or_stop() -> None:
    changes: list[int | None] = []
    wait = ServerWait(lambda: changes.append(wait.remaining_s), tick_s=0.01)

    task = asyncio.create_task(wait.wait(30))
    await asyncio.sleep(0.05)
    assert changes[-1] == 30
    assert len(changes) > 1  # drawn again every tick
    wait.retry_now()
    assert await task is True
    assert wait.checking
    assert wait.remaining_s is None

    assert await wait.wait(0.02) is True  # the time is up

    task = asyncio.create_task(wait.wait(30))
    await asyncio.sleep(0)
    wait.stop()
    assert await task is False
    assert wait.stopped
    assert not checking(wait)
    assert await wait.wait(30) is False  # stays stopped


def test_the_ui_paces_the_watchdog_for_a_person() -> None:
    paced = interactive_settings(WatchdogSettings())
    assert paced.first_wait_s == FIRST_WAIT_CAP_S
    assert paced.max_wait_s == MAX_WAIT_CAP_S
    assert paced.restart_after == WatchdogSettings().restart_after
    quick = WatchdogSettings(first_wait_s=1.0, max_wait_s=2.0)
    assert interactive_settings(quick) == quick


def test_the_status_line_shows_the_wait_and_keeps_the_badges() -> None:
    status = StatusModel(model="qwen3", guardrails=False)
    status.tainted = True
    wait = "model server unavailable — retrying in 7s · Ctrl+R retry now · Esc stop"
    line = status_line(status, DARK, width=140, busy=False, waiting=wait, queued=1).plain
    assert line.startswith(f"! {wait}")
    assert "1 queued" in line
    assert "UNTRUSTED" in line
    assert "GUARDRAILS OFF" in line
    narrow = status_line(status, DARK, width=40, busy=False, waiting=wait).plain
    assert narrow.startswith(" UNTRUSTED   GUARDRAILS OFF ")
    assert len(narrow) <= 40


# --- at startup -------------------------------------------------------------------------


async def test_the_launcher_waits_for_a_server_that_is_not_up_yet(tmp_path: Path) -> None:
    workspace = tmp_path / "project"
    workspace.mkdir()
    env = {
        "ATROX_PATHS__HOME": str(tmp_path / "home"),
        "ATROX_PROVIDER__MODEL": MODEL,
        "ATROX_WATCHDOG__FIRST_WAIT_S": "0.01",
    }
    loaded = load_config(project_dir=workspace, user_config=tmp_path / "none.toml", env=env)
    probes: list[bool] = []

    async def prober(config: ProviderConfig) -> ServerProbe:
        up = len(probes) >= 2
        probes.append(up)
        if not up:
            return ServerProbe(url=config.base_url, reachable=False, detail="connection refused")
        return ServerProbe(url=config.base_url, reachable=True, models=(ModelInfo(MODEL),))

    fakes = fake_wiring()
    wiring = replace(fakes.wiring, provider=None, prober=prober)
    messages: list[str] = []
    request = InteractiveRequest(
        loaded=loaded, workspace=workspace, env=env, status=messages.append, wiring=wiring
    )
    opened: list[str] = []

    async def pilot(driver: Pilot[object]) -> None:
        app = driver.app
        assert isinstance(app, AtroxApp)
        opened.append(app.session.model)
        await driver.pause()
        await driver.press("ctrl+d")

    assert await run_tui(request, headless=True, auto_pilot=pilot) == 0
    assert opened == [MODEL]
    assert probes == [False, False, True, True]
    waits = [message for message in messages if "model server unavailable" in message]
    assert len(waits) == 2
    assert "retrying in 0.01s" in waits[0]
    assert "Ctrl+C stops" in waits[0]
    assert "the model server answers; opening the session" in messages
