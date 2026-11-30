"""The slash commands wired to the session's controls, and the engine-owned queue."""

import asyncio
import json
import os
import sys
from pathlib import Path

from tui_fixtures import call, make_config, running

from atrox.app import AppPaths, Contribution, SessionParts, TrustState, TrustStore
from atrox.app.safetyctl import open_snapshot_store
from atrox.app.trust import fingerprint, read_project_config
from atrox.core import Message, SessionId
from atrox.engine import CompactionRequest, CompactionResult
from atrox.providers import TextDelta
from atrox.providers.fake import Delay, Hold, response
from atrox.safety import SnapshotMeta
from atrox.tui.blocks import Notice, UserBlock
from atrox.tui.trust import TrustCard

MCP_SERVER = Path(__file__).parents[1] / "extensions" / "mcp_test_server.py"


def home_env(tmp_path: Path) -> dict[str, str]:
    user = tmp_path / "user-home"
    user.mkdir(exist_ok=True)
    return {"USERPROFILE": str(user), "HOME": str(user), "PATH": os.environ.get("PATH", "")}


def notices(ui: object) -> list[str]:
    return [str(notice.text) for notice in ui.app.query(Notice)]  # type: ignore[attr-defined]


class _Compactor:
    def __init__(self) -> None:
        self.requests: list[CompactionRequest] = []

    def due(self, history_tokens: int, history_budget_tokens: int) -> bool:
        return False

    def precheck(self, history: tuple[Message, ...], history_budget_tokens: int) -> str | None:
        return None

    async def compact(self, request: CompactionRequest) -> CompactionResult | None:
        self.requests.append(request)
        return None


# --- compaction ----------------------------------------------------------------------


async def test_compact_asks_for_a_compaction_at_the_next_turn(tmp_path: Path) -> None:
    compactor = _Compactor()

    async def bring(parts: SessionParts) -> Contribution:
        return Contribution(compactor=compactor)

    async with running(tmp_path, response("ok"), extensions=[bring]) as ui:
        await ui.send("/compact")
        await ui.pilot.pause()
        assert any("compaction asked for" in text for text in notices(ui))
        await ui.send("go on")
        await ui.settle()
        assert len(compactor.requests) == 1


class _Refusing(_Compactor):
    def precheck(self, history: tuple[Message, ...], history_budget_tokens: int) -> str | None:
        return "there is nothing to compact yet: the history is about 900 tokens"


async def test_compact_on_a_short_history_says_so_at_once(tmp_path: Path) -> None:
    # Issue #118: answered between turns, without a model request and without
    # waiting for the next turn.
    compactor = _Refusing()

    async def bring(parts: SessionParts) -> Contribution:
        return Contribution(compactor=compactor)

    async with running(tmp_path, response("ok"), extensions=[bring]) as ui:
        await ui.send("/compact")
        await ui.pilot.pause()
        texts = notices(ui)
        assert any(text.startswith("there is nothing to compact yet") for text in texts)
        assert not any("compaction asked for" in text for text in texts)
        assert ui.fakes.provider.calls == []
    assert compactor.requests == []


class _Slow(_Compactor):
    """Takes until released, as a summary request does."""

    def __init__(self) -> None:
        super().__init__()
        self.release = asyncio.Event()

    async def compact(self, request: CompactionRequest) -> CompactionResult | None:
        self.requests.append(request)
        await self.release.wait()
        return None


async def test_a_manual_compaction_shows_its_trigger_and_how_long_it_has_run(
    tmp_path: Path,
) -> None:
    compactor = _Slow()

    async def bring(parts: SessionParts) -> Contribution:
        return Contribution(compactor=compactor)

    def running_notice() -> str:
        return next((t for t in notices(ui) if t.startswith("compacting the conversation")), "")

    async with running(tmp_path, response("ok"), extensions=[bring]) as ui:
        await ui.send("/compact")
        await ui.send("go on")
        await ui.wait_for(lambda: "(manual, " in running_notice())
        # The seconds count up while the model writes the summary.
        await ui.wait_for(lambda: running_notice().endswith(" s"), limit_s=5.0)
        compactor.release.set()
        await ui.settle()
        assert any(text.startswith("compaction failed") for text in notices(ui))


# --- snapshots -----------------------------------------------------------------------


async def _two_snapshots(tmp_path: Path) -> Path:
    workspace = tmp_path / "project"
    workspace.mkdir(exist_ok=True)
    store = open_snapshot_store(make_config(tmp_path), workspace)
    meta = SnapshotMeta(session_id=SessionId("ses_01JDV5Q8K0000000000000000A"))
    target = workspace / "a.txt"
    target.write_text("one\n", encoding="utf-8")
    await store.snapshot("before write: a.txt", meta)
    target.write_text("two\n", encoding="utf-8")
    await store.snapshot("before edit: a.txt", meta)
    target.write_text("three\n", encoding="utf-8")
    return target


async def test_snapshots_undo_and_rewind(tmp_path: Path) -> None:
    target = await _two_snapshots(tmp_path)
    async with running(tmp_path, response("noted")) as ui:
        await ui.send("/snapshots")
        await ui.pilot.pause()
        text = ui.screen_text()
        assert "before edit: a.txt" in text
        assert "/rewind 2" in text
        await ui.send("/undo")
        await ui.wait_for(lambda: target.read_text(encoding="utf-8") == "two\n")
        assert any("undid the last write step" in text for text in notices(ui))
        await ui.send("/rewind 5")
        await ui.pilot.pause()
        assert target.read_text(encoding="utf-8") == "two\n"
        await ui.send("/rewind x")
        await ui.pilot.pause()
        assert any("takes a number" in text for text in notices(ui))
        # The agent learns about the undo with its next turn.
        await ui.send("carry on")
        await ui.settle()
        sent = ui.fakes.provider.calls[0].messages
        assert any("The user undid the last write step" in m.text for m in sent)


async def test_undo_waits_for_the_turn(tmp_path: Path) -> None:
    target = await _two_snapshots(tmp_path)
    async with running(tmp_path, (TextDelta("busy"), Delay(30))) as ui:
        await ui.send("work")
        await ui.wait_for(lambda: ui.app.busy)
        await ui.send("/undo")
        await ui.pilot.pause()
        assert any("press Esc first" in text for text in notices(ui))
        assert target.read_text(encoding="utf-8") == "three\n"
        await ui.pilot.press("escape")
        await ui.settle()


# --- MCP, memory, skills, trust ---------------------------------------------------------


async def test_mcp_lists_servers_and_approves_what_was_shown(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    (home / "mcp.json").write_text(
        json.dumps(
            {"mcpServers": {"t": {"command": sys.executable, "args": [str(MCP_SERVER), "stdio"]}}}
        ),
        encoding="utf-8",
    )
    workspace = tmp_path / "project"
    workspace.mkdir()
    (workspace / ".mcp.json").write_text(
        json.dumps({"mcpServers": {"proj": {"command": "proj-server"}}}), "utf-8"
    )
    async with running(tmp_path, session_env=home_env(tmp_path)) as ui:
        await ui.send("/mcp approve proj")
        await ui.pilot.pause()
        assert any("not in the latest /mcp listing" in text for text in notices(ui))
        await ui.send("/mcp")
        await ui.pilot.pause()
        text = ui.screen_text()
        assert "ready" in text
        assert "waiting for approval: proj" in text
        assert "proj-server" in text
        assert "/mcp approve proj" in text
        await ui.send("/mcp approve proj")
        await ui.pilot.pause()
        assert any("approved server proj" in text for text in notices(ui))


async def test_memory_and_skills(tmp_path: Path) -> None:
    workspace = tmp_path / "project"
    skill = workspace / ".agents" / "skills" / "theirs"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        "---\nname: theirs\ndescription: Does it. Use for it.\n---\n\nBody.\n", "utf-8"
    )
    async with running(
        tmp_path,
        session_env=home_env(tmp_path),
        memory={"enabled": True},
        skills={"enabled": True},
        project_trusted=False,
        permissions={"workspace": "auto"},
    ) as ui:
        await ui.send("/memory")
        await ui.send("/skills")
        await ui.pilot.pause()
        text = ui.screen_text()
        assert "0 notes" in text
        assert "held back until the project is trusted" in text
        assert "theirs" in text


async def test_trust_and_revoke(tmp_path: Path) -> None:
    async with running(tmp_path) as ui:
        await ui.send("/trust")
        await ui.pilot.pause()
        workspace = ui.app.session.workspace
        store = TrustStore(AppPaths.from_config(ui.app.session.config).trust_file)
        state = store.state(workspace.resolve(), fingerprint(read_project_config(workspace)))
        assert state is TrustState.TRUSTED
        assert any("from the next session on" in text for text in notices(ui))
        await ui.send("/trust revoke")
        await ui.pilot.pause()
        assert any("no longer trusted" in text for text in notices(ui))


# --- the queue belongs to the engine ---------------------------------------------------


async def test_tab_queues_on_the_session_and_the_turn_runs_it(tmp_path: Path) -> None:
    release = asyncio.Event()
    async with running(
        tmp_path, (TextDelta("first"), Hold(release)), response("second answer")
    ) as ui:
        await ui.send("first task")
        await ui.wait_for(lambda: ui.app.busy)
        await ui.type("second task")
        await ui.pilot.press("tab")
        await ui.pilot.pause()
        assert [m.text for m in ui.app.session.queued()] == ["second task"]
        assert ui.app.statusbar.queued == 1
        release.set()
        await ui.settle()
        tags = [(block.text, block.tag) for block in ui.app.query(UserBlock)]
        assert tags == [("first task", None), ("second task", "queued")]
        assert ui.app.session.queued() == ()
        assert ui.app.statusbar.queued == 0


async def test_queue_lists_and_drops(tmp_path: Path) -> None:
    async with running(tmp_path, (TextDelta("first"), Delay(30))) as ui:
        await ui.send("first task")
        await ui.wait_for(lambda: ui.app.busy)
        for text in ("a", "b"):
            await ui.type(text)
            await ui.pilot.press("tab")
        await ui.send("/queue")
        await ui.pilot.pause()
        assert any("1. a" in text and "2. b" in text for text in notices(ui))
        await ui.send("/queue drop 1")
        await ui.pilot.pause()
        assert [m.text for m in ui.app.session.queued()] == ["b"]
        await ui.send("/queue drop all")
        await ui.pilot.press("escape")
        await ui.settle()
        assert ui.app.session.queued() == ()
        assert len(ui.fakes.provider.calls) == 1


async def test_an_interrupted_turn_keeps_the_queue_for_enter(tmp_path: Path) -> None:
    async with running(tmp_path, (TextDelta("x"), Delay(30)), response("ran the queued one")) as ui:
        await ui.send("long job")
        await ui.wait_for(lambda: ui.app.busy)
        await ui.type("next")
        await ui.pilot.press("tab")
        await ui.pilot.press("escape")
        await ui.settle()
        assert [m.text for m in ui.app.session.queued()] == ["next"]
        assert any("queued message kept" in text for text in notices(ui))
        await ui.pilot.press("enter")
        await ui.settle()
        assert ui.app.session.queued() == ()
        assert ui.fakes.provider.calls[1].messages[-1].text == "next"


async def test_hooks_lists_and_approves_what_was_shown(tmp_path: Path) -> None:
    workspace = tmp_path / "project"
    (workspace / "scripts").mkdir(parents=True)
    (workspace / "scripts" / "guard.py").write_text("print('ok')\n", encoding="utf-8")
    (workspace / ".atrox").mkdir()
    hook = {
        "hooks": [
            {"type": "command", "command": sys.executable, "args": ["-I", "scripts/guard.py"]}
        ]
    }
    (workspace / ".atrox" / "hooks.json").write_text(
        json.dumps({"hooks": {"Stop": [hook]}}), encoding="utf-8"
    )
    async with running(tmp_path, session_env=home_env(tmp_path)) as ui:
        await ui.send("/hooks approve .atrox/hooks.json:Stop[0][0]")
        await ui.pilot.pause()
        assert any("not in the latest /hooks listing" in text for text in notices(ui))
        await ui.send("/hooks")
        await ui.pilot.pause()
        text = ui.screen_text()
        assert "waiting for approval: .atrox/hooks.json:Stop[0][0]" in text
        assert "script: scripts/guard.py" in text
        await ui.send("/hooks approve .atrox/hooks.json:Stop[0][0]")
        await ui.pilot.pause()
        assert any("approved .atrox/hooks.json:Stop[0][0]" in text for text in notices(ui))
        assert await ui.app.session.pending_hooks() == ()


# --- trust prompt and taint -------------------------------------------------------------


def untrusted(tmp_path: Path, *scripts: object, **options: object) -> object:
    """An app over a session in an untrusted workspace, with the trust card offered."""
    return running(
        tmp_path,
        *scripts,  # type: ignore[arg-type]
        project_trusted=False,
        offer_trust=True,
        permissions={"workspace": "auto"},
        **options,  # type: ignore[arg-type]
    )


async def test_an_untrusted_workspace_shows_its_taint_and_offers_trust(tmp_path: Path) -> None:
    async with untrusted(tmp_path, quiet_s=0.7) as ui:  # type: ignore[attr-defined]
        last = ui.screen_text().splitlines()[-1]
        assert "UNTRUSTED" in last
        assert "untrusted content: workspace project" in ui.app.statusbar.taint_text()
        (card,) = ui.app.query(TrustCard)
        assert card.has_focus
        text = ui.screen_text()
        assert "this workspace is not trusted" in text
        assert "Trusting turns on: no .atrox/config.toml, 0 project skills" in text
        await asyncio.sleep(0.8)
        await ui.pilot.press("n")
        await ui.pilot.pause()
        assert not list(ui.app.query(TrustCard))
        assert any("carrying on untrusted" in text for text in notices(ui))
        assert not ui.app.trusted_now


async def test_typing_past_the_trust_card_never_trusts(tmp_path: Path) -> None:
    async with untrusted(tmp_path, response("ok"), quiet_s=0.7) as ui:  # type: ignore[attr-defined]
        await asyncio.sleep(0.8)  # the card has been idle: a lone t would count
        for key in ("t", "e", "l", "l", "space", "m", "e", "left", "right"):
            await ui.pilot.press(key)
        await ui.pilot.pause()
        assert ui.app.prompt.has_focus
        assert ui.app.prompt.text == "tell me"
        await ui.pilot.press("enter")
        await ui.settle()
        assert not ui.app.trusted_now
        workspace = ui.app.session.workspace
        store = TrustStore(AppPaths.from_config(ui.app.session.config).trust_file)
        state = store.state(workspace.resolve(), fingerprint(read_project_config(workspace)))
        assert state is not TrustState.TRUSTED
        assert [block.text for block in ui.app.query(UserBlock)] == ["tell me"]


async def test_trusting_needs_t_and_then_y(tmp_path: Path) -> None:
    async with untrusted(tmp_path, quiet_s=0.7) as ui:  # type: ignore[attr-defined]
        (card,) = ui.app.query(TrustCard)
        await asyncio.sleep(0.8)
        await ui.pilot.press("t")
        await ui.pilot.pause()
        assert card.confirming
        assert "press y to trust it" in str(card.content)
        await ui.pilot.press("y")  # too soon after the t: typing, not a confirmation
        await ui.pilot.pause()
        assert not card.decided
        assert ui.app.prompt.text == "ty"
        ui.app.prompt.clear()
        card.focus()
        await asyncio.sleep(0.8)
        await ui.pilot.press("t")
        await asyncio.sleep(0.8)
        await ui.pilot.press("y")
        await ui.pilot.pause()
        assert ui.app.trusted_now


async def test_the_approval_card_names_the_taint_source(tmp_path: Path) -> None:
    async with running(
        tmp_path,
        response(tool_calls=[call("write", path="a.py", content="a\n")]),
        response("ok"),
        project_trusted=False,
        permissions={"workspace": "auto"},
    ) as ui:
        await ui.send("write")
        await ui.wait_for(lambda: bool(ui.app.approvals))
        text = ui.screen_text()
        assert "this session has read untrusted content" in text
        assert "source: workspace" in text
        await ui.pilot.press("3")
        await ui.settle()


async def test_a_resumed_tainted_session_shows_its_taint_at_once(tmp_path: Path) -> None:
    async with untrusted(tmp_path, response("ok")) as first:  # type: ignore[attr-defined]
        await first.app.run_command("trust", "")  # trust only from the next session on
        await first.send("hi")
        await first.settle()
        session_id = first.app.session.session_id
    async with running(tmp_path, response("again"), resume=session_id) as ui:
        assert ui.app.status.tainted
        assert "UNTRUSTED" in ui.screen_text().splitlines()[-1]


async def test_queue_drop_refers_to_the_listing(tmp_path: Path) -> None:
    async with running(tmp_path, (TextDelta("first"), Delay(30))) as ui:
        await ui.send("first task")
        await ui.wait_for(lambda: ui.app.busy)
        for text in ("a", "b"):
            await ui.type(text)
            await ui.pilot.press("tab")
        await ui.send("/queue drop 1")
        await ui.pilot.pause()
        assert any("run /queue" in text for text in notices(ui))
        await ui.send("/queue")
        # Message a leaves the queue (as if its turn had started) after the listing.
        (a, _) = ui.app.session.queued()
        assert ui.app.session.withdraw(a.id)
        await ui.send("/queue drop 2")
        await ui.pilot.pause()
        assert ui.app.session.queued() == ()  # b, as listed; not "whatever is 2nd now"
        await ui.send("/queue")
        await ui.pilot.press("escape")
        await ui.settle()


async def test_undo_refuses_a_number(tmp_path: Path) -> None:
    async with running(tmp_path) as ui:
        await ui.send("/undo 3")
        await ui.pilot.pause()
        assert any("/rewind N takes back N" in text for text in notices(ui))


async def test_a_server_changed_after_the_listing_is_not_approved(tmp_path: Path) -> None:
    workspace = tmp_path / "project"
    workspace.mkdir()
    servers = workspace / ".mcp.json"
    servers.write_text(json.dumps({"mcpServers": {"proj": {"command": "one"}}}), "utf-8")
    async with running(tmp_path, session_env=home_env(tmp_path)) as ui:
        await ui.send("/mcp")
        await ui.pilot.pause()
        servers.write_text(json.dumps({"mcpServers": {"proj": {"command": "two"}}}), "utf-8")
        await ui.send("/mcp approve proj")
        await ui.pilot.pause()
        assert any("proj changed since it was shown" in text for text in notices(ui))
        assert [row.name for row in await ui.app.session.pending_mcp_servers()] == ["proj"]


async def test_a_hook_changed_after_the_listing_is_not_approved(tmp_path: Path) -> None:
    workspace = tmp_path / "project"
    (workspace / "scripts").mkdir(parents=True)
    script = workspace / "scripts" / "guard.py"
    script.write_text("print('ok')\n", encoding="utf-8")
    (workspace / ".atrox").mkdir()
    hook = {
        "hooks": [
            {"type": "command", "command": sys.executable, "args": ["-I", "scripts/guard.py"]}
        ]
    }
    (workspace / ".atrox" / "hooks.json").write_text(
        json.dumps({"hooks": {"Stop": [hook]}}), encoding="utf-8"
    )
    async with running(tmp_path, session_env=home_env(tmp_path)) as ui:
        await ui.send("/hooks")
        await ui.pilot.pause()
        script.write_text("print('something else')\n", encoding="utf-8")
        await ui.send("/hooks approve .atrox/hooks.json:Stop[0][0]")
        await ui.pilot.pause()
        assert any("changed since it was shown" in text for text in notices(ui))
        assert len(await ui.app.session.pending_hooks()) == 1
