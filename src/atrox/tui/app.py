"""The terminal UI application: one started session, its events on screen, the prompt.

Layout, top to bottom: the conversation (banner, messages, reasoning, tool cards,
notices), the composer (an approval card when one is open, queued messages, the
completion menu, the prompt and a key hint) and the status line.

How it stays responsive
-----------------------

* **The engine never waits for the UI.** The application subscribes to the bus like
  any front end; the bus never blocks a publisher and, when the UI falls behind,
  merges or drops stream deltas for this subscriber only (``atrox.events.bus``).
* **Bounded frame rate.** The event pump takes everything that is queued at once
  (``Subscription.drain``), folds it into the blocks, draws once, then sleeps for
  one frame (:data:`FRAME_S`). A fast stream costs one Markdown update per frame;
  meanwhile the bus coalesces what arrives.
* **Bounded blocks.** Tool output, reasoning and the number of blocks on screen are
  all capped (``atrox.tui.blocks``, ``atrox.tui.conversation``).
* **Nothing blocking on the UI loop.** The turn runs in its own task; the workspace
  listing for ``@`` completion runs in a thread.

A goal (``/goal start``, ``/goal resume``) is supervised in this process, or followed
when another process supervises it (``atrox.tui.goalwatch``): its live status is
shown above the prompt, its work sessions' approval requests come up as cards
marked with the goal, and the chat is read-only while it runs. There is one writer
per workspace: the UI's session hands the workspace over to the goal and takes it
back with its next turn. Closing the UI pauses a goal it supervises first.

Keys and what they do depend on the UI's state machine (``atrox.tui.state``):

==========  ==================================  ========================================
key         idle                                while the agent works
==========  ==================================  ========================================
Enter       send                                steer: the agent reads it at its next
                                                step
Tab         (completion)                        queue: sent when the turn is over
Esc         close the menu                      interrupt; again: cancel at once
Ctrl+C      clear the prompt; on an empty one,  as Esc
            exit
Ctrl+D      exit (on an empty prompt)           -
Ctrl+O      open or close tool output and       same
            reasoning
==========  ==================================  ========================================

Ctrl+C matches the headless CLI: the first press interrupts the turn through the
engine, the second cancels it at once, and a press with nothing running quits.

When a turn ends because the model server did not answer, the UI waits for it
(``atrox.tui.waiting``): the status line and a notice count down to the next check,
Ctrl+R checks at once, Esc (or Ctrl+C) stops waiting, and the turn carries on by
itself once the server answers. Meanwhile slash commands that need no model work and
typed messages are queued.
"""

import asyncio
import contextlib
import functools
import time
from collections.abc import Callable, Coroutine, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, ClassVar, Final

from rich.console import Group, RenderableType
from rich.table import Table
from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding, BindingType

from atrox import __version__
from atrox.app import Session, SessionSummary, find_session, fork_session, list_sessions
from atrox.app.goalctl import Goals
from atrox.core import AtroxError, GoalId, SessionId, SubscriberOverflowError
from atrox.engine import TurnResult
from atrox.events import (
    Envelope,
    SessionTainted,
    SteeringDelivered,
    SteeringQueued,
    Subscription,
)
from atrox.goals import GoalError
from atrox.goals import NoticeKind as WatchdogStep
from atrox.goals.watchdog import Watchdog, WatchdogNotice
from atrox.safety import ApprovalPrompt, ApprovalResponse, PermissionMode
from atrox.tui.approval import QUIET_S, ApprovalCard, approval_body, describe_answer, full_text
from atrox.tui.blocks import Banner, BannerFacts, Block, Notice, NoticeKind, UserBlock
from atrox.tui.commands import COMMANDS, SlashCommand, find_command, parse_command
from atrox.tui.controls import Controls, Reply
from atrox.tui.conversation import Conversation, EventView
from atrox.tui.exact import visible
from atrox.tui.goalpanel import GoalPanel
from atrox.tui.goals import GoalCommands
from atrox.tui.goalwatch import UNKNOWN_GOAL, GoalView, GoalWatch
from atrox.tui.history import InputHistory
from atrox.tui.mentions import WorkspaceIndex
from atrox.tui.model import StatusModel, taint_label
from atrox.tui.prompt import Composer, PromptArea
from atrox.tui.responder import TuiResponder
from atrox.tui.state import BUSY_STATES, UiState, new_ui_machine
from atrox.tui.statusbar import StatusBar
from atrox.tui.text import clean, display_path, format_duration, format_tokens
from atrox.tui.theme import DARK, LIGHT, choose_palette, palette_named, textual_theme
from atrox.tui.trust import TrustCard, TrustFacts
from atrox.tui.viewer import TextViewer
from atrox.tui.waiting import (
    STOPPED_WAITING,
    UNAVAILABLE,
    ServerWait,
    TurnOutages,
    WatchdogFactory,
    session_watchdog,
)

__all__ = ["FRAME_S", "GOAL_POLL_S", "TICK_S", "TUI_QUEUE_SIZE", "AtroxApp", "GoalsFactory"]

FRAME_S: Final[float] = 1 / 30
"""Shortest time between two draws of the event pump (at most 30 frames a second)."""

TICK_S: Final[float] = 0.25
"""Interval of the clock that turns the spinner and counts seconds."""

TUI_QUEUE_SIZE: Final[int] = 2048
"""Soft bound of the UI's subscription; above it the bus merges stream deltas."""

GOAL_POLL_S: Final[float] = 1.0
"""Interval at which the goal the UI follows is read again (state file, events)."""

GoalsFactory = Callable[[TuiResponder], Goals]
"""Builds the workspace's goals, their work sessions asking through the responder."""

_SCANS_PER_POLL: Final[int] = 5
"""A goal started by another process is looked for every this many goal polls."""

_WRITERS: Final[frozenset[str]] = frozenset({"continue", "undo", "rewind", "compact", "trust"})
"""Commands that would write the workspace (or start a turn): refused while a goal runs.

Refused as well while the UI waits for the model server: the turn is not over. The
others stay usable then, ``/mcp approve`` and ``/hooks approve`` too: none of them
needs the model.
"""

_KEYS_HELP: Final[tuple[tuple[str, str], ...]] = (
    ("Enter", "send; while the agent works: steer it"),
    ("Tab", "while the agent works: queue for after the turn; in a menu: complete"),
    ("Ctrl+J, Alt+Enter, \\ Enter", "new line"),
    ("Up / Down", "input history"),
    ("Esc", "interrupt the turn; twice: cancel at once; stop waiting for the model server"),
    ("Ctrl+R", "while waiting for the model server: check it now"),
    ("Ctrl+C", "as Esc while working; clears the prompt, or exits when it is empty"),
    ("Ctrl+O", "open or close tool output and reasoning"),
    ("Ctrl+D", "exit (the session is saved)"),
    ("@path", "mention a file of the workspace"),
)
_SESSIONS_SHOWN: Final[int] = 15
_SECONDS_PER_DAY: Final[int] = 86_400


class AtroxApp(App[int]):
    """The terminal UI over one started :class:`~atrox.app.Session`.

    Attributes:
        session: The session (started by the caller, closed by the caller).
        render_errors: Events that could not be drawn (a bug), as text.
        switch_to: The session to open next, if the user resumed or forked one
            (``/sessions``); the launcher opens it after this app exits.
    """

    TITLE = "ATROX"
    ENABLE_COMMAND_PALETTE = False

    CSS: ClassVar[str] = """
    Screen { layout: vertical; background: $background; }
    """

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("ctrl+c", "ctrl_c", "interrupt / exit", show=False, priority=True),
        Binding("ctrl+d", "ctrl_d", "exit", show=False, priority=True),
        Binding("ctrl+o", "toggle_output", "open output", show=False, priority=True),
        Binding("escape", "escape", "interrupt", show=False),
        Binding("ctrl+r", "retry_now", "retry now", show=False),
    ]

    def __init__(  # noqa: PLR0913 - keyword options of one application
        self,
        session: Session,
        *,
        responder: TuiResponder,
        env: Mapping[str, str],
        frame_s: float = FRAME_S,
        approval_quiet_s: float = QUIET_S,
        offer_trust: bool = False,
        goals: GoalsFactory | None = None,
        goal_poll_s: float = GOAL_POLL_S,
        watchdog: WatchdogFactory = session_watchdog,
    ) -> None:
        """Create the application.

        Args:
            session: A started session; the app subscribes to it when mounted.
            responder: The session's approval responder; the app attaches to it.
            env: The environment (theme choice).
            frame_s: Shortest time between two draws.
            approval_quiet_s: Seconds without input before an approval key counts.
            offer_trust: Show the trust prompt (``atrox.tui.trust``).
            goals: Builds the workspace's goals; default: work sessions built like
                ``session`` (``Goals.for_session``).
            goal_poll_s: Interval at which a goal on screen is read again.
            watchdog: Builds the watchdog the UI waits for the model server with.
        """
        super().__init__()
        self.session: Final[Session] = session
        self.switch_to: SessionId | None = None
        self.trusted_now: bool = False
        self._offer_trust: Final[bool] = offer_trust
        self._responder: Final[TuiResponder] = responder
        self._frame_s: Final[float] = frame_s
        self._approval_quiet_s: Final[float] = approval_quiet_s
        self._watchdog: Final[WatchdogFactory] = watchdog
        # The wait for the model server, while there is one (``UiState.WAITING``).
        self._wait: ServerWait | None = None
        self._wait_notice: Notice | None = None
        self.register_theme(textual_theme(DARK))
        self.register_theme(textual_theme(LIGHT))
        self.theme = choose_palette(env).name
        self.machine: Final = new_ui_machine()
        policy = session.policy
        self.status: Final[StatusModel] = StatusModel(
            model=session.model,
            mode=policy.status.mode.value if policy is not None else "custom",
            guardrails=(
                policy.status.guardrails
                if policy is not None
                else session.config.guardrails.enabled
            ),
            sandbox=session.config.sandbox.backend,
            compact_threshold=session.context.compact_threshold,
            window_tokens=session.context.window_tokens,
        )
        source = session.taint_source
        if source is not None:
            # An untrusted workspace or a resumed tainted session: the engine announces
            # it with the first turn, the user should see it now.
            self.status.tainted = True
            self.status.taint_source = taint_label(source.kind.value, source.name)
            self.status.taint_detail = source.detail
        self.conversation: Final[Conversation] = Conversation()
        self.view: Final[EventView] = EventView(self.conversation)
        self.composer: Final[Composer] = Composer(InputHistory())
        self.statusbar: Final[StatusBar] = StatusBar(self.status)
        self.controls: Final[Controls] = Controls(session)
        self.index: Final[WorkspaceIndex] = WorkspaceIndex(session.workspace)
        self._subscription: Subscription | None = None
        self._tasks: Final[set[asyncio.Task[None]]] = set()
        self._turn: asyncio.Task[None] | None = None
        self._turn_started: float = 0.0
        self._approvals: Final[list[ApprovalCard]] = []
        self.render_errors: Final[list[str]] = []
        # Ids of the messages the latest /queue listing showed, in its order.
        self._shown_queue: list[str] = []
        # The goal on screen, and the responder its work sessions ask through.
        self.goal_responder: Final[TuiResponder] = TuiResponder()
        self._goals: Final[GoalsFactory] = (
            goals
            if goals is not None
            else (lambda responder: Goals.for_session(session, responder=responder))
        )
        self._goal_poll_s: Final[float] = goal_poll_s
        self._goal: GoalWatch | None = None
        self._goal_panel: GoalPanel | None = None
        # Counts the goals taken up and ended: a look for goals that started before
        # a change is out of date when it returns.
        self._goal_changes = 0
        self.goal_commands: Final[GoalCommands] = GoalCommands(
            session, goals=lambda: self._goals(self.goal_responder), host=self
        )

    # --- life -------------------------------------------------------------------------

    @property
    def prompt(self) -> PromptArea:
        """The prompt."""
        return self.composer.prompt

    @property
    def subscription(self) -> Subscription | None:
        """The app's subscription to the session's events, once mounted."""
        return self._subscription

    @property
    def approvals(self) -> tuple[ApprovalCard, ...]:
        """The approval cards on screen, oldest first."""
        return tuple(self._approvals)

    @property
    def plugin_commands(self) -> tuple[SlashCommand, ...]:
        """The slash commands of the session's plugins (fixed for the session)."""
        return tuple(
            SlashCommand(
                command.name,
                _one_line(command.description) or "a plugin command",
                _one_line(command.argument_hint),
                plugin=command.plugin,
            )
            for command in self.session.plugins_overview().commands
        )

    @property
    def busy(self) -> bool:
        """Whether a turn is running (or being stopped)."""
        return self.machine.state in BUSY_STATES

    @property
    def waiting(self) -> bool:
        """Whether the UI waits for the model server to carry the turn on."""
        return self.machine.state is UiState.WAITING

    @property
    def server_wait(self) -> ServerWait | None:
        """The wait for the model server, while there is one."""
        return self._wait

    def compose(self) -> ComposeResult:
        """Yield the conversation, the composer and the status line."""
        yield self.conversation
        yield self.composer
        yield self.statusbar

    async def on_mount(self) -> None:
        """Subscribe, draw the banner (and a resumed history), start the clocks."""
        self._subscription = self.session.subscribe(name="tui", maxsize=TUI_QUEUE_SIZE)
        self._responder.attach(self._ask)
        self.goal_responder.attach(self._ask_goal)
        self.prompt.index = self.index
        self.prompt.plugin_commands = self.plugin_commands
        await self.conversation.add(Banner(self._banner_facts()))
        if self.session.resumed:
            await self.view.replay(self.session.history)
        self.composer.set_hint(busy=False)
        self._spawn(self._pump())
        self._spawn(self._index_workspace())
        self._spawn(self._scan_for_goals())
        self.set_interval(TICK_S, self._tick)
        self.prompt.focus()
        if self._offer_trust:
            card = TrustCard(self._trust_facts(), quiet_s=self._approval_quiet_s)
            await self.composer.mount(card, before=self.composer.queue_strip)
            card.focus()

    def _trust_facts(self) -> TrustFacts:
        session = self.session
        return TrustFacts(
            workspace=display_path(session.workspace),
            has_config=(session.workspace / ".atrox" / "config.toml").is_file(),
            skills=len(session.skills_overview().pending_trust),
            stays_tainted=self._stays_tainted(),
        )

    def _stays_tainted(self) -> bool:
        """Whether trusting now would leave this session tainted (it read untrusted content)."""
        return self.session.resumed and self.session.taint_source is not None

    def on_trust_card_typed_past(self, message: TrustCard.TypedPast) -> None:
        """Typing reached the trust card: it belongs in the prompt, which takes the focus."""
        prompt = self.prompt
        prompt.focus()
        for key, character in message.keys:
            prompt.press(key, character)

    async def on_trust_card_decided(self, message: TrustCard.Decided) -> None:
        """Trust the project (and reopen the session with it), or carry on untrusted."""
        for card in self.query(TrustCard):
            await card.remove()
        self.prompt.focus()
        if not message.trust:
            await self.say("carrying on untrusted; /trust trusts the project later")
            return
        reply = await self.controls.trust("")
        if reply.kind is NoticeKind.ERROR:
            await self.reply(reply)
            return
        if self.busy or self.session.last_result is not None or self._stays_tainted():
            # Work has begun under taint, which stays with this session.
            await self.reply(reply)
            return
        self.trusted_now = True
        await self.leave()

    async def on_unmount(self) -> None:
        """Detach from the session and stop the tasks (the caller closes the session)."""
        self._responder.attach(None)
        await self._stop_goal()
        self.goal_responder.attach(None)
        await self._stop_turn()
        for task in list(self._tasks):
            task.cancel()
        if self._subscription is not None:
            self._subscription.close()

    def _spawn(self, coroutine: Coroutine[Any, Any, None]) -> asyncio.Task[None]:
        task = asyncio.create_task(coroutine)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    def _banner_facts(self) -> BannerFacts:
        session = self.session
        backend = session.config.sandbox.backend
        sandbox = "docker (isolated container)" if backend == "docker" else "host (no isolation)"
        profile = session.profile
        return BannerFacts(
            version=__version__,
            model=session.model,
            profile=profile.name if profile is not None else None,
            workspace=display_path(session.workspace),
            sandbox=sandbox,
            mode=self.status.mode,
            guardrails=self.status.guardrails,
            session_id=str(session.session_id),
            resumed=session.resumed,
            context_tokens=session.context.window_tokens,
        )

    # --- the event pump -----------------------------------------------------------------

    async def _pump(self) -> None:
        """Fold the session's events into the screen, one draw per frame at most."""
        subscription = self._subscription
        if subscription is None:  # pragma: no cover - set in on_mount
            return
        try:
            async for envelope in subscription:
                batch = [envelope, *subscription.drain()]
                try:
                    await self.apply_batch(batch)
                except Exception as exc:
                    # A bug in drawing one event must not leave the screen frozen
                    # while the session goes on.
                    self.render_errors.append(f"{type(exc).__name__}: {exc}")
                    await self.say(
                        f"could not show an event ({type(exc).__name__}: {exc}); the "
                        "session is not affected and its trace has everything",
                        NoticeKind.ERROR,
                    )
                await asyncio.sleep(self._frame_s)
        except SubscriberOverflowError:
            await self.say(
                "the screen fell too far behind the session and stopped following it; "
                "the session goes on (its trace has everything)",
                NoticeKind.ERROR,
            )

    async def apply_batch(self, batch: list[Envelope]) -> None:
        """Fold ``batch`` into the blocks and the status line, then draw once."""
        status_changed = False
        strip = self.composer.queue_strip
        for envelope in batch:
            was_tainted = self.status.tainted is True
            status_changed |= self.status.apply(envelope)
            event = envelope.event
            if isinstance(event, SessionTainted) and not was_tainted:
                await self.say(
                    f"this session read untrusted content ({self.status.taint_source}: "
                    f"{event.detail}). Outward-facing actions ask every time from now on.",
                    NoticeKind.WARNING,
                )
            if isinstance(event, SteeringQueued) and event.mode == "inject":
                strip.steering.append(event.text)
                strip.paint()
            elif isinstance(event, SteeringDelivered) and event.mode == "inject":
                if event.text in strip.steering:
                    strip.steering.remove(event.text)
                strip.paint()
            elif isinstance(event, SteeringQueued | SteeringDelivered):
                # The engine owns the queue; the screen only shows it.
                self.show_queue()
                if isinstance(event, SteeringDelivered):
                    await self.conversation.add(UserBlock(event.text, tag="queued"))
            await self.view.apply(envelope)
        await self.view.flush(datetime.now(UTC))
        if status_changed:
            self.statusbar.paint()

    def _tick(self) -> None:
        bar = self.statusbar
        if not self.busy:
            return
        bar.frame += 1
        bar.elapsed_s = int(time.monotonic() - self._turn_started)
        bar.paint()
        self.view.tick(datetime.now(UTC))

    async def _index_workspace(self) -> None:
        await asyncio.to_thread(self.index.refresh)

    # --- turns --------------------------------------------------------------------------

    async def send(self, text: str, *, tag: str | None = None) -> bool:
        """Show ``text`` as the user's message and start a turn for it.

        Returns:
            Whether a turn started (none while a goal writes the workspace).
        """
        if await self._refuse_turn():
            return False
        await self._send(text, tag=tag)
        return True

    async def _send(self, text: str, *, tag: str | None = None) -> None:
        await self.conversation.add(UserBlock(text, tag=tag))
        self.conversation.scroll_end(animate=False)
        self._start_turn(text)

    def _start_turn(self, text: str | None) -> None:
        self.machine.transition(UiState.RUNNING, reason="send")
        self._turn_started = time.monotonic()
        self.statusbar.busy = True
        self.statusbar.elapsed_s = 0
        self.statusbar.paint()
        self.composer.set_hint(busy=True)
        self._turn = self._spawn(self._run_turn(text))

    async def _run_turn(self, text: str | None) -> None:
        completed = False
        try:
            session = self.session
            result = await (session.run(text) if text is not None else session.resume_turn())
            result = await self._outlast_outages(result)
            completed = result.completed
        except asyncio.CancelledError:
            # The second Esc (or exiting): the turn has ended as interrupted.
            pass
        except AtroxError as exc:
            await self.say(str(exc), NoticeKind.ERROR)
        finally:
            self._turn = None
            self._end_wait()
            if self.machine.state in BUSY_STATES or self.machine.state is UiState.WAITING:
                self.machine.transition(UiState.IDLE, reason="turn ended")
            self.statusbar.busy = False
            self.statusbar.paint()
            self.composer.set_hint(busy=False)
        waiting = self.session.queued()
        self.show_queue()
        if self.machine.state is UiState.IDLE and waiting and not completed:
            await self.say(
                f"{len(waiting)} queued message{'' if len(waiting) == 1 else 's'} kept: Enter "
                "on an empty prompt sends the next, /queue drop all drops them",
                NoticeKind.INFO,
            )

    # --- waiting for the model server ---------------------------------------------------

    async def _outlast_outages(self, result: TurnResult) -> TurnResult:
        """Wait for a model server that went away, then carry the turn on.

        Only after a turn that ended because the server did not answer, and not when
        the user stopped it meanwhile. The turn carries on (``resume_turn``) from the
        history as it is: the user's message is in it already. One turn's outages
        share one watchdog and its back-off (a server that answers the health check
        but refuses the chat request is not asked again every few seconds), one cap
        on the time spent waiting (``watchdog.tui_wait_s``) and the turn's step,
        token and time budgets: a resumed turn only gets what is left of them.
        """
        if result.reason != UNAVAILABLE:
            return result
        session = self.session
        outages = TurnOutages.of(session.config)
        outages.spent(result)
        watchdog: Watchdog | None = None
        while result.reason == UNAVAILABLE and self.machine.state is UiState.RUNNING:
            self.machine.transition(UiState.WAITING, reason="model server unavailable")
            self.statusbar.busy = False
            self.composer.set_hint(busy=False)
            if watchdog is None:
                watchdog = self._watchdog(session, functools.partial(self._watchdog_step, outages))
            problem = result.detail or "the model server did not answer"
            back = await self._wait_for_server(watchdog, outages, problem)
            if not back or not self.waiting:
                return result
            self._end_wait()
            self.machine.transition(UiState.RUNNING, reason="model server back")
            self._turn_started = time.monotonic()
            self.statusbar.busy = True
            self.statusbar.elapsed_s = 0
            self.statusbar.paint()
            self.composer.set_hint(busy=True)
            queued = {message.id for message in session.queued()}
            result = await session.resume_turn(limits=outages.left())
            if queued - {message.id for message in session.queued()}:
                # The turn completed and a queued message ran as a turn of its own:
                # that turn has budgets (and outages) of its own.
                outages = TurnOutages.of(session.config)
                watchdog = None
            outages.spent(result)
        return result

    async def _wait_for_server(
        self, watchdog: Watchdog, outages: TurnOutages, problem: str
    ) -> bool:
        """Wait until the model server answers; ``False`` if the user stopped waiting."""
        outages.outages += 1
        wait = ServerWait(self._show_wait)
        wait.problem = problem
        wait.outage = outages.outages
        self._wait = wait
        notice = Notice("", NoticeKind.WARNING)
        self._wait_notice = notice
        await self.conversation.add(notice)
        self.conversation.scroll_end(animate=False)
        self._show_wait()
        started = time.monotonic()
        try:
            missing = await watchdog.recover(
                problem,
                wait=wait.wait,
                remaining=lambda: outages.cap_s - outages.waited_s - (time.monotonic() - started),
                first_wait_s=outages.next_wait_s or None,
            )
        finally:
            outages.waited(time.monotonic() - started, watchdog.settings.max_wait_s)
        # From here on the notice says how the wait ended; the status line is cleared.
        self._wait_notice = None
        if missing is None:
            notice.set("the model server is back: carrying the turn on", NoticeKind.DONE)
            return True
        if wait.stopped:
            notice.set(f"{STOPPED_WAITING}; /continue carries the turn on", NoticeKind.INFO)
        else:
            notice.set(
                f"gave up after waiting {format_duration(round(outages.waited_s * 1000))} "
                "for the model server in this turn (watchdog.tui_wait_s): the turn stops "
                f"here, interrupted; /continue carries it on ({missing})",
                NoticeKind.ERROR,
            )
        return False

    def _watchdog_step(self, outages: TurnOutages, step: WatchdogNotice) -> None:
        """A step of the watchdog: into the trace (a ``model.*`` warning) and on screen."""
        with contextlib.suppress(AtroxError):
            self.session.tell_model_status(step)
        wait = self._wait
        if step.kind is WatchdogStep.WAITING:
            outages.last_wait_s = step.wait_s
            if wait is not None:
                wait.problem = step.problem
                wait.attempt = step.attempt
        self._show_wait()

    def _show_wait(self) -> None:
        """Draw the wait (countdown, what is missing) in the status line and its notice."""
        wait = self._wait
        if wait is None:
            return
        remaining = wait.remaining_s
        if remaining is None:
            when = "checking now…" if wait.checking else "retrying…"
        else:
            when = f"retrying in {remaining}s"
        self.statusbar.waiting = f"model server unavailable — {when} · Ctrl+R retry now · Esc stop"
        self.statusbar.paint()
        notice = self._wait_notice
        if notice is not None:
            outage = f", outage {wait.outage} of this turn" if wait.outage > 1 else ""
            notice.set(
                f"model server unavailable ({wait.problem}) — {when} "
                f"(check {wait.attempt}{outage}). "
                "Ctrl+R checks now, Esc stops waiting; slash commands still work and "
                "messages you send are queued for when the turn carries on."
            )

    def _end_wait(self) -> None:
        """Clear the wait from the status line (the notice keeps how it ended)."""
        notice = self._wait_notice
        if notice is not None:
            # Cancelled (the UI closes) in the middle of the wait.
            notice.set(STOPPED_WAITING, NoticeKind.INFO)
        self._wait = None
        self._wait_notice = None
        if self.statusbar.waiting:
            self.statusbar.waiting = ""
            self.statusbar.paint()

    def stop_waiting(self) -> None:
        """Esc while waiting for the model server: stop; the turn stays resumable."""
        if self._wait is not None:
            self._wait.stop()

    def action_retry_now(self) -> None:
        """Ctrl+R: while waiting for the model server, check it at once."""
        if self._wait is not None:
            self._wait.retry_now()

    async def _send_queued(self) -> None:
        """Take the next queued message off the engine's queue and send it."""
        if await self._refuse_turn():
            return  # the message stays queued
        waiting = self.session.queued()
        if not waiting or not self.session.withdraw(waiting[0].id):
            return
        self.show_queue()
        await self._send(waiting[0].text, tag="queued")

    def interrupt(self) -> None:
        """Esc while working: ask the engine to stop; a second time: cancel at once."""
        state = self.machine.state
        if state is UiState.RUNNING:
            self.machine.transition(UiState.STOPPING, reason="esc")
            self.session.interrupt("interrupted by the user")
            self.composer.set_hint(busy=True, stopping=True)
        elif state is UiState.STOPPING and self._turn is not None:
            self.machine.transition(UiState.CANCELLING, reason="esc again")
            self._turn.cancel()

    async def _stop_turn(self) -> None:
        turn = self._turn
        if turn is None:
            return
        self.session.interrupt("the terminal UI is closing")
        turn.cancel()
        await asyncio.gather(turn, return_exceptions=True)

    @property
    def queued(self) -> list[str]:
        """The texts waiting in the session's queue, in the order they will run."""
        return [message.text for message in self.session.queued()]

    def show_queue(self) -> None:
        """Show the session's queue above the prompt and in the status line."""
        queued = self.queued
        strip = self.composer.queue_strip
        strip.queued = queued
        strip.paint()
        self.statusbar.queued = len(queued)
        self.statusbar.paint()

    # --- goals --------------------------------------------------------------------------

    @property
    def goal_watch(self) -> GoalWatch | None:
        """The goal on screen (supervised here or followed), while it runs."""
        return self._goal

    @property
    def goal_running(self) -> bool:
        """Whether a goal on screen runs: then the chat is read-only."""
        return self._goal is not None and self._goal.active

    def goal_refusal(self) -> str | None:
        """Why no goal can be taken up now (a turn runs, or another goal is on screen)."""
        if self.busy or self.waiting:
            return "a turn is running: let it end (or press Esc) before a goal takes over"
        if self._goal is not None and self._goal.active:
            return f"{self._goal.goal_id} runs here already: one goal at a time"
        return None

    async def follow_goal(self, goals: Goals, goal_id: GoalId, *, supervise: bool) -> None:
        """Supervise ``goal_id`` here (or follow its supervisor), with its status on screen.

        The session hands the workspace over first (``Session.step_aside``): from
        now until the goal ends the goal's sessions are its only writer.

        Raises:
            AtroxError: If the session cannot hand over now, or the goal's files
                cannot be read.
        """
        refusal = self.goal_refusal()
        if refusal is not None:
            # Never replaces the goal on screen (a look for goals may race a command).
            raise GoalError(refusal)
        self.session.step_aside()
        watch = GoalWatch(goals, goal_id, supervise=supervise)
        self._goal = watch  # before the first await: one goal at a time
        self._goal_changes += 1
        try:
            await watch.start()
            view = await watch.poll()
        except (AtroxError, OSError):
            await watch.stop("paused: the terminal UI could not read the goal")
            self._goal = None
            self._goal_changes += 1
            raise
        panel = GoalPanel(view)
        self._goal_panel = panel
        await self.composer.mount(panel, before=self.composer.queue_strip)
        self._spawn(self._follow_goal(watch))

    async def _follow_goal(self, watch: GoalWatch) -> None:
        """Read the goal again every interval and show it, until nobody supervises it."""
        view: GoalView | None = None
        while watch.active:
            await asyncio.sleep(self._goal_poll_s)
            try:
                view = await watch.poll()
            except (AtroxError, OSError) as exc:
                await self.say(f"{watch.goal_id}: cannot read the goal: {exc}", NoticeKind.ERROR)
                continue
            panel = self._goal_panel
            if panel is not None:
                panel.show(view)
            for line in view.lines:
                kind = NoticeKind.WARNING if line.warning else NoticeKind.INFO
                await self.say(Text(f"goal {watch.goal_id}: {visible(line.text)}"), kind)
        await self._goal_ended(watch, view)

    async def _goal_ended(self, watch: GoalWatch, view: GoalView | None) -> None:
        panel, self._goal_panel = self._goal_panel, None
        if self._goal is watch:
            self._goal = None
            self._goal_changes += 1
        if panel is not None:
            await panel.remove()
        state = view.state.value if view is not None else "stopped"
        text = f"goal {watch.goal_id} is {state}; the chat is yours again"
        if view is not None and view.error:
            text += f" (the supervisor failed: {visible(view.error)})"
        await self.say(Text(text), NoticeKind.DONE)

    async def _follow_running_goal(self) -> None:
        """Follow a goal another process supervises in this workspace, if there is one."""
        goals = self._goals(self.goal_responder)
        changes = self._goal_changes
        try:
            goal_id = await asyncio.to_thread(_running_goal, goals)
        except (AtroxError, OSError):
            return
        if (
            goal_id is None
            or goal_id == UNKNOWN_GOAL
            or changes != self._goal_changes
            or self.goal_refusal() is not None
        ):
            return
        try:
            await self.follow_goal(goals, goal_id, supervise=False)
        except (AtroxError, OSError) as exc:
            await self.say(f"{goal_id}: cannot follow the goal: {exc}", NoticeKind.ERROR)
            return
        await self.say(
            f"{goal_id} is supervised by another process in this workspace: following it "
            "here; the chat is read-only until it ends",
            NoticeKind.WARNING,
        )

    async def _scan_for_goals(self) -> None:
        """Every few intervals: follow a goal another process has started meanwhile."""
        while True:
            if self._goal is None and not self.busy and not self.waiting:
                await self._follow_running_goal()
            await asyncio.sleep(self._goal_poll_s * _SCANS_PER_POLL)

    async def _refuse_turn(self) -> bool:
        """Refuse a turn while a goal writes the workspace; else take the workspace back.

        Checked before every turn: typed, queued, ``/continue``, a plugin's. The
        session refuses as well (``Session.take_back``): this is the friendly
        check, that one the guarantee.
        """
        if await self._goal_elsewhere():
            await self._read_only()
            return True
        if not self.session.stepped_aside:
            return False
        try:
            active = await asyncio.to_thread(self.session.active_goal)
            if active is None:
                self.session.take_back()
        except (AtroxError, OSError) as exc:
            await self.say(str(exc), NoticeKind.WARNING)
            return True
        if active is not None:
            await self._read_only(active)
            return True
        return False

    async def _goal_elsewhere(self) -> bool:
        """Whether a goal runs in this workspace (one found now is followed)."""
        if self.goal_running:
            return True
        await self._follow_running_goal()
        return self.goal_running

    async def _stop_goal(self) -> None:
        """Before the UI closes: pause the goal supervised here; leave others' alone.

        A goal another process supervises runs on, so the session steps aside if
        it has not yet (its end would check the files and end the processes that
        are the goal's).
        """
        watch = self._goal
        if watch is not None and watch.supervising:
            await watch.stop("paused: the terminal UI closed")
            return
        if watch is not None or self.busy:
            return
        try:
            goal_id = await asyncio.to_thread(_running_goal, self._goals(self.goal_responder))
            if goal_id is not None:
                self.session.step_aside()
        except (AtroxError, OSError):
            return

    async def _read_only(self, active: str | None = None) -> None:
        watch = self._goal
        goal_id = watch.goal_id if watch is not None else active or "a goal"
        await self.say(
            f"{goal_id} runs in this workspace: the chat is read-only until it ends (one "
            f"writer per workspace). /goal pause {goal_id} or /goal cancel {goal_id} stops it",
            NoticeKind.WARNING,
        )

    # --- approvals ----------------------------------------------------------------------

    async def _ask_goal(self, prompt: ApprovalPrompt) -> ApprovalResponse:
        """A request of a goal's work session: a card that says whose it is."""
        watch = self._goal
        goal_id = watch.goal_id if watch is not None else "a goal"
        tainted = True  # if the goal cannot be read: warn rather than not
        if watch is not None:
            # From the state file, not the panel: a request may come before it is up.
            with contextlib.suppress(AtroxError, OSError):
                tainted = await asyncio.to_thread(watch.tainted)
        return await self._ask(prompt, origin=f"goal {goal_id} (its work session)", tainted=tainted)

    async def _ask(
        self, prompt: ApprovalPrompt, *, origin: str = "", tainted: bool | None = None
    ) -> ApprovalResponse:
        """Show ``prompt`` as a card above the prompt and wait for the answer.

        Args:
            prompt: The request.
            origin: Whose request it is, when not the UI's own session's.
            tainted: Whether that session read untrusted content; default: the
                UI's session's taint.
        """
        # Bounded, but not free for a large action: prepared off the event loop.
        body = await asyncio.to_thread(approval_body, prompt)
        card = ApprovalCard(
            prompt,
            body,
            quiet_s=self._approval_quiet_s,
            tainted=self.status.tainted is True if tainted is None else tainted,
            taint_source=self.status.taint_source if tainted is None else "",
            origin=origin,
        )
        await self.composer.mount(card, before=self.composer.queue_strip)
        self._approvals.append(card)
        card.focus()
        try:
            response = await card.answer
        finally:
            self._approvals.remove(card)
            await card.remove()
            self.prompt.focus()
        await self.say(f"{prompt.action.tool}: {describe_answer(response)}", NoticeKind.INFO)
        return response

    def on_approval_card_typed(self, message: ApprovalCard.Typed) -> None:
        """Typing that reached an approval card goes into the prompt, not lost."""
        prompt = self.prompt
        if message.key == "backspace":
            prompt.action_delete_left()
        elif message.key == "delete":
            prompt.action_delete_right()
        elif message.text:
            prompt.insert(message.text)

    async def on_approval_card_view_all(self, message: ApprovalCard.ViewAll) -> None:
        """Open the whole action in a viewer (prepared off the event loop)."""
        lines = await asyncio.to_thread(full_text, message.prompt)
        await self.push_screen(TextViewer(f"{message.prompt.action.tool}: the whole action", lines))

    # --- input --------------------------------------------------------------------------

    async def on_prompt_area_submitted(self, message: PromptArea.Submitted) -> None:
        """Send, steer, queue or run a command, depending on the state."""
        text, how = message.text, message.how
        if not text.strip():
            # Enter on an empty prompt: send the next queued message, if any.
            if not self.busy and not self.waiting and self.queued:
                await self._send_queued()
            return
        command = parse_command(text) if not text.startswith("//") else None
        if command is not None:
            await self.run_command(*command)
            return
        if text.startswith("//"):
            text = text[1:]
        if self.busy and self.goal_running:
            # Steering or queueing feeds a turn: none while a goal writes the workspace.
            await self._read_only()
            return
        if self.waiting:
            # No turn runs to steer: the message waits for the turn to carry on.
            self.session.queue(text)
            self.show_queue()
            await self.say(
                "queued: sent once the model server is back and this turn ends "
                "(Esc stops waiting, /queue drop all drops it)"
            )
            return
        if self.busy:
            if how == "send":
                self.session.inject(text)
            else:
                self.session.queue(text)
                self.show_queue()
            return
        await self.send(text)

    async def action_escape(self) -> None:
        """Esc: interrupt the turn (the menu and the approval card handle theirs first)."""
        if self.waiting:
            self.stop_waiting()
        elif self.busy:
            self.interrupt()

    async def action_ctrl_c(self) -> None:
        """Ctrl+C: as Esc while working; otherwise clear the prompt or exit."""
        if self.waiting:
            self.stop_waiting()
        elif self.busy:
            self.interrupt()
        elif self.prompt.text:
            self.prompt.clear()
        else:
            await self.leave()

    async def action_ctrl_d(self) -> None:
        """Ctrl+D: exit if the prompt is empty and nothing runs."""
        if not self.busy and not self.prompt.text:
            await self.leave()

    def action_toggle_output(self) -> None:
        """Ctrl+O: open or close every tool card and reasoning block."""
        self.view.set_expanded(not self.view.expand_tools)

    async def leave(self, switch_to: SessionId | None = None) -> None:
        """Stop the turn if one runs, then exit (to ``switch_to`` if given)."""
        self.switch_to = switch_to
        if self._goal is not None and self._goal.supervising:
            await self.say(f"pausing {self._goal.goal_id} before closing...")
            await self._stop_goal()
        await self._stop_turn()
        if self.machine.state is not UiState.CLOSED:
            self.machine.transition(UiState.CLOSED, reason="exit")
        self.exit(0)

    async def say(self, text: str | Text, kind: NoticeKind = NoticeKind.INFO) -> None:
        """Add a notice of the UI's own to the conversation."""
        await self.conversation.add(Notice(text, kind))

    async def show(self, renderable: RenderableType) -> None:
        """Add a block of the UI's own output (help, listings) to the conversation."""
        await self.conversation.add(_Output(renderable))

    # --- slash commands -----------------------------------------------------------------

    async def run_command(self, name: str, argument: str) -> None:
        """Run the slash command ``name`` with ``argument``."""
        command = find_command(name)
        if (command is None or command.name in _WRITERS) and self.goal_running:
            await self._read_only()
            return
        if (command is None or command.name in _WRITERS) and self.waiting:
            await self.say(
                f"/{name} has to wait: the turn is waiting for the model server "
                "(Ctrl+R checks now, Esc stops waiting)",
                NoticeKind.WARNING,
            )
            return
        await self._run_found(command, name, argument)

    async def _run_found(self, command: SlashCommand | None, name: str, argument: str) -> None:
        """Run a slash command found by :meth:`run_command` (or a plugin's, if ``None``)."""
        if command is None:
            await self._plugin_command(name, argument)
            return
        name = command.name
        if name == "help":
            await self.show(_help(self))
        elif name == "exit":
            await self.leave()
        elif name == "clear":
            await self.conversation.clear()
            self.view.reset()
        elif name == "mode":
            await self._mode(argument)
        elif name == "guardrails":
            await self._guardrails(argument)
        elif name == "model":
            await self.show(_model_facts(self))
        elif name == "sessions":
            await self._sessions(argument)
        elif name == "theme":
            await self._theme(argument)
        elif name == "continue":
            await self._continue()
        elif name == "goal":
            await self.reply(await self.goal_commands.run(argument, palette_named(self.theme)))
        else:
            await self._subsystem(name, argument)

    async def _plugin_command(self, name: str, argument: str) -> None:
        """Send the plugin command ``name`` (``Session.plugin_message``: fenced, tainting).

        Not a plugin's command either: say that there is no such command.
        """
        if ":" not in name or self.session.render_command(f"/{name}") is None:
            await self.say(
                f"no command /{name}: /help lists them (start with // to send it as text)",
                NoticeKind.WARNING,
            )
            return
        if self.busy:
            await self.say(
                f"/{name} starts a turn of its own: wait for this one, or Esc to stop it",
                NoticeKind.WARNING,
            )
            return
        message = self.session.plugin_message(f"/{name} {argument}".rstrip())
        if message is None:
            return
        plugin = name.split(":", 1)[0]
        await self.send(message, tag=f"/{name} from plugin {plugin}")

    async def _subsystem(self, name: str, argument: str) -> None:
        """The commands that act on the session's subsystems (``atrox.tui.controls``)."""
        controls, palette = self.controls, palette_named(self.theme)
        if name == "compact":
            await self.reply(controls.compact(busy=self.busy))
        elif name == "undo":
            if argument.strip() not in ("", "force"):
                await self.say(
                    "/undo takes back one write step (or /undo force); /rewind N takes back N",
                    NoticeKind.WARNING,
                )
                return
            await self.reply(await controls.rewind(argument, busy=self.busy))
        elif name == "rewind":
            await self.reply(await controls.rewind(argument, busy=self.busy))
        elif name == "snapshots":
            await self.reply(await controls.snapshots(palette))
        elif name == "mcp":
            await self.reply(await controls.mcp(argument, palette))
        elif name == "hooks":
            await self.reply(await controls.hooks(argument, palette))
        elif name == "memory":
            await self.reply(await controls.memory(palette))
        elif name == "skills":
            await self.reply(controls.skills(palette))
        elif name == "trust":
            await self.reply(await controls.trust(argument))
        elif name == "queue":
            await self._queue(argument)

    async def reply(self, reply: Reply) -> None:
        """Add a command's reply to the conversation."""
        if isinstance(reply.body, str):
            await self.say(reply.body, reply.kind)
        else:
            await self.show(reply.body)

    async def _queue(self, argument: str) -> None:
        words = argument.split()
        waiting = self.session.queued()
        if not words:
            if not waiting:
                await self.say("nothing is queued (Tab queues a message while the agent works)")
                return
            # /queue drop N refers to this listing, whatever runs meanwhile.
            self._shown_queue = [message.id for message in waiting]
            lines = [f"{n}. {message.text}" for n, message in enumerate(waiting, 1)]
            await self.say("queued:\n" + "\n".join(lines))
            return
        if words[0] != "drop" or len(words) != 2:  # noqa: PLR2004 - drop and what
            await self.say("/queue drop N, or /queue drop all", NoticeKind.WARNING)
            return
        if words[1] == "all":
            chosen = [message.id for message in waiting]
        else:
            try:
                number = int(words[1])
                if number < 1:
                    raise IndexError(number)
                chosen = [self._shown_queue[number - 1]]
            except (ValueError, IndexError):
                await self.say(
                    f"no queued message {words[1]} in the latest /queue listing: run /queue",
                    NoticeKind.WARNING,
                )
                return
        dropped = [message_id for message_id in chosen if self.session.withdraw(message_id)]
        if len(dropped) < len(chosen):
            await self.say("its turn has already started", NoticeKind.WARNING)
        self.show_queue()
        await self.say(f"dropped {len(dropped)} queued message{'' if len(dropped) == 1 else 's'}")

    async def _mode(self, argument: str) -> None:
        policy = self.session.policy
        if not argument:
            await self.say(f"permission mode: {self.status.mode}")
            return
        if policy is None:
            await self.say("this session decides approvals another way", NoticeKind.WARNING)
            return
        try:
            mode = PermissionMode(argument)
        except ValueError:
            await self.say(
                f"no mode {argument!r}: default, accept-edits or plan", NoticeKind.WARNING
            )
            return
        await policy.set_mode(mode, by="user")

    async def _guardrails(self, argument: str) -> None:
        policy = self.session.policy
        words = argument.split()
        if not words:
            state = "on" if self.status.guardrails else "OFF"
            await self.say(f"guardrails are {state}")
            return
        if policy is None:
            await self.say("this session decides approvals another way", NoticeKind.WARNING)
            return
        if words[0] == "on":
            await policy.set_guardrails(True, by="user")
            await self.say("guardrails are on", NoticeKind.DONE)
        elif words[0] == "off" and words[1:] == ["confirm"]:
            await policy.set_guardrails(False, by="user")
        elif words[0] == "off":
            await self.say(
                "guardrails off lets every action run without asking, also pushes, "
                "host-run files and new network domains. Snapshots, the audit log and "
                "the loop guard stay on. Type /guardrails off confirm to do it.",
                NoticeKind.WARNING,
            )
        else:
            await self.say("/guardrails takes on or off", NoticeKind.WARNING)

    async def _sessions(self, argument: str) -> None:
        session = self.session
        words = argument.split()
        if words and words[0] in ("resume", "fork"):
            if self.busy or self.waiting:
                await self.say("wait for the turn to end (or press Esc) first", NoticeKind.WARNING)
                return
            try:
                if words[0] == "resume":
                    if len(words) < 2:  # noqa: PLR2004 - the command and its id
                        await self.say("/sessions resume ID", NoticeKind.WARNING)
                        return
                    target = find_session(session.paths, words[1])
                else:
                    source = (
                        find_session(session.paths, words[1])
                        if len(words) > 1
                        else session.session_id
                    )
                    target = fork_session(session.paths, source).header.session_id
            except AtroxError as exc:
                await self.say(str(exc), NoticeKind.ERROR)
                return
            await self.leave(switch_to=target)
            return
        summaries = list_sessions(session.paths, workspace=session.workspace)
        await self.show(_sessions_table(self, summaries[:_SESSIONS_SHOWN], len(summaries)))

    async def _theme(self, argument: str) -> None:
        wanted = argument.strip().lower()
        if wanted not in ("dark", "light", ""):
            await self.say("/theme takes dark or light", NoticeKind.WARNING)
            return
        current = palette_named(self.theme)
        if wanted == "":
            palette = LIGHT if current.dark else DARK
        else:
            palette = DARK if wanted == "dark" else LIGHT
        self.theme = palette.name
        self.repaint()

    def repaint(self) -> None:
        """Draw every block again (after a theme change)."""
        for block in self.query(Block):
            block.paint()
        for card in self._approvals:
            card.paint()
        if self._goal_panel is not None:
            self._goal_panel.paint()
        self.composer.queue_strip.paint()
        self.statusbar.paint()

    async def _continue(self) -> None:
        if self.busy:
            await self.say("a turn is running", NoticeKind.WARNING)
            return
        last = self.session.last_result
        if last is not None and not last.resumable:
            await self.say("the last turn finished; send a message instead", NoticeKind.INFO)
            return
        if last is None and not self.session.resumed:
            await self.say("nothing to carry on yet", NoticeKind.INFO)
            return
        if await self._refuse_turn():
            return
        await self.say("carrying on…")
        self._start_turn(None)


class _Output(Block):
    """A block of the UI's own output: help, listings, facts."""

    def __init__(self, renderable: RenderableType) -> None:
        super().__init__(classes="notice")
        self.renderable: Final[RenderableType] = renderable

    def build(self) -> RenderableType:
        return self.renderable


def _running_goal(goals: Goals) -> GoalId | None:
    """The goal a supervisor runs in the workspace now (blocking: probes its lock)."""
    return goals.store.active_goal()


def _one_line(text: str, limit: int = 100) -> str:
    """A plugin's words as one short line, without terminal control characters."""
    line = " ".join(clean(text).split())
    return line if len(line) <= limit else line[: limit - 1] + "…"


def _help(app: AtroxApp) -> RenderableType:
    palette = palette_named(app.theme)
    commands = Table.grid(padding=(0, 2))
    commands.add_column(style=f"bold {palette.accent}", no_wrap=True)
    commands.add_column(style=palette.foreground)
    for command in COMMANDS:
        usage = f" {command.usage}" if command.usage else ""
        commands.add_row(f"/{command.name}{usage}", command.summary)
    for command in app.plugin_commands:
        usage = f" {command.usage}" if command.usage else ""
        commands.add_row(
            Text(f"/{command.name}{usage}"), Text(f"{command.summary} (plugin {command.plugin})")
        )
    keys = Table.grid(padding=(0, 2))
    keys.add_column(style=f"bold {palette.secondary}", no_wrap=True)
    keys.add_column(style=palette.foreground)
    for key, meaning in _KEYS_HELP:
        keys.add_row(key, meaning)
    return Group(
        Text("commands", style=f"bold {palette.muted}"),
        commands,
        Text(""),
        Text("keys", style=f"bold {palette.muted}"),
        keys,
    )


def _model_facts(app: AtroxApp) -> RenderableType:
    session, palette = app.session, palette_named(app.theme)
    profile = session.profile
    rows = (
        ("model", session.model),
        ("profile", profile.name if profile is not None else "none"),
        ("server", session.config.provider.base_url),
        ("context", f"{format_tokens(session.context.window_tokens)} tokens"),
        ("compacts at", f"{round(session.context.compact_threshold * 100)}% of the history budget"),
    )
    table = Table.grid(padding=(0, 2))
    table.add_column(style=palette.muted, no_wrap=True)
    table.add_column(style=palette.foreground)
    for label, value in rows:
        table.add_row(label, value)
    return table


def _sessions_table(
    app: AtroxApp, summaries: Sequence[SessionSummary], total: int
) -> RenderableType:
    palette = palette_named(app.theme)
    if not summaries:
        return Text("no stored sessions for this workspace", style=palette.muted)
    now = datetime.now(UTC)
    table = Table.grid(padding=(0, 2))
    table.add_column(style=f"bold {palette.accent}", no_wrap=True)
    table.add_column(style=palette.muted, no_wrap=True)
    table.add_column(style=palette.foreground)
    current = str(app.session.session_id)
    for summary in summaries:
        age = now - summary.modified
        when = (
            summary.modified.astimezone().strftime("%H:%M")
            if age.total_seconds() < _SECONDS_PER_DAY
            else summary.modified.astimezone().strftime("%Y-%m-%d")
        )
        mark = "  (this one)" if str(summary.session_id) == current else ""
        table.add_row(str(summary.session_id), when, f"{summary.model}{mark}")
    footer = Text(
        f"{total} session{'' if total == 1 else 's'}  ·  /sessions resume ID  ·  "
        "/sessions fork [ID]",
        style=palette.muted,
    )
    return Group(table, footer)
