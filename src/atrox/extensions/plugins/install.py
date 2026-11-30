"""Fetching, approving and recording plugins and marketplaces.

Installing is two steps with a person in between:

1. :meth:`PluginInstaller.prepare` fetches the plugin into a staging directory
   (a copy of a local directory, or a ``git clone`` checked out at one commit),
   scans and hashes its whole tree and loads it *for display*. The
   :class:`InstallPlan` it returns lists every component and capability.
2. The front end shows that list and asks. Only with the answer does it call
   :meth:`PluginInstaller.complete` with the digest that was shown; the staged
   tree is hashed again and installed only if it is still exactly that tree.
   :meth:`PluginInstaller.discard` drops a plan that was not approved.

Nothing here asks anybody, and nothing installs without ``complete``: there is
no unattended path. Updates work the same way (:meth:`prepare_update`): the
plugin is fetched again from where it came from, and the plan carries what the
new version adds and removes, compared with what was approved before. Nothing is
ever updated on its own.

Sources (:func:`parse_source`):

* a plugin of an added marketplace: ``<plugin>@<marketplace>``,
  ``marketplace:<plugin>`` or ``marketplace:<plugin>@<marketplace>``. This form
  always goes to the marketplace, even if a directory of that name exists;
* a git URL (``https://``, ``ssh://``, ``user@host:path``, and ``file://``
  because the user typed it), optionally followed by ``#<branch, tag or
  commit>``; ``github:owner/repo[#ref]``;
* a local directory, only when written as a path (``./x``, ``../x``, ``~/x`` or
  absolute): a bare name is never looked up in the current directory.

Every git URL, typed or from a marketplace or a recorded install, passes
:func:`~atrox.extensions.plugins.marketplace.check_git_url`. Git runs through the
injected process runner with ``GIT_TERMINAL_PROMPT=0`` and
``GIT_PROTOCOL_FROM_USER=0``, ``protocol.allow=never`` plus explicit allows for
https and ssh (and file when typed), ``core.hooksPath`` set to an empty
directory, no submodules, git-lfs filters and fsmonitor off. A fetch is bounded
in time and disk space (:class:`GitFetcher`).
"""

import asyncio
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final

from atrox.core import Clock, PluginError, SandboxError, SystemClock
from atrox.core.fsutil import remove_tree
from atrox.extensions.plugins.loader import load_plugin
from atrox.extensions.plugins.marketplace import (
    GitSource,
    LocalSource,
    Marketplace,
    check_git_url,
    read_marketplace,
)
from atrox.extensions.plugins.model import LoadedPlugin, UserConfigOption
from atrox.extensions.plugins.store import InstalledPlugin, MarketplaceRecord, PluginStore
from atrox.extensions.plugins.summary import PluginSummary, summarize_plugin, summary_diff
from atrox.extensions.plugins.tree import PluginTree, copy_tree, scan_tree, tree_changes
from atrox.sandbox.process import ProcessRunner

__all__ = [
    "DEFAULT_GIT_MAX_BYTES",
    "DEFAULT_GIT_MAX_FILES",
    "DEFAULT_GIT_TIMEOUT_S",
    "GitFetcher",
    "GitRequest",
    "InstallPlan",
    "MarketplaceRequest",
    "PathRequest",
    "PluginInstaller",
    "SourceRequest",
    "check_user_config",
    "parse_source",
    "tree_usage",
]

_MB: Final[int] = 1024 * 1024
DEFAULT_GIT_TIMEOUT_S: Final[float] = 300.0
"""Time limit of one git fetch, all its commands together (``plugins.clone_timeout_s``)."""
DEFAULT_GIT_MAX_BYTES: Final[int] = 100 * _MB
"""Most disk space one clone may take (``plugins.clone_max_mb``)."""
DEFAULT_GIT_MAX_FILES: Final[int] = 20_000
"""Most files and directories one clone may hold (``plugins.clone_max_files``)."""
_SIZE_POLL_S: Final[float] = 0.1

_SHA: Final[re.Pattern[str]] = re.compile(r"[0-9a-f]{40}")
_URL_SCHEME: Final[re.Pattern[str]] = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://")
_SCP_LIKE: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9._-]+@[A-Za-z0-9.-]+:.+")
_PATH_PREFIXES: Final[tuple[str, ...]] = ("./", "../", ".\\", "..\\", "~/", "~\\")
_GIT_SETTINGS: Final[tuple[str, ...]] = (
    "protocol.allow=never",
    "protocol.https.allow=always",
    "protocol.ssh.allow=always",
    "submodule.recurse=false",
    "core.fsmonitor=false",
    # git for Windows: check out files past the 260-character limit as well.
    "core.longpaths=true",
    "filter.lfs.smudge=",
    "filter.lfs.process=",
    "filter.lfs.required=false",
)
_MARKETPLACE_PREFIX: Final[str] = "marketplace:"
_GITHUB_PREFIX: Final[str] = "github:"
_PLUGIN_AT: Final[re.Pattern[str]] = re.compile(
    r"(?P<plugin>[a-z0-9][a-z0-9.-]*)@(?P<market>[A-Za-z0-9][A-Za-z0-9._-]*)"
)
_STDERR_CHARS: Final[int] = 600
_NS_PER_S: Final[int] = 1_000_000_000


@dataclass(frozen=True, slots=True)
class PathRequest:
    """Install from a local directory."""

    path: Path


@dataclass(frozen=True, slots=True)
class GitRequest:
    """Install from a git repository."""

    source: GitSource


@dataclass(frozen=True, slots=True)
class MarketplaceRequest:
    """Install a plugin an added marketplace offers.

    Attributes:
        plugin: The plugin's name.
        marketplace: The marketplace; ``None`` searches all added ones.
    """

    plugin: str
    marketplace: str | None = None


SourceRequest = PathRequest | GitRequest | MarketplaceRequest
"""What ``atrox plugin install <source>`` asks for."""


def parse_source(text: str, *, cwd: Path) -> SourceRequest:
    """Read the source of an install (see the module docstring).

    Raises:
        PluginError: ``text`` is none of the accepted forms.
    """
    value = text.strip()
    if not value or value.startswith("-"):
        raise PluginError(f"`{text}` is not a plugin source")
    match = _PLUGIN_AT.fullmatch(value)
    if match is not None:
        return MarketplaceRequest(match.group("plugin"), match.group("market"))
    if value.startswith(_MARKETPLACE_PREFIX):
        rest = value[len(_MARKETPLACE_PREFIX) :]
        plugin, _, market = rest.partition("@")
        if not plugin:
            raise PluginError("name the plugin: marketplace:<plugin>[@<marketplace>]")
        return MarketplaceRequest(plugin, market or None)
    if value.startswith(_GITHUB_PREFIX):
        repo, _, ref = value[len(_GITHUB_PREFIX) :].partition("#")
        if re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo) is None:
            raise PluginError("github sources are github:<owner>/<repo>[#ref]")
        return GitRequest(_git_source(f"https://github.com/{repo}.git", ref))
    url, _, ref = value.partition("#")
    if "::" in url or _URL_SCHEME.match(url) or _SCP_LIKE.fullmatch(url):
        return GitRequest(_git_source(url, ref, typed=True))
    if value.startswith(_PATH_PREFIXES) or value in (".", "..", "~") or Path(value).is_absolute():
        path = Path(value).expanduser()
        path = path if path.is_absolute() else cwd / path
        if not path.is_dir():
            raise PluginError(f"`{text}` is not a directory")
        return PathRequest(path.resolve())
    raise PluginError(
        f"`{text}` is not a plugin source: write a local directory as a path (./{value}), "
        "or give a git URL or <plugin>@<marketplace>"
    )


def check_user_config(
    options: tuple[UserConfigOption, ...], values: Mapping[str, str]
) -> dict[str, str]:
    """Return the values to record for ``options``: given ones, else defaults.

    Raises:
        PluginError: A value is given for an unknown option, a required option
            has no value, or a value does not fit its type.
    """
    known = {option.key: option for option in options}
    unknown = sorted(set(values) - set(known))
    if unknown:
        raise PluginError(f"the plugin has no option {', '.join(unknown)}")
    chosen: dict[str, str] = {}
    for option in options:
        value = values.get(option.key, option.default)
        if value is None:
            if option.required:
                raise PluginError(f"the option {option.key} is required (--set {option.key}=...)")
            continue
        if option.type == "number":
            try:
                float(value)
            except ValueError:
                raise PluginError(f"{option.key} must be a number") from None
        if option.type == "boolean" and value not in ("true", "false"):
            raise PluginError(f"{option.key} must be true or false")
        chosen[option.key] = value
    return chosen


class GitFetcher:
    """Clones a git repository at one commit, through an injected process runner.

    Every fetch is bounded (``[plugins]`` ``clone_timeout_s``, ``clone_max_mb`` and
    ``clone_max_files``):

    * **time:** one deadline for all git commands of the fetch together; each
      command gets what is left of it;
    * **size:** while git runs, the clone's directory (checkout and ``.git``) is
      measured every ``poll_s`` seconds (0.1 s), and once more at the end. A clone
      that grows past ``max_bytes`` or holds more than ``max_files`` entries is
      stopped (its process tree is killed) and fails. A measurement stops as soon
      as either bound is passed, so it never walks more than ``max_files``
      entries. Between two measurements git can write at most what it writes in
      ``poll_s``: the bound can be overshot by that much;
    * **less to fetch:** without a pinned commit the clone is shallow
      (``--depth 1``: one commit of one branch). With a pinned commit it is a
      partial clone (``--filter=blob:none --no-checkout``): commits and trees
      first, then only the files of the pinned commit when it is checked out. The
      pin is checked as before: the commit checked out must be the pinned one
      (git verifies every object against its hash), so neither weakens it. A
      server without partial-clone support sends a full clone instead, which the
      size bound still covers.

    A fetch that fails for any reason (also a cancelled one) removes what it
    cloned.
    """

    def __init__(  # noqa: PLR0913 - keyword-only bounds of one fetcher
        self,
        runner: ProcessRunner,
        *,
        env: Mapping[str, str],
        executable: str = "git",
        timeout_s: float = DEFAULT_GIT_TIMEOUT_S,
        max_bytes: int = DEFAULT_GIT_MAX_BYTES,
        max_files: int = DEFAULT_GIT_MAX_FILES,
        clock: Clock | None = None,
        poll_s: float = _SIZE_POLL_S,
    ) -> None:
        """Bind the fetcher to a runner.

        Args:
            runner: Runs git on the host.
            env: The environment; ``GIT_*`` variables are dropped from it and
                prompts are turned off.
            executable: The git program.
            timeout_s: Time limit of one fetch, all git commands together.
            max_bytes: Most bytes one clone may take on disk.
            max_files: Most files and directories one clone may hold.
            clock: Time source of the deadline and the size checks.
            poll_s: Seconds between two size checks while git runs.
        """
        self._runner: Final[ProcessRunner] = runner
        self._executable: Final[str] = executable
        self._timeout_s: Final[float] = timeout_s
        self._max_bytes: Final[int] = max_bytes
        self._max_files: Final[int] = max_files
        self._clock: Final[Clock] = clock if clock is not None else SystemClock()
        self._poll_s: Final[float] = poll_s
        clean = {key: value for key, value in env.items() if not key.upper().startswith("GIT_")}
        clean["GIT_TERMINAL_PROMPT"] = "0"
        clean["GIT_PROTOCOL_FROM_USER"] = "0"
        self._env: Final[dict[str, str]] = clean

    async def fetch(self, source: GitSource, destination: Path) -> str:
        """Clone ``source`` into the new directory ``destination``; return the commit.

        Raises:
            PluginError: git failed, took too long, cloned too much or could not
                be started. ``destination`` is removed then.
        """
        protocol = check_git_url(source.url, allow_local=source.local)
        no_hooks = destination.with_name(f".{destination.name}-no-hooks")
        no_hooks.mkdir(parents=True, exist_ok=True)
        # The budget is kept in whole nanoseconds: ``(t + limit) - t`` in floats can
        # exceed ``limit`` by a rounding step, handing git more time than configured.
        started_ns = _to_ns(self._clock.monotonic())
        try:
            settings = [*_GIT_SETTINGS, f"core.hooksPath={no_hooks.as_posix()}"]
            if protocol == "file":
                settings.append("protocol.file.allow=always")
            git = [self._executable]
            for setting in settings:
                git += ["-c", setting]
            clone = [*git, "clone", "--quiet", "--no-recurse-submodules"]
            if source.sha:
                clone += ["--filter=blob:none", "--no-checkout"]
            else:
                clone += ["--depth", "1"]
                if source.ref:
                    clone += ["--branch", source.ref]
            argv = [*clone, "--", source.url.strip(), str(destination)]
            await self._bounded(argv, "clone", destination, started_ns)
            here = [*git, "-C", str(destination)]
            if source.sha:
                await self._bounded(
                    [*here, "checkout", "--quiet", "--detach", source.sha],
                    "checkout",
                    destination,
                    started_ns,
                )
            out = await self._bounded([*here, "rev-parse", "HEAD"], "rev-parse", None, started_ns)
            await self._check_size(destination)
        except BaseException:
            remove_tree(destination)
            raise
        finally:
            remove_tree(no_hooks)
        commit = out.strip()
        if _SHA.fullmatch(commit) is None:
            remove_tree(destination)
            raise PluginError("git did not report the commit it checked out")
        if source.sha and commit != source.sha:
            remove_tree(destination)
            raise PluginError(f"git checked out {commit}, not the pinned {source.sha}")
        return commit

    async def _bounded(
        self, argv: list[str], what: str, watched: Path | None, started_ns: int
    ) -> str:
        """Run one git command in what is left of the fetch's time limit.

        The fetch started at ``started_ns`` (monotonic, whole nanoseconds); ``watched``
        is stopped if it grows too large.
        """
        elapsed_ns = max(0, _to_ns(self._clock.monotonic()) - started_ns)
        remaining_ns = _to_ns(self._timeout_s) - elapsed_ns
        if remaining_ns <= 0:
            raise PluginError(self._too_slow(what))
        running = asyncio.ensure_future(self._git(argv, what, remaining_ns / _NS_PER_S))
        try:
            while watched is not None and not running.done():
                pause = asyncio.ensure_future(self._clock.sleep(self._poll_s))
                try:
                    await asyncio.wait({running, pause}, return_when=asyncio.FIRST_COMPLETED)
                finally:
                    pause.cancel()
                if not running.done():
                    await self._check_size(watched)
            return await running
        finally:
            if not running.done():
                # Cancelling the runner's call kills git's process tree.
                running.cancel()
                await asyncio.wait({running})
            if running.done() and not running.cancelled():
                running.exception()  # retrieved, so it is not reported as lost

    async def _check_size(self, root: Path) -> None:
        """Raise if the clone at ``root`` takes more than ``max_bytes`` or ``max_files``."""
        size, entries = await asyncio.to_thread(
            tree_usage, root, max_bytes=self._max_bytes, max_entries=self._max_files
        )
        if size > self._max_bytes:
            raise PluginError(
                f"the clone grew past {_megabytes(self._max_bytes)} "
                "(plugins.clone_max_mb); it was stopped and removed"
            )
        if entries > self._max_files:
            raise PluginError(
                f"the clone holds more than {self._max_files} files and directories "
                "(plugins.clone_max_files); it was stopped and removed"
            )

    def _too_slow(self, what: str) -> str:
        return (
            f"git {what} did not finish within {self._timeout_s:g} s "
            "(plugins.clone_timeout_s); the clone was removed"
        )

    async def _git(self, argv: list[str], what: str, timeout_s: float) -> str:
        try:
            result = await self._runner.run(argv, timeout_s=timeout_s, env=self._env)
        except SandboxError as exc:
            raise PluginError(f"git could not be started: {exc}") from exc
        if result.timed_out:
            raise PluginError(self._too_slow(what))
        if result.exit_code != 0:
            detail = result.stderr.decode("utf-8", "replace").strip()[-_STDERR_CHARS:]
            raise PluginError(f"git {what} failed: {detail or f'exit status {result.exit_code}'}")
        return result.stdout.decode("utf-8", "replace")


def tree_usage(
    root: Path, *, max_bytes: int | None = None, max_entries: int | None = None
) -> tuple[int, int]:
    """Return the bytes the files under ``root`` take and how many entries it holds.

    Links are not followed; entries are files, directories and links. Counting
    stops once either bound is passed. Files that vanish while counting (git
    renames its temporary files) are skipped; a missing ``root`` is ``(0, 0)``.
    """
    total = entries = 0
    for folder, directories, files in os.walk(root, followlinks=False):
        entries += len(directories)
        if max_entries is not None and entries > max_entries:
            return total, entries
        for name in files:
            entries += 1
            try:
                total += os.lstat(os.path.join(folder, name)).st_size
            except OSError:
                continue
            over_bytes = max_bytes is not None and total > max_bytes
            if over_bytes or (max_entries is not None and entries > max_entries):
                return total, entries
    return total, entries


def _to_ns(seconds: float) -> int:
    """Whole nanoseconds of ``seconds``, so deadline arithmetic is exact."""
    return round(seconds * _NS_PER_S)


def _megabytes(count: int) -> str:
    return f"{count / _MB:g} MB"


@dataclass(frozen=True, slots=True)
class InstallPlan:
    """A fetched plugin waiting for the user's answer.

    Attributes:
        name: The plugin's name.
        staging: The staging directory (removed by ``complete`` or ``discard``).
        tree: The scanned tree of the staged plugin.
        plugin: The plugin, loaded for display.
        summary: Its components and capabilities: what the user approves.
        source: Where it comes from, as one line.
        origin: How to fetch it again.
        commit: The git commit, for a git source.
        previous: The installed version an update replaces, if any.
        file_changes: For an update: ``(added|removed|changed, path)`` per file.
        added: For an update: summary lines the new version adds.
        removed: For an update: summary lines it drops.
    """

    name: str
    staging: Path
    tree: PluginTree
    plugin: LoadedPlugin
    summary: PluginSummary
    source: str
    origin: Mapping[str, Any]
    commit: str | None = None
    previous: InstalledPlugin | None = None
    file_changes: tuple[tuple[str, str], ...] = ()
    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()

    @property
    def digest(self) -> str:
        """The digest of the staged tree: what an approval names."""
        return self.tree.digest

    @property
    def unchanged(self) -> bool:
        """For an update: whether the fetched tree is the one installed."""
        return self.previous is not None and self.previous.tree_hash == self.digest


class PluginInstaller:
    """Installs, updates and removes plugins and marketplaces of one ATROX home."""

    def __init__(self, store: PluginStore, fetcher: GitFetcher, *, cwd: Path) -> None:
        """Bind the installer to the store, a git fetcher and the current directory."""
        self._store: Final[PluginStore] = store
        self._fetcher: Final[GitFetcher] = fetcher
        self._cwd: Final[Path] = cwd

    @property
    def store(self) -> PluginStore:
        """The record of installed plugins."""
        return self._store

    # --- plugins ----------------------------------------------------------------------

    async def prepare(self, source: str) -> InstallPlan:
        """Fetch the plugin ``source`` names, for the user to approve.

        Raises:
            PluginError: It cannot be fetched, is not a valid plugin or is
                installed already.
        """
        request = parse_source(source, cwd=self._cwd)
        plan = await self._fetch(request)
        if self._store.get(plan.name) is not None:
            self.discard(plan)
            raise PluginError(
                f"{plan.name} is installed already; `atrox plugin update {plan.name}` fetches "
                "it again"
            )
        return plan

    async def prepare_update(self, name: str) -> InstallPlan:
        """Fetch the installed plugin ``name`` again from where it came from.

        Raises:
            PluginError: It is not installed or cannot be fetched.
        """
        previous = self._store.get(name)
        if previous is None:
            raise PluginError(f"{name} is not installed")
        request = _request_of(previous.origin)
        plan = await self._fetch(request, origin_name=name)
        if plan.name != name:
            self.discard(plan)
            raise PluginError(f"the source now holds a plugin named {plan.name}, not {name}")
        before = _scan_or_empty(self._store.plugin_dir(previous))
        added, removed = summary_diff(previous.summary, plan.summary.lines)
        return replace(
            plan,
            previous=previous,
            file_changes=tree_changes(before, plan.tree),
            added=added,
            removed=removed,
        )

    def complete(
        self,
        plan: InstallPlan,
        *,
        approved_digest: str,
        user_config: Mapping[str, str] | None = None,
    ) -> InstalledPlugin:
        """Install ``plan`` if its staged tree is still the one with ``approved_digest``.

        Args:
            plan: The plan the user was shown.
            approved_digest: The digest that was shown (``plan.digest``).
            user_config: Values for the plugin's options; an update keeps the
                recorded values of the options the new version still has, unless
                given again.

        Raises:
            PluginError: The staged tree changed, or the options are not valid.
            OSError: The files cannot be moved or the record written.
        """
        try:
            current = scan_tree(plan.staging)
            if current.digest != approved_digest or plan.digest != approved_digest:
                raise PluginError(
                    f"{plan.name} changed after it was shown and was NOT installed; review it again"
                )
            options = plan.plugin.manifest.user_config
            known = {option.key for option in options}
            kept = (
                {**plan.previous.user_config, **self._store.secrets(plan.name)}
                if plan.previous is not None
                else {}
            )
            values = {key: value for key, value in kept.items() if key in known}
            values.update(user_config or {})
            chosen = check_user_config(options, values)
            relative = self._store.cache_dir(plan.name, approved_digest)
            target = self._store.root.joinpath(*relative.split("/"))
            if target.exists() and not remove_tree(target):
                raise OSError(f"cannot remove the old copy {target}")
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(plan.staging, target)
        except BaseException:
            self.discard(plan)
            raise
        self._store.data_dir(plan.name).mkdir(parents=True, exist_ok=True)
        sensitive = {option.key for option in options if option.sensitive}
        # Sensitive values first: if they cannot be stored privately, nothing is recorded.
        self._store.save_secrets(
            plan.name, {key: value for key, value in chosen.items() if key in sensitive}
        )
        record = InstalledPlugin(
            name=plan.name,
            source=plan.source,
            origin=dict(plan.origin),
            tree_hash=approved_digest,
            directory=relative,
            enabled=True,
            commit=plan.commit,
            version=plan.plugin.manifest.version,
            layout=plan.plugin.manifest.layout.value,
            user_config={key: value for key, value in chosen.items() if key not in sensitive},
            summary=plan.summary.lines,
        )
        self._store.save(record)
        if plan.previous is not None and plan.previous.directory != relative:
            remove_tree(self._store.plugin_dir(plan.previous))
        return record

    def discard(self, plan: InstallPlan) -> None:
        """Remove the staging directory of a plan that was not approved."""
        remove_tree(plan.staging)

    def remove(self, name: str, *, keep_data: bool = False) -> InstalledPlugin | None:
        """Uninstall ``name``: its record, its files and (unless kept) its data.

        Raises:
            OSError: The record cannot be written.
        """
        record = self._store.forget(name)
        if record is None:
            return None
        remove_tree(self._store.plugin_dir(record))
        self._store.save_secrets(name, {})
        if not keep_data:
            remove_tree(self._store.data_dir(name))
        return record

    # --- marketplaces -----------------------------------------------------------------

    async def add_marketplace(self, source: str) -> tuple[MarketplaceRecord, Marketplace]:
        """Add (or refresh) the marketplace at ``source``: a directory or a git URL.

        Raises:
            PluginError: It cannot be fetched or has no usable catalogue.
            OSError: The record cannot be written.
        """
        request = parse_source(source, cwd=self._cwd)
        if isinstance(request, PathRequest):
            marketplace = read_marketplace(request.path)
            record = MarketplaceRecord(
                marketplace.name, source, "path", str(request.path.resolve())
            )
            self._store.save_marketplace(record)
            return record, marketplace
        if not isinstance(request, GitRequest):
            raise PluginError("a marketplace is a directory or a git URL")
        staging = self._store.staging_dir()
        staging.parent.mkdir(parents=True, exist_ok=True)
        try:
            commit = await self._fetcher.fetch(request.source, staging)
            marketplace = read_marketplace(staging)
            relative = f"marketplaces/{marketplace.name}"
            target = self._store.root / "marketplaces" / marketplace.name
            if target.exists() and not remove_tree(target):
                raise OSError(f"cannot remove the old copy {target}")
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staging, target)
        finally:
            remove_tree(staging)
        record = MarketplaceRecord(marketplace.name, source, "git", relative, commit)
        self._store.save_marketplace(record)
        return record, read_marketplace(target)

    def remove_marketplace(self, name: str) -> MarketplaceRecord | None:
        """Forget the marketplace ``name`` (and its clone). Installed plugins stay."""
        record = self._store.forget_marketplace(name)
        if record is not None and record.kind == "git":
            remove_tree(self._store.marketplace_dir(record))
        return record

    def marketplaces(self) -> tuple[tuple[MarketplaceRecord, Marketplace | None, str], ...]:
        """Return each added marketplace with its catalogue (or why it cannot be read)."""
        found: list[tuple[MarketplaceRecord, Marketplace | None, str]] = []
        for record in self._store.marketplaces():
            try:
                found.append((record, read_marketplace(self._store.marketplace_dir(record)), ""))
            except PluginError as exc:
                found.append((record, None, str(exc)))
        return tuple(found)

    # --- internals --------------------------------------------------------------------

    async def _fetch(
        self, request: SourceRequest, *, origin_name: str | None = None
    ) -> InstallPlan:
        if isinstance(request, MarketplaceRequest):
            return await self._from_marketplace(request)
        staging = self._store.staging_dir()
        staging.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(request, PathRequest):
            origin = {"kind": "path", "path": str(request.path.resolve())}
            return self._stage(
                request.path,
                staging=staging,
                source=f"local directory {request.path}",
                origin=origin,
                commit=None,
                name=origin_name or request.path.resolve().name.lower(),
            )
        return await self._stage_git(
            request.source, staging, origin_name, _git_origin(request.source)
        )

    async def _stage_git(
        self,
        source: GitSource,
        staging: Path,
        name: str | None,
        origin: Mapping[str, Any],
        *,
        label: str | None = None,
    ) -> InstallPlan:
        clone = staging.with_name(staging.name + "-clone")
        try:
            commit = await self._fetcher.fetch(source, clone)
            root = clone.joinpath(*source.subdir.split("/")) if source.subdir else clone
            if not root.is_dir():
                raise PluginError(f"the repository has no directory {source.subdir}")
            hint = name or _name_hint(source)
            return self._stage(
                root,
                staging=staging,
                source=label or source.describe(),
                origin=origin,
                commit=commit,
                name=hint,
            )
        finally:
            remove_tree(clone)

    async def _from_marketplace(self, request: MarketplaceRequest) -> InstallPlan:
        offers = [
            (record, marketplace)
            for record, marketplace, _ in self.marketplaces()
            if marketplace is not None
            and (request.marketplace is None or record.name == request.marketplace)
            and marketplace.entry(request.plugin) is not None
        ]
        if not offers:
            where = (
                f"marketplace {request.marketplace}"
                if request.marketplace
                else "any added marketplace"
            )
            raise PluginError(f"{request.plugin} is not offered by {where}")
        if len(offers) > 1:
            names = ", ".join(record.name for record, _ in offers)
            raise PluginError(
                f"{request.plugin} is offered by {names}; name one: {request.plugin}@<marketplace>"
            )
        record, marketplace = offers[0]
        entry = marketplace.entry(request.plugin)
        if entry is None:  # filtered above; keeps the type checker informed
            raise PluginError(f"{request.plugin} is not offered by {record.name}")
        origin = {"kind": "marketplace", "marketplace": record.name, "plugin": entry.name}
        label = f"{entry.name}@{record.name} ({entry.source.describe()})"
        staging = self._store.staging_dir()
        staging.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(entry.source, LocalSource):
            root = marketplace.root.joinpath(*entry.source.path.split("/"))
            plan = self._stage(
                root,
                staging=staging,
                source=label,
                origin=origin,
                commit=record.commit,
                name=entry.name,
            )
        else:
            plan = await self._stage_git(entry.source, staging, entry.name, origin, label=label)
        if plan.name != entry.name:
            self.discard(plan)
            raise PluginError(
                f"the marketplace lists {entry.name}, but the plugin's manifest names it "
                f"{plan.name}"
            )
        return plan

    def _stage(  # noqa: PLR0913 - the parts of one plan
        self,
        root: Path,
        *,
        staging: Path,
        source: str,
        origin: Mapping[str, Any],
        commit: str | None,
        name: str | None,
    ) -> InstallPlan:
        try:
            tree = copy_tree(scan_tree(root), staging)
            plugin = load_plugin(staging, name=name)
        except BaseException:
            remove_tree(staging)
            raise
        return InstallPlan(
            name=plugin.name,
            staging=staging,
            tree=tree,
            plugin=plugin,
            summary=summarize_plugin(plugin),
            source=source,
            origin=origin,
            commit=commit,
        )


def _git_source(url: str, ref: str, *, typed: bool = False) -> GitSource:
    url = url.strip()
    local = check_git_url(url, allow_local=typed) == "file"
    ref = ref.strip()
    if not ref:
        return GitSource(url, local=local)
    if ref.startswith("-") or any(char.isspace() for char in ref):
        raise PluginError(f"`{ref}` is not a branch, tag or commit")
    if _SHA.fullmatch(ref):
        return GitSource(url, sha=ref, local=local)
    return GitSource(url, ref=ref, local=local)


def _git_origin(source: GitSource) -> dict[str, Any]:
    return {
        "kind": "git",
        "url": source.url,
        "ref": source.ref,
        "sha": source.sha,
        "subdir": source.subdir,
        "local": source.local,
    }


def _request_of(origin: Mapping[str, Any]) -> SourceRequest:
    kind = origin.get("kind")
    if kind == "path" and isinstance(origin.get("path"), str):
        return PathRequest(Path(origin["path"]))
    if kind == "git" and isinstance(origin.get("url"), str):
        ref, sha, subdir = origin.get("ref"), origin.get("sha"), origin.get("subdir", "")
        return GitRequest(
            GitSource(
                origin["url"],
                ref if isinstance(ref, str) else None,
                sha if isinstance(sha, str) else None,
                subdir if isinstance(subdir, str) else "",
                local=origin.get("local") is True,
            )
        )
    if kind == "marketplace" and isinstance(origin.get("plugin"), str):
        market = origin.get("marketplace")
        return MarketplaceRequest(origin["plugin"], market if isinstance(market, str) else None)
    raise PluginError("the record does not say where the plugin came from")


def _name_hint(source: GitSource) -> str:
    last = (source.subdir or source.url).rstrip("/").rsplit("/", 1)[-1].rsplit(":", 1)[-1]
    return last.removesuffix(".git").lower()


def _scan_or_empty(directory: Path) -> PluginTree:
    try:
        return scan_tree(directory)
    except PluginError:
        return PluginTree(root=directory, entries=(), digest="")
