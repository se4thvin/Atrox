"""The ``skill`` tool: load a skill's instructions on demand (tiers 2 and 3).

:class:`SkillTool` has the shape of the ``Tool`` protocol the engine, the registry
and the safety layer consume (``atrox.tools.base.Tool``). ``extensions`` and
``tools`` are L3 peers and may not import each other, so, like the MCP adapter, it
satisfies the protocol structurally; a test checks that it keeps doing so.

A call with a skill's name returns the body of its ``SKILL.md`` (frontmatter
removed), the directory the skill can be reached at *inside the sandbox*, and the
list of its bundled files. The files themselves are not loaded: the model opens
the ones it needs with ``read`` and runs scripts with ``bash``, exactly as the
instructions of a skill expect. A call without a name lists every skill. The
schema does not enumerate the skill names (the tool definition is part of the
frozen prefix and stays the same for every session); a wrong name is answered
with the closest names instead.

Where a skill lives decides how that works:

* **In the workspace** (project skills): the directory is already mounted at
  ``/workspace/...``. The body is read *through the sandbox backend*, not from the
  host, because the agent can change workspace files: a ``SKILL.md`` swapped for a
  link to a file elsewhere on the host must not be followed by the harness.
* **Outside the workspace** (user and plugin skills): the sandbox cannot see the
  user's home directory. On activation the skill's files are copied through the
  backend into ``.agent/skills-cache/<name>/`` in the workspace, and that is the
  directory reported to the model. Copying, rather than serving file contents
  from this tool, is what lets bundled *scripts run* in the sandbox and keeps
  ``read``, ``grep`` and ``bash`` working on bundled files with no special case.
  It is done per activation, so unused skills cost nothing, and the body itself
  is always taken from the original. Each activation *replaces* the skill's cache
  directory: the files are written to a staging directory beside it, then the old
  directory is moved away and the staged one renamed into place (two renames in
  one sandbox command), so no file of an earlier version or an edit by the agent
  is left over and a reader never sees a half-written copy. Before anything is
  written, a sandbox command checks that the cache directory, its parents, the
  skill's directory and the staging directory are real directories (or absent):
  a repository can commit a link at ``.agent/skills-cache`` to send the copy
  elsewhere in the workspace, and such a link is refused. The staging directory
  is removed if the copy fails or is cancelled. An invalid ``SKILL.md`` is
  refused before anything is copied. A ``.gitignore`` in the cache keeps the
  copies out of the project's history.
  Copies are bounded: ``MAX_BUNDLED_FILES`` files, ``MAX_COPY_FILE_BYTES`` each,
  ``MAX_COPY_TOTAL_BYTES`` per skill; what is left out is named in the result.

Because of the copy the tool is not ``read_only``; ``touches_paths`` names the
directory a call reads or writes.

An activation result carries ``pinned: True`` in its metadata (the key the context
layer documents as ``PINNED_METADATA_KEY``; the layers may not import each other,
so the name is repeated here and a test keeps the two equal): instructions are
lasting guidance, so they get the larger output cap and are not masked. Lists and
errors are not pinned.

``allowed-tools`` is passed on as a hint and enforced nowhere in this package: it
is in ``Skill.allowed_tools``, in ``spec.annotations["allowedTools"]`` (per skill)
and in the ``allowed_tools`` metadata of each activation result, for the policy
layer to use or ignore.
"""

import asyncio
import contextlib
import difflib
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Final, Protocol

from atrox.core.errors import SandboxError
from atrox.core.messages import ToolResult, ToolSpec
from atrox.extensions.skills.frontmatter import (
    MAX_SKILL_FILE_BYTES,
    SkillFileError,
    decode_skill_file,
    parse_skill_file,
)
from atrox.extensions.skills.listing import one_line
from atrox.extensions.skills.model import SKILL_FILE_NAME, Skill, SkillCatalog
from atrox.providers.schema import validate_arguments
from atrox.sandbox.backend import WORKSPACE_ROOT, ExecBackend, SandboxFileNotFound

__all__ = [
    "DEFAULT_CACHE_DIR",
    "ERROR_INVALID_ARGUMENTS",
    "ERROR_IO",
    "ERROR_NOT_FOUND",
    "ERROR_SANDBOX",
    "MAX_BUNDLED_FILES",
    "MAX_COPY_FILE_BYTES",
    "MAX_COPY_TOTAL_BYTES",
    "PINNED_METADATA_KEY",
    "SKILL_TOOL_NAME",
    "SkillTool",
    "SkillToolContext",
]

SKILL_TOOL_NAME: Final[str] = "skill"
"""The tool's name; the skills list in the prefix refers to it."""

DEFAULT_CACHE_DIR: Final[str] = ".agent/skills-cache"
"""Workspace directory that receives the copies of skills from outside the workspace."""

MAX_BUNDLED_FILES: Final[int] = 64
"""Most bundled files listed (and copied) per skill."""
MAX_COPY_FILE_BYTES: Final[int] = 1024 * 1024
"""Largest bundled file copied into the workspace."""
MAX_COPY_TOTAL_BYTES: Final[int] = 4 * 1024 * 1024
"""Most bytes copied into the workspace for one skill."""

ERROR_INVALID_ARGUMENTS: Final[str] = "invalid_arguments"
"""The arguments do not fit the schema (same value as the built-in tools use)."""
ERROR_NOT_FOUND: Final[str] = "not_found"
"""No skill of that name, or its ``SKILL.md`` is gone."""
ERROR_IO: Final[str] = "io_error"
"""The skill's files could not be read or are no longer a valid skill."""
ERROR_SANDBOX: Final[str] = "sandbox"
"""The sandbox backend failed while reading or copying the skill."""

PINNED_METADATA_KEY: Final[str] = "pinned"
"""Result metadata key that marks an activation as lasting guidance for the context
layer (same value as ``atrox.context.PINNED_METADATA_KEY``)."""

_COPY_TIMEOUT_S: Final[float] = 60.0
# Arguments: every path that must be a real directory, or not exist yet.
_CHECK_SCRIPT: Final[str] = (
    'for p in "$@"; do if [ -L "$p" ] || { [ -e "$p" ] && [ ! -d "$p" ]; }; then '
    'echo "$p is not a real directory" >&2; exit 3; fi; done'
)
# $1 the staged copy, $2 the skill's cache directory, $3 where the old one waits.
_SWAP_SCRIPT: Final[str] = (
    'set -e; rm -rf -- "$3"; if [ -e "$2" ]; then mv -- "$2" "$3"; fi; '
    'mv -- "$1" "$2"; rm -rf -- "$3"'
)
_CONTENT_TAG: Final[re.Pattern[str]] = re.compile(
    r"<\s*(/?)\s*(skill_content|skill_resources)\b[^>\n]*>?", re.IGNORECASE
)
_MAX_LIST_DEPTH: Final[int] = 4
_SKIPPED_NAMES: Final[frozenset[str]] = frozenset({"node_modules", "__pycache__"})
_LISTED_DESCRIPTION_CHARS: Final[int] = 300
_MAX_SUGGESTED_NAMES: Final[int] = 40

_SPEC_DESCRIPTION: Final[str] = (
    "Load a skill: ready-made instructions for one kind of task. Give the `name` of a "
    "skill from the skills list; the result is its instructions, the directory of its "
    "bundled files and their names. Read bundled files with `read` and run bundled "
    "scripts with `bash` only when the instructions call for them. Without `name`, "
    "lists every skill."
)


class SkillToolContext(Protocol):
    """The part of the engine's tool context this tool uses (``ToolContext`` fits)."""

    @property
    def backend(self) -> ExecBackend:
        """The session's sandbox."""
        ...


@dataclass(frozen=True, slots=True)
class _Placement:
    """Where a skill is reached in the sandbox, relative to the workspace root."""

    directory: PurePosixPath
    in_workspace: bool


@dataclass(frozen=True, slots=True)
class _HostCopy:
    """What was read from a skill outside the workspace."""

    skill_file: bytes
    files: tuple[tuple[str, bytes], ...]
    left_out: tuple[str, ...]
    more: bool


class SkillTool:
    """Loads skills of one session's catalogue; see the module docstring.

    Register it only when the catalogue has skills (``SkillCatalog.skills``): a
    ``skill`` tool with nothing to load would only confuse the model.

    Attributes:
        spec: The definition advertised to the model. ``annotations`` holds
            ``allowedTools``: ``{skill name: [entries]}`` for skills that declare
            ``allowed-tools``.
        read_only: ``False``: activating a skill from outside the workspace
            copies its files into the workspace.
        is_outward_facing: ``False``: nothing leaves the machine.
        catalog: The catalogue the tool serves.
    """

    def __init__(self, catalog: SkillCatalog, *, cache_dir: str = DEFAULT_CACHE_DIR) -> None:
        """Create the tool.

        Args:
            catalog: The session's skills (from ``discover_skills``).
            cache_dir: Workspace-relative directory for the copies of skills that
                live outside the workspace.
        """
        self.catalog: Final[SkillCatalog] = catalog
        self.read_only: Final[bool] = False
        self.is_outward_facing: Final[bool] = False
        self._cache: Final[PurePosixPath] = PurePosixPath(cache_dir)
        self._placements: Final[dict[str, _Placement]] = {
            skill.name: _placement(skill, catalog.project_dir, self._cache)
            for skill in catalog.skills
        }
        self.spec: Final[ToolSpec] = ToolSpec(
            name=SKILL_TOOL_NAME,
            description=_SPEC_DESCRIPTION,
            parameters={
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "Name of the skill, exactly as in the skills list.",
                    }
                },
                "additionalProperties": False,
            },
            annotations={
                "allowedTools": {
                    skill.name: list(skill.allowed_tools)
                    for skill in catalog.skills
                    if skill.allowed_tools
                }
            },
        )

    def touches_paths(
        self, args: Mapping[str, Any], workspace_root: PurePosixPath = WORKSPACE_ROOT
    ) -> list[str]:
        """Return the workspace directory a call reads (project skill) or writes (copy).

        Relative to the workspace root. For an unknown or missing name it is the
        cache directory, where nothing is written in that case.
        """
        del workspace_root
        placement = self._placements.get(str(args.get("name", "")).strip())
        return [str(placement.directory if placement is not None else self._cache)]

    async def run(  # noqa: PLR0911 - one return per failure the model can see
        self, args: Mapping[str, Any], ctx: SkillToolContext
    ) -> ToolResult:
        """Load a skill, or list the skills. Every expected failure is an error result.

        Args:
            args: ``{"name": <skill name>}``, or ``{}`` to list the skills.
            ctx: The engine's tool context; only its sandbox ``backend`` is used.
        """
        checked = validate_arguments(args, self.spec.parameters)
        if not checked.ok:
            problems = "; ".join(checked.errors)
            return ToolResult.error(
                f"Invalid arguments for {SKILL_TOOL_NAME}: {problems}",
                error_kind=ERROR_INVALID_ARGUMENTS,
            )
        name = str(checked.value.get("name", "")).strip()
        if not name:
            return self._list()
        skill = self.catalog.get(name)
        if skill is None:
            return self._unknown(name)
        if not skill.model_invocable:
            return ToolResult.error(
                f"The skill `{name}` can only be started by the user. Continue without it "
                "or ask the user to start it.",
                error_kind=ERROR_INVALID_ARGUMENTS,
                skill=name,
            )
        placement = self._placements[name]
        directory = ctx.backend.workspace_root / placement.directory
        try:
            if placement.in_workspace:
                raw = await ctx.backend.get_file(str(directory / SKILL_FILE_NAME))
                files, more = await asyncio.to_thread(_bundled_files, skill.directory, False)
                left_out: tuple[str, ...] = ()
            else:
                copy = await asyncio.to_thread(_read_host_skill, skill.directory)
                raw, left_out, more = copy.skill_file, copy.left_out, copy.more
                files = tuple(path for path, _ in copy.files)
            body = parse_skill_file(decode_skill_file(raw)).body
            if not placement.in_workspace:  # only a valid skill is copied
                await self._copy(ctx.backend, placement.directory, copy)
        except SandboxFileNotFound:
            return self._failure(skill, "its SKILL.md no longer exists", ERROR_NOT_FOUND)
        except SandboxError as exc:
            return self._failure(skill, f"sandbox error: {exc}", ERROR_SANDBOX)
        except SkillFileError as exc:
            return self._failure(skill, str(exc), ERROR_IO)
        except OSError as exc:
            reason = f"its files cannot be read: {exc.strerror or type(exc).__name__}"
            return self._failure(skill, reason, ERROR_IO)
        return ToolResult.ok(
            _activation_text(skill, body, directory, files, left_out, more),
            skill=skill.name,
            skill_scope=skill.scope.value,
            skill_source=skill.source,
            skill_directory=str(directory),
            allowed_tools=list(skill.allowed_tools),
            bundled_files=len(files),
            **{PINNED_METADATA_KEY: True},
        )

    async def _copy(self, backend: ExecBackend, target: PurePosixPath, copy: _HostCopy) -> None:
        """Replace a skill's cache directory by the files read from the host.

        Raises:
            SandboxError: The backend failed, or a sandbox command did.
        """
        staging = self._cache / f".staging-{target.name}"
        old = self._cache / f".old-{target.name}"
        parents = [str(parent) for parent in reversed(self._cache.parents) if parent.name]
        guarded = [*parents, str(self._cache), str(target), str(staging), str(old)]
        await _checked(backend, ["sh", "-c", _CHECK_SCRIPT, "skill-cache-check", *guarded])
        try:
            await _checked(backend, ["rm", "-rf", "--", str(staging)])
            await backend.put_file(str(self._cache / ".gitignore"), b"*\n")
            await backend.put_file(str(staging / SKILL_FILE_NAME), copy.skill_file)
            for path, data in copy.files:
                await backend.put_file(str(staging / path), data)
            swap = [str(staging), str(target), str(old)]
            await _checked(backend, ["sh", "-c", _SWAP_SCRIPT, "skill-cache-swap", *swap])
        except BaseException:
            # Failed or cancelled half-way: do not leave the staged files behind.
            with contextlib.suppress(Exception):
                await asyncio.shield(
                    backend.run(["rm", "-rf", "--", str(staging)], timeout_s=_COPY_TIMEOUT_S)
                )
            raise

    def _list(self) -> ToolResult:
        shown = [skill for skill in self.catalog.skills if skill.model_invocable]
        if not shown:
            return ToolResult.ok("No skills are available in this session.", skills=0)
        lines = [f"{len(shown)} skills. Call `skill` with a name to load one."]
        lines.extend(
            f"- {skill.name}: {one_line(skill.description, _LISTED_DESCRIPTION_CHARS)}"
            for skill in shown
        )
        return ToolResult.ok("\n".join(lines), skills=len(shown))

    def _unknown(self, name: str) -> ToolResult:
        names = [skill.name for skill in self.catalog.skills if skill.model_invocable]
        close = difflib.get_close_matches(name, names, n=3, cutoff=0.6)
        hint = f" Did you mean: {', '.join(close)}?" if close else ""
        listed = ", ".join(names[:_MAX_SUGGESTED_NAMES]) or "none"
        if len(names) > _MAX_SUGGESTED_NAMES:
            listed += f" and {len(names) - _MAX_SUGGESTED_NAMES} more"
        return ToolResult.error(
            f"There is no skill named `{name}`.{hint} Available skills: {listed}.",
            error_kind=ERROR_NOT_FOUND,
        )

    def _failure(self, skill: Skill, reason: str, kind: str) -> ToolResult:
        return ToolResult.error(
            f"The skill `{skill.name}` could not be loaded: {reason}. Continue without it.",
            error_kind=kind,
            skill=skill.name,
        )

    def __repr__(self) -> str:
        """Return ``<SkillTool n skills>``."""
        return f"<SkillTool {len(self.catalog.skills)} skills>"


async def _checked(backend: ExecBackend, command: list[str]) -> None:
    """Run a short sandbox command; a failure of the command is a ``SandboxError``."""
    result = await backend.run(command, timeout_s=_COPY_TIMEOUT_S)
    if not result.ok:
        detail = " ".join(result.stderr_text.split())[:200] or f"exit {result.exit_code}"
        raise SandboxError(f"the skill could not be copied into the workspace: {detail}")


def _placement(skill: Skill, project_dir: Path | None, cache: PurePosixPath) -> _Placement:
    """Decide where ``skill`` is reached in the sandbox."""
    if project_dir is not None:
        try:
            relative = skill.directory.resolve().relative_to(project_dir.resolve())
        except (OSError, RuntimeError, ValueError):
            pass
        else:
            return _Placement(PurePosixPath(relative.as_posix()), in_workspace=True)
    # ``:`` separates a plugin's namespace; ``+`` cannot occur in a skill name, so
    # the directory name stays unique.
    return _Placement(cache / skill.name.replace(":", "+"), in_workspace=False)


def _bundled_files(directory: Path, follow_links: bool) -> tuple[tuple[str, ...], bool]:
    """List a skill's files (relative POSIX paths, sorted), without ``SKILL.md``.

    Hidden entries, ``node_modules`` and ``__pycache__`` are left out. With
    ``follow_links`` false, links are listed by name and never entered or opened.

    Returns:
        The paths (at most ``MAX_BUNDLED_FILES``) and whether there are more.
    """
    found: list[str] = []
    pending: list[tuple[Path, str, int]] = [(directory, "", 0)]
    while pending:
        current, prefix, depth = pending.pop(0)
        try:
            with os.scandir(current) as entries:
                ordered = sorted(entries, key=lambda entry: entry.name)
        except OSError:
            continue
        deeper: list[tuple[Path, str, int]] = []
        for entry in ordered:
            if entry.name.startswith(".") or entry.name in _SKIPPED_NAMES:
                continue
            relative = f"{prefix}{entry.name}"
            try:
                is_directory = entry.is_dir(follow_symlinks=follow_links)
                is_file = not is_directory and (
                    entry.is_file(follow_symlinks=follow_links) or entry.is_symlink()
                )
            except OSError:
                continue
            if is_directory:
                if depth + 1 < _MAX_LIST_DEPTH:
                    deeper.append((Path(entry.path), f"{relative}/", depth + 1))
            elif is_file and relative != SKILL_FILE_NAME:
                if len(found) >= MAX_BUNDLED_FILES:
                    return tuple(sorted(found)), True
                found.append(relative)
        pending.extend(deeper)
    return tuple(sorted(found)), False


def _read_host_skill(directory: Path) -> _HostCopy:
    """Read a skill that lives outside the workspace, within the copy limits.

    Raises:
        OSError: ``SKILL.md`` cannot be read.
    """
    with (directory / SKILL_FILE_NAME).open("rb") as handle:
        skill_file = handle.read(MAX_SKILL_FILE_BYTES + 1)
    listed, more = _bundled_files(directory, True)
    files: list[tuple[str, bytes]] = []
    left_out: list[str] = []
    total = 0
    for relative in listed:
        try:
            with directory.joinpath(*relative.split("/")).open("rb") as handle:
                data = handle.read(MAX_COPY_FILE_BYTES + 1)
        except OSError:
            left_out.append(relative)
            continue
        if len(data) > MAX_COPY_FILE_BYTES or total + len(data) > MAX_COPY_TOTAL_BYTES:
            left_out.append(relative)
            continue
        total += len(data)
        files.append((relative, data))
    return _HostCopy(skill_file, tuple(files), tuple(left_out), more)


def _activation_text(  # noqa: PLR0913, PLR0917 - one value per part of the text
    skill: Skill,
    body: str,
    directory: PurePosixPath,
    files: tuple[str, ...],
    left_out: tuple[str, ...],
    more: bool,
) -> str:
    """Build the result of an activation: instructions first, location and files last.

    The location and the file list come last on purpose: when the output pipeline
    has to cut a long skill, it keeps the head and the tail.
    """
    lines = [
        f'<skill_content name="{skill.name}">',
        _CONTENT_TAG.sub(r"[\1\2]", body)
        or "(This skill has no instructions beyond its description.)",
        "</skill_content>",
        "",
    ]
    if skill.compatibility:
        lines.append(f"Compatibility: {one_line(skill.compatibility, 500)}")
    lines.append(f"Skill directory: {directory}")
    lines.append(
        "Paths in the instructions are relative to that directory. Open bundled files "
        "with `read` and run bundled scripts with `bash`, using the full path."
    )
    if files:
        lines.append("Bundled files:")
        lines.extend(f"- {path}" for path in files)
        if more:
            lines.append(f"(only the first {len(files)} are listed)")
    else:
        lines.append("Bundled files: none")
    if left_out:
        lines.append(
            "Not copied into the workspace (too large or unreadable): " + ", ".join(left_out)
        )
    return "\n".join(lines)
