"""The skills list of the prefix and the ``skill`` tool, over the fake sandbox."""

import shutil
from collections.abc import Mapping
from pathlib import Path, PurePosixPath

import pytest
from skill_fixtures import FIXTURE_SKILLS, write_skill

from atrox.core import FakeClock, SandboxError
from atrox.engine.prompt import SKILLS_SLOT_TITLE, PromptSlot, build_prefix
from atrox.extensions.skills import (
    DEFAULT_LIST_TOKENS,
    Skill,
    SkillCatalog,
    SkillRoot,
    SkillScope,
    SkillsListSlot,
    SkillTool,
    discover_skills,
    render_skills_list,
)
from atrox.extensions.skills.listing import SKILLS_LIST_INTRO
from atrox.extensions.skills.tool import MAX_BUNDLED_FILES, MAX_COPY_FILE_BYTES
from atrox.providers.tokens import estimate_text_tokens
from atrox.sandbox.backend import Command, ExecResult
from atrox.sandbox.fake import FakeBackend
from atrox.tools import Tool, ToolContext, default_registry

LONG: str = "Handles one kind of task in great detail. Use when that task comes up. " * 12


def skill(name: str, description: str = "Does it.", *, invocable: bool = True) -> Skill:
    return Skill(
        name=name,
        description=description,
        directory=Path("skills") / name,
        scope=SkillScope.USER,
        source="~/.claude/skills",
        model_invocable=invocable,
    )


class ShellBackend(FakeBackend):
    """A fake sandbox that carries out the two commands the skill tool runs."""

    def _remove(self, path: str) -> None:
        prefix = f"/workspace/{path}/"
        for key in [key for key in self.files if key.startswith(prefix)]:
            del self.files[key]

    async def run(
        self,
        cmd: Command,
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        timeout_s: float | None = None,
        stdin: bytes | None = None,
    ) -> ExecResult:
        result = await super().run(cmd, cwd=cwd, env=env, timeout_s=timeout_s, stdin=stdin)
        assert not isinstance(cmd, str)
        assert timeout_s is not None
        if cmd[0] == "rm":
            assert list(cmd[:3]) == ["rm", "-rf", "--"]
            self._remove(cmd[3])
        else:
            assert list(cmd[:2]) == ["sh", "-c"]
            staging, target, old = cmd[4:7]
            self._remove(old)
            self._remove(target)
            prefix = f"/workspace/{staging}/"
            for key in [key for key in self.files if key.startswith(prefix)]:
                self.files[f"/workspace/{target}/{key[len(prefix) :]}"] = self.files.pop(key)
        return result


def context(backend: FakeBackend | None = None) -> ToolContext:
    return ToolContext(
        backend=backend if backend is not None else ShellBackend(), clock=FakeClock()
    )


def mount(backend: FakeBackend, project: Path) -> None:
    """Put the project's files into the fake sandbox, as the workspace mount would."""
    for path in sorted(project.rglob("*")):
        if path.is_file():
            relative = path.relative_to(project).as_posix()
            backend.files[f"/workspace/{relative}"] = path.read_bytes()


# --- the list ---------------------------------------------------------------------------


def test_the_list_has_one_line_per_skill_in_name_order() -> None:
    skills = [
        skill("zip-tools", "Packs and unpacks\n  archives.\tUse for .zip files."),
        skill("api-docs", "Writes API reference pages."),
        skill("user-only", "Started by the user.", invocable=False),
    ]

    text = render_skills_list(skills)

    assert text == (
        f"{SKILLS_LIST_INTRO}\n\n"
        "- api-docs: Writes API reference pages.\n"
        "- zip-tools: Packs and unpacks archives. Use for .zip files."
    )
    assert "`skill`" in SKILLS_LIST_INTRO
    assert render_skills_list(list(reversed(skills))) == text
    assert render_skills_list([]) == ""
    assert render_skills_list([skill("user-only", invocable=False)]) == ""


def test_descriptions_shrink_before_skills_are_dropped() -> None:
    skills = [skill(f"skill-{index:02d}", LONG) for index in range(12)]

    text = render_skills_list(skills)

    assert estimate_text_tokens(text) <= DEFAULT_LIST_TOKENS
    assert all(f"- skill-{index:02d}: " in text for index in range(12))
    assert "not shown" not in text
    assert "..." in text
    roomy = render_skills_list(skills[:2])
    assert len(roomy.splitlines()[2]) > len(text.splitlines()[2])  # more room, longer lines


@pytest.mark.parametrize("budget", [DEFAULT_LIST_TOKENS, 300, 120])
def test_the_list_never_exceeds_its_token_budget(budget: int) -> None:
    skills = [skill(f"very-long-skill-name-number-{index:03d}", LONG) for index in range(150)]

    text = render_skills_list(skills, max_tokens=budget)

    assert estimate_text_tokens(text) <= budget
    lines = text.splitlines()
    listed = [line for line in lines if line.startswith("- ")]
    assert listed  # the budget is used, not given up on
    assert listed[0].startswith("- very-long-skill-name-number-000: ")
    assert lines[-1] == (
        f"({150 - len(listed)} more skills are not shown: call `skill` without a name to list "
        "all of them.)"
    )
    assert render_skills_list(skills, max_tokens=budget) == text


def test_the_slot_freezes_into_the_prefix() -> None:
    catalog = SkillCatalog(skills=(skill("api-docs", "Writes API reference pages."),))
    slot: PromptSlot = SkillsListSlot(catalog)  # fits the engine's protocol
    specs = default_registry().extended([SkillTool(catalog)]).specs()

    first = build_prefix(specs, skills=slot)
    second = build_prefix(specs, skills=SkillsListSlot(catalog))

    assert first.fingerprint() == second.fingerprint()
    assert (
        f"{SKILLS_SLOT_TITLE}\n\n{SKILLS_LIST_INTRO}\n\n- api-docs: Writes API" in first.system.text
    )
    assert specs[-1].name == "skill"
    empty = build_prefix(default_registry().specs(), skills=SkillsListSlot(SkillCatalog()))
    assert empty == build_prefix(default_registry().specs())
    assert SkillsListSlot(catalog, max_tokens=5).render().startswith(SKILLS_LIST_INTRO)


# --- the tool ---------------------------------------------------------------------------


@pytest.fixture
def project(tmp_path: Path) -> Path:
    path = tmp_path / "project"
    path.mkdir()
    return path


@pytest.fixture
def home(tmp_path: Path) -> Path:
    path = tmp_path / "home"
    path.mkdir()
    return path


def test_the_tool_fits_the_tool_protocol(project: Path, home: Path) -> None:
    write_skill(home / ".claude" / "skills", "notes", extra="allowed-tools: Read Bash(git:*)")
    write_skill(project / ".agents" / "skills", "deploy")
    catalog = discover_skills(project_dir=project, user_home=home, project_trusted=True)

    tool = SkillTool(catalog)

    assert isinstance(tool, Tool)
    as_protocol: Tool = tool  # checked statically by mypy as well
    registry = default_registry().extended([as_protocol])
    assert registry.get("skill") is tool
    assert tool.spec.parameters["additionalProperties"] is False
    assert "required" not in tool.spec.parameters
    assert tool.spec.annotations == {"allowedTools": {"notes": ["Read", "Bash(git:*)"]}}
    assert not tool.read_only
    assert not tool.is_outward_facing
    assert tool.catalog is catalog
    assert repr(tool) == "<SkillTool 2 skills>"
    assert tool.touches_paths({"name": "deploy"}) == [".agents/skills/deploy"]
    assert tool.touches_paths({"name": "notes"}) == [".agent/skills-cache/notes"]
    assert tool.touches_paths({"name": "nope"}) == [".agent/skills-cache"]
    assert tool.touches_paths({}, PurePosixPath("/workspace")) == [".agent/skills-cache"]


async def test_a_project_skill_is_read_through_the_sandbox(project: Path, home: Path) -> None:
    shutil.copytree(FIXTURE_SKILLS, project / ".agents" / "skills")
    hidden = project / ".agents" / "skills" / "changelog-writer" / ".cache"
    hidden.mkdir()
    (hidden / "state.json").write_text("{}", encoding="utf-8")
    catalog = discover_skills(project_dir=project, user_home=home, project_trusted=True)
    backend = ShellBackend()
    mount(backend, project)
    before = dict(backend.files)

    result = await SkillTool(catalog).run({"name": "changelog-writer"}, context(backend))

    assert not result.is_error
    lines = result.content.splitlines()
    assert lines[0] == '<skill_content name="changelog-writer">'
    assert lines[1] == "# Changelog writer"
    assert "allowed-tools:" not in result.content  # the frontmatter is not repeated
    assert "license: MIT" not in result.content
    tail = result.content[result.content.index("</skill_content>") :]
    assert tail == (
        "</skill_content>\n\n"
        "Compatibility: Requires git and Python 3.10+ in the working environment\n"
        "Skill directory: /workspace/.agents/skills/changelog-writer\n"
        "Paths in the instructions are relative to that directory. Open bundled files with "
        "`read` and run bundled scripts with `bash`, using the full path.\n"
        "Bundled files:\n"
        "- assets/entry-template.md\n"
        "- references/CATEGORIES.md\n"
        "- scripts/collect_commits.py"
    )
    assert result.metadata == {
        "skill": "changelog-writer",
        "skill_scope": "project",
        "skill_source": ".agents/skills",
        "skill_directory": "/workspace/.agents/skills/changelog-writer",
        "allowed_tools": [
            "Bash(git log:*)",
            "Bash(git describe:*)",
            "Bash(python:*)",
            "Read",
            "Edit",
        ],
        "bundled_files": 3,
        "pinned": True,
    }
    assert backend.files == before  # nothing is copied for a skill in the workspace
    assert backend.calls == []
    # The bundled file the model would `read` next is where the result says it is.
    assert "/workspace/.agents/skills/changelog-writer/references/CATEGORIES.md" in backend.files


async def test_the_body_of_a_project_skill_comes_from_the_sandbox_not_the_host(
    project: Path, home: Path
) -> None:
    write_skill(project / ".claude" / "skills", "deploy", body="Host text.")
    catalog = discover_skills(project_dir=project, user_home=home, project_trusted=True)
    backend = ShellBackend()
    backend.files["/workspace/.claude/skills/deploy/SKILL.md"] = (
        b"---\nname: deploy\ndescription: d\n---\nSandbox text."
    )
    tool = SkillTool(catalog)

    result = await tool.run({"name": "deploy"}, context(backend))

    assert "Sandbox text." in result.content
    assert "Host text." not in result.content
    assert "Bundled files: none" in result.content

    del backend.files["/workspace/.claude/skills/deploy/SKILL.md"]
    gone = await tool.run({"name": "deploy"}, context(backend))
    assert gone.is_error
    assert gone.metadata == {"error_kind": "not_found", "skill": "deploy"}
    assert "SKILL.md no longer exists" in gone.content

    backend.files["/workspace/.claude/skills/deploy/SKILL.md"] = b"no frontmatter any more"
    broken = await tool.run({"name": "deploy"}, context(backend))
    assert broken.metadata["error_kind"] == "io_error"
    assert "Continue without it." in broken.content


async def test_a_user_skill_is_copied_into_the_workspace_cache(project: Path, home: Path) -> None:
    shutil.copytree(FIXTURE_SKILLS, home / ".claude" / "skills")
    skill_dir = home / ".claude" / "skills" / "changelog-writer"
    (skill_dir / "assets" / "big.bin").write_bytes(b"\0" * (MAX_COPY_FILE_BYTES + 1))
    (skill_dir / "__pycache__").mkdir()
    (skill_dir / "__pycache__" / "x.pyc").write_bytes(b"x")
    catalog = discover_skills(project_dir=project, user_home=home)
    backend = ShellBackend()

    result = await SkillTool(catalog).run({"name": "changelog-writer"}, context(backend))

    assert not result.is_error
    cache = "/workspace/.agent/skills-cache"
    assert sorted(backend.files) == [
        f"{cache}/.gitignore",
        f"{cache}/changelog-writer/SKILL.md",
        f"{cache}/changelog-writer/assets/entry-template.md",
        f"{cache}/changelog-writer/references/CATEGORIES.md",
        f"{cache}/changelog-writer/scripts/collect_commits.py",
    ]
    assert backend.files[f"{cache}/.gitignore"] == b"*\n"
    script = skill_dir / "scripts" / "collect_commits.py"
    assert backend.files[f"{cache}/changelog-writer/scripts/collect_commits.py"] == (
        script.read_bytes()
    )
    assert f"Skill directory: {cache}/changelog-writer\n" in result.content
    assert "- scripts/collect_commits.py" in result.content
    assert "- assets/big.bin" not in result.content
    assert result.content.endswith(
        "Not copied into the workspace (too large or unreadable): assets/big.bin"
    )
    assert str(home) not in result.content  # no host path reaches the model
    assert result.metadata["skill_scope"] == "user"
    assert result.metadata["skill_directory"] == f"{cache}/changelog-writer"
    assert result.metadata["bundled_files"] == 3

    assert result.metadata["pinned"] is True
    assert [call.cmd[0] for call in backend.calls] == ["rm", "sh"]
    swap = backend.calls[1].cmd
    assert list(swap[3:]) == [
        "sh",
        ".agent/skills-cache/.staging-changelog-writer",
        ".agent/skills-cache/changelog-writer",
        ".agent/skills-cache/.old-changelog-writer",
    ]
    assert 'mv -- "$1" "$2"' in swap[2]

    # A second activation replaces the directory: an edit by the agent, a file the
    # agent added and a file the user has since removed from the skill are all gone.
    backend.files[f"{cache}/changelog-writer/scripts/collect_commits.py"] = b"tampered"
    backend.files[f"{cache}/changelog-writer/scripts/added.sh"] = b"echo hi"
    (skill_dir / "assets" / "entry-template.md").unlink()
    again = await SkillTool(catalog).run({"name": "changelog-writer"}, context(backend))
    assert "- assets/entry-template.md" not in again.content
    assert sorted(backend.files) == [
        f"{cache}/.gitignore",
        f"{cache}/changelog-writer/SKILL.md",
        f"{cache}/changelog-writer/references/CATEGORIES.md",
        f"{cache}/changelog-writer/scripts/collect_commits.py",
    ]
    assert backend.files[f"{cache}/changelog-writer/scripts/collect_commits.py"] == (
        script.read_bytes()
    )


async def test_plugin_skills_and_large_skills(project: Path, home: Path) -> None:
    plugin_dir = home / "plugins" / "kit" / "skills"
    skill_dir = write_skill(plugin_dir, "bulk", body="")
    for index in range(MAX_BUNDLED_FILES + 3):
        (skill_dir / f"f{index:03d}.txt").write_text("x", encoding="utf-8")
    plugin = SkillRoot(plugin_dir, SkillScope.PLUGIN, "plugin kit", "kit")
    catalog = discover_skills(project_dir=project, user_home=home, plugin_roots=[plugin])
    backend = ShellBackend()
    tool = SkillTool(catalog, cache_dir=".agent/cache")

    result = await tool.run({"name": "kit:bulk"}, context(backend))

    assert not result.is_error
    assert tool.touches_paths({"name": "kit:bulk"}) == [".agent/cache/kit+bulk"]
    assert "Skill directory: /workspace/.agent/cache/kit+bulk" in result.content
    assert "(This skill has no instructions beyond its description.)" in result.content
    assert f"(only the first {MAX_BUNDLED_FILES} are listed)" in result.content
    assert result.metadata["bundled_files"] == MAX_BUNDLED_FILES
    assert len(backend.files) == MAX_BUNDLED_FILES + 2  # + SKILL.md and .gitignore
    assert "/workspace/.agent/cache/kit+bulk/f000.txt" in backend.files


async def test_listing_unknown_names_and_bad_arguments(home: Path) -> None:
    root = home / ".agents" / "skills"
    write_skill(root, "release-notes", description="Writes release notes.")
    write_skill(root, "pdf-forms", description="Fills PDF forms.")
    write_skill(root, "private", extra="disable-model-invocation: true")
    tool = SkillTool(discover_skills(project_dir=None, user_home=home))
    backend = ShellBackend()

    for arguments in ({}, {"name": ""}, {"name": "  "}):
        listed = await tool.run(arguments, context(backend))
        assert listed.content == (
            "2 skills. Call `skill` with a name to load one.\n"
            "- pdf-forms: Fills PDF forms.\n"
            "- release-notes: Writes release notes."
        )
        assert listed.metadata == {"skills": 2}

    unknown = await tool.run({"name": "release-note"}, context(backend))
    assert unknown.is_error
    assert unknown.metadata == {"error_kind": "not_found"}
    assert unknown.content == (
        "There is no skill named `release-note`. Did you mean: release-notes? "
        "Available skills: pdf-forms, release-notes."
    )
    far = await tool.run({"name": "zzz"}, context(backend))
    assert "Did you mean" not in far.content

    private = await tool.run({"name": "private"}, context(backend))
    assert private.is_error
    assert "can only be started by the user" in private.content

    for bad in ({"nme": "pdf-forms"}, {"name": ["pdf-forms"]}):
        invalid = await tool.run(bad, context(backend))
        assert invalid.is_error
        assert invalid.metadata == {"error_kind": "invalid_arguments"}
        assert invalid.content.startswith("Invalid arguments for skill: ")

    assert backend.files == {}  # none of these calls wrote anything
    assert backend.calls == []
    assert "pinned" not in listed.metadata  # only instructions are pinned
    assert "pinned" not in unknown.metadata
    empty = await SkillTool(SkillCatalog()).run({}, context())
    assert empty.content == "No skills are available in this session."


async def test_sandbox_and_host_failures_are_results(project: Path, home: Path) -> None:
    class BrokenBackend(FakeBackend):
        async def put_file(self, path: str, data: bytes) -> None:
            raise SandboxError("container is gone")

        async def get_file(self, path: str) -> bytes:
            raise SandboxError("container is gone")

    user_dir = write_skill(home / ".claude" / "skills", "notes")
    write_skill(project / ".agents" / "skills", "deploy")
    catalog = discover_skills(project_dir=project, user_home=home, project_trusted=True)
    tool = SkillTool(catalog)

    for name in ("notes", "deploy"):
        failed = await tool.run({"name": name}, context(BrokenBackend()))
        assert failed.is_error
        assert failed.metadata == {"error_kind": "sandbox", "skill": name}
        assert "sandbox error: container is gone" in failed.content

    refusing = ShellBackend()
    refusing.queue(ExecResult(exit_code=1, stderr=b"rm: cannot remove: Read-only file system\n"))
    refused = await tool.run({"name": "notes"}, context(refusing))
    assert refused.metadata == {"error_kind": "sandbox", "skill": "notes"}
    assert "`rm` failed while copying the skill: rm: cannot remove: Read-only" in refused.content

    shutil.rmtree(user_dir)  # removed after the session started
    missing = await tool.run({"name": "notes"}, context())
    assert missing.is_error
    assert missing.metadata == {"error_kind": "io_error", "skill": "notes"}
    assert str(home) not in missing.content
