"""Skill discovery: roots, precedence, deduplication, trust, bad input, determinism."""

import shutil
from pathlib import Path

import pytest
from skill_fixtures import FIXTURE_SKILLS, symlink_or_skip, write_raw_skill, write_skill

from atrox.extensions.skills import (
    PendingSkill,
    Skill,
    SkillCatalog,
    SkillRoot,
    SkillScope,
    default_skill_roots,
    discover_skills,
)
from atrox.extensions.skills.discovery import MAX_DIRECTORIES_PER_ROOT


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


def discover(project: Path | None, home: Path, *, trusted: bool = True) -> SkillCatalog:
    return discover_skills(project_dir=project, user_home=home, project_trusted=trusted)


def sources(catalog: SkillCatalog) -> dict[str, str]:
    return {skill.name: skill.source for skill in catalog.skills}


def test_roots_are_searched_in_the_documented_order(project: Path, home: Path) -> None:
    plugin = SkillRoot(home / "plugins" / "p" / "skills", SkillScope.PLUGIN, "plugin p", "p")

    roots = default_skill_roots(project_dir=project, user_home=home, plugin_roots=[plugin])

    assert [(root.label, root.scope) for root in roots] == [
        (".agents/skills", SkillScope.PROJECT),
        (".claude/skills", SkillScope.PROJECT),
        (".atrox/skills", SkillScope.PROJECT),
        ("~/.atrox/skills", SkillScope.USER),
        ("~/.agents/skills", SkillScope.USER),
        ("~/.claude/skills", SkillScope.USER),
        ("plugin p", SkillScope.PLUGIN),
    ]
    assert roots[0].path == project / ".agents" / "skills"
    assert roots[3].path == home / ".atrox" / "skills"
    custom = default_skill_roots(project_dir=None, user_home=home, atrox_home=home / "state")
    assert custom[0].path == home / "state" / "skills"
    assert all(root.scope is SkillScope.USER for root in custom)


def test_each_root_wins_over_every_later_one(project: Path, home: Path) -> None:
    roots = default_skill_roots(project_dir=project, user_home=home)
    for index in range(len(roots)):
        # skill "s<i>" exists in root i and in every later root: root i must win.
        for later in roots[index:]:
            write_skill(later.path, f"s{index}", description=f"from {later.label}")

    catalog = discover(project, home)

    assert sources(catalog) == {f"s{index}": root.label for index, root in enumerate(roots)}
    assert catalog.names == tuple(f"s{index}" for index in range(len(roots)))
    shadowed = [problem for problem in catalog.problems if "shadowed" in problem.reason]
    assert len(shadowed) == sum(range(len(roots)))
    assert shadowed[0].name == "s0"
    assert shadowed[0].source == ".claude/skills/s0"
    assert shadowed[0].reason == (
        "shadowed by the skill of the same name in .agents/skills (directory s0)"
    )
    assert catalog.pending_trust == ()


def test_discovery_is_deterministic(project: Path, home: Path) -> None:
    for name in ("zeta", "alpha", "mid"):
        write_skill(project / ".claude" / "skills", name)
        write_skill(home / ".agents" / "skills", name)
    write_skill(home / ".claude" / "skills", "only-user")

    first, second = discover(project, home), discover(project, home)

    assert first == second
    assert first.names == ("alpha", "mid", "only-user", "zeta")
    assert first.get("alpha") == first.skills[0]
    assert first.get("missing") is None
    assert first.project_dir == project


def test_project_skills_wait_for_trust(project: Path, home: Path) -> None:
    write_skill(project / ".agents" / "skills", "deploy", description="Project deploy.")
    write_skill(project / ".claude" / "skills", "lint")
    write_skill(home / ".claude" / "skills", "deploy", description="User deploy.")

    untrusted = discover(project, home, trusted=False)

    deploy = untrusted.get("deploy")
    assert deploy is not None
    assert deploy.scope is SkillScope.USER  # the untrusted project skill does not shadow it
    assert deploy.description == "User deploy."
    assert untrusted.names == ("deploy",)
    assert [pending.skill.name for pending in untrusted.pending_trust] == ["deploy", "lint"]
    pending = untrusted.pending_trust[0]
    assert isinstance(pending, PendingSkill)
    assert pending.skill.scope is SkillScope.PROJECT
    assert pending.skill.description == "Project deploy."
    assert "not trusted" in pending.reason
    assert not [problem for problem in untrusted.problems if "shadowed" in problem.reason]

    default = discover_skills(project_dir=project, user_home=home)
    assert default == untrusted  # untrusted is the default

    trusted = discover(project, home, trusted=True)
    assert trusted.names == ("deploy", "lint")
    trusted_deploy = trusted.get("deploy")
    assert trusted_deploy is not None
    assert trusted_deploy.scope is SkillScope.PROJECT
    assert trusted.pending_trust == ()


def test_bad_skills_become_problems_and_never_raise(project: Path, home: Path) -> None:
    root = project / ".agents" / "skills"
    write_skill(root, "good")
    write_skill(root, "no-description", description=None)
    write_raw_skill(root, "not-utf8", "---\nname: x\ndescription: café\n---\n".encode("latin-1"))
    write_raw_skill(root, "no-frontmatter", b"# Hello\n")
    write_raw_skill(root, "broken-yaml", b"---\nname: [a\n---\n")
    write_raw_skill(root, "huge", b"---\nname: huge\ndescription: d\n---\n" + b"x" * 300_000)
    write_raw_skill(root, "bomb", b"---\na: &a [x]\nname: *a\ndescription: d\n---\n")
    write_skill(root, "renamed", name="other")
    (root / "empty-dir").mkdir()
    (root / "README.md").write_text("not a skill", encoding="utf-8")
    (root / "directory-as-file").mkdir()
    (root / "directory-as-file" / "SKILL.md").mkdir()

    catalog = discover(project, home)

    assert catalog.names == ("good", "other")
    skipped = {problem.name: problem.reason for problem in catalog.problems if problem.skipped}
    assert set(skipped) == {
        "no-description",
        "not-utf8",
        "no-frontmatter",
        "broken-yaml",
        "huge",
        "bomb",
    }
    assert "no `description`" in skipped["no-description"]
    assert "UTF-8" in skipped["not-utf8"]
    assert "256 KiB" in skipped["huge"]
    warnings = [problem for problem in catalog.problems if not problem.skipped]
    assert [(problem.name, problem.source) for problem in warnings] == [
        ("other", ".agents/skills/renamed")
    ]
    assert str(project) not in "".join(p.source + p.reason for p in catalog.problems)


def test_missing_roots_and_no_project_are_fine(tmp_path: Path, home: Path) -> None:
    assert discover(None, home) == SkillCatalog()
    assert discover(tmp_path / "does-not-exist", home).skills == ()
    (home / ".claude").mkdir()
    (home / ".claude" / "skills").write_text("a file, not a directory", encoding="utf-8")
    assert discover(None, home).skills == ()


def test_nested_layouts_and_skipped_directories(home: Path) -> None:
    root = home / ".claude" / "skills"
    write_skill(root, "synced/from-web")
    write_skill(root, "group/sub/deep")
    write_skill(root, "a/b/c/too-deep")
    write_skill(root, ".hidden/secret")
    write_skill(root, "node_modules/dep")
    outer = write_skill(root, "outer")
    write_skill(outer, "inner")  # a skill's own sub-directories are not searched

    catalog = discover(None, home)

    assert catalog.names == ("deep", "from-web", "outer")
    assert catalog.problems == ()


def test_the_scan_of_one_root_is_bounded(home: Path) -> None:
    root = home / ".agents" / "skills"
    for index in range(MAX_DIRECTORIES_PER_ROOT + 5):
        (root / f"d{index:05d}").mkdir(parents=True)
    write_skill(root, "zzz-last")  # sorts after the directory budget is used up

    assert discover(None, home).skills == ()


def test_plugin_roots_are_namespaced(project: Path, home: Path) -> None:
    plugin_dir = home / "plugins" / "release-kit" / "skills"
    shutil.copytree(FIXTURE_SKILLS, plugin_dir)
    write_skill(home / ".claude" / "skills", "changelog-writer", description="User's own.")
    plugin = SkillRoot(plugin_dir, SkillScope.PLUGIN, "plugin release-kit", "release-kit")

    catalog = discover_skills(project_dir=project, user_home=home, plugin_roots=[plugin])

    assert catalog.names == ("changelog-writer", "release-kit:changelog-writer")
    skill = catalog.get("release-kit:changelog-writer")
    assert isinstance(skill, Skill)
    assert skill.scope is SkillScope.PLUGIN
    assert skill.source == "plugin release-kit"
    assert skill.directory == plugin_dir / "changelog-writer"
    assert skill.skill_file == plugin_dir / "changelog-writer" / "SKILL.md"
    assert skill.allowed_tools[0] == "Bash(git log:*)"
    assert skill.license == "MIT"
    assert catalog.problems == ()  # no collision: the namespace keeps them apart


def test_a_project_in_the_home_directory_uses_the_users_authority(home: Path) -> None:
    write_skill(home / ".claude" / "skills", "mine")

    catalog = discover_skills(project_dir=home, user_home=home, project_trusted=False)

    assert catalog.names == ("mine",)
    assert catalog.skills[0].scope is SkillScope.USER
    assert catalog.pending_trust == ()
    assert catalog.problems == ()


def test_project_links_out_of_the_project_are_refused(project: Path, home: Path) -> None:
    outside = write_skill(home / "elsewhere", "leaky")
    root = project / ".agents" / "skills"
    root.mkdir(parents=True)
    symlink_or_skip(root / "leaky", outside, directory=True)
    inside = root / "file-link"
    inside.mkdir()
    symlink_or_skip(inside / "SKILL.md", outside / "SKILL.md")

    catalog = discover(project, home)

    assert catalog.skills == ()
    assert [(problem.name, problem.reason) for problem in catalog.problems] == [
        ("file-link", "the skill is a link that leads out of the project"),
        ("leaky", "the skill is a link that leads out of the project"),
    ]


def test_links_in_user_roots_are_followed(home: Path) -> None:
    target = write_skill(home / "checkouts", "linked")
    root = home / ".claude" / "skills"
    root.mkdir(parents=True)
    symlink_or_skip(root / "linked", target, directory=True)

    assert discover(None, home).names == ("linked",)
