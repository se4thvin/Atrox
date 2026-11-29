"""SKILL.md parsing: limits, hostile YAML, lenient validation of the standard's fields."""

from pathlib import Path
from typing import Any

import pytest
from skill_fixtures import FIXTURE_SKILLS

from atrox.extensions.skills import (
    SkillFields,
    SkillFileError,
    parse_allowed_tools,
    parse_skill_file,
    read_skill_file,
    skill_fields,
)
from atrox.extensions.skills.frontmatter import (
    MAX_COMPATIBILITY_CHARS,
    MAX_FRONTMATTER_BYTES,
    MAX_SKILL_FILE_BYTES,
    MAX_YAML_DEPTH,
    decode_skill_file,
)


def fields(frontmatter: dict[Any, Any], directory_name: str = "demo") -> SkillFields:
    return skill_fields(frontmatter, directory_name=directory_name)


def test_the_real_world_fixture_parses_per_the_standard() -> None:
    parsed = parse_skill_file(read_skill_file(FIXTURE_SKILLS / "changelog-writer" / "SKILL.md"))
    result = fields(dict(parsed.frontmatter), "changelog-writer")

    assert not parsed.repaired
    assert parsed.body.startswith("# Changelog writer")
    assert parsed.body.endswith("- Fixed a crash when the configuration file was empty.")
    assert result.name == "changelog-writer"
    assert result.description.startswith("Writes and updates a CHANGELOG.md")
    assert result.license == "MIT"
    assert result.compatibility == "Requires git and Python 3.10+ in the working environment"
    assert result.metadata == (("author", "atrox-tests"), ("version", "1.2"))
    assert result.allowed_tools == (
        "Bash(git log:*)",
        "Bash(git describe:*)",
        "Bash(python:*)",
        "Read",
        "Edit",
    )
    assert result.model_invocable
    assert result.warnings == ()


def test_bom_and_crlf_are_accepted() -> None:
    raw = b"\xef\xbb\xbf---\r\nname: demo\r\ndescription: Works.\r\n---\r\n\r\nBody\r\nline two\r\n"

    parsed = parse_skill_file(decode_skill_file(raw))

    assert parsed.frontmatter == {"name": "demo", "description": "Works."}
    assert parsed.body == "Body\nline two"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("# Just markdown\n", "does not start with"),
        ("", "does not start with"),
        ("---\nname: demo\ndescription: x\n", "no closing"),
        ("---\n- a\n- b\n---\n", "must be a YAML mapping"),
        ("---\njust text\n---\n", "must be a YAML mapping"),
        ("---\nname: [unclosed\n---\n", "not valid YAML"),
        ("---\nname: !!python/object/apply:os.system ['true']\n---\n", "not valid YAML"),
        ("---\nbase: &a [x, y]\nname: *a\n---\n", "aliases"),
    ],
)
def test_unusable_files_are_refused_with_a_reason(text: str, message: str) -> None:
    with pytest.raises(SkillFileError, match=message):
        parse_skill_file(text)


def test_an_empty_frontmatter_is_a_mapping_without_fields() -> None:
    parsed = parse_skill_file("---\n---\nBody")

    assert parsed.frontmatter == {}
    assert parsed.body == "Body"
    with pytest.raises(SkillFileError, match="no `description`"):
        fields(dict(parsed.frontmatter))


def test_size_limits_hold(tmp_path: Path) -> None:
    huge = tmp_path / "SKILL.md"
    huge.write_bytes(b"---\nname: demo\ndescription: x\n---\n" + b"a" * MAX_SKILL_FILE_BYTES)
    with pytest.raises(SkillFileError, match="larger than 256 KiB"):
        read_skill_file(huge)

    padding = "x" * MAX_FRONTMATTER_BYTES
    with pytest.raises(SkillFileError, match="frontmatter is larger than 16 KiB"):
        parse_skill_file(f"---\nname: demo\ndescription: {padding}\n---\n")

    many = "\n".join(f"k{n}: v" for n in range(1500))
    assert len(many) < MAX_FRONTMATTER_BYTES
    with pytest.raises(SkillFileError, match="too large to be skill metadata"):
        parse_skill_file(f"---\n{many}\n---\n")


def test_deep_nesting_and_alias_bombs_are_refused_before_loading() -> None:
    nested = "x: " + "[" * (MAX_YAML_DEPTH + 1) + "]" * (MAX_YAML_DEPTH + 1)
    with pytest.raises(SkillFileError, match="nested more than"):
        parse_skill_file(f"---\nname: demo\ndescription: d\n{nested}\n---\n")
    allowed = "x: " + "[" * (MAX_YAML_DEPTH - 1) + "]" * (MAX_YAML_DEPTH - 1)
    assert "x" in parse_skill_file(f"---\n{allowed}\n---\n").frontmatter

    bomb = "a: &a [x, x]\nb: &b [*a, *a]\nc: &c [*b, *b]\nd: [*c, *c]"
    with pytest.raises(SkillFileError, match="aliases"):
        parse_skill_file(f"---\n{bomb}\n---\n")

    very_deep = "x: " + "[" * 5000 + "]" * 5000
    with pytest.raises(SkillFileError):
        parse_skill_file(f"---\n{very_deep}\n---\n")


def test_non_utf8_and_unreadable_files_are_refused(tmp_path: Path) -> None:
    latin = tmp_path / "SKILL.md"
    latin.write_bytes("---\nname: demo\ndescription: café\n---\n".encode("latin-1"))
    with pytest.raises(SkillFileError, match="not valid UTF-8"):
        read_skill_file(latin)
    with pytest.raises(SkillFileError, match=r"cannot read SKILL\.md"):
        read_skill_file(tmp_path / "missing" / "SKILL.md")


def test_plain_values_with_a_colon_are_repaired() -> None:
    text = (
        "---\n"
        "name: demo\n"
        'description: Use this skill when: the user says "PDF" or asks about forms\n'
        "metadata:\n"
        "  version: 1\n"
        "---\nBody"
    )

    parsed = parse_skill_file(text)

    assert parsed.repaired
    assert parsed.frontmatter["description"] == (
        'Use this skill when: the user says "PDF" or asks about forms'
    )
    assert parsed.frontmatter["metadata"] == {"version": 1}


def test_block_scalars_and_quoted_values_need_no_repair() -> None:
    text = "---\nname: demo\ndescription: >\n  Folded text\n  over two lines.\n---\n"

    parsed = parse_skill_file(text)

    assert not parsed.repaired
    assert fields(dict(parsed.frontmatter)).description == "Folded text over two lines."


def test_name_rules_are_lenient_but_safe() -> None:
    ok = fields({"name": "demo", "description": "d"})
    assert (ok.name, ok.warnings) == ("demo", ())

    mismatch = fields({"name": "other-name", "description": "d"})
    assert mismatch.name == "other-name"
    assert "differs from its directory name 'demo'" in mismatch.warnings[0]

    upper = fields({"name": "PDF_Tools", "description": "d"}, "PDF_Tools")
    assert upper.name == "PDF_Tools"
    assert "naming rules" in upper.warnings[0]

    double = fields({"name": "pdf--tools", "description": "d"}, "pdf--tools")
    assert "naming rules" in double.warnings[0]

    bad_names: tuple[object, ...] = ("My Skill!", "../escape", "a/b", "x" * 65, "", None, 12, ["a"])
    for bad in bad_names:
        fallback = fields({"name": bad, "description": "d"})
        assert fallback.name == "demo"
        assert "the directory name 'demo' is used" in fallback.warnings[0]

    with pytest.raises(SkillFileError, match="neither can the directory name"):
        fields({"description": "d"}, "bad dir name")


@pytest.mark.parametrize("description", [None, "", "   \n", 5, ["a", "b"], {"a": 1}])
def test_a_skill_without_a_text_description_is_refused(description: object) -> None:
    with pytest.raises(SkillFileError, match="no `description`"):
        fields({"name": "demo", "description": description})


def test_optional_fields_are_validated_with_warnings() -> None:
    result = fields(
        {
            "name": "demo",
            "description": "d" * 1500,
            "license": ["MIT"],
            "compatibility": "c" * 700,
            "metadata": {"version": 1.5, "stable": True, 7: "seven", "nested": {"a": 1}, "n": None},
            "allowed-tools": {"Bash": True},
            "disable-model-invocation": True,
            "unknown-field": "ignored",
        }
    )

    assert len(result.description) == 1500
    assert result.license is None
    assert result.compatibility is not None
    assert len(result.compatibility) == MAX_COMPATIBILITY_CHARS
    assert result.metadata == (("7", "seven"), ("stable", "true"), ("version", "1.5"))
    assert result.allowed_tools == ()
    assert not result.model_invocable
    joined = "\n".join(result.warnings)
    for needle in (
        "`description` is 1500 characters",
        "`license` must be text",
        "`compatibility` is 700 characters",
        "`metadata` entries",
        "`allowed-tools` must be",
    ):
        assert needle in joined
    assert "unknown-field" not in joined

    listed = fields({"name": "demo", "description": "d", "metadata": ["a"]})
    assert "`metadata` must be a map" in listed.warnings[0]


def test_allowed_tools_forms() -> None:
    assert parse_allowed_tools(None) == ()
    assert parse_allowed_tools("Bash(git:*) Bash(jq:*) Read") == (
        "Bash(git:*)",
        "Bash(jq:*)",
        "Read",
    )
    assert parse_allowed_tools("Read, Grep,Bash(git add:*)") == ("Read", "Grep", "Bash(git add:*)")
    assert parse_allowed_tools(["Read", " Edit ", ""]) == ("Read", "Edit")
    assert parse_allowed_tools("  ") == ()
    assert parse_allowed_tools(5) is None
    assert parse_allowed_tools(["Read", 5]) is None
