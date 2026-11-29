"""Reading ``SKILL.md``: size limits, the YAML frontmatter, the fields of the standard.

The format is the Agent Skills standard (https://agentskills.io/specification):
YAML frontmatter between two ``---`` lines, then a Markdown body. A skill file
comes from a repository or a download, so nothing here trusts it:

* the file is read up to ``MAX_SKILL_FILE_BYTES`` and must be UTF-8;
* the frontmatter is at most ``MAX_FRONTMATTER_BYTES``;
* before the YAML is built into objects its event stream is checked: no aliases
  (the "billion laughs" expansion), at most ``MAX_YAML_DEPTH`` nested collections
  and ``MAX_YAML_NODES`` nodes;
* it is loaded with ``yaml.safe_load`` (plain data only, no object construction).

Validation is *lenient* where the standard's client guide says so, because skills
written for other harnesses must keep working: a name that breaks the naming rules
or differs from its directory, an over-long description or an unknown field is a
warning, not a reason to drop the skill. A skill without a usable description, or
whose YAML cannot be read at all, is refused (:class:`SkillFileError`).

One repair is attempted on YAML that does not parse: plain one-line values such as
``description: Use when: the user asks`` (a colon inside an unquoted value, which
several other clients accept) are quoted and the text is parsed once more. Only
the *text* fields are quoted (``name``, ``description``, ``license``,
``compatibility``, ``allowed-tools``): quoting changes a YAML boolean or number
into a string, and a repair must never change what ``disable-model-invocation:
true`` means. That field is read strictly: anything but ``true`` or ``false``
keeps the skill away from the model, with a warning.
"""

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import yaml

__all__ = [
    "MAX_COMPATIBILITY_CHARS",
    "MAX_DESCRIPTION_CHARS",
    "MAX_FRONTMATTER_BYTES",
    "MAX_NAME_CHARS",
    "MAX_SKILL_FILE_BYTES",
    "MAX_YAML_DEPTH",
    "MAX_YAML_NODES",
    "ParsedSkillFile",
    "SkillFields",
    "SkillFileError",
    "decode_skill_file",
    "is_usable_name",
    "parse_allowed_tools",
    "parse_skill_file",
    "read_skill_file",
    "skill_fields",
]

MAX_SKILL_FILE_BYTES: Final[int] = 256 * 1024
"""Largest ``SKILL.md`` that is read (the standard recommends under 500 lines)."""
MAX_FRONTMATTER_BYTES: Final[int] = 16 * 1024
"""Largest frontmatter block that is parsed."""
MAX_YAML_DEPTH: Final[int] = 6
"""Deepest nesting of maps and lists accepted in the frontmatter."""
MAX_YAML_NODES: Final[int] = 2000
"""Most YAML parser events accepted in the frontmatter."""

MAX_NAME_CHARS: Final[int] = 64
"""Longest ``name`` the standard allows."""
MAX_DESCRIPTION_CHARS: Final[int] = 1024
"""Longest ``description`` the standard allows."""
MAX_COMPATIBILITY_CHARS: Final[int] = 500
"""Longest ``compatibility`` the standard allows."""

_MAX_METADATA_ENTRIES: Final[int] = 64
_MAX_METADATA_VALUE_CHARS: Final[int] = 1024
_MAX_ALLOWED_TOOLS: Final[int] = 128

_DELIMITER: Final[str] = "---"
# The standard: lowercase letters, digits and single hyphens, not at either end.
_SPEC_NAME: Final[re.Pattern[str]] = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")
# What this harness can work with: usable as a tool argument and a directory name.
_USABLE_NAME: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_PLAIN_ENTRY: Final[re.Pattern[str]] = re.compile(r"([A-Za-z_][A-Za-z0-9_-]*):[ \t]+(\S.*)")
# The fields whose value is text; the repair pass quotes these and no others.
_TEXT_FIELDS: Final[frozenset[str]] = frozenset(
    {"name", "description", "license", "compatibility", "allowed-tools"}
)
_YAML_INDICATORS: Final[str] = "\"'|>[{&*!%@`#"


class SkillFileError(ValueError):
    """A ``SKILL.md`` cannot be used; the message is fit to show the user."""


@dataclass(frozen=True, slots=True)
class ParsedSkillFile:
    """A ``SKILL.md`` split into its two parts.

    Attributes:
        frontmatter: The frontmatter as plain data (a mapping with string keys).
        body: The Markdown after the frontmatter, without surrounding blank lines.
        repaired: True if the YAML only parsed after plain values were quoted.
    """

    frontmatter: Mapping[str, Any]
    body: str
    repaired: bool = False


@dataclass(frozen=True, slots=True)
class SkillFields:
    """The validated frontmatter fields of one skill.

    Attributes:
        name: The skill's name (the directory name when the file gives none or an
            unusable one).
        description: What the skill does and when to use it.
        license: The ``license`` field, if given.
        compatibility: The ``compatibility`` field, if given.
        metadata: The ``metadata`` map as sorted ``(key, value)`` pairs.
        allowed_tools: The entries of ``allowed-tools``.
        model_invocable: False if ``disable-model-invocation`` is set.
        warnings: What is not as the standard asks, in words fit to show the user.
    """

    name: str
    description: str
    license: str | None
    compatibility: str | None
    metadata: tuple[tuple[str, str], ...]
    allowed_tools: tuple[str, ...]
    model_invocable: bool
    warnings: tuple[str, ...]


def read_skill_file(path: Path) -> str:
    """Read a ``SKILL.md`` from the host as text.

    Raises:
        SkillFileError: The file cannot be read, is too large or is not UTF-8.
    """
    try:
        with path.open("rb") as handle:
            raw = handle.read(MAX_SKILL_FILE_BYTES + 1)
    except OSError as exc:
        raise SkillFileError(f"cannot read SKILL.md: {exc.strerror or type(exc).__name__}") from exc
    return decode_skill_file(raw)


def decode_skill_file(raw: bytes) -> str:
    """Decode the bytes of a ``SKILL.md``, with every line end as a line feed.

    Raises:
        SkillFileError: The data is larger than ``MAX_SKILL_FILE_BYTES`` or is not
            UTF-8.
    """
    if len(raw) > MAX_SKILL_FILE_BYTES:
        raise SkillFileError(
            f"SKILL.md is larger than {MAX_SKILL_FILE_BYTES // 1024} KiB and was not read"
        )
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise SkillFileError("SKILL.md is not valid UTF-8 text") from exc
    return text.replace("\r\n", "\n").replace("\r", "\n")


def parse_skill_file(text: str) -> ParsedSkillFile:
    """Split the text of a ``SKILL.md`` into frontmatter data and body.

    Raises:
        SkillFileError: There is no frontmatter, it is too large or too deeply
            nested, uses aliases, is not valid YAML or is not a mapping.
    """
    lines = text.split("\n")
    while len(lines) > 1 and not lines[0].strip():
        del lines[0]  # blank lines before the frontmatter, as other clients accept
    if lines[0].rstrip() != _DELIMITER:
        raise SkillFileError("SKILL.md does not start with a `---` frontmatter line")
    try:
        end = next(i for i, line in enumerate(lines[1:], start=1) if line.rstrip() == _DELIMITER)
    except StopIteration:
        raise SkillFileError("the frontmatter has no closing `---` line") from None
    block = "\n".join(lines[1:end])
    if len(block.encode("utf-8")) > MAX_FRONTMATTER_BYTES:
        raise SkillFileError(
            f"the frontmatter is larger than {MAX_FRONTMATTER_BYTES // 1024} KiB and was not read"
        )
    body = "\n".join(lines[end + 1 :]).strip()
    try:
        data, repaired = _load_yaml(block), False
    except yaml.YAMLError as first:
        try:
            data, repaired = _load_yaml(_quote_plain_values(block)), True
        except yaml.YAMLError:
            raise SkillFileError(
                f"the frontmatter is not valid YAML: {_yaml_reason(first)}"
            ) from first
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise SkillFileError("the frontmatter must be a YAML mapping (`key: value` lines)")
    return ParsedSkillFile(
        frontmatter={str(key): value for key, value in data.items()}, body=body, repaired=repaired
    )


def skill_fields(frontmatter: Mapping[str, Any], *, directory_name: str) -> SkillFields:
    """Validate the frontmatter of one skill, leniently (see the module docstring).

    Args:
        frontmatter: The data from :func:`parse_skill_file`.
        directory_name: Name of the skill's directory; the standard wants the
            ``name`` field to equal it, and it stands in for a missing name.

    Raises:
        SkillFileError: The skill has no usable description, or neither its
            ``name`` nor its directory name can serve as a skill name.
    """
    warnings: list[str] = []
    name = _name(frontmatter.get("name"), directory_name, warnings)
    description = frontmatter.get("description")
    if not isinstance(description, str) or not description.strip():
        raise SkillFileError(
            "the frontmatter has no `description` (text saying what the skill does and "
            "when to use it)"
        )
    description = description.strip()
    if len(description) > MAX_DESCRIPTION_CHARS:
        warnings.append(
            f"`description` is {len(description)} characters long; the standard allows "
            f"{MAX_DESCRIPTION_CHARS}"
        )
    compatibility = _optional_text(frontmatter, "compatibility", warnings)
    if compatibility is not None and len(compatibility) > MAX_COMPATIBILITY_CHARS:
        warnings.append(
            f"`compatibility` is {len(compatibility)} characters long; the standard allows "
            f"{MAX_COMPATIBILITY_CHARS}; it was cut"
        )
        compatibility = compatibility[:MAX_COMPATIBILITY_CHARS]
    allowed_tools = parse_allowed_tools(frontmatter.get("allowed-tools"))
    if allowed_tools is None:
        warnings.append(
            "`allowed-tools` must be a space-separated string or a list of strings; it was ignored"
        )
    return SkillFields(
        name=name,
        description=description,
        license=_optional_text(frontmatter, "license", warnings),
        compatibility=compatibility,
        metadata=_metadata(frontmatter.get("metadata"), warnings),
        allowed_tools=allowed_tools or (),
        model_invocable=_model_invocable(frontmatter, warnings),
        warnings=tuple(warnings),
    )


def parse_allowed_tools(value: object) -> tuple[str, ...] | None:
    """Return the entries of an ``allowed-tools`` value; ``None`` if it is malformed.

    The standard's form is one space-separated string (``Bash(git:*) Read``).
    Commas and a YAML list are accepted too, as other clients write them. Spaces
    inside parentheses belong to the entry (``Bash(git add:*)``).
    """
    if value is None:
        return ()
    if isinstance(value, str):
        entries = _split_tools(value)
    elif isinstance(value, list) and all(isinstance(item, str) for item in value):
        entries = [item.strip() for item in value if item.strip()]
    else:
        return None
    return tuple(entries[:_MAX_ALLOWED_TOOLS])


def _load_yaml(block: str) -> Any:
    """Check the shape of ``block`` on its event stream, then load it as plain data."""
    depth = 0
    for count, event in enumerate(yaml.parse(block, Loader=yaml.SafeLoader)):
        if count >= MAX_YAML_NODES:
            raise SkillFileError("the frontmatter is too large to be skill metadata")
        if isinstance(event, yaml.AliasEvent):
            raise SkillFileError("the frontmatter uses YAML aliases (`*name`), which are not read")
        if isinstance(event, yaml.MappingStartEvent | yaml.SequenceStartEvent):
            depth += 1
            if depth > MAX_YAML_DEPTH:
                raise SkillFileError(
                    f"the frontmatter is nested more than {MAX_YAML_DEPTH} levels deep"
                )
        elif isinstance(event, yaml.MappingEndEvent | yaml.SequenceEndEvent):
            depth -= 1
    try:
        return yaml.safe_load(block)
    except (RecursionError, ValueError, OverflowError) as exc:  # a malformed scalar
        raise SkillFileError(f"the frontmatter cannot be read: {type(exc).__name__}") from exc


def _quote_plain_values(block: str) -> str:
    """Quote the plain one-line values of top-level entries (the repair pass)."""
    lines = []
    for line in block.split("\n"):
        match = _PLAIN_ENTRY.fullmatch(line.rstrip())
        if (
            match is not None
            and match.group(1) in _TEXT_FIELDS
            and match.group(2)[0] not in _YAML_INDICATORS
        ):
            lines.append(f"{match.group(1)}: {json.dumps(match.group(2), ensure_ascii=False)}")
            continue
        lines.append(line)
    return "\n".join(lines)


def _yaml_reason(error: yaml.YAMLError) -> str:
    problem = getattr(error, "problem", None)
    mark = getattr(error, "problem_mark", None)
    if isinstance(problem, str) and mark is not None:
        return f"{problem} (frontmatter line {mark.line + 1})"
    return type(error).__name__


def _name(value: object, directory_name: str, warnings: list[str]) -> str:
    if isinstance(value, str) and value.strip():
        name = value.strip()
        if _USABLE_NAME.fullmatch(name):
            if not _SPEC_NAME.fullmatch(name):
                warnings.append(
                    f"`name` {name!r} breaks the standard's naming rules (lowercase letters, "
                    "digits and single hyphens)"
                )
            if name != directory_name:
                warnings.append(
                    f"`name` {name!r} differs from its directory name {directory_name!r}"
                )
            return name
        problem = f"`name` {_short(name)!r} cannot be used as a skill name"
    else:
        problem = "the frontmatter has no `name`"
    if not _USABLE_NAME.fullmatch(directory_name):
        raise SkillFileError(
            f"{problem}, and neither can the directory name (use 1-{MAX_NAME_CHARS} lowercase "
            "letters, digits and hyphens)"
        )
    warnings.append(f"{problem}; the directory name {directory_name!r} is used")
    return directory_name


def is_usable_name(name: str) -> bool:
    """Return whether ``name`` can serve as a skill name or a plugin namespace.

    Looser than the standard (capitals, ``.`` and ``_`` pass) but safe as a tool
    argument, a line of the prompt and a directory name: 1-64 characters, no
    separators, spaces or control characters.
    """
    return _USABLE_NAME.fullmatch(name) is not None


def _model_invocable(frontmatter: Mapping[str, Any], warnings: list[str]) -> bool:
    """Read ``disable-model-invocation`` strictly: only a YAML ``false`` enables."""
    flag = frontmatter.get("disable-model-invocation")
    if flag is None or flag is False:
        return True
    if flag is not True:
        warnings.append(
            "`disable-model-invocation` must be `true` or `false`; the skill is kept away "
            "from the model until that is fixed"
        )
    return False


def _optional_text(frontmatter: Mapping[str, Any], key: str, warnings: list[str]) -> str | None:
    value = frontmatter.get(key)
    if value is None:
        return None
    if isinstance(value, str):
        return value.strip() or None
    warnings.append(f"`{key}` must be text; it was ignored")
    return None


def _metadata(value: object, warnings: list[str]) -> tuple[tuple[str, str], ...]:
    if value is None:
        return ()
    if not isinstance(value, dict):
        warnings.append("`metadata` must be a map of text keys to text values; it was ignored")
        return ()
    pairs: dict[str, str] = {}
    dropped = False
    for key, item in value.items():
        if isinstance(item, bool):
            text: str | None = "true" if item else "false"
        elif isinstance(item, str | int):
            text = str(item)
        elif isinstance(item, float):
            text = repr(item)
        else:
            text = None
        if text is None or len(pairs) >= _MAX_METADATA_ENTRIES:
            dropped = True
            continue
        pairs[str(key)] = text[:_MAX_METADATA_VALUE_CHARS]
    if dropped:
        warnings.append("`metadata` entries that are not simple text values were ignored")
    return tuple(sorted(pairs.items()))


def _split_tools(text: str) -> list[str]:
    entries: list[str] = []
    current: list[str] = []
    depth = 0
    for char in text:
        if char == "(":
            depth += 1
        elif char == ")":
            depth = max(0, depth - 1)
        if depth == 0 and (char.isspace() or char == ","):
            if current:
                entries.append("".join(current))
                current = []
        else:
            current.append(char)
    if current:
        entries.append("".join(current))
    return entries


def _short(text: str) -> str:
    return text if len(text) <= MAX_NAME_CHARS else text[:MAX_NAME_CHARS] + "..."
