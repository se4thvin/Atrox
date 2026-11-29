"""Keeping secrets out of hook events.

What a hook prints to standard error, its ``systemMessage`` and its command line
end up in ``hook.*`` events, trace files and front ends. :class:`Redactor` replaces

* the values of environment variables whose names mark them as secret
  (``*_KEY``, ``*TOKEN*``, ``*SECRET*``, ``*PASSWORD*``, ``*CREDENTIAL*`` ...), when
  at least 8 characters long, wherever they appear;
* text shaped like a well-known credential: ``sk-...`` API keys, GitHub, GitLab
  and Slack tokens, AWS access key ids, ``Bearer ...`` values, and the value of a
  ``password=`` / ``token: ...`` style assignment;

by ``[redacted]``. Command lines are shown as written, ``${VAR}`` unexpanded, so a
secret passed through the environment does not appear there in the first place.
"""

import re
from collections.abc import Iterable, Mapping
from typing import Final

__all__ = ["REDACTED", "Redactor"]

REDACTED: Final[str] = "[redacted]"
_MIN_SECRET_CHARS: Final[int] = 8
_MIN_EXTRA_CHARS: Final[int] = 4
_SECRET_NAME: Final[re.Pattern[str]] = re.compile(
    r"(KEY|TOKEN|SECRET|PASSW(OR)?D|CREDENTIAL|AUTH|PRIVATE|SESSION|COOKIE)", re.IGNORECASE
)
_TOKENS: Final[re.Pattern[str]] = re.compile(
    r"""(?x)
    \bsk-(?:ant-|proj-)?[A-Za-z0-9_\-]{16,}
    | \bgh[pousr]_[A-Za-z0-9]{20,}
    | \bgithub_pat_[A-Za-z0-9_]{20,}
    | \bglpat-[A-Za-z0-9_\-]{16,}
    | \bxox[abposr]-[A-Za-z0-9\-]{10,}
    | \bAKIA[0-9A-Z]{16}\b
    | (?i:\bbearer\s+)[A-Za-z0-9._~+/=\-]{8,}
    """
)
_ASSIGNMENT: Final[re.Pattern[str]] = re.compile(
    r"(?i)\b([a-z0-9_]*(?:password|passwd|secret|token|api[_-]?key)[a-z0-9_]*)"
    r"(\s*[=:]\s*)(\"[^\"]*\"|'[^']*'|\S+)"
)


class Redactor:
    """Replaces secret-looking text by ``[redacted]``."""

    def __init__(self, env: Mapping[str, str], *, extra: Iterable[str] = ()) -> None:
        """Remember the secret values of ``env`` (see the module docstring).

        ``extra`` are further values known to be secret (a plugin's sensitive
        options); they are replaced whatever their length, from 4 characters.
        """
        values = {
            value
            for name, value in env.items()
            if _SECRET_NAME.search(name) and len(value) >= _MIN_SECRET_CHARS
        }
        values.update(value for value in extra if len(value) >= _MIN_EXTRA_CHARS)
        # Longest first, so a secret that contains another is replaced whole.
        self._values: Final[tuple[str, ...]] = tuple(sorted(values, key=len, reverse=True))

    def __call__(self, text: str | None) -> str | None:
        """Return ``text`` with secrets replaced; ``None`` stays ``None``."""
        if not text:
            return text
        for value in self._values:
            text = text.replace(value, REDACTED)
        text = _TOKENS.sub(REDACTED, text)
        return _ASSIGNMENT.sub(lambda m: f"{m.group(1)}{m.group(2)}{REDACTED}", text)
