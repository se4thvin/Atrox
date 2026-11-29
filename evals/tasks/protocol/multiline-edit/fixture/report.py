"""Formatting helpers for the nightly report."""

import re


def slug(title):
    """Return a URL slug for ``title``."""
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


def render(rows):
    """Render ``rows`` as text."""
    raise NotImplementedError("TODO: implement render")


def total(rows):
    """Return the sum of the values in ``rows``."""
    return sum(value for _, value in rows)
