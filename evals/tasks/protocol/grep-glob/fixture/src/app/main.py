"""Entry point."""

from app.cli import run


def main(argv=None):
    return run(argv or [])
