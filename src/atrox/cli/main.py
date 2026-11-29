"""The ``atrox`` console entry point.

Placeholder for the real CLI: it only understands ``--version`` and ``--help``.
"""

import argparse
from collections.abc import Sequence

from atrox import __version__


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser for the ``atrox`` command."""
    parser = argparse.ArgumentParser(
        prog="atrox",
        description="ATROX: a local-LLM-first agent harness for the terminal.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``atrox`` command and return its process exit code.

    ``--version``, ``--help`` and usage errors leave through the ``SystemExit`` that
    argparse raises. With no arguments there is nothing to run yet, so the help text
    is shown.

    Args:
        argv: Arguments without the program name. Defaults to ``sys.argv[1:]``.

    Returns:
        The process exit code.
    """
    parser = build_parser()
    parser.parse_args(argv)
    parser.print_help()
    return 0
