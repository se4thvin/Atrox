"""ATROX: a local-LLM-first agent harness for the terminal.

The package is organised in strict layers (see ``docs/ARCHITECTURE.md``). This root
module only exposes the installed distribution's version.
"""

from importlib.metadata import version
from typing import Final

__all__ = ["__version__"]

__version__: Final[str] = version("atrox")
