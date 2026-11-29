"""Layer L7: ``atrox.tui``.

The terminal UI (Textual). Independent of ``atrox.cli``: the command line finds it
through the ``atrox.frontends`` entry point (``atrox.app.frontend``) and calls
:func:`atrox.tui.launch.launch`. This package is the only place ``textual`` is
imported (``docs/ARCHITECTURE.md`` section 2, rule 6).
"""
