"""Layer L7: ``atrox.cli``.

The ``atrox`` entry point, headless ``-p`` mode and subcommands.
Independent of ``atrox.tui``.

* ``main``: the console entry point and the dispatch to the commands.
* ``args``: the argument parser and the parsed :class:`~atrox.cli.args.Invocation`.
* ``runtime``: the process-level inputs of a command and configuration loading.
* ``headless``: ``atrox -p``: one turn, events to standard output, exit code.
* ``render``: the JSONL and the text renderer of a session's events.
* ``commands``: ``sessions``, ``config show``, ``sandbox``, ``doctor``.
* ``evalcmd``: ``eval run|report|compare`` (the runner itself is ``atrox.evals``).
* ``tbenchcmd``: ``eval tbench``: Terminal-Bench through Harbor (``atrox.evals.tbench``).
* ``console``: the output streams.

Library code never prints: it emits events (``docs/ARCHITECTURE.md`` section 5).
This package is the front end that renders them, so it is the one place allowed
to write to standard output and standard error. It does so only through
``console.Console`` (no ``print``), which keeps every command testable with
in-memory streams.

Sessions are built by ``atrox.app``; nothing here constructs a provider, a sandbox
backend or an agent.
"""
