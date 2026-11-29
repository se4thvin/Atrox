r"""The Harbor agent: ATROX as a custom agent of Harbor, the Terminal-Bench runner.

Use it with Harbor directly::

    harbor run -d terminal-bench/terminal-bench-2-1@6 -i 'terminal-bench/fix-git' \\
        -a atrox.evals.tbench.agent:AtroxAgent -m <model id> -n 1 \\
        --ak provider_url=http://localhost:1234/v1

or through ``atrox eval tbench`` (``atrox.cli.tbenchcmd``), which builds the same
job. This module is the only one that imports Harbor (``pip install
'atrox[tbench]'``); everything it does is in :mod:`atrox.evals.tbench.adapter`.

Kind of agent. Harbor knows two: *installed* agents are put into the task
container and run there; *external* agents run in Harbor's own process and act on
the container through the environment (``exec``, ``upload_file`` ...). This is an
external agent. Installing ATROX into every task image would need Python 3.11+ in
images that do not have it, network access from the container to the model server,
and would leave ATROX's packages next to the task's own (some tasks are about
Python environments). Run from the host, the harness talks to the model server
directly, the task container keeps only what the agent does, and all ATROX
artefacts (session, trace) stay in the trial's log directory on the host.

Agent kwargs (``--ak NAME=VALUE``, or ``kwargs`` of the agent in a job config):

* ``atrox_home``: the ATROX home of the run: its ``config.toml`` is read, its
  ``sessions/`` and ``traces/`` are written. Default: ``<trial>/agent/atrox``.
* ``atrox_overrides``: configuration overrides, a mapping like
  ``{"engine": {"max_steps": 150}}`` (JSON on the command line).
* ``provider_url``, ``provider_kind`` (``chat_completions`` or ``anthropic``),
  ``api_key_env``: shortcuts for the ``provider`` section.

The model is Harbor's ``-m``, taken as the model id as it is (no ``provider/``
prefix is stripped); without it ATROX asks the model server for its loaded model.
The default model server is LM Studio's, ``http://localhost:1234/v1``.
"""

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from atrox import __version__
from atrox.evals.tbench.adapter import (
    TbenchOutcome,
    agent_overrides,
    fill_context,
    run_instruction,
    tbench_config,
)

__all__ = ["AGENT_NAME", "AtroxAgent"]

AGENT_NAME: Final[str] = "atrox"
_HOME_DIR: Final[str] = "atrox"
_WORKSPACE_DIR: Final[str] = "workspace"


class AtroxAgent(BaseAgent):
    """ATROX as an external Harbor agent; see the module docstring."""

    def __init__(  # noqa: PLR0913 - Harbor passes its options by keyword
        self,
        logs_dir: Path,
        model_name: str | None = None,
        *,
        atrox_home: str | None = None,
        atrox_overrides: Mapping[str, Any] | None = None,
        provider_url: str | None = None,
        provider_kind: str | None = None,
        api_key_env: str | None = None,
        **kwargs: Any,
    ) -> None:
        """Create the agent for one trial; Harbor calls this.

        Args:
            logs_dir: The trial's agent log directory on the host.
            model_name: Harbor's ``-m``: the model id.
            atrox_home: See the module docstring.
            atrox_overrides: See the module docstring.
            provider_url: See the module docstring.
            provider_kind: See the module docstring.
            api_key_env: See the module docstring.
            **kwargs: Harbor's other options, for ``BaseAgent``.
        """
        super().__init__(logs_dir, model_name, **kwargs)
        self._home: Final[Path] = (
            Path(atrox_home) if atrox_home else Path(logs_dir) / _HOME_DIR
        ).resolve()
        self._overrides: Final[dict[str, Any]] = agent_overrides(
            atrox_overrides,
            model=model_name,
            provider_url=provider_url,
            provider_kind=provider_kind,
            api_key_env=api_key_env,
        )

    @staticmethod
    def name() -> str:
        """The agent's name in Harbor's results."""
        return AGENT_NAME

    def version(self) -> str | None:
        """ATROX's version."""
        return __version__

    async def setup(self, environment: BaseEnvironment) -> None:
        """Nothing to install: ATROX runs on the host and only executes in the container."""
        del environment

    async def run(
        self, instruction: str, environment: BaseEnvironment, context: AgentContext
    ) -> None:
        """Run the instruction as one ATROX turn and record tokens and metadata in ``context``."""
        config = tbench_config(self._home, overrides=self._overrides, env=os.environ)

        def record(outcome: TbenchOutcome) -> None:
            fill_context(context, outcome)

        await run_instruction(
            instruction,
            environment,
            config=config,
            workspace=Path(self.logs_dir) / _WORKSPACE_DIR,
            on_outcome=record,
        )
