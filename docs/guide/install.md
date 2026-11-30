# Install

ATROX needs:

- **Python 3.11 or newer** (3.12 for the optional Terminal-Bench extra).
- **Docker** (Docker Desktop on Windows and macOS, Docker Engine with the compose
  plugin on Linux) for the default sandbox. Without Docker you can still run with
  `--sandbox host`, which gives up the isolation (see [Sandbox](sandbox.md)).
- **A model server** that speaks the OpenAI Chat Completions API (LM Studio,
  llama-server, vLLM, OpenRouter, OpenAI ...) or an Anthropic API key. See
  [First run](getting-started.md).
- **git** on the host, for snapshots and undo.

## As a tool (recommended)

> ATROX is not on PyPI yet, so the two commands below do not work until it is.
> Until then, install a wheel you build from a checkout ([below](#from-a-wheel)), or
> run from source.

With [uv](https://docs.astral.sh/uv/):

```bash
uv tool install atrox
atrox --version
```

With [pipx](https://pipx.pypa.io/):

```bash
pipx install atrox
```

Either puts the `atrox` command on your `PATH` in an environment of its own. Upgrade
with `uv tool upgrade atrox` or `pipx upgrade atrox`.

### From a wheel

Build the wheel from a checkout and install it as a tool:

```bash
git clone https://github.com/se4thvin/Atrox.git
cd Atrox
uv build                                          # dist/atrox-0.1.0-py3-none-any.whl
uv tool install dist/atrox-0.1.0-py3-none-any.whl
atrox --version
```

The release workflow attaches the same wheel (and the sdist) to each
[GitHub release](https://github.com/se4thvin/Atrox/releases); there is none until
v0.1.0 is tagged. A downloaded wheel installs the same way:
`uv tool install ./atrox-0.1.0-py3-none-any.whl`.

## From source

```bash
git clone https://github.com/se4thvin/Atrox.git
cd Atrox
uv sync                  # a .venv with ATROX and the development tools
uv run atrox --version
```

`uv run atrox ...` runs the checkout. To put that checkout on your `PATH` as
`atrox`, use `uv tool install --editable .`.

## Optional extras

| Extra | What it adds | Install |
|---|---|---|
| `tbench` | [Harbor](https://github.com/harbor-framework/harbor), to run Terminal-Bench (`atrox eval tbench`). Python 3.12+. Large dependency tree. | `uv tool install 'atrox[tbench]'`, or `uv sync --extra tbench` in a checkout |

## What gets installed where

- The package itself, including the sandbox's `Dockerfile` and compose files. The
  sandbox image is built from them the first time a session needs it (a few
  minutes, once).
- Nothing else until you run it. ATROX keeps its state under `~/.atrox/` (config,
  sessions, audit log, snapshots, trust records) and, per project, in `.agent/`
  (memory, progress, logs of spilled tool output). See [Memory](memory.md).

## Check the installation

```bash
atrox doctor
```

`doctor` checks the configuration, Docker, the sandbox image, the model server and the
model, the GPU, disk space, memory, instructions, skills, MCP servers, snapshots and
the audit log, and says what to fix. See [Troubleshooting](troubleshooting.md).

## Uninstall

```bash
atrox sandbox down             # in each project: remove its sandbox container
uv tool uninstall atrox        # or: pipx uninstall atrox
docker ps -a --filter name=atrox-sandbox       # containers left over (docker rm NAME)
docker volume ls --filter name=atrox-sandbox   # their package volumes (docker volume rm NAME)
docker image rm atrox-sandbox:latest
```

Remove `~/.atrox/` to delete sessions, the audit log and every setting, and `.agent/`
in a project to delete that project's memory.
