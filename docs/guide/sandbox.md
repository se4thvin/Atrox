# Sandbox

Every command the agent runs (`bash`, and the file tools' reads and writes) goes
through one sandbox backend. You choose it in **your** config, the environment or
on the command line; no project file can choose it.

| Backend | What it is | Choose it with |
|---|---|---|
| `docker` (default) | A hardened container per project: non-root user, read-only root file system, no capabilities, only the workspace mounted, limits on processes, memory and CPU. | `sandbox.backend = "docker"` |
| `host` | Commands run on your machine, as you, with your files, credentials and network. No isolation. | `--sandbox host` or `sandbox.backend = "host"` |

The image and compose files ship with ATROX (they are the repository's
[`sandbox/`](../../sandbox/README.md) directory). ATROX builds the image the first
time it needs it and starts the container on demand.

## Managing the container

```bash
atrox sandbox up          # create and start this project's container (--build: rebuild the image first)
atrox sandbox status
atrox sandbox shell       # a shell inside, as the agent's user
atrox sandbox down        # remove the container (installed packages are kept in a volume)
```

Each workspace gets its own container, `atrox-sandbox-<hash of the path>`, with its
own package volume and network: `docker ps --filter name=atrox-sandbox` lists them.

The container keeps running after a session or an `atrox -p` run ends, so the next
one in that project starts without waiting for it; an idle container uses little
memory. It stays until `atrox sandbox down`, and its package volume stays after that
until `atrox sandbox down --volumes`. `atrox gc` does not remove containers, volumes
or networks. For a project you are done with, run `atrox sandbox down --volumes`
there. A run that crashed can leave a volume or network without a container;
`docker volume ls --filter name=atrox-sandbox` and
`docker network ls --filter name=atrox-sandbox` show them, and `docker volume rm` and
`docker network rm` remove them.

Inside, the project is `/workspace`. The agent can `pip install`, `npm install -g`
and create virtual environments (they go to `~/.local`, a volume that survives
restarts); it cannot `apt-get install`, because nothing runs as root. To add system
packages, build your own image on top and set `sandbox.image`
([how](../../sandbox/README.md#installing-packages)).

Limits (`sandbox.pids_limit`, `memory_limit`, `cpus`, `tmp_size`, `cache_size`,
`default_timeout_s`) are in the [reference](config-reference.md#sandbox). When the
configuration of a running container no longer matches, ATROX recreates it, and
`/tmp` is lost then. One exception: a goal's work session may keep the container
while the job the goal waits for still runs, if the only change is new protected paths
to mount read-only, for at most `sandbox.stale_keep_max_s` (default 2 hours). Any other
change recreates it, and the goal is told its job was lost. See
[SECURITY.md](../SECURITY.md).

## Network

| `sandbox.network` | Effect |
|---|---|
| `open` (default) | The container reaches the internet and your LAN. |
| `allowlist` | All traffic goes through a logging proxy that allows only the domains in its allowlist (PyPI and npm by default) and refuses private, loopback, link-local and cloud-metadata addresses. Only HTTP(S) works. |

```toml
# ~/.atrox/config.toml
[sandbox]
network = "allowlist"
```

The allowlist is `egress/allowlist.txt` of the sandbox assets; to use your own,
see the [sandbox README](../../sandbox/README.md#allowlist-egress). Every request is
logged: `docker logs atrox-sandbox-<hash>-egress`. With allowlist mode on, a new
network domain is an always-ask action.

Use `allowlist` when the agent handles content you did not write (issues, web pages,
third-party repositories): it is the main thing that stops a hijacked agent from
sending your code somewhere.

## GPU

```toml
[sandbox]
gpu = true
```

gives the container all NVIDIA GPUs. It needs the NVIDIA Container Toolkit 1.17.8 or
newer on Linux (older versions have known container-escape bugs), or Docker Desktop
with WSL 2 GPU support on Windows. The image has no CUDA libraries; install wheels
that bundle them (`pip install torch`) or build on a CUDA base image
([details](../../sandbox/README.md#gpu)). The model server does not need this: it
runs on the host.

## The host backend

`--sandbox host` is for people who know they want it: a container you already run
ATROX in, a machine you can wipe, or a task that needs the host's tools. What
changes:

- Nothing contains the model. Your files, credentials, SSH keys and network are all
  reachable.
- **Shell commands ask** before they run (in the container they run without asking),
  and `allow` rules for `bash` are stricter: no redirections, no values the shell
  works out (`$VAR`, `$(...)`, globs).
- The `explore` helper gets no shell at all.

`--no-guardrails` does **not** select the host backend; the two are separate
decisions.

## Hardening, and its limits

What the container does and does not protect against, how it was verified, and how
to run it under gVisor or in a VM for a stronger boundary is in
[SECURITY.md](../SECURITY.md). In short: it shares the host kernel; it reduces what a
hijacked agent can do, it is not a guarantee.

### Windows: keep the project near the drive

Docker Desktop cannot share a host path
with more than 16 names below the drive with the agent's uid 1000 (`Input/output
error`). The sandbox therefore refuses to start for a workspace more than 14 folders
below the drive with guardrails on (its read-only `.git/hooks` and `.agent/notes`
mounts lie 2 deeper), or 16 with them off, and `atrox doctor` says so; see
[troubleshooting](troubleshooting.md).
