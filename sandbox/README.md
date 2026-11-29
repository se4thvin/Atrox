# The ATROX sandbox

This directory is the machine the agent works on: a Docker image with a normal
development toolchain, and the compose files that run it locked down. ATROX starts it
for you (`DockerBackend.ensure_running()` runs the same `docker compose` commands shown
here), but everything works by hand too.

| File | What it is |
|---|---|
| `Dockerfile` | Ubuntu 24.04 with Python 3 (pip, venv), Node.js + npm, build-essential, cmake, git, curl, wget, jq, ripgrep, zip/unzip, ffmpeg, and the small command-line tools agents reach for (`xxd`, `file`, `tree`, `less`, `bc`, `sqlite3`, `patch`, `rsync`, `ps`/`pkill`, `killall`, `lsof`). Runs as the non-root user `atrox` (uid 1000). |
| `compose.yaml` | The hardened container (`atrox-sandbox`), open network. |
| `compose.gpu.yaml` | Opt-in override: NVIDIA GPUs. |
| `compose.egress.yaml` + `egress/` | Opt-in override: all traffic through an allowlist proxy. |

## Quick start

```bash
cd sandbox
export ATROX_WORKSPACE=/path/to/your/project      # PowerShell: $env:ATROX_WORKSPACE = "C:/path/to/project"
docker compose -p atrox up -d                     # builds the image the first time
docker exec -it atrox-sandbox bash                # look around
docker compose -p atrox down                      # remove the container (keeps installed packages)
docker compose -p atrox down --volumes            # ...and delete the installed packages too
```

On Windows give the workspace with forward slashes (`C:/Users/me/project`).

## Modes

| Mode | Command | Config |
|---|---|---|
| Default: hardened, open internet | `docker compose -p atrox up -d` | `sandbox.network = "open"` |
| GPU | `docker compose -p atrox -f compose.yaml -f compose.gpu.yaml up -d` | `sandbox.gpu = true` |
| Allowlist egress | `docker compose -p atrox -f compose.yaml -f compose.egress.yaml --profile egress-proxy up -d` | `sandbox.network = "allowlist"` |
| No sandbox at all | (none: commands run on your machine) | `sandbox.backend = "host"` |

GPU and allowlist egress can be combined by passing both override files.

The **host backend** is not a mode of this container; it skips it. Commands then run
as you, with your files, credentials and network, and none of the limits below apply.
It has to be selected explicitly and is meant for people who know they want that.

## What the hardening does

| Setting | Effect |
|---|---|
| commands run as `atrox` (uid 1000) | Nothing runs as root. There is no `sudo`, and the image has no setuid programs. |
| idle process runs as `nobody` (uid 65534) | The agent cannot signal the container's init or keep-alive process: `kill -9 -1` or `pkill sleep` do not stop the container. |
| `read_only: true` | The root filesystem cannot be changed. Writable places are listed below. |
| `cap_drop: [ALL]` | No Linux capabilities, not even the Docker default set. |
| `no-new-privileges` | setuid binaries cannot raise privileges. |
| `pids_limit` | A fork bomb hits a ceiling (default 1024 processes and threads). ATROX notices a container that has run out of process slots and restarts it. |
| `mem_limit` = `memswap_limit` | Memory is capped (default 8 GiB, tmpfs included, no swap): a runaway process is killed inside the container instead of starving the host or the model server. |
| `cpus` | CPU is capped (ATROX default: half the host's cores). |
| `init: true` | A minimal init reaps finished background jobs. |
| no Docker socket, no host mounts except the workspace | The container cannot reach the host's Docker or files outside the project. |
| read-only mounts of host-executed files (guardrails on) | `.git/hooks`, `.git/config`, `.vscode`, `.github/workflows`, `.envrc`, `.atrox`, `.mcp.json`, `.claude` and the rest of the list in `docs/SECURITY.md`, plus the agent's memory files, are read-only inside the container when ATROX starts it with guardrails on, and the directories holding them (`.git`, `.github`, `.agent`) cannot be renamed. Only paths that exist at start are covered; `.git` is only partly protected (see `docs/SECURITY.md`). |

Writable places:

| Path | Backed by | Lifetime |
|---|---|---|
| `/workspace` | bind mount of `ATROX_WORKSPACE` | your project; permanent |
| `/home/atrox/.local` | named volume `home-local` | until `down --volumes` |
| `/tmp` | tmpfs, 2 GiB (`ATROX_TMP_SIZE`) | until the container stops |
| `/home/atrox/.cache` | tmpfs, 2 GiB (`ATROX_CACHE_SIZE`) | until the container stops |

Both tmpfs mounts allow executing files, because compilers and test runners need that.
They count against the container's memory limit, so keep their sizes well below it:
tmpfs contents cannot be reclaimed, and a container whose memory is full of them is
killed (and restarted by ATROX on the next command).

The network is **open by default**: the container can reach the internet and your LAN.
That is a deliberate default (see `docs/DESIGN.md` section 13); use the allowlist mode
when the agent handles untrusted content. Secrets are never put into the container.

This reduces what a hijacked agent can do; it is not a guarantee. A container shares
the host kernel. For a stronger boundary run it under gVisor (`runtime: runsc`) or in
a VM; `docs/SECURITY.md` has the threat model, the known limits and how to report a
vulnerability.

## Installing packages

The agent can install what it needs without root:

```bash
pip install requests          # as non-root this goes to ~/.local, same as: pip install --user requests
python3 -m venv .venv         # virtual environments work as usual
npm install -g typescript     # global npm packages go to ~/.local as well
npm install                   # project-local node_modules live in the workspace
```

`~/.local/bin` is on `PATH`. These installs live in the `home-local` volume, so they
survive restarts and `down`. Each container has its own volume, so by default
installs are per project.

**System packages cannot be installed at run time.** `apt-get install` needs root and
a writable root filesystem, and the container has neither. Add system packages to the
image instead: either edit the `apt-get install` list in `Dockerfile`, or keep your own
image on top of this one:

```dockerfile
FROM atrox-sandbox:latest
USER root
RUN apt-get update && apt-get install -y --no-install-recommends graphviz \
    && rm -rf /var/lib/apt/lists/*
USER atrox
```

Build it (`docker build -t my-sandbox .`) and set `sandbox.image = "my-sandbox"`
(or `ATROX_IMAGE=my-sandbox` when using compose by hand).

Because `$HOME` itself is read-only, tool configuration is redirected into
`~/.local` through the `XDG_*` variables; `git config --global` writes to
`~/.local/config/git/config`.

## GPU

`compose.gpu.yaml` reserves all NVIDIA GPUs for the container. It needs the NVIDIA
Container Toolkit on the host (version 1.17.8 or newer; older versions have known
container-escape bugs) or Docker Desktop with WSL 2 GPU support. Without the override
the container has no GPU access at all. The image contains no CUDA libraries; install
the Python wheels that bundle them (`pip install torch`), or build the image on a CUDA
base: `ATROX_BASE_IMAGE=nvidia/cuda:12.6.3-base-ubuntu24.04 docker compose -p atrox build`.

## Allowlist egress

With `compose.egress.yaml` and the `egress-proxy` profile:

* the sandbox is attached only to an internal network that has no route out;
* the one thing it can reach is a squid proxy (`atrox-sandbox-egress`), and
  `HTTP_PROXY` / `HTTPS_PROXY` point at it;
* the proxy allows the domains in `egress/allowlist.txt` (PyPI and npm by default)
  on ports 80 and 443 and refuses everything else. GitHub is in the file but
  commented out: it is also a place data can be *sent* to (pushes, gists, issues).
  Uncomment it if your work needs it (git over HTTPS, packages from GitHub URLs);
* private (RFC 1918), loopback, link-local and cloud-metadata addresses
  (`169.254.169.254`) are refused even if an allowed name resolves to them;
* every request is logged: `docker logs atrox-sandbox-egress`.

Edit `egress/allowlist.txt`, or point `ATROX_ALLOWLIST` at your own file, then restart
the proxy. Tools that ignore the proxy variables simply cannot connect. DNS names are
resolved by the proxy, not in the sandbox, and only HTTP(S) is possible: `git` over
SSH and other raw TCP protocols do not work in this mode.

## Variables

When ATROX starts the container it sets these from its configuration (the
`sandbox.*` keys); by hand you set them in the environment.

| Variable | Default | Meaning |
|---|---|---|
| `ATROX_WORKSPACE` | (required) | Host directory mounted at `/workspace`. |
| `ATROX_CONTAINER_NAME` | `atrox-sandbox` | Container name; the proxy is `<name>-egress`. |
| `ATROX_IMAGE` | `atrox-sandbox:latest` | Image tag to build and run. |
| `ATROX_BASE_IMAGE` | `ubuntu:24.04`, pinned by digest | Base image of the build. |
| `ATROX_PIDS_LIMIT` | `1024` | Process and thread limit (`sandbox.pids_limit`). |
| `ATROX_MEMORY_LIMIT` | `8g` | Memory limit, tmpfs included (`sandbox.memory_limit`). |
| `ATROX_CPUS` | `2` by hand; half the host's cores from ATROX | CPU limit (`sandbox.cpus`). |
| `ATROX_TMP_SIZE` / `ATROX_CACHE_SIZE` | `2g` | tmpfs sizes (`sandbox.tmp_size`, `sandbox.cache_size`). |
| `ATROX_ALLOWLIST` | `./egress/allowlist.txt` | Allowlist file for the proxy. |

Build arguments of the image: `BASE_IMAGE`, `NODE_VERSION` with `NODE_SHA256_AMD64` and
`NODE_SHA256_ARM64` (the tarball hashes; change all three together), `ATROX_UID`,
`ATROX_GID`.
On a Linux host where your uid is not 1000, build with your own uid so files the agent
creates in the workspace belong to you, and change the tmpfs `uid`/`gid` in
`compose.yaml` to match.

## How ATROX uses the container

* Commands run with `docker exec --user atrox`, wrapped in `timeout` *inside* the
  container, so a timeout kills the command and its children, not just the client.
  Afterwards anything still carrying the command's id is killed too. A process that
  detaches itself *and* wipes its environment (`env -i setsid ...`) escapes that
  clean-up; it stays inside the container and its limits.
* Commands longer than 16 KiB are written to a file in `/tmp/.atrox-exec/` first and
  run from there (Windows limits a command line to 32 767 characters).
* `put_file` / `get_file` resolve links inside the container and refuse a path that
  ends up outside `/workspace`.
* The container carries an `atrox.config` label (a digest of its configuration,
  including the guardrails mode and the protected paths found). When it no longer
  matches, ATROX stops the container and recreates it; jobs and `/tmp` are lost.
* If the container stops answering or runs out of process slots (a fork bomb), ATROX
  kills it from the host and starts it again on the next command. Background jobs
  and the contents of `/tmp` and `~/.cache` are lost when that happens.
* Background jobs are detached with `setsid` and keep their state in
  `/workspace/.agent/jobs/<id>/` (`command`, `pid`, `output`, `exit_code`), so they
  outlive the harness and are found again after a restart. Stopping the container
  ends them. With guardrails on, the end of an ATROX session kills every process of
  the agent's user in the container (seen from the host with `docker top`); the
  container keeps running.
* One container serves one workspace. By default ATROX names the container (and its
  compose project) `atrox-sandbox-<hash>`, where the hash is derived from the
  workspace path, so every project gets its own container, package volume and
  network. `docker ps --filter name=atrox-sandbox` lists them; remove one with
  `docker compose -p <name> down` (add `--volumes` to drop its packages).
* If you set `sandbox.container_name` yourself and two projects end up with the same
  name, ATROX refuses to take over a running container that was started for the
  other project; stop it first.
* The default command timeout (120 s) and the per-stream output cap (8 MiB) are
  `sandbox.default_timeout_s` and `sandbox.max_output_bytes`.

## Pinned images

The base image (`ubuntu:24.04`) and the proxy image (`ubuntu/squid`) are pinned by
digest, so a rebuild cannot silently pick up a different image. Pinned images do not
receive security updates on their own: refresh them from time to time with
`docker pull <image>`, copy the digest it prints into `Dockerfile` and `compose.yaml`
(the comments there mark the places), rebuild and re-run `uv run pytest --run-docker`.

The apt packages are not pinned to versions: they come from the Ubuntu archive at
build time, so adding a package to the list in `Dockerfile` (or rebuilding later)
changes the apt layer and everything after it, but not the base digest. Only a new
base image needs the digest replaced.
