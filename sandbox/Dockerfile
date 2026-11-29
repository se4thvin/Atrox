# syntax=docker/dockerfile:1
# The ATROX sandbox image: the machine the agent works on.
#
# Everything the agent runs happens in a container made from this image, as the
# unprivileged user `atrox`, with the hardening in compose.yaml (read-only root, no
# capabilities, no privilege escalation). See README.md in this directory.
#
# System packages cannot be installed at run time (no root, read-only root): add them
# to the apt list below, or extend this image with your own Dockerfile.

# The base is pinned by digest so a rebuild gives the same image. To update (do
# this regularly, it is how security fixes arrive): `docker pull ubuntu:24.04`,
# copy the digest it prints, replace it here and in compose.yaml, rebuild and
# re-run the docker tests.
ARG BASE_IMAGE=ubuntu:24.04@sha256:562111b88caa79c71391c0c4d3c2114a7d5c35915c20561fd893cb1e07929e6b
FROM ${BASE_IMAGE}

ARG NODE_VERSION=24.22.3
ARG ATROX_UID=1000
ARG ATROX_GID=1000

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        bash \
        bc \
        build-essential \
        ca-certificates \
        cmake \
        curl \
        ffmpeg \
        file \
        git \
        jq \
        less \
        lsof \
        openssh-client \
        patch \
        pkg-config \
        procps \
        psmisc \
        python3 \
        python3-dev \
        python3-pip \
        python3-venv \
        python-is-python3 \
        ripgrep \
        rsync \
        sqlite3 \
        tree \
        unzip \
        wget \
        xxd \
        xz-utils \
        zip \
    && rm -rf /var/lib/apt/lists/*

# Node.js: the official binary build, pinned and checked against the published SHA-256
# list (Ubuntu's own package is several major versions behind).
RUN set -eux; \
    arch="$(dpkg --print-architecture)"; \
    case "${arch}" in \
        amd64) node_arch=x64 ;; \
        arm64) node_arch=arm64 ;; \
        *) echo "unsupported architecture: ${arch}" >&2; exit 1 ;; \
    esac; \
    tarball="node-v${NODE_VERSION}-linux-${node_arch}.tar.xz"; \
    cd /tmp; \
    curl -fsSLO --retry 5 --retry-all-errors "https://nodejs.org/dist/v${NODE_VERSION}/${tarball}"; \
    curl -fsSLO --retry 5 --retry-all-errors "https://nodejs.org/dist/v${NODE_VERSION}/SHASUMS256.txt"; \
    grep " ${tarball}\$" SHASUMS256.txt | sha256sum -c -; \
    tar -xJf "${tarball}" -C /usr/local --strip-components=1 --no-same-owner \
        --exclude="*/CHANGELOG.md" --exclude="*/README.md" --exclude="*/LICENSE"; \
    rm -f "${tarball}" SHASUMS256.txt; \
    node --version; \
    npm --version

# The non-root user. Ubuntu 24.04 ships a default `ubuntu` user with uid 1000; remove
# it so `atrox` can take that uid (it matches the first user on most Linux hosts, which
# keeps files in the bind-mounted workspace owned by the person running ATROX).
RUN set -eux; \
    if id ubuntu >/dev/null 2>&1; then userdel --remove ubuntu; fi; \
    groupadd --gid "${ATROX_GID}" atrox; \
    useradd --uid "${ATROX_UID}" --gid "${ATROX_GID}" --create-home --shell /bin/bash atrox; \
    mkdir -p /workspace; \
    chown atrox:atrox /workspace; \
    # No setuid/setgid programs: nothing in the image can raise privileges, also
    # when it is run without the compose file's no-new-privileges.
    find / -xdev -perm /6000 -type f -exec chmod a-s {} +

# Package installs without root:
#  * pip: Ubuntu marks the system Python as externally managed; allow user-level
#    installs. As a non-root user pip then installs into ~/.local on its own, and
#    virtual environments are unaffected.
#  * npm: global installs go to ~/.local as well (NPM_CONFIG_PREFIX below).
#  * git: the workspace is a bind mount whose owner may differ from uid 1000.
RUN printf '[global]\nbreak-system-packages = true\ndisable-pip-version-check = true\n' > /etc/pip.conf \
    && git config --system --add safe.directory '*'

ENV HOME=/home/atrox \
    PATH=/home/atrox/.local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    NPM_CONFIG_PREFIX=/home/atrox/.local \
    NPM_CONFIG_CACHE=/home/atrox/.cache/npm \
    NPM_CONFIG_UPDATE_NOTIFIER=false \
    XDG_CACHE_HOME=/home/atrox/.cache \
    XDG_CONFIG_HOME=/home/atrox/.local/config \
    XDG_DATA_HOME=/home/atrox/.local/share \
    XDG_STATE_HOME=/home/atrox/.local/state \
    HISTFILE=/dev/null

USER atrox

# ~/.local is a named volume and ~/.cache a tmpfs in compose.yaml; create both here so
# the volume starts with the right owner and layout, and so the image also works when
# run without compose. With a read-only root these two are the only writable places
# under $HOME, so tool configuration is pointed into ~/.local (XDG variables above);
# the empty git config makes `git config --global` write there instead of ~/.gitconfig.
RUN mkdir -p \
        /home/atrox/.cache \
        /home/atrox/.local/bin \
        /home/atrox/.local/lib \
        /home/atrox/.local/share \
        /home/atrox/.local/state \
        /home/atrox/.local/config/git \
    && touch /home/atrox/.local/config/git/config

WORKDIR /workspace

# The container idles; the harness runs everything through `docker exec`.
CMD ["sleep", "infinity"]
