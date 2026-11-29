# Self-hosted Actions runner: deliberately minimal, deliberately empty.
#
# Written rather than pulled from a third party because the whole point of this
# image is that its contents are auditable. It is the sandbox standing between a
# **public** repository's workflow code and a host that holds the production SSH
# key and a live `.env`.
#
# What is absent is the design:
#   * no docker CLI and no socket — a job cannot reach the host daemon, which also
#     means workflow `services:` do not work here (see README.md);
#   * no mount of `~/.ssh`, `.env`, or the project directory — the job clones the
#     repository itself, like any hosted runner;
#   * an unprivileged user, not in the docker group;
#   * `--ephemeral`: one job per container, then the runner unregisters.
FROM ubuntu:24.04@sha256:73b999393d07f2bf65a40373778a44dc9a6d54ad7718d29247d8ff9413c4d6a8

# Kept current deliberately, because entrypoint.sh passes `--disableupdate`.
# A container that lives for one job has nothing to gain from self-updating and
# a great deal to lose: 2.321.0 downloaded and unpacked 2.336.0 into its own
# tmpfs mid-job, filled it, and died writing its log —
# "No space left on device: _diag/Runner_....log", exit 134.
#
# The supervisor checks the official release before registration and supplies
# RUNNER_VERSION to the build. The default below is a reproducible baseline.
ENV DEBIAN_FRONTEND=noninteractive

# Only what the static gates need.
# `libicu74` and `libssl3` are the runner's own .NET 6 dependencies. Installed
# here explicitly rather than left to `bin/installdependencies.sh`, which runs
# later in this file — after the apt lists have been removed — and therefore
# cannot install anything. The container built cleanly and then refused to start
# with "Libicu's dependencies is missing for Dotnet Core 6.0", which is the kind
# of defect only launching it finds.
#
# `xz-utils` because `actions/setup-node` unpacks Node into the tool cache from a
# `.tar.xz` on some download paths; without `xz`, tar fails before npm starts.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl git jq xz-utils \
        libicu74 libssl3 \
        python3.12 python3.12-venv python3-pip \
    && rm -rf /var/lib/apt/lists/*

# npm's cache must live on a writable volume. Its default is `~/.npm`, which is
# on the read-only root filesystem, so every `npm ci` here died with a bare
# "npm error enoent" (and could not even write its own log). That one default
# is what kept the frontend, MCP and wizard suites off this runner: with the
# cache on the `.cache` volume, the same `npm ci` installs in seconds.
# `actions/setup-node`'s `cache: npm` asks npm for this path, so it follows.
ENV npm_config_cache=/home/runner/.cache/npm

# `uv`, pinned, because CI must install the way `run-tests.sh` does. The previous
# workflow pip-installed a hand-picked subset (`ruff pytest pyyaml`) and could
# never have worked: `tests/conftest.py` imports `routes._deps`, which imports the
# whole FastAPI app, so even the "pure-parse" gates need the project's real
# dependencies. Chasing that subset went dotenv -> sqlalchemy -> alembic ->
# fastapi -> ... which is the hand-listing that caused it.
#
# From PyPI at a pinned version rather than the vendor's curl|sh installer, so the
# image stays auditable.
RUN pip install --no-cache-dir --break-system-packages uv==0.12.0

RUN useradd -m -u 10001 -s /bin/bash runner

# `config.sh` writes its registration material — `.credentials`,
# `.credentials_rsaparams`, `.runner`, `.env`, `.path` — into the runner's *own*
# directory, which `--read-only` refuses. The container reported "Connected to
# GitHub" and then died on `.credentials_rsaparams`, relaunched, and repeated: a
# crash loop that minted a fresh registration token every few seconds while never
# running a job, and reported zero registered runners throughout.
#
# So run-runner.sh mounts an anonymous volume over this directory. Docker
# populates such a volume from the image content beneath it, ownership included,
# so the runner simply arrives writable — no copy step, and nothing to keep in
# sync. `docker run --rm` deletes the volume with the container, which is what
# keeps the one-job-then-gone guarantee intact.
#
# A volume rather than a tmpfs because this unpacks to 674 MB: 2.336.0 bundles
# node24 with per-architecture OpenSSL headers. Holding that in RAM would take a
# fifth of this host, and the host runs the dev pool.
ARG RUNNER_VERSION=2.338.2
RUN arch="$(dpkg --print-architecture)" \
    && case "$arch" in \
         amd64) rarch=x64 ;; \
         arm64) rarch=arm64 ;; \
         *) echo "unsupported architecture: $arch" >&2; exit 1 ;; \
       esac \
    && mkdir -p /home/runner/actions-runner /home/runner/_work /home/runner/.cache \
    && curl -fsSL -o /tmp/runner.tar.gz \
        "https://github.com/actions/runner/releases/download/v${RUNNER_VERSION}/actions-runner-linux-${rarch}-${RUNNER_VERSION}.tar.gz" \
    && tar xzf /tmp/runner.tar.gz -C /home/runner/actions-runner \
    && rm /tmp/runner.tar.gz \
    && chown -R runner:runner /home/runner

LABEL ca.xcelsior.runner.version=${RUNNER_VERSION}

USER runner
WORKDIR /home/runner/actions-runner
COPY --chown=runner:runner entrypoint.sh /home/runner/entrypoint.sh
ENTRYPOINT ["/home/runner/entrypoint.sh"]
