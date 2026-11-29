# syntax=docker/dockerfile:1.7
#
# The PLN HTTP API (pln_chat/api.py) with the PeTTa runtime and POST /atlas/rank, for a Linux host.
#
#   docker compose -f deploy/docker-compose.yml build        # context is the repository root
#   docker build -f deploy/Dockerfile -t pln-longevity:local .
#
# Four stages: SWI-Prolog from a pinned source release, the Python environment (janus-swi compiles against that
# SWI-Prolog), the application tree (pinned PeTTa checkout, DrugAge build, secrets scrubbed), and the runtime image,
# which holds no compiler, no git and no file the build context did not need. Nothing secret is copied: keys reach the
# container at run time (deploy/README.md, "Keys"). See deploy/README.md for what this image does and does not cover.

# Pin by digest for a reproducible build: `docker buildx imagetools inspect python:3.12.10-slim-bookworm`, then
# --build-arg PYTHON_IMAGE=python:3.12.10-slim-bookworm@sha256:<digest>. 3.12.10 is the interpreter the test suite
# and every measurement in pln_chat/API.md were taken with.
ARG PYTHON_IMAGE=python:3.12.10-slim-bookworm

# ── 1. SWI-Prolog ────────────────────────────────────────────────────────────────────────────────────────────────
# PeTTa needs SWI-Prolog >= 9.3 (its README); Debian bookworm ships 9.0.4, so it is built from the source release.
# 10.0.2 is the version every PeTTa measurement in this repository was taken with (Homebrew, the development Mac).
FROM ${PYTHON_IMAGE} AS swipl
ARG SWIPL_VERSION=10.0.2
# The release's SHA-256. swi-prolog.org publishes none for source tarballs, so compute it once on a trusted machine
# (`curl -fsSLO https://www.swi-prolog.org/download/stable/src/swipl-10.0.2.tar.gz && sha256sum swipl-10.0.2.tar.gz`)
# and pass it; the build then refuses any other bytes. Empty: the build warns and goes on (TLS is the only check).
ARG SWIPL_SHA256=
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      build-essential cmake ninja-build pkg-config ca-certificates curl \
      libgmp-dev libssl-dev zlib1g-dev libpcre2-dev libedit-dev libncurses-dev libyaml-dev libarchive-dev \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /build
RUN curl -fsSLo swipl.tar.gz "https://www.swi-prolog.org/download/stable/src/swipl-${SWIPL_VERSION}.tar.gz" \
 && if [ -n "${SWIPL_SHA256}" ]; then echo "${SWIPL_SHA256}  swipl.tar.gz" | sha256sum -c -; \
    else echo "WARNING: SWIPL_SHA256 not given; swipl-${SWIPL_VERSION}.tar.gz is not checksum-verified" >&2; fi \
 && tar xzf swipl.tar.gz && rm swipl.tar.gz
# No X11/Java/ODBC/BDB packages and no documentation; janus (packages/swipy) is built against this image's Python.
# USE_TCMALLOC=OFF: tcmalloc reserves address space its own way, and the child's RLIMIT_AS slack (1 GB, measured
# against glibc malloc's arenas) was not sized for it.
RUN cmake -S "swipl-${SWIPL_VERSION}" -B build -G Ninja \
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/opt/swipl \
      -DSWIPL_PACKAGES_X=OFF -DSWIPL_PACKAGES_JAVA=OFF -DSWIPL_PACKAGES_ODBC=OFF -DSWIPL_PACKAGES_BDB=OFF \
      -DSWIPL_PACKAGES_QT=OFF -DINSTALL_DOCUMENTATION=OFF -DBUILD_TESTING=OFF -DUSE_TCMALLOC=OFF \
      -DPython_EXECUTABLE=/usr/local/bin/python3 -DPython3_EXECUTABLE=/usr/local/bin/python3 \
 && cmake --build build \
 && cmake --install build \
 && rm -rf build "swipl-${SWIPL_VERSION}"
# Fail the build here, not at the first request, if a library PeTTa's src/*.pl loads did not get built.
RUN /opt/swipl/bin/swipl --version \
 && /opt/swipl/bin/swipl -q -g "use_module(library(janus)),use_module(library(pcre)),use_module(library(sha)),use_module(library(process)),use_module(library(filesex)),use_module(library(clpfd)),use_module(library(fastrw)),halt" -t "halt(1)"

# ── 2. Python environment ────────────────────────────────────────────────────────────────────────────────────────
FROM ${PYTHON_IMAGE} AS pyenv
RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential libgmp10 libssl3 zlib1g libpcre2-8-0 libedit2 \
      libncursesw6 libyaml-0-2 libarchive13 \
 && rm -rf /var/lib/apt/lists/*
COPY --from=swipl /opt/swipl /opt/swipl
ENV PATH=/opt/swipl/bin:$PATH
RUN dirname "$(find /opt/swipl -name 'libswipl.so*' | head -n 1)" > /etc/ld.so.conf.d/swipl.conf && ldconfig
COPY pln_chat/requirements.txt pln_chat/requirements-petta.txt /tmp/req/
COPY deploy/constraints.txt /tmp/req/constraints.txt
# janus-swi has no Linux wheel: pip compiles it here against /opt/swipl (found through `swipl` on PATH).
RUN python -m venv /opt/venv \
 && /opt/venv/bin/pip install --no-cache-dir --upgrade pip==25.1.1 \
 && /opt/venv/bin/pip install --no-cache-dir -c /tmp/req/constraints.txt \
      -r /tmp/req/requirements.txt -r /tmp/req/requirements-petta.txt \
 && /opt/venv/bin/python -c "import janus_swi, hyperon, fastapi, uvicorn, pandas; print('python deps ok')"

# ── 3. Application tree ──────────────────────────────────────────────────────────────────────────────────────────
FROM pyenv AS app
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates && rm -rf /var/lib/apt/lists/*
WORKDIR /src
# Explicit paths only (never `COPY . .`): no .env, no .git, no logs, no local .petta or build/ from the host.
COPY pln_chat/ pln_chat/
COPY vendor/ vendor/
COPY *.metta ./
# The committed data the code reads (gene_index reads the zips in memory; nothing is extracted into data/ at run time).
COPY data/drugage/dataset.zip data/drugage/dataset.zip
COPY data/cellage/cellAge.zip data/cellage/cellSignatures.zip data/cellage/
COPY data/genage/human_genes.zip data/genage/models_genes.zip data/genage/
COPY data/atlas/ data/atlas/
COPY data/linage2/ data/linage2/
COPY drugage_etl.py ./
COPY scripts/setup_petta.sh scripts/setup_petta.sh
COPY deploy/memory_probe.py deploy/linux_memory_test.sh deploy/entrypoint.sh deploy/
# Belt and braces for a context without deploy/Dockerfile.dockerignore: this stage's layers never reach the runtime
# image (it copies the cleaned tree), so a stray pln_chat/.env or log removed here is not in any shipped layer.
RUN rm -rf pln_chat/.env pln_chat/logs pln_chat/ontology/metta_files \
 && find . -name '__pycache__' -prune -exec rm -rf {} + \
 && mkdir -p pln_chat/logs build
# PeTTa (and patham9's PLN under it) at the commits scripts/setup_petta.sh pins. The .git directories are dropped
# after the commit is recorded: the runtime needs the files, not the history.
RUN sh scripts/setup_petta.sh \
 && git -C .petta/PeTTa rev-parse HEAD > .petta/PeTTa/PINNED_COMMIT \
 && git -C .petta/PeTTa/repos/PLN rev-parse HEAD > .petta/PeTTa/repos/PLN/PINNED_COMMIT \
 && rm -rf .petta/PLN-trueagi .petta/PeTTa/.git .petta/PeTTa/repos/PLN/.git
# The DrugAge build POST /atlas/rank reads its candidates' rows from (git-ignored, so generated here, never copied).
RUN /opt/venv/bin/python -m zipfile -e data/drugage/dataset.zip /tmp/drugage \
 && /opt/venv/bin/python drugage_etl.py --input /tmp/drugage/drugage.csv --output build/drugage_etl.metta \
 && rm -rf /tmp/drugage \
 && test -s build/drugage_etl.metta
RUN /opt/venv/bin/python -m compileall -q pln_chat deploy/memory_probe.py >/dev/null

# ── 4. Runtime ───────────────────────────────────────────────────────────────────────────────────────────────────
FROM ${PYTHON_IMAGE} AS runtime
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgmp10 libssl3 zlib1g libpcre2-8-0 libedit2 libncursesw6 \
      libyaml-0-2 libarchive13 \
 && rm -rf /var/lib/apt/lists/* \
 && groupadd --system --gid 10001 pln \
 && useradd --system --uid 10001 --gid pln --home-dir /nonexistent --no-create-home --shell /usr/sbin/nologin pln
COPY --from=swipl /opt/swipl /opt/swipl
COPY --from=pyenv /opt/venv /opt/venv
COPY --from=pyenv /etc/ld.so.conf.d/swipl.conf /etc/ld.so.conf.d/swipl.conf
RUN ldconfig
# Owned by root and not writable by the service user: the code, the curated .metta layers, PeTTa and the build.
COPY --from=app --chown=root:root /src /app
RUN chmod 0755 /app/deploy/entrypoint.sh /app/deploy/linux_memory_test.sh \
 && install -d -o pln -g pln -m 0700 /app/pln_chat/logs
ENV PATH=/opt/venv/bin:/opt/swipl/bin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    SWI_HOME_DIR=/opt/swipl/lib/swipl \
    PETTA_HOME=/app/.petta/PeTTa \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HOME=/tmp/home \
    XDG_CACHE_HOME=/tmp/cache \
    HF_HOME=/tmp/cache/hf \
    GRADIO_ANALYTICS_ENABLED=False \
    GRADIO_TEMP_DIR=/tmp/gradio \
    PLN_API_HOST=0.0.0.0 \
    PLN_API_PORT=8000 \
    PLN_CORS_ORIGINS= \
    PLN_FORWARDED_ALLOW_IPS= \
    PLN_RUNTIME=hyperon \
    PLN_WORKER_POOL_SIZE=2 \
    PETTA_MEMORY_LIMIT_MB=512 \
    PLN_QUERY_TIMEOUT_SECONDS=60
WORKDIR /app/pln_chat
USER pln:pln
EXPOSE 8000
# /health is open without a key by design (api.py `_OPEN_PATHS`), so the probe needs no secret.
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
  CMD ["python", "-c", "import json,os,sys,urllib.request; r=urllib.request.urlopen('http://127.0.0.1:%s/health' % os.environ.get('PLN_API_PORT','8000'), timeout=8); sys.exit(0 if json.load(r).get('status') == 'ok' else 1)"]
ENTRYPOINT ["/app/deploy/entrypoint.sh"]
CMD ["python", "api.py"]
