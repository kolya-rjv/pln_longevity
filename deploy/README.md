# Deploying the PLN API on Linux

This directory packages the HTTP API (`pln_chat/api.py`), with the PeTTa runtime and `POST /atlas/rank`, for a Linux
host. It adds the protections the 2026-11 security review asked for before outside callers are let in:

- a **pool-level memory cap**: the container's `mem_limit` or the unit's `MemoryMax=`. `PETTA_MEMORY_LIMIT_MB` bounds
  each PeTTa child, but N concurrent children can still use N times it;
- a **Linux test of the per-child `RLIMIT_AS` wall**, which had never run against a Linux kernel (`linux_memory_test.sh`);
- **safe defaults**: API keys required, CORS closed, proxy headers ignored, loopback-only publishing.

| file | what it is |
|---|---|
| `Dockerfile` | four stages: SWI-Prolog 10.0.2 built from source, the venv (janus-swi compiled against it), the app tree (PeTTa pinned by `scripts/setup_petta.sh`, `build/drugage_etl.metta` generated, secrets scrubbed), and a runtime image with no compiler or git that runs as uid 10001 |
| `Dockerfile.dockerignore` | BuildKit's ignore file for this Dockerfile (the context is the repo root) |
| `docker-compose.yml` | memory, pids and CPU caps, read-only root, tmpfs, `cap_drop: [ALL]`, `no-new-privileges`, keys as a secret |
| `entrypoint.sh` | reads `*_FILE` secrets into the environment and refuses to start without an API key, or with one shorter than 24 characters |
| `constraints.txt` | exact pip versions, taken from the development venv the suite runs in |
| `systemd/pln-longevity.service`, `systemd/pln.env.example` | the systemd alternative to the container |
| `linux_memory_test.sh`, `memory_probe.py` | the memory test (PASS/FAIL lines) |
| `secrets/` | key files for compose. Git-ignored: never commit one |

## Build and run (Docker)

Run these from the repository root. Docker Compose v2 and BuildKit are required.

```bash
install -m 0700 -d deploy/secrets
openssl rand -base64 32 > deploy/secrets/api_keys            # one key per line
sudo chown 10001:10001 deploy/secrets/api_keys && sudo chmod 0400 deploy/secrets/api_keys
docker compose -f deploy/docker-compose.yml build             # 10-20 min the first time: SWI-Prolog compiles
docker compose -f deploy/docker-compose.yml up -d
curl -s http://127.0.0.1:8000/health                          # open without a key, by design
curl -s -H "X-API-Key: $(sudo head -n1 deploy/secrets/api_keys)" -H 'Content-Type: application/json' \
     -d '{"disease":"Cardiovascular disease including congestive cardiac failure","sex":"M","pc_groups":["PC1M"]}' \
     http://127.0.0.1:8000/atlas/rank
```

Compose bind-mounts a file secret with the file's own owner and mode, so the key file must be readable by uid 10001,
the user the container runs as. If the file belongs to someone else, the entrypoint stops with "not a readable file".

The port is published on `127.0.0.1` only. Put a TLS-terminating reverse proxy in front of it. If that proxy
**overwrites** `X-Forwarded-For` and is the only way in, set `PLN_FORWARDED_ALLOW_IPS` to the proxy's address as the
container sees it. Leave it empty otherwise: then every caller shares the proxy's address in the rate limit and the
log, but no caller can choose its own.

Reproducible build: pin the base image by digest
(`--build-arg PYTHON_IMAGE=python:3.12.10-slim-bookworm@sha256:...`) and pass `SWIPL_SHA256`. swi-prolog.org publishes
no checksum for source tarballs, so compute it once on a trusted machine and put it in `deploy/.env`
(`SWIPL_SHA256=...`). Without it the build prints a warning, and TLS is the only check on the tarball.

The image runs `python api.py`, the API-only listener. The Gradio UI (`python server.py` / `app.py`) cannot send
`X-API-Key`, so a locked deployment cannot use it. It is not wired here.

## Environment

The image and the compose file set these. The service reads every name in `pln_chat/config.py`, except
`PETTA_MEMORY_LIMIT_MB` (`core/metta_runtime.py`). The other rows are read by the entrypoint, the probe, compose or a
library, as marked.

| variable | here | service default | meaning |
|---|---|---|---|
| `PLN_API_KEYS_FILE` | `/run/secrets/pln_api_keys` | — | entrypoint: file of API keys (one per line) → `PLN_API_KEYS`. Also `PLN_OPERATOR_KEYS_FILE`, `OPENAI_API_KEY_FILE` |
| `PLN_API_KEYS` / `PLN_API_KEY` | from the file | unset (open) | every route but `/health`, `/docs`, `/redoc`, `/openapi.json` needs `X-API-Key` |
| `PLN_ALLOW_NO_API_KEY` | unset | — | entrypoint: `1` starts with no key at all (open API). Off: the container refuses to start |
| `PLN_OPERATOR_KEYS` | unset | unset | operator keys for the ontology write routes. With API keys set and none of these, writes are 403 |
| `PLN_ALLOW_CURATED_WRITES` | `0` | `0` | writes to curated `.metta` files (the root filesystem is read-only anyway) |
| `PLN_CORS_ORIGINS` | empty | empty | browser origins allowed cross-origin; empty = none. The entrypoint warns on `*` |
| `PLN_FORWARDED_ALLOW_IPS` | empty | empty | peers trusted for `X-Forwarded-For`; empty = uvicorn ignores the header |
| `PLN_RATE_LIMIT_PER_MINUTE` | `60` | `0` | per-address courtesy limit (not a security control; see `core/rate_limit.py`) |
| `PLN_API_HOST` / `PLN_API_PORT` | `0.0.0.0` / `8000` | same | the listener inside the container (published on host loopback only) |
| `PLN_RUNTIME` | `hyperon` | `hyperon` | engine for every route except `/atlas/rank`, which always runs on PeTTa |
| `PLN_WORKER_POOL_SIZE` | `2` | `2` | concurrent query processes, so concurrent PeTTa children. **Part of the memory arithmetic** |
| `PETTA_MEMORY_LIMIT_MB` | `512` | `512` | per-child memory limit (watchdog everywhere, plus `RLIMIT_AS` on Linux). **Part of the memory arithmetic** |
| `PETTA_STACK_LIMIT_MB` | `2048` | `2048` | SWI-Prolog stack limit; does NOT bound memory |
| `PLN_QUERY_TIMEOUT_SECONDS` | `60` | `60` | per-request budget; the worker is SIGKILLed past it |
| `PLN_MAX_INFLIGHT_QUERIES` | `8` | `0` (=4×pool) | queued + running before `503 pln_overloaded` |
| `PLN_MAX_REQUEST_BYTES` / `PLN_LOG_BODY_MAX_BYTES` | 2 MiB / 16 KiB | same | body cap; how much of a body reaches the log |
| `PETTA_HOME` | `/app/.petta/PeTTa` | `<repo>/.petta/PeTTa` | the pinned PeTTa checkout |
| `ATLAS_AUDIT_LOOKUP` | `online` | `online` | `/atlas/rank` audit mode: may a candidate name the knowledge base does not record be looked up (`online`), only read from answers already kept (`cache`), or never (`off`). `online` makes OUTBOUND https requests to seven public hosts (ChEMBL, UniProt, RxNav, openFDA, ClinicalTrials.gov, MeSH, PubMed; `pln_chat/API.md`, "The atlas ranker"): set `off` on a host with no egress, or where no caller-chosen text may leave it |
| `ATLAS_AUDIT_CACHE_DIR` | `/tmp/atlas_audit_cache` | `<system temp>/pln_atlas_audit_cache` | where lookup answers are kept (on the `/tmp` tmpfs here: lost on restart, counted in its 256 MB) |
| `ATLAS_AUDIT_BUDGET_S` / `ATLAS_AUDIT_MAX_LOOKUPS` | `20` / `30` | same | seconds all the lookups of one request may take; names looked up per request |
| `PLN_DEPLOY_PARENT_BUDGET_MB` | `768` | — | probe: the parent's share in the pool-cap check |
| `PLN_MEM_LIMIT`, `PLN_CPUS`, `PLN_PUBLISH_PORT`, `SWIPL_SHA256` | `3072m`, `2.0`, `8000`, empty | — | compose interpolation only (`deploy/.env`) |
| `GRADIO_ANALYTICS_ENABLED`, `HOME`, `XDG_CACHE_HOME`, `HF_HOME`, `GRADIO_TEMP_DIR` | `False`, `/tmp/...` | — | libraries: no telemetry calls, and caches on the tmpfs |

## Memory

The parent forks one worker per running query (`core/executor.py`, at most `PLN_WORKER_POOL_SIZE` at once). A query
that runs PeTTa forks one child from that worker. The child's growth is bounded by `PETTA_MEMORY_LIMIT_MB`. On Linux,
the fork's copy-on-write pages are charged to the cgroup once, not once per process.

```
parent (uvicorn + api.py)                       budget   768 MB   measured idle: 180 MB for the heavier combined
                                                                  app (Gradio included), Mac, 2026-11-29
per query slot:
  PeTTa child growth (PETTA_MEMORY_LIMIT_MB)             512 MB   includes janus + PeTTa's own 30-60 MB
  watchdog overshoot (5 ms sampling)                      64 MB   "some tens of MB" past the limit
  the worker fork's own private pages                    256 MB
                                                         ------
                                                         832 MB x PLN_WORKER_POOL_SIZE 2 = 1664 MB
tmpfs charged to the same cgroup (/tmp 256 + logs 64)    320 MB
                                                        -------
total                                                   2752 MB  <=  mem_limit / MemoryMax 3072 MB (320 MB headroom)
```

The general rule is `mem_limit >= 768 + PLN_WORKER_POOL_SIZE × (PETTA_MEMORY_LIMIT_MB + 320) + 320` (MB). Pool 4 at 512
needs 4416 MB, so `PLN_MEM_LIMIT=4608m`. Pool 2 at 1024 needs 3776 MB. `memswap_limit` equals `mem_limit` (no swap),
otherwise the cap leaks into swap. `deploy/memory_probe.py`'s `pool-cap` check reads the cgroup's `memory.max` and
applies the same formula.

What each layer does when something grows:

1. **The watchdog** (every platform) ends a PeTTa child whose peak RSS has grown past the limit. The request gets
   `502 runtime_error` ("used more than N MB"), and the worker and the parent keep running.
2. **`RLIMIT_AS`** (Linux only) makes the kernel refuse a child's allocation past its address space at preparation +
   the limit + 1 GB. This catches a single allocation the 5 ms sampler misses. Until the wall stops such a child, its
   RSS can reach about the limit + 1 GB, more than the 832 MB slot above. Two of them at once can exceed the
   arithmetic. When that happens, layer 3 decides.
3. **The cgroup cap** is the bound on everything: N children, the workers, and hyperon. Past it, the kernel OOM-kills
   a process **inside this container**, normally the largest one (the runaway child or worker), and the rest of the
   host is untouched. The API process can die too if it is the largest process. With `restart: unless-stopped` or
   `Restart=on-failure` it comes back.

**Hyperon has no per-process limit.** Under `PLN_RUNTIME=hyperon` (the default for every route except `/atlas/rank`),
a query runs in its worker, and only the deadline (60 s) and the cgroup bound it. A divergent recursion was measured at
3.7 GB in two minutes, so one bad hyperon query can reach the cap within its deadline and trigger an OOM kill.
`PLN_RUNTIME=petta` moves every query into a bounded child, but it changes the engine for all routes: do it only after
the suite passes with it.

## The Linux memory test

```bash
docker compose -f deploy/docker-compose.yml exec pln /app/deploy/linux_memory_test.sh     # in the container
PYTHON=/opt/pln-longevity/.venv/bin/python /opt/pln-longevity/deploy/linux_memory_test.sh   # systemd host
ALLOW_NON_LINUX=1 PYTHON=../pln_longevity/.venv/bin/python deploy/linux_memory_test.sh     # macOS
```

Run it while the service is idle: its bombs use up to about 1.3 GB for a second, in the server's cgroup. On a systemd
host, run it inside the unit's limits, e.g. `systemd-run --scope -p MemoryMax=3G --uid=pln ...`. Otherwise `pool-cap`
fails, correctly, because a login shell has no cap. Each check prints `PASS`, `FAIL` or `SKIP`, and the script exits 0
only when nothing failed:

| check | Linux | macOS |
|---|---|---|
| `pool-cap`: cgroup `memory.max` ≥ the arithmetic above | runs | SKIP |
| `petta-ready`: the real PeTTa answers `!(+ 1 2)` | runs | runs |
| `rlimit-prepared`: a child prepared by `_child_prepare` has a finite `RLIMIT_AS` ≥ limit + 1 GB, and the parent's own is unchanged | runs | SKIP (EINVAL) |
| `rlimit-petta`: a **real PeTTa child** shows a finite "Max address space" in `/proc/<pid>/limits` while it runs | runs | SKIP |
| `bomb-watchdog`: the review's `let*`/`atom_concat` program is stopped with `kind="memory"` within 20 s, the child is reaped, and the next program answers | runs | runs |
| `wall-python`: with the watchdog off, an allocation past the wall raises `MemoryError` in the child. It is never touched, so it costs nothing even if the wall is missing | runs | SKIP |
| `wall-petta`: with the watchdog off, a real PeTTa bomb (25 doublings) fails inside the child and is not SIGKILLed (a SIGKILL would mean the OOM killer or the deadline stopped it, not the wall). The next program answers. Attempted only after `wall-python` passed | runs | SKIP |
| `parent-alive`, `server-health`: the probe (the children's parent) is alive, and in the container the server's `/health` still answers after the bombs | runs | runs |

## systemd instead of Docker

`systemd/pln-longevity.service` applies the same caps (`MemoryMax=3G`, `MemorySwapMax=0`, `TasksMax=256`) and
`ProtectSystem=strict`, `PrivateTmp`, `NoNewPrivileges`, an empty capability set and a dedicated `pln` user.
Keys arrive through `LoadCredential=`. It needs systemd ≥ 248 and cgroup v2. To install:

```bash
sudo useradd --system --home-dir /nonexistent --shell /usr/sbin/nologin pln
# SWI-Prolog >= 9.3 on PATH (Debian/Ubuntu's 9.0.4 is too old: build 10.0.2 as the Dockerfile does, or use the PPA)
sudo git clone <this repo> /opt/pln-longevity && cd /opt/pln-longevity
sudo python3.12 -m venv .venv
sudo .venv/bin/pip install -c deploy/constraints.txt -r pln_chat/requirements.txt -r pln_chat/requirements-petta.txt
sudo sh scripts/setup_petta.sh
sudo .venv/bin/python -m zipfile -e data/drugage/dataset.zip /tmp/drugage
sudo .venv/bin/python drugage_etl.py --input /tmp/drugage/drugage.csv --output build/drugage_etl.metta
sudo install -d -m 0755 /etc/pln-longevity
sudo install -m 0644 deploy/systemd/pln.env.example /etc/pln-longevity/pln.env
openssl rand -base64 32 | sudo install -m 0600 /dev/stdin /etc/pln-longevity/api_keys
sudo install -m 0644 deploy/systemd/pln-longevity.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now pln-longevity
```

The tree stays owned by root. The service writes only its session logs (`/var/log/pln-longevity`, bound over
`pln_chat/logs`) and its private `/tmp`.

## Rotating keys

The service reads `PLN_API_KEYS_FILE` and `PLN_OPERATOR_KEYS_FILE` itself and re-reads them at most every
`PLN_KEYS_FILE_RELOAD_SECONDS` (default 5; `pln_chat/core/key_file.py`). The entrypoint only checks them at start and
never copies them into an environment variable, so editing the file is enough, with no restart:

1. Append the new key to the file and give it to the caller.
2. Once it is in use, delete the old line. The old key is refused within the reload interval.

Where that works without a restart:

- **Docker compose:** the secret is a bind mount of `deploy/secrets/api_keys`, so an edit on the host is seen inside the
  container. Edit the file in place (an editor that replaces the file with a new inode may break a single-file bind
  mount; if so, recreate the container).
- **systemd:** `LoadCredential=` copies the file into the credential directory when the service starts, so an edit of
  `/etc/pln-longevity/api_keys` reaches the service only after `systemctl restart pln-longevity`. For revocation without a
  restart, drop `LoadCredential=` and point `PLN_API_KEYS_FILE` at the file directly (owner root, group `pln`, mode
  0640), as the comment in the unit shows.

A missing, empty or unreadable key file at start stops the entrypoint. If it later becomes unreadable, the service fails
closed for file keys (environment keys keep working). Give each consumer its own key, so one can be revoked without the
others.

## What this does NOT cover

- **Not built or run here.** This directory was written on a Mac with no Docker, podman or Linux. The Dockerfile, the
  compose file and the unit have not been built or started. The `RLIMIT_AS` checks have never run on a Linux kernel.
  `linux_memory_test.sh` is how to find out; until it passes on the target host, treat the wall as unproven.
- **No TLS, no authentication beyond shared keys, no per-key quotas.** The rate limit is per process and per address.
- **Hyperon queries are not bounded per process** (see "Memory"). The cgroup bounds them, and an OOM kill inside the
  container is the failure mode.
- **Ontology writes do not persist.** The root filesystem is read-only and `pln_chat/ontology/metta_files` is not
  mounted. With API keys set and no operator keys, writes are refused (403). To allow them, mount a volume there and
  set `PLN_OPERATOR_KEYS_FILE`.
- **Session logs are on a tmpfs** (64 MB) in the container and are lost on restart. To keep them, mount a volume on
  `/app/pln_chat/logs` and decide who may read it. The request log withholds every patient object, patient text,
  LinAge2 block and earlier chat reply, on the API and in the UI (`pln_chat/API.md`, "The request log holds no patient
  data"), but a question is logged as typed: a caller who writes a patient into a question puts it in the log.
- **Only the DrugAge build is generated.** The GenAge, CellAge and NHANES ETL outputs (`scripts/run_etl.sh`) are not in
  the image. `/atlas/rank` does not need them, but routes that read them answer without them.
- **Not checked:** `SystemCallFilter=` and `MemoryDenyWriteExecute=` (left out of the unit), a seccomp or AppArmor
  profile beyond Docker's default, the image's CVE scan, arm64 builds (written for both architectures, built on
  neither), and the base image digest and SWI-Prolog checksum (your job, above).
