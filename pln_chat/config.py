import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
# Primary ontology dir: the pln_longevity repo root (parent of pln_chat)
ONTOLOGY_DIR = BASE_DIR.parent
# Drop additional .metta files here to extend the knowledge base
CUSTOM_ONTOLOGY_DIR = BASE_DIR / "ontology" / "metta_files"
PROMPTS_DIR = BASE_DIR / "prompts"
LOGS_DIR = BASE_DIR / "logs"

# ── OpenAI ─────────────────────────────────────────────────────────────────────
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
DEFAULT_MODEL: str = os.getenv("PLN_MODEL", "gpt-5.4-mini")
AVAILABLE_MODELS: list[str] = ["gpt-5.4-mini", "gpt-5.4", "gpt-4o", "gpt-4-turbo"]
DEFAULT_TEMPERATURE: float = 0.2
OPENAI_TIMEOUT_SECONDS: float = float(os.getenv("OPENAI_TIMEOUT_SECONDS", "60"))
OPENAI_MAX_RETRIES: int = max(0, int(os.getenv("OPENAI_MAX_RETRIES", "1")))
# The model that reads the My Patient text (core/patient_extract.py) has its own
# settings: it is called while a person waits on the Read button, so its timeout is
# short and it never retries. It must support strict structured outputs; the name is
# checked against core.patient_extract.SUPPORTED_MODELS, and an unsupported one is a
# configuration error, never a silent fall-back to the rules.
PLN_EXTRACT_MODEL: str = os.getenv("PLN_EXTRACT_MODEL", "gpt-6-luna")
PLN_EXTRACT_TIMEOUT_SECONDS: float = float(os.getenv("PLN_EXTRACT_TIMEOUT_SECONDS", "20"))
# GPT-5-family and o-series models take a reasoning effort instead of a temperature.
PLN_EXTRACT_REASONING_EFFORT: str = os.getenv("PLN_EXTRACT_REASONING_EFFORT", "low")
# Longest text the model reader takes; longer text is read by the rules only (the UI)
# or refused with 413 (the API, reader='model').
PLN_EXTRACT_MAX_CHARS: int = int(os.getenv("PLN_EXTRACT_MAX_CHARS", "4000"))
# Largest prompt (system + history + question) the API will SEND, in estimated
# tokens. The default /query prompt pastes the curated .metta files verbatim and
# already measures ~62k tokens; selecting a gene ETL file pushed it to 417k and
# came back as an OpenAI 400 AFTER the request was billed and the caller waited.
# Checking the estimate first turns that into an immediate, actionable 413 that
# names the files responsible. Raise it for a larger-context model.
PLN_MAX_PROMPT_TOKENS: int = int(os.getenv("PLN_MAX_PROMPT_TOKENS", "200000"))
# Characters per token used by that estimate. 4.0 is the usual English rule of
# thumb; MeTTa's punctuation density makes it conservative (i.e. it slightly
# OVER-counts), which is the safe direction for a pre-flight guard.
PLN_CHARS_PER_TOKEN: float = float(os.getenv("PLN_CHARS_PER_TOKEN", "4.0"))
# A selected .metta file larger than this is SUMMARISED into a schema card
# (predicates, arities, fact counts) instead of being pasted into the prompt
# verbatim. Every hand-written layer in this repo is under 20 KB; the files that
# exceed it are ETL dumps, whose row-by-row text is the least useful thing per
# token the translator could be shown. 0 disables summarisation.
PLN_PROMPT_FILE_MAX_BYTES: int = int(os.getenv("PLN_PROMPT_FILE_MAX_BYTES", "25000"))

# ── PLN runtime ────────────────────────────────────────────────────────────────
# Which MeTTa engine runs the knowledge base (core/metta_runtime.py):
#   hyperon  hyperon-experimental 0.2.10, in process. The default, and exactly what the service always did.
#   petta    PeTTa (MeTTa compiled to SWI-Prolog) through janus, in a forked child per program. Needs
#            SWI-Prolog, `pip install janus-swi` and a PeTTa checkout (PETTA_HOME); see API.md.
#   auto     hyperon when it is importable, else petta.
# An unknown value is a configuration error, not a silent fall-back.
def _runtime_choice() -> str:
    choice = os.getenv("PLN_RUNTIME", "hyperon").strip().lower() or "hyperon"
    if choice not in ("hyperon", "petta", "auto"):
        raise ValueError(f"PLN_RUNTIME must be hyperon, petta or auto; got {choice!r}")
    return choice

PLN_RUNTIME: str = _runtime_choice()

# ── PLN chainer ────────────────────────────────────────────────────────────────
# Which engine answers `infer` and `explain` (core/pln_chainer.py):
#   legacy  the MeTTa equations of pln_deduction.metta (and DrugAge's third `infer` equation). The default, and
#           exactly what the service always did; every setting below is ignored.
#   pln     patham9's PLN (the vendored fork library, vendor/pln_fork/): each `infer`/`explain` answer is derived by
#           his Modus Ponens, Negation-elimination and Revision formulas, his stamp rule and his confidence-ranked
#           PLN.Derive queue, run inside the PeTTa child before the first query. OPT-IN, and it needs
#           PLN_RUNTIME=petta (the library is PeTTa-only; hyperon never loads it). It does not become a default
#           until the owner and Ben Goertzel sign it off. An unknown value, or `pln` on another runtime, is a
#           configuration error, not a silent fall-back.
def _chainer_choice() -> str:
    choice = os.getenv("PLN_CHAINER", "legacy").strip().lower() or "legacy"
    if choice not in ("legacy", "pln"):
        raise ValueError(f"PLN_CHAINER must be legacy or pln; got {choice!r}")
    if choice == "pln" and PLN_RUNTIME != "petta":
        raise ValueError(f"PLN_CHAINER=pln needs PLN_RUNTIME=petta (patham9's PLN runs on PeTTa only); "
                         f"PLN_RUNTIME is {PLN_RUNTIME!r}")
    return choice

PLN_CHAINER: str = _chainer_choice()

# The settings below are read ONLY under PLN_CHAINER=pln. Under the default chainer a malformed value is ignored (the
# default stands and a warning is logged), so a stray `PLN_QUEUE_SIZE=` in a compose file cannot stop the legacy service
# from starting; under `pln` the same value is a configuration error, raised here at import.
def _under_pln_only(name: str, default, read):
    try:
        return read()
    except ValueError as exc:
        if PLN_CHAINER == "pln":
            raise
        import logging
        logging.getLogger(__name__).warning(
            "%s=%r is ignored (%s); it is only read under PLN_CHAINER=pln", name, os.getenv(name), exc)
        return default


# How a chain's confidence is reported under PLN_CHAINER=pln:
#   legacy  the library's own confidence (the product of the link confidences, Modus Ponens' c1*c2), times the
#           legacy per-combination discount `(chain-discount)` = 0.9 read from pln_deduction.metta, once for every
#           combination (hops - 1 times). Every pinned (s, c) and ordering of the legacy chainer holds. The default.
#   native  the library's confidence as it stands, no discount. Patient001's personalised order flips its 4th and
#           5th places and diagnose's c(CellularSenescence) moves outside its test tolerance (decision.md, row R1).
def _chain_confidence_choice() -> str:
    choice = os.getenv("PLN_CHAIN_CONFIDENCE", "legacy").strip().lower() or "legacy"
    if choice not in ("legacy", "native"):
        raise ValueError(f"PLN_CHAIN_CONFIDENCE must be legacy or native; got {choice!r}")
    return choice

PLN_CHAIN_CONFIDENCE: str = _under_pln_only("PLN_CHAIN_CONFIDENCE", "legacy", _chain_confidence_choice)

# The derivation's two bounds (PLN_CHAINER=pln). PLN.Derive keeps two bounded priority queues: the tasks still to be
# expanded and the beliefs derived so far; when one is full the lowest-confidence entry is dropped. The service sets
# BOTH to one value K, because "the task queue ran empty and the belief queue never reached K - 1" is then a proof
# that nothing was dropped (with the task queue smaller than the belief queue a cut goes unseen: measured, 11 of 11).
#   PLN_QUEUE_SIZE  K of the first attempt, default 256 (the shipped graphs need less than 60). A source whose
#                   sub-graph is larger starts at the first rung that fits; an attempt that did drop something is
#                   repeated at 8 x K and then 64 x K (256, 2048, 16384); a source that still cannot finish fails
#                   the request as a service error (HTTP 502), it is never answered from a partial table. A source
#                   whose walks cannot fit the largest rung at all is refused up front, in milliseconds, with the
#                   number of walks (core.pln_chainer.plan_sources).
#   PLN_MAX_STEPS   how many tasks one run may expand; 0 (default) = 4 x K of the rung. A positive value fixes it
#                   (clamped to 1..1,000,000). Read from the environment only: no request can set it.
# The two sizes can differ, and an incomplete table can be returned flagged `partial`, only in the research lane
# (core.pln_chainer.compute_table(..., settings=ChainSettings(task_queue=.., belief_queue=..))), never from a request.
PLN_QUEUE_SIZE: int = _under_pln_only("PLN_QUEUE_SIZE", 256, lambda: max(16, int(os.getenv("PLN_QUEUE_SIZE", "256"))))
PLN_MAX_STEPS: int = _under_pln_only("PLN_MAX_STEPS", 0, lambda: max(0, int(os.getenv("PLN_MAX_STEPS", "0"))))

# The rule set of the library (PLN_CHAINER=pln):
#   restricted  Revision, Modus Ponens and Negation-elimination: the rules whose conclusions follow the links of the graph,
#               so a chain is never invented. The default, and the only one a service should run.
#   full        all seventeen rules of the fork (inversion, induction, abduction, deduction, ...) with uniform node
#               probabilities (p = 0.1, c = 0.9). A RESEARCH LANE: it concludes things outside the legacy closure (false
#               chains) and loses true pairs in its budget; the tables count both. Set in the environment only, never by a
#               request, and it is not a way to make the service "smarter".
def _ruleset_choice() -> str:
    choice = os.getenv("PLN_RULESET", "restricted").strip().lower() or "restricted"
    if choice not in ("restricted", "full"):
        raise ValueError(f"PLN_RULESET must be restricted or full; got {choice!r}")
    return choice

PLN_RULESET: str = _under_pln_only("PLN_RULESET", "restricted", _ruleset_choice)

# The reasoning trace (PLN_CHAINER=pln; core/pln_trace.py): which conclusions a program read through infer/explain, the rule
# applications that derived each, and the evidence behind every link. Recorded for every query while on (the default) and
# written to the session log; a caller chooses how much of it to see (`trace_level`, the "PLN trace" setting of the chat).
def _trace_choice() -> bool:
    choice = os.getenv("PLN_TRACE", "on").strip().lower() or "on"
    if choice not in ("on", "off", "true", "false", "1", "0"):
        raise ValueError(f"PLN_TRACE must be on or off; got {choice!r}")
    return choice in ("on", "true", "1")

PLN_TRACE: bool = _under_pln_only("PLN_TRACE", True, _trace_choice)
# The PeTTa checkout: it holds src/main.pl, python/helper.pl and python/petta/. scripts/setup_petta.sh clones
# the pinned commit to <repo>/.petta/PeTTa, which is the default. Only read when PLN_RUNTIME needs PeTTa.
PETTA_HOME: Path = Path(os.getenv("PETTA_HOME") or (ONTOLOGY_DIR / ".petta" / "PeTTa"))
# SWI-Prolog stack limit of a PeTTa child, in MB. PeTTa's own default is 8 GB; a runaway recursion should die
# of this long before it takes the machine, as an exception the API answers with a 502.
PETTA_STACK_LIMIT_MB: int = max(64, int(os.getenv("PETTA_STACK_LIMIT_MB", "2048")))

# Auto-detected: true when the SELECTED runtime can run here (`hyperon` is importable; for petta,
# `janus_swi` is importable and PETTA_HOME holds a PeTTa checkout). Nothing is imported to find out.
# Override with PLN_RUNTIME_AVAILABLE=false in .env to force stub mode.
def _detect_runtime_available() -> bool:
    _env = os.getenv("PLN_RUNTIME_AVAILABLE", "").lower()
    if _env == "false":
        return False
    if _env == "true":
        return True
    try:
        from core.metta_runtime import runtime_available_for
        available = runtime_available_for(PLN_RUNTIME, PETTA_HOME)
    except Exception:
        # core.metta_runtime could not be imported (an odd sys.path): decide as the service always did.
        if PLN_RUNTIME == "petta":
            available = False
        else:
            try:
                import importlib.util  # NB: submodule must be imported explicitly
                available = importlib.util.find_spec("hyperon") is not None
            except Exception:
                available = False
    if not available:
        # Not an override (PLN_RUNTIME_AVAILABLE is unset here) and not the implicit default either: the
        # service falls back to stub (mock) results silently otherwise, which reads as "it works" until a
        # real query is sent. One line at import time, so an operator sees it in the startup log.
        import logging
        logging.getLogger(__name__).warning(
            "PLN_RUNTIME=%s was selected but cannot run here; PLN_RUNTIME_AVAILABLE is false and the "
            "service answers with stub (mock) results until this is fixed.", PLN_RUNTIME)
    return available

PLN_RUNTIME_AVAILABLE: bool = _detect_runtime_available()

# Max size (bytes) of a .metta file loaded into the hyperon runtime space.
# Files larger than this are SKIPPED at execution time: hyperon 0.2.10 panics
# (hyperon-space trie: "Option::unwrap() on None") — or silently mis-matches —
# once a space grows past a few thousand atoms, and the ~107 KB
# drugage_etl_short.metta dump trips it. A size cap excludes that (and any future
# oversized ETL output) generically while keeping every hand-written ontology /
# inference file (all < 10 KB). Such bulk data stays queryable in stub mode.
# Raise this (or set PLN_MAX_KB_FILE_BYTES) once the runtime handles larger spaces.
PLN_MAX_KB_FILE_BYTES: int = int(os.getenv("PLN_MAX_KB_FILE_BYTES", "60000"))

# ── DrugAge ranking ────────────────────────────────────────────────────────────
# Hard cap on the compound pool one ranking request may ask for. The MeTTa
# insertion sort behind `rank-interventions` is O(n^2) with a large constant
# (measured: n=10 -> 6.1 s), which is how one 35-compound request blocked the
# API for 115 s. The default `linear` strategy is ~70 ms per compound, so this
# cap bounds a single request at a few seconds rather than minutes.
PLN_MAX_RANK_COMPOUNDS: int = int(os.getenv("PLN_MAX_RANK_COMPOUNDS", "60"))
# The SAME cap does not fit both strategies, and one number for both was a
# quiet promise the service could not keep: `metta_sort` is the O(n^2) MeTTa
# insertion sort, measured at 6.1 s for n=10, 52.6 s for n=20 and past the 60 s
# deadline by n=40 — so every request between 40 and the 60 published here was
# advertised as legal and answered with a 504. `linear` is ~70 ms per compound
# and is the default. metta_sort is kept because it is the reference
# implementation the parity test scores against, not because it scales.
PLN_MAX_METTA_SORT_COMPOUNDS: int = int(
    os.getenv("PLN_MAX_METTA_SORT_COMPOUNDS", "10")
)
# Max DrugAge source rows echoed back in a ranking response (0 disables the
# per-row listing). Rapamycin alone has 37 rows, so an unbounded list makes a
# big response out of a small question.
PLN_MAX_RANK_ROWS: int = int(os.getenv("PLN_MAX_RANK_ROWS", "120"))
# Max entries in a request's `ontology_files` selection. The list is read and
# re-parsed as given, so repeats used to amplify work with no ceiling; the API
# now also de-duplicates it. There are ~30 .metta files in total, so 64 is
# generous.
PLN_MAX_ONTOLOGY_FILES: int = int(os.getenv("PLN_MAX_ONTOLOGY_FILES", "64"))

# ── Ontology writes ────────────────────────────────────────────────────────────
# The curated .metta files ARE the service's reasoning: its rules, its evidence
# tiers, its calibration constants. `POST /ontology/apply` (and the Gradio
# "Apply to Ontology" button, which is mounted on the same app) appended a
# caller-supplied block to any of them. Verified on this checkout: one
# unauthenticated request appending `(= (evidence-confidence RCT_Human) 0.05)`
# to epistemic_calibration.metta silently re-tiers every human trial for every
# subsequent caller. Caller-generated entries belong in CUSTOM_ONTOLOGY_DIR;
# writing a curated file is an operator decision, made here.
PLN_ALLOW_CURATED_WRITES: bool = os.getenv(
    "PLN_ALLOW_CURATED_WRITES", "0"
).strip().lower() in {"1", "true", "yes", "on"}
# Largest block a single write may append. Generous for an extracted paper
# (the canonical taurine block is ~2 KB) and far below PLN_MAX_KB_FILE_BYTES,
# so no one write can push a file past the size at which the runtime stops
# loading it.
PLN_MAX_APPLY_BYTES: int = int(os.getenv("PLN_MAX_APPLY_BYTES", "32000"))

# ── PLN execution workers ──────────────────────────────────────────────────────
# hyperon 0.2.10 HOLDS THE GIL for the whole of MeTTa.run() (measured: two runs
# in two threads take exactly as long as two runs in sequence, ratio 0.998), so
# a MeTTa query starves the event loop and every other request with it — one
# 35-compound ranking blocked the whole API for 115 s. A thread pool cannot fix
# that; a process pool can, and it also makes a per-request timeout enforceable
# and contains hyperon's non-unwinding Rust abort (which kills the interpreter
# in-process but only a worker out-of-process).
# The value is the number of MeTTa queries that may run AT ONCE — each one gets
# its own forked process, because a shared pool cannot kill a single task and a
# timeout there takes other callers' healthy requests down with it (measured).
#   0 = run inline, in the request thread (the pre-2026-09 behaviour; used by
#       the in-process contract tests, which monkeypatch module globals a child
#       process could never see). Inline mode CANNOT enforce the timeout or the
#       admission limit — GET /health says so under pln_execution.
PLN_WORKER_POOL_SIZE: int = max(0, int(os.getenv("PLN_WORKER_POOL_SIZE", "2")))
# Per-request PLN budget in seconds. 0 disables. 60 s is deliberately generous:
# a legitimate 20-compound ranking is a few seconds, so this only catches the
# pathological shapes.
PLN_QUERY_TIMEOUT_SECONDS: float = float(os.getenv("PLN_QUERY_TIMEOUT_SECONDS", "60"))
# Max PLN tasks queued or running before new ones are refused with 503.
# 0 = derive it (4x the worker count).
PLN_MAX_INFLIGHT_QUERIES: int = max(0, int(os.getenv("PLN_MAX_INFLIGHT_QUERIES", "0")))
# (PLN_WORKER_MAX_TASKS was removed: every query now runs in its own process,
#  which exits when the query does, so there is nothing left to recycle.)

# ── UI defaults ────────────────────────────────────────────────────────────────
DEFAULT_CONFIDENCE_THRESHOLD: float = 0.0
SHOW_METTA_DEFAULT: bool = True
SHOW_EXPLANATION_DEFAULT: bool = True
SHOW_DEBUG_DEFAULT: bool = False

# ── HTTP API (api.py) ────────────────────────────────────────────────────────
# Standalone API-only listener (`python api.py`). The normal combined listener
# below serves both the Gradio UI and these routes from one origin.
PLN_API_HOST: str = os.getenv("PLN_API_HOST", "0.0.0.0")
PLN_API_PORT: int = int(os.getenv("PLN_API_PORT", "8000"))
# Combined Gradio + API server used by `python app.py`. Defaults preserve the
# original Gradio listener so an existing ngrok tunnel to port 7860 keeps working.
PLN_SERVER_HOST: str = os.getenv("PLN_SERVER_HOST", "127.0.0.1")
PLN_SERVER_PORT: int = int(os.getenv("PLN_SERVER_PORT", "7860"))
# Browser origins allowed to call the API cross-origin. DEFAULT: NONE. It used to
# be `*`, which let any web page open in the operator's browser POST to this
# service (including the ontology write routes) and read the answer. The Gradio
# UI is served from the same origin and needs no CORS. Set a comma-separated
# allowlist (e.g. `http://localhost:3000`) for a browser client on another
# origin, or `*` to restore the old behaviour knowingly.
PLN_CORS_ORIGINS: list[str] = [
    origin.strip()
    for origin in os.getenv("PLN_CORS_ORIGINS", "").split(",")
    if origin.strip()
]

# Largest request body the API accepts, in bytes; larger is refused with 413
# before it is buffered or logged. The largest legitimate bodies are a pasted
# paper for /ontology/expand and a long /query history, both well under 2 MB.
PLN_MAX_REQUEST_BYTES: int = int(os.getenv("PLN_MAX_REQUEST_BYTES", str(2 * 1024 * 1024)))
# At most this many bytes of a request body reach the session log; the rest is
# replaced by a note giving the full size. Bodies can carry patient data, and a
# whole body in the log made the log as large as the largest request.
PLN_LOG_BODY_MAX_BYTES: int = max(0, int(os.getenv("PLN_LOG_BODY_MAX_BYTES", "16384")))

# Which peers uvicorn trusts to set X-Forwarded-For / X-Forwarded-Proto. DEFAULT:
# NONE, so the client address the rate limit and the log use is the real socket
# peer. uvicorn's own default trusts 127.0.0.1, which on a host where anything
# local can connect (or behind a tunnel that does not overwrite the header) lets
# a caller pick its own address with one header. Set this to the proxy's address
# (e.g. `127.0.0.1` for ngrok or a local nginx that overwrites X-Forwarded-For)
# only when such a proxy is the sole way in. Read by server.py, `python app.py`
# and `python api.py` (see uvicorn_proxy_kwargs).
PLN_FORWARDED_ALLOW_IPS: str = os.getenv("PLN_FORWARDED_ALLOW_IPS", "").strip()


def uvicorn_proxy_kwargs() -> dict:
    """`proxy_headers` / `forwarded_allow_ips` for every `uvicorn.run` in this repo."""
    if not PLN_FORWARDED_ALLOW_IPS:
        return {"proxy_headers": False}
    return {"proxy_headers": True, "forwarded_allow_ips": PLN_FORWARDED_ALLOW_IPS}

# ── HTTP API: version ────────────────────────────────────────────────────────
# Reported three ways: the FastAPI `info.version` in /openapi.json, a `version`
# field on GET /health, and an `X-API-Version` response header on every reply.
# A client that caches a schema or hard-codes a response shape can watch one
# string instead of diffing the OpenAPI document.
#
# 2.0.0 is a deliberate MAJOR bump, not a courtesy one. 1.1.0 answered an
# upstream outage, a hyperon exception and an oversized prompt with HTTP 200 and
# `intent: "clarification"`; those are now 4xx/5xx with a machine-readable
# `code` (see API.md "Failures are HTTP failures"). Any client that branched on
# `status == 200` is broken by that, which is exactly what a major version is
# for. The same release adds the discovery endpoints (/drugage/top,
# /interventions, /hallmarks, /kb/schema, /patients/markers), caller-supplied
# patients, and the optional auth + rate limiting below.
#
# 2.1.0 was additive: POST /patients/from-text took `reader: "rules" | "model"`.
#
# 3.0.0 breaks POST /patients/from-text: a model reads the text and code checks it
# (core/patient_read.py). `reader` is "auto" (the model when configured, else canonical
# lines) | "model" | "lines" ("rules" is the old name of "lines"); the default was
# "rules". The response loses `read_as_text`, `suggestions` and the statements'
# `source`/`typed` (there are no rewrites any more) and gains `discarded`.
PLN_API_VERSION: str = "3.0.0"

# ── HTTP API: optional access control ────────────────────────────────────────
# BOTH CONTROLS ARE OFF BY DEFAULT. Unset, the service behaves exactly as it
# did before this file grew these lines — that is the shape the Gradio UI, the
# contract tests and every existing agent integration expect.
#
# `.env.example` has documented `PLN_API_KEY` since the API was first split out
# of app.py; until now nothing read it. It does now. Set it (or the plural
# `PLN_API_KEYS`, comma-separated, to issue one key per consumer and revoke
# them independently) and every request must carry `X-API-Key: <value>`.
# /health, /docs, /redoc, /openapi.json and CORS preflights stay open: a
# readiness probe that needs a secret is a readiness probe that reports the
# wrong thing, and an agent that cannot read the schema cannot find the header
# it is missing.
def _collect_api_keys() -> list[str]:
    keys: list[str] = []
    for raw in (os.getenv("PLN_API_KEY", ""), os.getenv("PLN_API_KEYS", "")):
        for candidate in raw.split(","):
            value = candidate.strip()
            if value and value not in keys:
                keys.append(value)
    return keys

PLN_API_KEYS: list[str] = _collect_api_keys()
# Operator keys for the ontology WRITE routes (POST /ontology/apply, POST
# /ontology/expand with apply=true, and the Gradio "Apply to Ontology" button),
# sent in an `X-Operator-Key` header. A write changes what every later caller is
# answered from, so it is a different privilege from asking a question:
#   * no API keys and no operator keys (the default): writes stay open, as before;
#   * API keys set, no operator keys: writes are refused (403) — a deployment
#     that locked its API did not mean to leave its knowledge base writable;
#   * operator keys set: a write needs one of them, whatever else is set.
def _collect_operator_keys() -> list[str]:
    keys: list[str] = []
    for raw in (os.getenv("PLN_OPERATOR_KEY", ""), os.getenv("PLN_OPERATOR_KEYS", "")):
        for candidate in raw.split(","):
            value = candidate.strip()
            if value and value not in keys:
                keys.append(value)
    return keys

PLN_OPERATOR_KEYS: list[str] = _collect_operator_keys()
# Requests per minute per client address, 0 = off (the default). This is a
# per-process courtesy limit keyed on `request.client.host`; see the HONESTY
# CONTRACT in core/rate_limit.py for what it does and does not defend against.
PLN_RATE_LIMIT_PER_MINUTE: int = max(0, int(os.getenv("PLN_RATE_LIMIT_PER_MINUTE", "0")))
# The same limit for the Gradio UI's WORK routes (queue/join, run, call, api,
# upload, ... — every non-GET request to the Gradio mount except cancel/reset/
# heartbeat-style ones; see api._is_gradio_work_request). Separate bucket, so
# using the UI does not spend a caller's API allowance and vice versa. Unset, it
# follows PLN_RATE_LIMIT_PER_MINUTE, so a deployment that turned the API limit
# on gets the UI metered too; 0 turns it off. The page, its static assets and
# the queue's result stream are never metered, so the UI always loads.
PLN_GRADIO_RATE_LIMIT_PER_MINUTE: int = max(0, int(
    os.getenv("PLN_GRADIO_RATE_LIMIT_PER_MINUTE", "").strip() or PLN_RATE_LIMIT_PER_MINUTE))

# Revocable keys (2026-11 security review, finding 8). A file named here holds
# one key per line ('#' comments allowed); its keys are ADDED to the env keys
# above and the file is re-read at most every PLN_KEYS_FILE_RELOAD_SECONDS, so
# removing a line revokes that key without a restart. Env keys still need a
# restart to revoke. A configured file always turns its key check on: a missing,
# empty or malformed file contributes no keys and never opens access. See
# core/key_file.py.
PLN_API_KEYS_FILE: str = os.getenv("PLN_API_KEYS_FILE", "").strip()
PLN_OPERATOR_KEYS_FILE: str = os.getenv("PLN_OPERATOR_KEYS_FILE", "").strip()
PLN_KEYS_FILE_RELOAD_SECONDS: float = max(0.0, float(os.getenv("PLN_KEYS_FILE_RELOAD_SECONDS", "5")))
