# PLN Query API

A plain HTTP/JSON API for `pln_chat`, meant for scripts and agents to call
directly instead of driving the Gradio UI through a browser. The normal launch
mounts it and Gradio on the same server and public origin. It wraps the
exact same pipeline as the "PLN Query" and "Ontology Expander" tabs in
`app.py` — same `translate -> validate -> run_query -> format` logic, same
`.metta` files — just returned as structured JSON instead of chat HTML.

The KB is now a curated inference stack — calibration, deduction, abductive
diagnosis, intervention ranking, patient grounding, counterfactual analysis,
risk prediction, supplement recommendations — plus a scoped DrugAge
lifespan-ranking engine. See "Demo query forms" below for what's reachable
and how.

## Run it

```bash
cd pln_chat
pip install -r requirements.txt
cp .env.example .env   # then fill in OPENAI_API_KEY

python app.py
# UI:               http://localhost:7860/
# interactive docs: http://localhost:7860/docs
# raw OpenAPI schema (useful for pointing an agent at the API's shape):
#   http://localhost:7860/openapi.json
```

Equivalent importable combined app:
`uvicorn server:app --host 127.0.0.1 --port 7860 --no-proxy-headers`
(or `python server.py`). Keep `--no-proxy-headers` on any bare `uvicorn`
command: uvicorn's own default trusts `X-Forwarded-For` from 127.0.0.1, which
lets a local caller choose the address the rate limit and the log see. The
`python app.py` / `server.py` / `api.py` launchers turn it off themselves unless
`PLN_FORWARDED_ALLOW_IPS` is set (see "Forwarded headers" below).

Point ngrok at that one listener:

```bash
ngrok http 7860
```

The resulting origin serves Gradio at `/` and the JSON API at `/query`,
`/metta/run`, `/patients`, etc. For an API-only process, `python api.py` still
listens on port 8000 by default.

## Operational controls: keys, rate limit, version

**Both controls below are off by default.** Unset, the service behaves exactly
as it always has: no credential, no metering, every endpoint open. That is
still the intended shape for a private environment where the Gradio UI and
invited agents can already reach the listener. They exist so a deployment that
leaves that environment does not have to be rewritten first.

### Optional API key

```bash
# one shared secret...
PLN_API_KEY=some-shared-secret
# ...or one per consumer, so a single agent can be revoked on its own
PLN_API_KEYS=key-for-agent-a,key-for-agent-b
```

With either set, every request must carry the secret in `X-API-Key`:

```bash
curl -s localhost:7860/patients -H 'X-API-Key: some-shared-secret'
```

| behaviour                     | key unset (default)      | key set                                  |
|-------------------------------|--------------------------|------------------------------------------|
| an ordinary request           | 200                      | 401 `api_key_required` without the header |
| a wrong header value          | —                        | 401 `api_key_invalid`                     |
| `/openapi.json` `components`  | no `securitySchemes`     | `securitySchemes.PLNApiKey` (`apiKey`, header `X-API-Key`) |
| `/openapi.json` per-operation | no `security`            | `security: [{PLNApiKey: []}]` on everything but the open paths |
| `GET /health`                 | `api_key_required: false`| `api_key_required: true`                  |

The schema tracks the deployment rather than describing a fixed ideal, so an
agent pointed at `/openapi.json` discovers the header it needs — or discovers
it needs none.

**Always open, and never metered:** `/health`, `/docs`, `/redoc`,
`/openapi.json` and CORS preflights (`OPTIONS`). A readiness probe that needs a
secret reports the wrong thing when the secret is wrong; one that can be
rate-limited reports the service as *down* when it is merely busy (observed
against a live listener with the limit at 3/min — a six-call smoke test left
`GET /health` answering 429). An agent that cannot read the schema cannot find
out what it is missing, either. None of those routes touch the LLM, the
knowledge base or the disk, so exempting them costs nothing a limit would have
protected.

#### Revoking a key without a restart (`PLN_API_KEYS_FILE`)

The env keys above are read once, at start-up, so revoking one needs a restart.
Keys in a file named by `PLN_API_KEYS_FILE` do not:

```bash
PLN_API_KEYS_FILE=/etc/pln/api_keys      # one key per line, '#' comments allowed
PLN_KEYS_FILE_RELOAD_SECONDS=5           # re-read at most this often (the default)
```

* The file's keys are **added to** `PLN_API_KEY(S)`; they do not replace them.
  The env keys still need a restart to revoke, so a deployment that wants every
  key revocable keeps them all in the file and leaves the env variables unset.
* Delete a line and that key is refused (401 `api_key_invalid`) within
  `PLN_KEYS_FILE_RELOAD_SECONDS`. The file is re-read whole at each check (it is
  a few lines; an mtime with one-second granularity would miss a same-length
  edit), never more than once per interval.
* **It fails closed.** A configured file turns the key check on even when it is
  empty, missing, unreadable or malformed; such a file contributes **no** keys
  (the env keys keep working) and never opens access. Malformed means larger
  than 64 KiB, not UTF-8, or a key containing whitespace, a comma or a control
  character, and a malformed file is rejected whole, so a half-edited file
  cannot keep a key valid that was meant to go. Breaking the file after a
  revocation does not bring the revoked key back.
* Keys are compared in constant time and never logged; a warning names the
  path, the line number and the reason, once per change.

`PLN_OPERATOR_KEYS_FILE` does the same for the operator keys of the ontology
write routes (below), with the same reload interval. A configured operator file
counts as "operator keys set" even while it is empty, so emptying it refuses
every write rather than opening them; a configured but empty API key file
likewise counts as "API keys set" for the write rule.

**Setting a key also locks the browser UI.** Gradio is mounted at `/` on the
same application and cannot send the header, so a combined deployment is either
open or API-only. That is deliberate: exempting the UI's own routes would leave
the whole pipeline reachable without a key and make "authentication" a word
rather than a control.

### Optional rate limit

```bash
PLN_RATE_LIMIT_PER_MINUTE=60   # per client address; 0 = off (the default)
```

A stdlib token bucket keyed on `request.client.host`, capacity one minute's
allowance, refilling continuously — so a burst of the full budget is allowed
once and the caller is metered after that. Over the limit:

```
HTTP/1.1 429 Too Many Requests
Retry-After: 30
{"detail": {"code": "rate_limited", "limit_per_minute": 2,
            "retry_after_seconds": 30, "message": "…"}}
```

Only this API's own routes are metered by this limit, and not the always-open
ones above. `slowapi` is deliberately not a dependency.

#### The Gradio UI's work routes (`PLN_GRADIO_RATE_LIMIT_PER_MINUTE`)

Gradio's own API reaches the same pipeline, LLM calls included, so it has the
same limiter with its own allowance and its own buckets (2026-11 security
review, finding 5: Gradio answered while the API limiter was returning 429):

```bash
PLN_GRADIO_RATE_LIMIT_PER_MINUTE=20   # unset: follows PLN_RATE_LIMIT_PER_MINUTE; 0 = off
```

* **Metered:** every non-`GET`/`HEAD`/`OPTIONS` request to the Gradio mount
  except `/gradio_api/cancel`, `/gradio_api/reset` and
  `/gradio_api/stream/{id}/close`. In gradio 6.29 that is `queue/join` (what
  the browser UI sends for every click), `run/{api_name}`, `api/{api_name}`,
  `call/{api_name}` (and `call/v2`), `upload`, `component_server`,
  `stream/{event_id}`, `process_recording`, the `vibe-*` routes and `/login`.
  The rule is deny-by-default, so a POST route a later Gradio adds is metered.
* **Never metered:** the page itself, `/assets`, `/static`, `/theme.css`,
  `/config`, `/gradio_api/info`, the queue's result stream (`GET queue/data`),
  heartbeats and cancelling — the UI always loads, and a caller over the limit
  can still stop what it started. None of these starts work.
* Over the limit: the same 429, `Retry-After` and `{"detail": {"code":
  "rate_limited", "surface": "UI", ...}}` as above (API refusals carry
  `"surface": "API"`). Spending the UI allowance does not spend the API
  allowance, and vice versa.
* Unset, it follows `PLN_RATE_LIMIT_PER_MINUTE`, so a deployment that turned
  the API limit on has the UI metered too without a new setting. With keys on,
  the key check runs first, so an unkeyed caller gets 401 and spends nothing.

**This is a courtesy limit, not a security control** — the honesty contract is
in [`core/rate_limit.py`](core/rate_limit.py). It is per process, so two
uvicorn workers mean twice the configured rate. Behind ngrok or any reverse
proxy, `request.client.host` is the proxy, so every caller shares one bucket.
It stops one enthusiastic agent or a runaway retry loop, which is the failure
mode the evaluation hit. It does not stop an adversary.

### Forwarded headers

**Correction.** This page used to say nothing here reads `X-Forwarded-For`. The
application code does not, but uvicorn does, before the application sees the
request: its default is `proxy_headers=True` with `forwarded_allow_ips=127.0.0.1`,
so any request arriving from 127.0.0.1 could name its own client address in one
header, evading the rate limit and forging the logged `client`. Every launcher
in this repo (`python app.py`, `python server.py`, `python api.py`) now passes
`config.uvicorn_proxy_kwargs()`:

| `PLN_FORWARDED_ALLOW_IPS` | uvicorn                                   | `request.client.host` |
|---------------------------|-------------------------------------------|-----------------------|
| unset (default)           | `proxy_headers=False`                     | the socket peer       |
| e.g. `127.0.0.1`          | `proxy_headers=True`, trusts that address | the forwarded client  |

Set it only when a proxy that overwrites `X-Forwarded-For` (ngrok, a local
nginx) is the sole way in; then each caller gets its own rate-limit bucket. A
bare `uvicorn …` command must pass `--no-proxy-headers` (or
`--forwarded-allow-ips <proxy>`) itself.

### Versioned responses

Every response carries `X-API-Version`; `GET /health` reports the same string
as `version`, and so does `info.version` in `/openapi.json`. It is **3.0.0**: the
third major changed `POST /patients/from-text` (a model reads the text; see "Or just
type it"). The second major was not cosmetic either: in 1.x an upstream outage, a hyperon
exception or an oversized prompt came back as HTTP 200 with
`intent: "clarification"`. They are 4xx/5xx with a machine-readable `code` now
(see "Failures are HTTP failures"), which breaks any client that branched on
the status code. The same release added the discovery endpoints, caller-
supplied patients and the two controls above.

`X-API-Version` and `Retry-After` are in the CORS `expose_headers` list, so a
browser client can actually read them.

### Prompt caching — what was already true

The evaluation asked for "prompt caching of the fixed system prompt". The
honest answer is that there is nothing to build here and a hand-rolled cache
would be the wrong thing: OpenAI applies automatic prefix caching to a stable
prompt prefix, and the system prompt **is** static for a given ontology
selection — the ontology snapshot, the schema card, the alias table and the
few-shot examples are all assembled the same way on every request.

The ordering was checked rather than assumed, and it is already cache-friendly:
the static prompt is the `system` message, the conversation history and the
question follow as separate messages, and the one genuinely per-request piece —
a caller-supplied `patient` — is **appended after** the static block, never
inserted before it. `tests/test_api_operations.py` pins both properties so a
future edit cannot quietly move dynamic text in front of the cacheable prefix.

The lever that actually mattered was prompt **size**, and it is already pulled:
an oversized `.metta` selection is replaced by a schema card rather than pasted
verbatim (`PLN_PROMPT_FILE_MAX_BYTES`, default 25 KB — measured on this
checkout, `drugage_etl_short.metta` is ~26,900 estimated tokens verbatim and
~340 as a card), and anything still too large is refused with **413
`prompt_too_large`** before a call is billed.

The default selection measures **308,717 characters, about 77,179 estimated
tokens** (25 files; `tests/test_prompt_size.py` pins that figure against the
real `build_system_prompt`, so this sentence cannot drift from the code again).
It came down from 301,035 (to 297,671) when execution was scoped to the curated stack:
`cellage_calibration.metta` left the runtime inventory the prompt reports, since
the CellAge feature builds its own query-scoped space and the translator was
never shown that file anyway. It has grown again since, to the figure above, with
the patient layers' rules and few-shots (rules 12-17: the default diagnosis, the
heart-risk and first-event rules, the single-supplement flag, the no-lever rule, the reported-CHD observation).
Every `/query` response also reports its own `prompt_tokens_estimate`, which is
the number to size `PLN_MAX_PROMPT_TOKENS` against — it must be comfortably
ABOVE this figure or every default query is refused with a 413 before the LLM
is called. The default limit is 200,000.

**Streaming and batching for `/query` are not implemented.** They were part of
the same recommendation and are deliberately left out: they need their own
response contract (an SSE or chunked shape that the current
`QueryResponse` model cannot express), and the LLM call is only part of a
request's wall time, so streaming would improve *perceived* latency and nothing
else. It belongs in its own change.

## PLN execution runs in a worker process

hyperon 0.2.10 holds the GIL for the whole of `MeTTa.run()` — measured, two
MeTTa runs in two Python threads take exactly as long as two runs in sequence
(ratio 0.998), and a canary thread gets 3 of ~386 expected ticks during one
2.3-second query. So while a query runs, the event loop and every other caller
is starved: a `GET /health` issued 0.4 s into a 3.9 s request took 3.5 s, and
one 35-compound ranking blocked the whole service for 115 s. No threadpool
size, `async def` conversion or asyncio timeout can fix that — you cannot
preempt a Rust call that holds the GIL.

MeTTa therefore runs in a separate PROCESS — one forked per query
(`pln_chat/core/executor.py`). Not a shared pool: a pool cannot aim a kill. A
timed-out query there forced a pool-wide shutdown, and a healthy 3-second
ranking well inside its own budget was SIGKILLed by an unrelated caller's
1-second deadline, then handed a 500 blaming a hyperon abort that never
happened to it. One process per query makes the kill precise; a
`BoundedSemaphore` caps how many run at once (`PLN_WORKER_POOL_SIZE`).

Three things follow:

* **The API stays responsive.** `/health` during a 3.7 s hyperon call: 0.007 s.
* **Deadlines are enforceable.** A query past `PLN_QUERY_TIMEOUT_SECONDS`
  (default 60) returns **504** `pln_timeout`, and the worker is *killed* — an
  abandoned divergent recursion pins a core and grows without bound (measured
  3.7 GB within two minutes), so a signal is the only way to stop it.
* **A hyperon abort no longer takes the API down.** hyperon aborts the
  interpreter with a non-unwinding Rust panic on some query shapes past a few
  hundred rows; `except Exception` cannot catch it. Out of process it is a
  **500** `pln_worker_crashed` and the service keeps serving.

When more than `PLN_MAX_INFLIGHT_QUERIES` PLN tasks are queued or running, new
ones get **503** `pln_overloaded` with `Retry-After` rather than piling up
behind a deadline they cannot meet. `GET /health` reports the live picture
under `pln_execution`.

| env var                          | default | meaning                                              |
|----------------------------------|---------|------------------------------------------------------|
| `PLN_WORKER_POOL_SIZE`           | 2       | concurrent query processes; **0 runs inline** (below) |
| `PLN_QUERY_TIMEOUT_SECONDS`      | 60      | per-request PLN budget; 0 disables                    |
| `PLN_MAX_INFLIGHT_QUERIES`       | 0       | admission limit; 0 derives 4x `PLN_WORKER_POOL_SIZE`  |
| `PLN_RUNTIME`                    | hyperon | the MeTTa engine: `hyperon` \| `petta` \| `auto` (hyperon when importable, else petta) |
| `PETTA_HOME`                     | `<repo>/.petta/PeTTa` | the PeTTa checkout (`src/main.pl`, `python/`); only read for `petta` |
| `PETTA_STACK_LIMIT_MB`           | 2048    | SWI-Prolog's stack limit in a PeTTa process; a runaway recursion dies of it. **It does not bound memory** (a string or an atom is on the heap, outside the stacks): that is `PETTA_MEMORY_LIMIT_MB` |
| `PETTA_MEMORY_LIMIT_MB`          | 512     | how far a PeTTa process's memory may grow while it runs one program (MB); past it the process is ended and the request is a `502 runtime_error`. Raised to 128 when smaller; `0` turns it off; an unreadable value is ignored with a warning and the default applies. See "What the memory limit is, and is not" |
| `PLN_PETTA_CHILD_ENV_KEEP`       | (none)  | extra environment variable names a PeTTa child keeps (comma-separated); it keeps `PATH`, `LANG`, `LC_*` and the library-path and `SWI_HOME_DIR` names and drops the rest, API keys included |
| `PLN_MAX_RANK_COMPOUNDS`         | 60      | cap on a ranking's compound pool, at every entrance    |
| `PLN_MAX_METTA_SORT_COMPOUNDS`   | 10      | the much smaller cap for `strategy="metta_sort"`       |
| `PLN_MAX_ONTOLOGY_FILES`         | 64      | cap on an `ontology_files` selection (deduped)        |
| `PLN_ALLOW_CURATED_WRITES`       | 0       | let `/ontology/apply` append to a CURATED `.metta`     |
| `PLN_MAX_APPLY_BYTES`            | 32000   | largest block one ontology write may append            |
| `PLN_OPERATOR_KEYS`              | unset   | keys for the ontology write routes (`X-Operator-Key`)  |
| `PLN_API_KEYS_FILE`              | unset   | re-read file of extra API keys, revocable live (above) |
| `PLN_OPERATOR_KEYS_FILE`         | unset   | the same for operator keys                             |
| `PLN_KEYS_FILE_RELOAD_SECONDS`   | 5       | how often a key file is re-read, at most               |
| `PLN_GRADIO_RATE_LIMIT_PER_MINUTE` | = `PLN_RATE_LIMIT_PER_MINUTE` | per-address limit on Gradio work routes; 0 = off |
| `PLN_MAX_REQUEST_BYTES`          | 2097152 | larger API request bodies get 413, unread              |
| `PLN_LOG_BODY_MAX_BYTES`         | 16384   | how much of a request body reaches the session log     |
| `PLN_FORWARDED_ALLOW_IPS`        | unset   | proxies uvicorn trusts for `X-Forwarded-For`; unset = none |
| `PLN_CORS_ORIGINS`               | unset   | browser origins allowed cross-origin; unset = none     |

**`PLN_WORKER_POOL_SIZE=0` turns off the deadline and the admission limit**, not
just the subprocess. Neither is enforceable in-process — you cannot preempt a
GIL-holding Rust call — so inline mode gets no 504 and no 503, and a hyperon
abort takes the whole service down again. `GET /health` says so rather than
advertising protections it is not applying: `pln_execution.timeout_enforced` and
`admission_control` read `false`, and `timeout_seconds` is `null`. Inline mode
exists for the in-process contract tests (a forked child cannot see a
monkeypatched module global) and for debugging; it is not a deployment setting.

`PLN_MAX_RANK_COMPOUNDS` is now applied at every entrance to the ranking engine,
not just on `DrugAgeRankRequest`. The pool can arrive as a JSON field
(`POST /drugage/rank`) or inside a `(rank-drugage-lifespan (C1 … Cn))` form that
pydantic never sees — from `/query`, from a hand-written `/metta/run` body, or
from the chat tab. A hand-written 400-compound form went straight past the cap
into ~70 ms of GIL-held work per compound; it is now a 422 `too_many_compounds`
wherever it comes from.

`strategy="metta_sort"` gets its own, much smaller cap. Its MeTTa insertion sort
is O(n²): 6.1 s at n=10, 52.6 s at n=20, past the 60-second deadline by n=40 —
so requests between 40 and the published 60 were advertised as legal and
answered with a 504. Over `PLN_MAX_METTA_SORT_COMPOUNDS` it is a 422 naming
`linear`, which is the default and agrees with it bit for bit.

Because the Gradio UI is mounted on the same ASGI app and drives the same
pipeline, its chat handler routes through the same worker pool — so a query
typed into the UI no longer freezes every REST caller, and a REST ranking no
longer freezes the UI. The UI also builds its prompt with the same grounded
schema card, validates against the same runtime inventory, and applies the same
oversized-file guard, so the two surfaces cannot answer the same question
differently.

OpenAI calls have a 60-second timeout and one SDK retry by default; configure
`OPENAI_TIMEOUT_SECONDS` / `OPENAI_MAX_RETRIES` as needed. Every HTTP request,
each raw chat prompt, and each translated MeTTa query are written to
`pln_chat/logs/session_*.jsonl`. **Request bodies are logged truncated** to
`PLN_LOG_BODY_MAX_BYTES` (16 KB) with a note of the full size, and multipart
uploads to the UI are not logged at all: a whole body in the log made the log
grow by the size of the largest request.

**The request log holds no patient data**, on any route: not a patient object,
not a patient's own words, not a LinAge2 block, not a marker. For each route that
takes patient data, `api._LOGGED_KEYS` names the top-level keys that are logged as
sent; every other key keeps its name and its value is replaced by `"<not logged>"`
(`"<patient block not logged>"` for `patient`), so the log still shows the
request's shape. A placeholder never gives a size (the size of a short value names
it: `"Male"` is 6 bytes, `"Female"` 8). A body on one of these routes that is not a
JSON object is not logged at all; a body with nothing to withhold is logged byte for
byte.

| Route                 | Logged                                                            | Withheld                                         |
|-----------------------|-------------------------------------------------------------------|--------------------------------------------------|
| `/atlas/rank`         | `disease`, `sex`, `pc_groups`, `risk_window`, `candidates`, `audit`, `trace_level`, `require_complete`, `tv_policy`, `tv_k`, `tv_two_sided` (the risk area and LinAge2 group every patient of that group shares, and the run's settings) | `patient`; `pc_contributions` (this patient's own LinAge2 numbers) |
| `/query`              | `message`, the questions in `history`, the run's settings         | `patient`; every earlier **reply** in `history`  |
| `/metta/run`          | `metta_query`, the run's settings                                 | `patient`; `extra_atoms`                         |
| `/patients/preview`   | nothing (the body is the patient)                                 | every value                                      |
| `/linage2/analyze`    | `levers`                                                          | every other value (the patient, at the top level)|
| `/patients/from-text` | `reader`                                                          | `text`, `id`                                     |

Three of these are judgment calls. A **reply** is withheld even when no patient is
in the request: once a caller's patient has been in a conversation the service's
replies are about it, and a later turn's body cannot show whether one was.
**`extra_atoms`** is withheld because hand-written atoms are the documented other
way to state a patient (the My Patient tab's `.metta` download is one) and the log
cannot tell them from scratch facts. A **question** (`message`, the questions in
`history`, the chat box) is logged as typed: put the patient in `patient`, not in
the question.

The UI (the Gradio mount at `/`) follows the same rule. `app.create_combined_app`
registers which inputs of the UI's events carry patient data: the My Patient text
(Read, Build), the session's patient, and the chat history, whose replies are
withheld and whose questions are kept. An event without such an input is logged as
sent. A body the log cannot place (an event it was not told about, a call by
parameter name, a path that is not an API route, such as `/patients/preview/` with
a trailing slash) keeps only its envelope (`fn_index`, `session_hash`, ...). A UI
body that is not JSON (the `/login` form) is not logged.

**Request size cap.** An API request body larger than `PLN_MAX_REQUEST_BYTES`
(2 MB) is refused with **413 `request_too_large`** before it is buffered,
validated or logged, whether it declares a `Content-Length` or arrives chunked.
It used to be read whole first: a 20 MB body to `/patients/preview` was held in
memory and written into the session log, then rejected.

**CORS: no origins by default.** `PLN_CORS_ORIGINS` used to default to `*`,
which let any web page open in the operator's browser call this service,
including the ontology write routes, and read the answers. **This is a
behaviour change** for a browser client on another origin only: set
`PLN_CORS_ORIGINS` to a comma-separated allowlist (or `*` knowingly). Scripts
and agents are not browsers and are unaffected, and the Gradio UI is served
from the same origin.

## Endpoints

| Method | Path               | Purpose                                                    |
|--------|--------------------|--------------------------------------------------------------|
| GET    | `/health`          | Liveness + readiness check (PLN, OpenAI, KB, and DrugAge build) |
| GET    | `/ontology/files`  | List discovered `.metta` files (+ default selection, + which are excluded from execution) |
| GET    | `/kb/schema`       | What the KB actually holds: predicates, arities, fact counts, and which predicates are declared but empty |
| GET    | `/drugage/top`     | Rank the **whole** DrugAge build by calibrated lifespan effect — no LLM, no compound list |
| GET    | `/interventions`   | Which interventions target a hallmark of aging (and the reverse), with provenance — review records and bare `TargetsHallmark` facts kept apart |
| GET    | `/hallmarks`       | Every hallmark in the KB, its anchor components and its interventions |
| GET    | `/evidence/human`  | What HUMAN evidence the KB holds for an intervention — design, n, what was measured, what was found, PMID, tier; a null result and a missing record kept apart |
| GET    | `/genes/sources`   | Which gene tables this instance can answer from — CellAge curated + expression, GenAge human + models — with row counts and availability |
| GET    | `/genes`           | Filtered listing across all four gene sources: "which genes drive cellular senescence", "GenAge human genes", cross-source membership |
| GET    | `/genes/{symbol_or_entrez}` | Everything known about one gene, with provenance; `?infer=true` also lifts its CellAge rows into calibrated senescence `Effect` links |
| GET    | `/genes/intersection` | Genes two sources share — the CellAge ∩ GenAge answer — joined on entrez, with a warning when a symbol join is asked for across species |
| GET    | `/patients`        | List the built-in patient profiles                            |
| GET    | `/patients/markers`| Which biomarkers a caller-supplied patient may carry, and in what units |
| POST   | `/patients/preview`| Validate your own patient and see the atoms it becomes — no inference |
| POST   | `/patients/from-text`| A few lines of plain text (age, sex, smoking, labs with units, diagnoses) -> what was read, and a patient with LinAge2 scored in-process — the UI's "My Patient" tab; fixed rules, no LLM, unless `reader: "model"` |
| GET    | `/linage2/features`| The LinAge2 clinical clock's 59 inputs (NHANES codes, KB symbols, which read out a KB biomarker), the forms, the scoped stack, whether an all-cause baseline is loaded |
| POST   | `/linage2/analyze` | A patient's LinAge2 result, analysed without an LLM: per-lab years with causes credited under evidence, mortality hazard, absolute risk when a baseline exists, counterfactuals in years |
| POST   | `/query`           | Ask a natural-language question of the KB (goes through the LLM translator) |
| POST   | `/metta/run`       | Validate + execute a raw MeTTa query directly (no LLM call)  |
| POST   | `/drugage/rank`    | Rank real DrugAge compounds by lifespan/mortality effect, no MeTTa needed |
| POST   | `/atlas/rank`      | Rank one risk area's candidate interventions by PLN truth values, with routes and evidence (PeTTa + pln; see "The atlas ranker") |
| POST   | `/ontology/expand` | Extract new ontology entries from pasted paper text, gated against the KB's schema |
| POST   | `/ontology/apply`  | Write a previously-previewed MeTTa block to disk             |

Full request/response schemas are in `/docs` and `/openapi.json` once the
server is running.

Invalid model names, ontology selections, MeTTa, and unsafe ontology target
filenames return HTTP 422 before paid inference, PLN execution, or disk writes.

### Failures are HTTP failures

**This is a behaviour change.** A translator or runtime failure used to come
back as HTTP 200 with `intent: "clarification"`, `validation_valid: true`,
`pln_status: "empty"` and the upstream error text buried in `answer` — the
exact shape of a successful-but-empty answer, so a client filtering on status
never noticed. Every failure now carries its own status and a structured
`detail` with a machine-readable `code`:

| code                      | status | meaning                                           |
|---------------------------|--------|---------------------------------------------------|
| `prompt_too_large`        | 413    | the assembled prompt exceeds `PLN_MAX_PROMPT_TOKENS` — **checked before the call is made** |
| `context_length_exceeded` | 413    | upstream rejected the prompt anyway                |
| `api_key_required`        | 401    | the deployment sets `PLN_API_KEY` and none was sent |
| `api_key_invalid`         | 401    | the `X-API-Key` header was not recognised          |
| `request_too_large`       | 413    | the body is over `PLN_MAX_REQUEST_BYTES`; it was not read |
| `rate_limited`            | 429    | this address' own budget (`Retry-After` is set)    |
| `rate_limit`              | 429    | upstream throttling (`Retry-After` is set)         |
| `timeout`                 | 504    | upstream did not answer in time                    |
| `pln_timeout`             | 504    | PLN execution passed its per-request budget        |
| `connection`              | 502    | could not reach upstream                           |
| `upstream_error`          | 502    | any other OpenAI-side failure                      |
| `bad_json`                | 502    | the model answered with something unparseable      |
| `runtime_error`           | 502    | the MeTTa runtime raised (hyperon: an exception; PeTTa: a failed load, an expression that raised, a process that died, one that used more than `PETTA_MEMORY_LIMIT_MB` of memory, or — in inline mode, or a late `run_query_parts` part — one killed at its deadline) |
| `refused_form`            | 422    | PeTTa only: the program asked for something the PeTTa runtime does not run (a form outside its allowed set, a change to the space, a call by name); the program is at fault, a retry gives the same answer |
| `pln_worker_crashed`      | 500    | the MeTTa WORKER process itself died (under hyperon, almost always a hyperon abort; under petta a PeTTa-internal crash is already `runtime_error` and never reaches this, so this means the worker process itself died) |
| `missing_api_key` / `auth`| 503    | the service has no usable OpenAI credential        |
| `drugage_build_missing`   | 503    | `build/drugage_etl.metta` has not been generated   |
| `pln_overloaded`          | 503    | too many PLN tasks in flight (`Retry-After` is set)|

Nothing is lost: `detail` carries the original message, the `stage` it failed
at, and — for a translation failure — the token `usage` that was already
spent.

The **413 `prompt_too_large`** guard is the one that removes a whole class of
wasted calls. The default `/query` prompt pastes the curated `.metta` files
verbatim and already measures ~62,000 tokens; selecting a gene ETL file pushed
it to 417,000 and came back as a billed upstream 400. The size is now estimated
first (characters / `PLN_CHARS_PER_TOKEN`), the request is refused with the
estimate, the limit and the largest selected files named, and every successful
response reports its own `prompt_tokens_estimate`.

A failed translation also sets `intent: "error"` rather than borrowing
`clarification`, which is a real answer the engine gives when a question needs
narrowing.

## Bring your own patient

The personalized stack — risk, decomposition, counterfactuals, intervention
ranking, tiered supplements — used to work for exactly two people, so an app
user's biomarkers could not be scored at all. The inference never needed
changing: it reads `PatientAge`, `PatientSex` and `MeasuredZ` and nothing else.
What was missing was a typed surface and sanitisation.

`/query` and `/metta/run` now take a `patient` object. It is loaded into that
request's space(s) only and never written to disk (a `linage2` block's atoms go
only to the LinAge2 scoped space — see "…and your LinAge2 result"):

```bash
curl -X POST localhost:7860/query -H 'Content-Type: application/json' -d '{
  "message": "what is my 10-year CHD risk, and what should I do about it?",
  "patient": {
    "id": "W45", "age": 45, "sex": "Female", "smoking": "NeverSmoker",
    "markers": {
      "AgeAccelGrim": {"value": 2.1, "unit": "years"},
      "CRP":          {"value": 4.0, "unit": "mg/L"},
      "DNAmGDF15":    1.3
    }
  }
}'
```

A bare number is a **z-score** — standard deviations from the age- and
sex-adjusted mean, which is what the KB reasons in. A `value` is standardised
server-side and the response says exactly how (`derived: true` plus the
formula).

**`unit` is honoured, or the marker is refused.** It used to be read off the
payload and then ignored, so `CRP {value: 0.4, unit: "mg/dL"}` — 4 mg/L, an
ordinary result — was standardised as 0.4 mg/L and came back z = -1.61 "Low"
instead of z = +0.69, and every number downstream inherited it. A unit the
marker has an exact conversion for is converted, and the conversion appears in
`formula`; any other unit is a **422 `unsupported_unit`** naming what is
accepted. Omitting `unit` still means the reference unit. `GET
/patients/markers` publishes `accepted_units` per marker, so a caller never
needs a 422 to find out: CRP takes mg/L, mg/dL and µg/mL; FastingGlucose mg/dL
and mmol/L; HbA1c % (NGSP) and mmol/mol (IFCC, via the published master
equation); fasting Triglycerides mg/dL and mmol/L (NHANES's factor, the one the
My Patient tab reads with); the age-acceleration markers, the LinAge2 delta
`LinAgeAccel` included, take years; RDW and LowSerumAlbumin take a z only.
`GET /patients/markers` lists what is supported; `POST
/patients/preview` shows the atoms and each marker's Elevated/Normal/Low status
without running anything.

**Where a patient question runs.** A program that names a patient — a built-in
`Patient00N` or your `Caller_<id>` — runs in the *patient stack*: the shared
runtime stack minus seven files no patient form reads (the DrugAge species and
short entries, the DrugAge calibration, the human-evidence and hallmark-targeting
layers, the López-Otín anchors, the measurement-type vocabulary). The full shared
space sits at hyperon 0.2.10's head-symbol limit, and there the patient forms
abort the interpreter depending on details as small as one float — built-in
patients included (`rank-interventions-for-patient` for Patient001). In the
patient stack they answer, with at least 64 head symbols of margin, and wherever
the full stack answers at all the answer is byte-identical
(`tests/test_patient_stack.py`). A program that names no patient runs in the
*generic stack*: the shared runtime stack minus the four patient layers
(`patient_profile`, `pln_counterfactual`, `pln_risk_prediction`,
`pln_supplement_recommendation`), which no such program needs; one that uses a
patient layer's form without naming a patient still runs in the patient stack
(`core.pln_runner.needs_patient_layers`). Nothing runs in the full shared space.

**A z you send and a z we derive are not the same thing, and the atom cannot
say which is which.** `Reference.to_z` standardises against a single POOLED
mean and sd — there is no age/sex-stratified reference table in this
repository — so a derived z is *not* adjusted, while the convention published
at `GET /patients/markers` says z means adjusted. Both end up as the same
`(MeasuredZ <patient> <marker> <z>)`, and writing the difference into the space
would mean inventing an adjustment that was never made. So it is reported
instead: `derived: true` and the formula on the marker, a warning on the
patient naming every marker it applies to, and the caveat in the convention
text itself. Send `z` when you have a properly standardised measurement. The
one exception is age acceleration in years, which is divided by the KB's own
`grimaccel-sd-to-years` knob and is exact.

**`/patients/preview` takes the patient object at the TOP LEVEL**, not wrapped
in `{"patient": …}` the way `/query` and `/metta/run` take it. Send the wrapped
shape and you now get a **422** naming the stray key; it used to be accepted
with a 200 and a confident, well-formed description of an EMPTY patient — the
whole payload discarded, and every documented refusal (`unknown_marker`,
`invalid_sex`) bypassed because nothing was ever read. An endpoint whose job is
to check a payload must not answer for one it did not look at.

A malformed field is a 422 that names it, too: `{"markers": {"AgeAccelGrim":
{"z": "high"}}}` returns `invalid_marker_value` with the value it received,
where it used to escape as an unhandled `ValueError` and a 500 with no field
name in it.

**Honesty about the conversions.** There is no calibrated age/sex-stratified
reference table anywhere in this repository. The raw-value conversions use
documented coarse priors, in the same "curated prior" tradition as
`mechanistic_bridges.metta`, and are flagged `provisional: true` with their
source text. Send `z` when you have a properly standardised measurement.
Age acceleration in years is the exception — it is divided by the KB's own
`grimaccel-sd-to-years` knob, so the two can never drift apart.

**What it refuses, and why.** These are not pedantry; each one was reproduced
against the raw `extra_atoms` path:

* an id is namespaced `Caller_…` and must be alphanumeric. An id of
  `Evil) (= (grimage-weight $m) 9.9) (PatientAge Zzz 10` redefined a
  calibration knob and made `decompose-grimage` report weights of 9.9 for a
  *different, pre-existing* patient.
* a colliding id is refused. A second `Patient001` does not replace the first —
  the engine unions both, and `predict-risk-patient` then took 63 seconds and
  returned 512 answers, some pairing a point estimate from one age/sex branch
  with a confidence interval from another.
* `extra_atoms` may no longer carry `(= (…) …)` definitions unless
  `allow_definitions: true`. A definition does not shadow the KB's own.
* an unsupported marker (`LDL`) is rejected **with the supported list**, rather
  than carried as an atom nothing reads.
* a sex outside Male/Female is refused: the baseline CHD table is stratified by
  exactly those two, and a third branch would be an invented number.
* a query naming a patient the KB does not hold is flagged
  `unpersonalized` — `rank-interventions-for-patient` otherwise returns a
  confident population-level ranking for a typo'd id.
* `medications` (`["Metformin"]`, from the drugs the KB holds an interaction fact for; anything else is a
  422 naming them) becomes `(CurrentMedication <id> <drug>)` in the **shared** space only — not in `atoms`, not
  in the LinAge2 space — so a supplement plan, and `(supplement-for-patient …)`, flag a supplement that
  interacts with it. It changes no ranking and no LinAge2 number ("already taking" is not modelled).
* a patient with no **elevated** value the KB has a curated edge into (CRP, DNAmGDF15,
  DNAmPACKYRS, DNAmPAI1, FastingGlucose, HbA1c, LowSerumAlbumin, RDW, Triglycerides) is told so: `patient.warnings` says its
  diagnosis returns `()`, every supplement tier is empty and its ranking is the population
  one, and a `diagnose-patient`, `recommend-supplements[-patient]`, `supplement-for-patient`
  or `rank-interventions-for-patient` form naming it carries the same note in `warnings`.
  That is "nothing to work from", not "no cause": a typed diagnosis, a lab with no edge
  (creatinine, blood pressure, cholesterol), a low value, and a glucose or a triglyceride not typed as fasting count for
  none of them. One exception: a reported heart disease (`prevalent_chd`) is an observation the diagnosis alone explains
  (a prevalence item, never a measured value), so for such a patient the diagnosis answers and the plan and ranking
  still have nothing to work from. `PatientCondition` is in the shared space only and is not in `atoms`.

### …and your LinAge2 result

GrimAge is a DNA-methylation clock almost no app user has. **LinAge2** (Fong et
al. 2025, npj Aging) is a mortality clock built from routine labs, and the
`Rejuve/LinAge2-Python` service already returns, per person, a biological age,
the BA−CA delta in years and one years-contribution per model input. Forward
that response under `patient.linage2` and it becomes part of the same
request-scoped patient:

```bash
curl -X POST localhost:7860/query -H 'Content-Type: application/json' -d '{
  "message": "which of my labs make me biologically older, and what could I do about it?",
  "patient": {
    "id": "W58", "age": 58, "sex": "Male", "smoking": "CurrentSmoker",
    "markers": {"HbA1c": 1.6, "CRP": {"value": 1.2, "unit": "mg/L"}},
    "linage2": { … the LinAge2 /predict response body, as received … }
  }
}'
```

What it becomes: the `LinAgeAccel` clock marker (`z = delta / linage-sd-to-years`,
8.66 years per SD, the spread of the delta across the model's training cohort) plus
one `(LinAgeContribution <Patient> <Input> <years> Measured|Imputed)` atom per
input. What it unlocks — the dedicated forms, which the translator emits for
matching questions and which run in their own **query-scoped space**
(`routed: "linage2"`; see "Demo query forms"). A program may mix them with other
forms — "my LinAge2 drivers and my supplement plan" — and is then split per
top-level expression: the `linage-*` forms run in the scoped space, the rest in the
generic one, in one request (one deadline), and the answers come back in program
order (`routed: "linage2+generic"`). Put each form on its own line: an expression
that nests a LinAge2 form inside another form cannot be split, and the response
warns about it. The generic
space receives the patient **without** the LinAge2 atoms (`LinAgeDelta`,
`LinAgeContribution`, the `LinAgeAccel` z): with them, hyperon 0.2.10 aborts on
`diagnose-patient`, `predict-risk-patient` and `recommend-supplements-patient` for
that patient, and nothing there reads them anyway.

| form | answers |
|---|---|
| `(linage-decomposition-patient &self <P>)` | every input's years, measured and imputed apart, the totals, the explicit age-term residual, and for the six inputs that read out a KB biomarker the hallmark causes — credited **only under a witness** |
| `(linage-hazard-patient &self <P>)` | the relative all-cause-mortality hazard, `1.093^delta`, always |
| `(linage-risk-patient &self <P>)` | an absolute ten-year risk — only when the generated NHANES all-cause baseline is loaded |
| `(linage-counterfactual-patient &self <P> <Lever>)` | how many LinAge2 years normalizing the lever's driver would remove, through the causal graph |
| `(linage-scenarios-patient &self <P>)` | the four standing levers at once |

**Send the witnesses.** A LinAge2 contribution's *sign is not the lab's
direction*: the per-input weights are sex-specific projections that flip sign
between the male and female models (CRP is +4.4 months/SD in women and −0.2 in
men). So the engine credits a cause to an input only when the patient's own z for
the biomarker it reads out is Elevated — or, for the cotinine input, when the
patient is a `CurrentSmoker`. Send `CRP`, `HbA1c`, `FastingGlucose` (z or value), `RDW` or `LowSerumAlbumin` (z
only) and `smoking` alongside the block; without any of them the years come back with no causes
and every counterfactual is 0, and the builder warns you so.

**Or just type it.** `POST /patients/from-text` takes `{"text": "58M, smoker,
albumin 4.1 g/dL, HbA1c 6.4 %, CRP 3.1 mg/L"}` and scores LinAge2
in-process from parameters extracted out of `Rejuve/LinAge2-Python` (matches the
service to 2e-14 years; `docs/linage2_integration.md §9`), so no service and no
pasted JSON are needed. It returns `read` — every value as typed, converted to
LinAge2's unit, with a status — and, when everything is usable, `patient`: send it
as `patient` anywhere above. A value whose unit cannot be pinned down (`CRP 3.1`:
mg/L or mg/dL?) is not guessed; `ok` is false and `problems` says which. The same
value doubles as the knowledge base's witness (CRP in mg/L, HbA1c, a *fasting*
glucose, RDW and a low albumin against LinAge2's reference, a *fasting* triglyceride, the stated smoking
status), so causes can be credited without typing
anything twice. This is what the Gradio UI's **My Patient** tab does; the patient
then lives in that browser session only.

`reader` is `"auto"` by default: a language model reads the text when the server has
`OPENAI_API_KEY` (`PLN_EXTRACT_MODEL`; the text is sent to OpenAI), else the text is read
as canonical lines. `"model"` insists on the model, `"lines"` (or the older name `"rules"`)
never calls it. The model returns each fact with the number and unit as written and the
quote that holds them; code checks every item against the text (the quote is in it, the
number and unit are in the quote, nothing inside a statement about someone else is the
person's) and the same unit, range and contradiction rules as for canonical lines apply,
so a unit is never guessed. Canonical lines are one fact per line, like the tab's examples
(`58 year old male, current smoker`, `albumin 4.1 g/dL`, `blood pressure 142/88`, `weight 61 kg`,
`height 5'3"`, `diagnoses: hypertension`, `medications: metformin`); anything else is listed
as not understood. The response says what happened: `reader_used` (`"model"` or `"lines"`),
`model_error` (`{code, message, configuration}` when the model was asked for but the text was
read as lines: `timeout`, `refused`, `truncated`, `bad_output`, ...), `discarded` (the model's
items that failed a check, `{quote, kind, why}`) and `statements` (`{index, line, start, end,
text, outcome}`). `reader: "model"` answers 503 `model_reader_not_configured` without the
server's `OPENAI_API_KEY` (or with a `PLN_EXTRACT_MODEL` that lacks strict structured outputs);
the model reader answers 413 `text_too_long_for_model_reader` over `PLN_EXTRACT_MAX_CHARS`
(4,000). Changed in API 3.0.0: the default was `"rules"`, and `read_as_text` and `suggestions`
are gone with the rewrites they described.

**No LLM needed.** `POST /linage2/analyze` takes the same patient at the top level
(the `linage2` block required, plus optional `levers`) and returns the whole
picture as JSON: decomposition, hazard, risk (or the reason there is none),
counterfactuals. `GET /linage2/features` publishes the 59 input codes and which
six can be explained. The refusals, each a 422 with a code:
`unknown_linage2_feature`, `duplicate_linage2_feature`, `linage2_inconsistent`
(delta ≠ BA − CA), `linage2_age_mismatch` (a result computed for another age),
`implausible_linage2_delta`, `implausible_linage2_contribution`,
`duplicate_clock` (a block and a bare `markers.LinAgeAccel`), `unknown_lever`,
`linage2_required`. A `linage-*` form naming a patient with no LinAge2 result is
valid, empty, and **warned** — the built-in patients have none.

Design, measurements and limits: `docs/linage2_integration.md`.

## Discovery without an LLM

The questions that used to be unanswerable are now plain GETs. None of them
spends an OpenAI call, and none of them needs the caller to already know the
answer.

**"Which drugs extend lifespan in mice with the strongest evidence?"** —
`POST /drugage/rank` only ever scored a pool the caller supplied, so the
translator invented a four-compound pool and ranked that. `GET /drugage/top`
ranks every scorable compound in the build — **1,035** of the 1,043 DrugAge
lists, the other 8 reporting no lifespan change on any row, and both numbers
are in the response (`total_compounds`, `total_compounds_in_source`,
`unscorable_compounds`):

```bash
curl 'localhost:7860/drugage/top?n=10&species=Mus_musculus&itp_only=true'
# -> Rapamycin +0.319, Astaxanthin +0.304, 17alpha-estradiol +0.304,
#    Canagliflozin +0.251, NDGA +0.251, Aspirin +0.231, Acarbose +0.187 ...
#    each with its species, sex, significance, change %, PMID and evidence tier
```

Filters compose: `species=`, `clade=` (Vertebrate / Invertebrate / Fungi /
Protozoa), `itp_only=`, `significant_only=`, `min_confidence=`, `n=`, and
`direction=harmful` to rank the compounds that SHORTENED lifespan, most harmful
first.

This one is scored in Python rather than in MeTTa, and the reason is not
performance: ranking 1,043 compounds would be 1,043 engine calls, and loading
the rows to rank them in one space **aborts** hyperon (a non-unwinding panic
past a few hundred rows in a variable-slot match). The scorer reads its
constants out of `drugage_calibration.metta` / `epistemic_calibration.metta` /
`species_taxonomy.metta` at load time — tuning a knob retunes both paths — and
`tests/test_drugage_discovery.py` asserts it reproduces the engine bit for bit.

**"Which interventions target mitochondrial dysfunction?"** and **"which
hallmarks does rapamycin target?"** — both directions of a relation that kept
returning empty, for two separate reasons: the translator reached for
`TargetsHallmark`, which the ontology declared and nothing populated, and
`Rapamycin` did not exist as an atom anywhere in the runtime, so any query
naming it was rejected with a 422.

```bash
curl 'localhost:7860/interventions?hallmark=MitochondrialDysfunction'
curl 'localhost:7860/interventions?intervention=Rapamycin'
curl 'localhost:7860/interventions?intervention=Fisetin'
curl localhost:7860/hallmarks
```

`hallmark_targeting.metta` populates `TargetsHallmark` — one line per curated
review record, plus Rapamycin (Harrison 2009, PMID 19587680; Saxton & Sabatini
2017, PMID 28283069) and Metformin (Bannister 2014, PMID 25041462). So the
predicate the translator kept reaching for is now the RIGHT form, in MeTTa too:

```
!(match &self (TargetsHallmark Rapamycin $h) $h)
!(match &self (TargetsHallmark $i MitochondrialDysfunction) $i)
!(hallmarks-of &self Rapamycin)
!(interventions-for &self CellularSenescence)
```

The response keeps the two shapes apart, and this is deliberate:

* `evidence` — a López-Otín 2023 review record, with the species model, the
  reported outcome text, the review reference number and the publication;
* `targeting` — a bare `(TargetsHallmark …)` fact, with its publications and
  `provenance: "targeting_fact"`. It says WHAT the intervention acts on and
  nothing else. Padding it out into an evidence record would mean inventing a
  species model and an outcome sentence no source states.

A link that a record already covers is not repeated under `targeting`. An
intervention with no link of either kind (say `?intervention=Berberine`) still
gets an explicit `note` saying the curated layer is a review table rather than
a census — not silence.

**`TargetsHallmark` is a targeting claim, not a causal edge.** It carries no
truth value, and it does NOT put the intervention into a chain: `!(infer &self
Rapamycin CoronaryHeartDisease)` still returns nothing, and rapamycin still
does not appear in `rank-interventions`. That is correct, not a gap. The
obvious shortcut — hanging rapamycin off the existing
`DeregulatedNutrientSensing -> InsulinResistance -> FastingGlucose -> CHD` axis
— would get the SIGN wrong: chronic rapamycin *causes* glucose intolerance in
mice while extending lifespan (Weiss 2018, PMID 29579736), and the KB records
that as a `Limitation` fact rather than a comment. An LLM will make that chain
on request; the point of the deduction layer is that it will not.

**"What does the evidence say about metformin in HUMANS?"** — this used to be
answered in prose. The answer was true (the bulk data loaded here — DrugAge,
GenAge, CellAge — is model-organism and cell evidence, which cannot speak to
people) but it was un-grounded: there was nothing in the KB to point at, so the
honest answer had to be *written* by a language model. `human_evidence.metta`
is the record set, and `GET /evidence/human` reads it:

```bash
curl 'localhost:7860/evidence/human?intervention=Metformin'
curl 'localhost:7860/evidence/human?intervention=DasatinibPlusQuercetin'
curl 'localhost:7860/evidence/human?intervention=dasatinib+quercetin'   # same thing
curl localhost:7860/evidence/human           # the whole table
```

**The name is resolved, not string-matched.** This endpoint used the same
`CompoundResolver` as `/drugage/rank` only from the 2026-09-28 fixes onward;
before that the lookup was a case-insensitive equality, so `omega-3` and
`dasatinib+quercetin` returned "no curated human study" while `Omega3` and
`DasatinibPlusQuercetin` were both covered — the endpoint denying evidence it
holds, which is the one mistake a layer built to separate "no record" from "no
effect" cannot afford. `+`, `&` and `and` between two compounds all name the
combination. The response carries a `resolution` block (`query`, `matched`,
`method`, `score`) so a caller can see which name was actually read; a `method`
of `ambiguous` means nothing was looked up and the suggestions name the
candidates.

```
Metformin
  Bannister2014_Metformin_Survival  ObservationalCohort  n=78241
      result ReportedBenefit   tier Epidemiological   PMID 25041462
  Barzilai2016_TAME_Metformin       PlannedTrial       n=null
      result NotYetReported    tier null              PMID 27304507
```

Each record carries its design (`RandomizedControlledTrial` /
`ObservationalCohort` / `OpenLabelPilot` / `PlannedTrial`), its n, what was
measured, what was found, the PMID and an `evidence_tier` drawn from
`epistemic_calibration.metta`. The point of the shape is the three states prose
destroys:

* `result: "ReportedNull"` — somebody measured it in people and nothing
  changed. Dasatinib + quercetin returns three records from two trials, and one
  of them is the null: pulmonary function in 14 people with IPF was
  **unchanged** (Justice 2019, PMID 30616998), from the same n=14 pilot whose
  physical-function measures improved. A summary sentence keeps the first and
  loses the second.
* `evidence_tier: null` with `result: "NotYetReported"` — **TAME has not
  reported.** Barzilai 2016 (PMID 27304507) is the trial's design rationale, not
  a result, so the record deliberately carries no tier and no truth value. This
  is the most consequential fabrication available in this field, and the record
  shape is built so it cannot be committed by accident.
* no record at all — an explicit `note` ("an absence of a RECORD, not evidence
  of absence"), never an unexplained empty list. Omega-3 is a fourth case: its
  human tier already lives in `supplement_evidence.metta`, so it comes back
  under `cross_references` rather than duplicated here.

Nothing in this layer carries a truth value or adds an edge to the graph
`infer` traverses — same stance as `TargetsHallmark`. A study record says what
was measured in how many people and what was found; turning that into a signed,
weighted causal edge is a separate act of calibration a curator performs
deliberately.

In MeTTa, the same thing:

```
!(human-evidence &self Metformin)
!(human-evidence &self DasatinibPlusQuercetin)
!(human-evidence-interventions &self)
```

**"What would his risk look like if he had never smoked?"** — recorded as an
honest Gap, and it was one. `PatientSmoking` reached **zero** inference paths:
before `lifestyle_evidence.metta` it appeared in its type declaration, two
patient facts, one doc line and a regex in `api.py`, and nothing consumed it.

The fix is not a `smoking -> CHD` edge. The risk model reads exactly one
predictor — the composite clock `AgeAccelGrim` — and a parallel smoking term
would double-count an exposure the clock already carries. GrimAge carries it
explicitly: `DNAmPACKYRS` is a GrimAge component built from 172 CpGs and is the
DNAm surrogate *for* pack-years. So the wiring is the one the clock's own
construction implies:

```
SmokingCessation --Neg--> SmokingPackYears --Pos--> DNAmPACKYRS  (PartOf GrimAge)
```

and the existing machinery does the rest — `resolve-lever` routes the lever to
the driver it reduces, `cf-parts` finds `DNAmPACKYRS` among the clock's
components, and `project-risk` turns the clock reduction into absolute risk.
Not one line of the counterfactual or risk layer changed.

```
!(counterfactual-patient &self Patient003 SmokingCessation)
;; => (Counterfactual SmokingCessation AgeAccelGrim (expected-delta -0.21)
;;       (signed Neg (stv 0.21 0.85)) (Via (DNAmPACKYRS)))

!(project-risk-patient &self Patient003 SmokingCessation)
;; => (ProjectedRisk SmokingCessation CoronaryHeartDisease
;;       (point 0.2226…) (reduction 0.01369…) (delta-clock -0.21)
;;       (confidence 0.85) (Via (DNAmPACKYRS)))
;;    23.63% -> 22.27% absolute over ten years.
```

`Patient003` is a new, **synthetic** smoking-dominant profile in
`lifestyle_evidence.metta` — a 64-year-old male CURRENT smoker with a strongly
elevated `DNAmPACKYRS` and normal senescence, inflammation and metabolic
markers, the third axis alongside senescence-dominant `Patient001` and
metabolic-dominant `Patient002`. `Patient002` was NOT edited to demo this,
although he is a `FormerSmoker`: his numbers are quoted in the evaluation and
pinned by a test, and rewriting a published patient to make a new feature look
good is how a knowledge base stops being trustworthy. (`Patient003` was written
a former smoker too, at first — which made the file's own flagship demo a case
the lever does not apply to, and it returned the full benefit only because the
precondition did not exist yet.)
`Patient001`'s and `Patient002`'s answers are byte-identical before and after.

Two consequences worth reading literally:

* The lever acts on `DNAmPACKYRS`, not on the status string. A caller-supplied
  smoker who sends no `DNAmPACKYRS` gets an expected delta of 0 and an empty
  `(Via ())`, and `POST /patients/preview` warns about exactly that — the zero
  means "no measured pack-years signal to act on", not "quitting would not
  help".
* **And the symmetric case, which is the one that mattered.** `DNAmPACKYRS` is
  an elastic-net estimate with real error that also responds to second-hand
  exposure, so an elevated value in a NEVER SMOKER is an ordinary data state —
  and it used to buy them a quantified benefit from quitting, byte-identical to
  a smoker's, silently. The knowledge base now declares
  `(LeverRequiresSmoking SmokingCessation CurrentSmoker)`, and `/query`,
  `/metta/run`, `/patients/preview` and the chat tab all warn when a query
  names a lever the patient cannot pull. The ENGINE does not yet enforce it:
  the curated KB is at hyperon 0.2.10's ceiling (four more trivial rule
  definitions before it aborts — measured, and asserted by
  `tests/test_smoking_lever.py`), and the composition below spends that budget.
  A caller talking to hyperon directly still gets the ungated number. That gap
  is recorded in `pln_counterfactual.metta` §3b rather than papered over.
* Quitting does not restore a never-smoker, and **the engine now applies that
  discount instead of only documenting it.** The cessation edge's strength is
  0.39, anchored on Duncan 2019's HR of 0.61 (95% CI 0.49–0.76) for quitting
  within 5 years versus continuing (PMID 31429895). `resolve-lever` routed the
  lever to the driver it reduces and DROPPED that edge, so the counterfactual
  answered "if the exposure burden vanished" for a question that asked "if he
  quits" — the exact claim the file's own `Limitation` fact says it does not
  make. Measured on Patient003: **−0.21 at confidence 0.85 before, −0.0819 at
  0.324 now**, and a projected 10-year CHD reduction of 0.54 percentage points
  rather than 1.37. It agrees exactly with
  `!(infer &self SmokingCessation DNAmPACKYRS)`, which it used to contradict.
  The same silent discard affected every intervention lever:
  `DasatinibPlusQuercetin` returned the senescence driver's number byte for
  byte, and now carries its own `(stv 0.70 …)`.
* Joehanes 2016 is tiered **Epidemiological (0.60)**, not `MultipleHumanTrials`
  (0.85). It is an observational 16-cohort EWAS meta-analysis, and this ladder
  orders DESIGNS, not sample sizes — `Epidemiological` sits below
  `SingleHumanTrial` precisely because pooling observational cohorts does not
  make them a trial. Duncan 2019, in the same file, was already tiered that way.
  Two observational studies cannot sit 0.25 apart on a design ladder.

**"Which genes drive cellular senescence?"**, **"GenAge human genes"** and
**"CellAge ∩ GenAge"** — the first returned four hallmark *components*
(`TelomereAttrition`, `DNADamage`, …) and not one of CellAge's 927 curated
genes; the second came back empty; the third could not be expressed at all. And
the one workaround failed too: selecting `cellage_genes.metta` or
`genage_models_etl.metta` as `ontology_files` took the prompt to 417k / 386k
tokens, over OpenAI's limit.

The prompt half is fixed (an oversized file becomes a schema card — see the KB
size note below). `GET /genes` is the other half:

```bash
curl 'localhost:7860/genes?source=cellage_curated&effect=Induces'      # 417 rows
curl 'localhost:7860/genes?source=cellage_curated&effect=Inhibits'     # 510 rows
curl 'localhost:7860/genes?source=genage_human'                        # 307 rows
curl 'localhost:7860/genes?source=genage_models&organism=Mus%20musculus'
curl 'localhost:7860/genes/TP53'                                       # or /genes/7157
curl 'localhost:7860/genes/intersection'                               # 113 genes
curl localhost:7860/genes/sources
```

```
GET /genes?source=cellage_curated&effect=Induces
  AAK1    22848  Induces  UnspecifiedSenescenceType  NonCancerCellContext  PMID_26583757
  ABCB1    5243  Induces  StressInducedSenescence    CancerCellContext     PMID_10825123
  ...  total 417, truncated true
```

These are **curated experimental annotations, not inference.** A CellAge effect
label means a curator read a paper reporting that gene inducing or inhibiting
senescence in a cell line. Nothing in a plain `/genes` response is ranked,
weighted or derived.

Four things about the shape are deliberate:

* **It is read from the CSVs under `data/`, not from the generated MeTTa.**
  `build/` is gitignored and is not on `_discover_metta_files`'s path, the files
  are 8-14x over `PLN_MAX_KB_FILE_BYTES`, and loading one into a hyperon space
  aborts the interpreter. There is also a data reason:
  `genage_models_parser.py:57` writes the sanitised atom back out as the gene
  name, so `aak-2` is emitted as `(GeneSymbol aak_2 "aak_2")` and the real
  symbol is gone. The index keeps `aak-2`. When the unpacked tables are missing
  (they are gitignored) the committed `.zip` archives are read in memory
  instead, and a source that cannot be read at all comes back
  `available: false` with a note — never a silently short answer.
* **One record per (source, row), not per gene.** CellAge annotates TP53 three
  times, one per senescence type; collapsing those would pick a winner no source
  picked. Records are *sparse* — a CellAge row has no `organism` key at all
  rather than `organism: null`, because a null there would read as "looked and
  found nothing". `GET /genes/sources` lists which keys each source contributes.
* **Entrez is the join key.** CellAge ∩ GenAge human is 113 genes by entrez and
  112 by symbol — close enough to look interchangeable, and it is not. Against
  `genage_models` the gap stops being cosmetic: 1 gene by entrez, 67 by symbol,
  and those 67 are worm/yeast/fly ORTHOLOGUES that happen to share a name
  (`ATM`, `AKT1`, `BRCA1`), not the same gene measured twice. A symbol join
  across that boundary always returns a `warnings` entry saying so.
* **Every listing is capped** (200 max) and carries `total` with an explicit
  `truncated` flag, so a page is never mistaken for the whole answer.

Each record also carries `metta_row_id` — the atom the ETL gives that row
(`CellAgeRow_869`, `GenAgeHumanRow_5`) — so a Python answer can be traced back
to the MeTTa the engine would see. Rows the ETL filters out (an `Unclear`
CellAge effect, an organism the models parser does not map) carry `null` there,
which is how you can tell.

**A real ETL defect, fixed in passing.** `cellage_etl.py` built its provenance
token as `f"PMID_{atom(ref, 'PMID_')}"`, and `atom()` already prepends `PMID_`
to an all-digit reference — which every CellAge reference is. So every CellAge
provenance atom read `(ReportedIn CellAgeRow_0 PMID_PMID_26583757)`: a symbol
matching no real PMID and joining to nothing. The ETL now emits
`PMID_26583757`, **so regenerating it changes the generated symbol**; readers
normalise both spellings, because a `build/` made before the fix is still on
disk and still has to be readable.

**Gene inference, opt-in:** `GET /genes/{gene}?infer=true`

```bash
curl 'localhost:7860/genes/TP53?infer=true'
# -> (Effect Gene_TP53 CellularSenescence Pos (stv 0.7 0.35))  x3, one per row
curl 'localhost:7860/genes/SIRT1?infer=true'
# -> (Effect Gene_SIRT1 CellularSenescence Neg (stv 0.7 0.35))
```

This is the one place in the gene stack a number is produced. It selects the
gene's CellAge rows, injects them into a query-scoped hyperon space with
`cellage_calibration.metta`, and lifts each into a signed, calibrated link — the
same architecture as the DrugAge lift, with a smaller stack
(`pln_runner.CELLAGE_STACK`). In MeTTa:

```
!(cellage-effect &self CellAgeRow_869)
!(cellage-gene-effects &self Gene_TP53)
!(genes-affecting-senescence &self Increases)
```

**These three run inside the query-scoped space that `GET /genes/{symbol}
?infer=true` builds — not through `POST /metta/run`.** The rules are loaded in
the generic space, but the CellAge rows they match are not (a variable-slot
match over ~900 of them aborts hyperon 0.2.10, which is why the slice is capped
at 100 and built per query). Sent to `/metta/run`, the first two are a 422
naming `CellAgeRow_869` / `Gene_TP53` — symbols the generic space does not hold
— and the third used to be the worse case: a 200 with `pln_status: "empty"`,
`pln_results: []` and an EMPTY `ungrounded_predicates`, which by the reading
rule two sections below says "no genes increase senescence". It now carries a
warning saying the space holds no rows for that rule and naming the endpoint
that does. The same warning covers the `drugage-*` accessors, and is derived
from the runtime inventory rather than a hand-kept list, so a new scoped layer
is covered the day it lands.

The returned `semantics` block says where both numbers come from, every time:

* **strength is a curated prior, identical for every curated row.** CellAge
  records a direction and no effect size, so there is no magnitude to report and
  none is invented. A per-row spread here would rank genes by a number no source
  states.
* **confidence is `(evidence-confidence InVitro)`** from
  `epistemic_calibration.metta`, written as that lookup rather than as a
  literal — retuning the tier retunes this layer, and a test proves it by
  retuning it.
* **the ETL's own numbers are not used.** `build/cellage_genes.metta` also
  carries `(Causes Gene_TP53 (Increases CellularSenescence) (stv 0.82 0.70))`.
  Those are computed by `cellage_etl.calibrated_stv` from the senescence type
  and the cancer-cell flag; they do not come from `epistemic_calibration.metta`,
  they are not calibrated, and this layer ignores them.

Three absences are reported rather than papered over. An `Unclear` CellAge
curation yields **no** link — the source declined to state a direction, so
neither does the engine. A gene with no CellAge row says so instead of returning
an empty list. And the expression signatures (1,259 genes differentially
expressed in senescent cells) are deliberately **not** lifted: a gene going up
in senescent cells is a correlation, and lifting it into `(Effect …)` would
convert association into causation at scale.

**This layer does not chain senescence to mortality.** `CellularSenescence` is a
hallmark, not an outcome, and the obvious bridge would get the sign wrong in
half the biology — senescence is tumour-suppressive in a cancer cell and
damaging in an ageing tissue. The KB holds no evidence that fixes that sign, so
no gene falls out of a mortality ranking on the strength of a CellAge row. Same
stance as `TargetsHallmark`.

The slice is capped at **100 rows**, enforced before hyperon is called, because
the failure it prevents is an abort rather than an exception. Measured on this
machine against `!(genes-affecting-senescence &self Increases)`: 125 rows fine,
150 rows abort. `build/` being gitignored, the selector falls back to a
committed 25-row fixture and the response says which one it used — a sample is
never presented as the corpus.

**"List your data sources and counts"** — `GET /kb/schema`, below.

### Valid, and guaranteed to return nothing

The ontology DECLARES a much larger vocabulary than it populates.
`logical_predicates.metta` declares `Predicts`, `Extends`, `HazardRatio`, the
gene predicates and the DrugAge row predicates; the generic runtime space holds
**zero** facts for any of them. A query over one of those is perfectly
well-formed MeTTa and returns nothing — which reads exactly like "the answer is
no". The translator emitted `TargetsHallmark` three times in the 2026-09-18
evaluation, and `UsesIntervention` / `AvgLifespanChangePercent` three more.
(`TargetsHallmark` and `Causes` have since been populated by
`hallmark_targeting.metta` and are no longer on that list — `GET /kb/schema` is
the live answer, not this paragraph.)

Two changes remove that failure mode:

* `GET /kb/schema` reports the truth — every grounded predicate with its arity,
  fact count and source files, plus `declared_but_empty_predicates`. It is also
  the answer to "what data do you have and how much of it".
* every `/query` and `/metta/run` response carries `ungrounded_predicates` and
  `validation_warnings`. An empty `pln_results` next to a non-empty
  `ungrounded_predicates` means *the KB cannot express this relation*, not *no*.
* and the third case, which this rule used to misread: a rule that IS loaded
  whose DATA lives in a scoped space. `ungrounded_predicates` is empty there,
  because the predicate is declared and the rule is real — so those responses
  now carry an explicit `warnings` entry naming the predicates that hold no
  facts here and the endpoint that does serve them. **An empty `pln_results` is
  only a real "no" when `ungrounded_predicates` AND `warnings` are both
  empty.**

The same inventory now backs the validator and the LLM's system prompt. That
also fixes the **opposite** bug, which was quietly worse: the symbol registry
only ever harvested type declarations, `Inheritance` and `InstanceOf`, so 71
symbols that genuinely exist in the KB — `MTORC1`, `AMPK`, `SIRT1`, `Mouse`,
`Human`, `CDKN2A_P16` — were reported as unknown, and `/metta/run` answered 422
to queries the engine would have served. Validation is now measured against the
actual ground atoms. (A p-value written as `2.0e-75` also no longer contributes
two imaginary "unknown symbols".)

**A note on KB size:** hyperon 0.2.10 panics once a space gets too large, so
any `.metta` file over `PLN_MAX_KB_FILE_BYTES` (default 60 KB — currently
just `drugage_etl_short.metta`) is excluded from execution (`run_query`,
`/metta/run`'s default validation) but still listed by `/ontology/files`
under `excluded_from_runtime`. It's still queryable in stub mode (no
`hyperon` installed / `PLN_RUNTIME_AVAILABLE=false`).

There is a second, sharper limit on the same space, and it is not about file
size — nor, as this document said until the 2026-09-28 re-test, about how many
expressions or rows the KB holds. **It is the number of distinct key atoms in
the space** — every distinct symbol, variable, number and string, so in practice
distinct predicates and values. hyperon 0.2.10 (the latest release) decodes its
trie keys wrongly past about 1,024 of them (upstream issues #1076 and #1095; the
one-line fix, PR #1081, is unreleased): such a space loads and answers exact
lookups, and aborts when a query reads back an atom stored past that point — a
match that binds it, or a result template the interpreter evaluates, such as
`(pair $i $h)`. The full shared stack holds about 1,064, which is why
`(match &self (TargetsHallmark $i $h) (pair $i $h))` aborted it; the generic
stack holds about 804 and keeps a margin of 77 rows of three new key atoms
(`tests/test_generic_stack.py`). Measured earlier in units of head symbols, with
`predict-risk-patient` for Patient001:

| Added to the space the query runs in | Result |
| --- | --- |
| patient stack + 400 atoms under ONE new head symbol | answers |
| patient stack + 86 new head symbols | answers |
| patient stack + 87 new head symbols | non-unwinding panic, process dies |
| full shared stack + 1 new head symbol | non-unwinding panic, process dies |

`tests/test_kb_head_symbol_budget.py` asserts the mechanism in the stack the app
actually runs each query in: 400 atoms under one new head symbol answer, 256 new
head symbols abort.

The panic is in `hyperon-space/src/index/trie.rs` and no `except` can catch it.
In the API it surfaces as a 500 and a replaced worker (`core/executor.py`
exists for exactly this); in the test suite it killed the run with "Fatal
Python error: Aborted" and no failing test to point at.

**Why this matters more than the atom count.** Trimming rows buys nothing:
reshaping the human-evidence records to one atom per study rather than one per
field helped because it removed *predicates*, not because it removed
expressions. The full shared stack has no margin at all, which is why no query
runs in it: a program that names a patient runs in the patient stack, every other
program in the generic stack (see "Where a patient question runs" above), a
program made only of human-evidence forms in its own four files, and the LinAge2
and DrugAge forms in theirs (`core.pln_runner`).

**Why a generated file in the root no longer crashes it.** Execution loads only
the curated stack (`_INFERENCE_STACK`), never every `.metta` in the root. The
deployment the 2026-09-28 re-test ran against loaded the whole root, so a
generated ETL file left there — a head symbol per field predicate — took every
inference query to a 500 at once, while the endpoints that do not go through
the shared space (`/drugage/*`, `/genes*`, `/evidence/human`, `/hallmarks`)
kept working. `scripts/run_etl.sh` still refuses to write to the repo root, for
this build's own reasons: the NHANES reference ETL's output would overwrite the
committed rules in `nhanes_reference.metta`, and the code reads generated
records from `./build`. `tests/test_kb_head_symbol_budget.py` checks the
refusal.

`tests/test_human_evidence.py` also carries the query that died, re-run in a
**subprocess**, so the next regression is a red test rather than a dead process.

The same size question applies to the **prompt**, and used to be fatal there.
The LLM context pasted every selected file verbatim; selecting a CellAge or
GenAge ETL file took the prompt to 417,000 tokens and the call came back as a
billed upstream 400. A selected file over `PLN_PROMPT_FILE_MAX_BYTES`
(default 25 KB) is now replaced by its **schema card** — `cellage_genes.metta`
goes from ~131,000 tokens to ~215, and says which predicates it holds and how
many facts each has, which is more useful to a translator than the rows are.
Every hand-written layer in this repo is under that limit and is still pasted
verbatim, because its prose is what the translator reasons from. The grounded
schema card also replaces a flat symbol index in which a declaration and 400
facts looked identical.

Earlier drafts of this section carried "~62,400 to ~57,400 tokens" for the
default prompt. Those figures were wrong — the measured value is the ~75,250
above — and an operator sizing `PLN_MAX_PROMPT_TOKENS` off them (say, 60,000 as
generous headroom) gets a **413 on every default query**. The number is now
asserted by a test rather than written down twice.

## The PeTTa runtime (optional)

MeTTa runs on **hyperon-experimental 0.2.10** unless told otherwise. With
`PLN_RUNTIME=petta` it runs on [PeTTa](https://github.com/trueagi-io/PeTTa)
instead, MeTTa compiled to SWI-Prolog, through the single seam
`pln_chat/core/metta_runtime.py` (`get_runtime().run_program(kb_text,
expressions)`). Nothing else changes: the stacks, the routing, the validator's
symbol checks, the executor and every response shape are the same, and
`GET /health` reports which engine answered:

```
"runtime_name": "hyperon"        # or "petta"; `auto` is reported as the one it resolved to
"runtime_importable": true       # the SELECTED engine is available here
```

`pln_mode`, `runtime_ready` and every other key keep their meaning.
`PLN_RUNTIME_AVAILABLE` is true when the selected runtime can run (for petta:
`janus_swi` is importable and `PETTA_HOME` holds a PeTTa checkout; nothing is
imported to find out).

**Install.** hyperon stays the default and needs none of this.

```bash
brew install swi-prolog                       # SWI-Prolog >= 9.3 (Homebrew ships 10.0.2)
bash scripts/setup_petta.sh                   # clones the pinned PeTTa into ./.petta/PeTTa
pip install janus-swi                         # or: pip install -r pln_chat/requirements-petta.txt
PLN_RUNTIME=petta python app.py               # PETTA_HOME=/elsewhere/PeTTa to use another checkout
```

**One KB load per process.** PeTTa's space and its compiled clauses are
process-global and cannot be reset, and a second load in the same process
duplicates every clause and multiplies recursive answers. So every program gets
a process of its own: each `run_program` forks a fresh child that imports janus
and PeTTa, loads the knowledge base once, evaluates each `!` expression with its
own call (which keeps the per-expression result grouping) and sends the strings
back; the child is then gone. The API process never imports janus or PeTTa
(forking after SWI-Prolog has started is unsafe), and a program that runs in two
stacks (`run_query_parts`, the LinAge2 mixed program) gets one child per stack
and one shared deadline. Measured on the development Mac (arm64, SWI-Prolog
10.0.2): 1-3 ms to fork, 0.14 s to import janus and consult PeTTa's `main.pl`
(0.024 + 0.118 s), then 0.04 s (the ten-file smoke stack) to 0.32 s (the LinAge2
stack) to load the knowledge base, and a child peak RSS of 33-110 MB. A whole
`run_program` is 0.19-0.48 s on those stacks, against 0.01-2.1 s on hyperon
(hyperon is faster to load, PeTTa to answer the patient and LinAge2 forms).

**Deadlines and crashes.** The child is killed with SIGKILL at the deadline
(`PLN_QUERY_TIMEOUT_SECONDS`), also in inline mode (`PLN_WORKER_POOL_SIZE=0`),
where hyperon cannot be stopped; its Prolog stacks are capped by `PETTA_STACK_LIMIT_MB`,
its memory by `PETTA_MEMORY_LIMIT_MB` (below), and,
if the process that started it disappears (the executor SIGKILLs a worker at
its own deadline, which leaves the worker's PeTTa child behind), by a CPU-time
backstop ten CPU seconds past the deadline (and on Linux by
`PR_SET_PDEATHSIG`, at once). Its stdin, stdout and stderr are `/dev/null`:
PeTTa's traces reach neither the log nor the client. A load that raises, an expression that raises, and a
child that dies (a PeTTa `halt`, a crash) come back as `runtime_error` (502) with the engine's text; a
query that fails without raising comes back empty, like any query with no answer. A deadline is `runtime_error`
(502) only when PeTTa's own adapter is the one that notices it — **inline mode**
(`PLN_WORKER_POOL_SIZE=0`), or a part of `run_query_parts` that starts after the shared budget is already
spent. With the default pooled executor the executor's OWN deadline (the same `PLN_QUERY_TIMEOUT_SECONDS`,
started earlier) fires first and the caller gets **504** `pln_timeout`; the CPU-time backstop above then
ends the now-orphaned PeTTa child a little later, with nobody left to read its answer.

**What PeTTa changes in an answer.** `true`/`false` are spelled `True`/`False`
as on hyperon (the one normaliser, `normalise_result`; the raw strings stay in
`PettaRuntime.last_raw`). Numbers keep PeTTa's rendering (`3`, `1.0e-05`); every
parser in the repo accepts both. A stored call such as
`(Effect A B Pos (stv 0.7 (evidence-confidence RCT_Human)))` is reduced to
`(stv 0.7 1.0)` in the KB text before the load, from the tier table in the same
text, because PeTTa does not evaluate a call stored in a fact (hyperon is not
touched). Results come back in assertion order where hyperon often returns the
reverse.

`pln_query_time_ms`/`query_time_ms` (every response that reports one) now also includes, for hyperon, the
cost of `import hyperon` and constructing `MeTTa()` — previously excluded. Measured in a fresh process:
about 15-17 ms on the first query, 11-12 ms on later ones (import stays cached, construction does not); a
few ms either way does not change what the service answers, only this one timing field.

**What the petta runtime does not run: the engine decides, the text scan explains.**
PeTTa compiles MeTTa to Prolog, so a program that can make it call a predicate
by a name the program chooses can read the server's files and environment or
change the space it shares with every later query. Three layers, innermost
first (`core/metta_runtime.py`, "the engine-level sandbox", has the table of
every such route and the one place each is closed).

1. **The engine.** `_install_petta_sandbox` runs in each forked child before
   anything is loaded, and closes each route where it happens, so how the text
   spelled the call, how it was assembled (`atom_concat`, `cons-atom`, then
   `eval`), and how it arrived (a query, `extra_atoms`, a session) do not
   matter:
   - *Calling a function by name* (`($f …)`, `map-atom`, a closure) runs only a
     name PeTTa lists as a function. PeTTa registers 148 names; 116 of them are
     allowed (`PETTA_ALLOWED_FUN_NAMES`: arithmetic, comparison, logic,
     list/tuple, string/repr and type introspection, `eval`/`reduce`, and the
     two space reads `match` and `get-atoms`); 22 are refused (`add-atom` and
     `remove-atom` while a `!` form runs, because an ordinary KB's facts need
     them to load; the other 20 always: `assert` and `test` which halt the
     process, `change-state!`, `get-state`, `bind!`, `add-translator-rule!`,
     `remove-translator-rule!`, `callPredicate`, `Predicate`,
     `assertaPredicate`, `assertzPredicate`, `retractPredicate`,
     `import_prolog_function`, `import!`, `cached-import!`, `library-import!`,
     `library`, `py-call`, `argv`, and `repra`, which can parse text into a term and
     so write a closure that names any predicate); 4 PeTTa calls itself on every
     load (`maplist`, `foldl`, `sread`, `exists_file`) and so cannot be redefined,
     and are taken off the function list instead, which makes them plain data
     to a program (`maplist getenv …` reached any two-argument Prolog
     predicate); and 6 have no Prolog predicate behind them (`let`, `let*`,
     `concat`, `get-mettatype`, `mm2-exec`, `set_hook`). The allowlist is
     compared with PeTTa's own registry when the child starts, so a builtin a
     later PeTTa adds is refused without anyone naming it. Checked by ARITY too,
     not only by name: `/` is allowed as PeTTa's own division (arity 3), but SWI's
     `library(yall)` (loaded for lambdas) also exports `/` as a generic
     "apply a goal" operator at every other arity, and PeTTa's own startup scan
     folded those into the same registered name. Every arity of an allowed name
     that resolves to `library(yall)` is refused the same as an unallowed name,
     whatever the name; division itself is untouched.
   - *`call` and `translatePredicate`* build a goal from the program's own data
     and run it. They are compiler forms, so no predicate can be redefined to
     stop them; the form is refused at compile time unless the target it names
     is a function PeTTa knows (PeTTa's own rewrites of `unique`, `union`, … are
     `(call (superpose …))` and keep working).
   - *`match` and `get-atoms`* turn their space argument into a predicate name
     (`(match getenv (HOME $v) $v)` was a call of `getenv/2`; the same for
     `read_file_to_string`, `directory_files`, …). They accept only the name of
     a space, an atom beginning with `&`.
   - *Changing the space*: `add-atom`, `remove-atom` and the `-proven` pair PeTTa
     emits for a typed space refuse while a `!` form runs (a `!` form inside
     `kb_text`/`extra_atoms` included), and for good once a `run_program` child
     has loaded its KB.
   - `shell` and `halt` are refused as a second line.

   A refusal reaches the caller as a 422, `refused_form` (below).
2. **The child.** It is a fork of the API process, so it starts out holding the
   server's secrets and sockets. `_child_prepare` replaces its environment by a
   short allowlist (API keys and every other variable are gone; `HOME`,
   `TMPDIR` and PeTTa's own cache directory point into its private working
   directory), points every inherited descriptor except its own pipe at
   `/dev/null`, makes it work in an empty directory of its own (removed with
   it), and sets no core file, at most 512 descriptors and a bounded file size,
   and a memory limit (next).
3. **The text scan** (`PETTA_REFUSED_FORMS`, `petta_refused_forms`; the
   validator and the runtime both apply it) gives the literal spelling a fast
   422 with the form's name. It reads symbols the way PeTTa's own reader does
   (a quote inside a token is an ordinary character, a token ends only at a
   space, tab, newline, carriage return or parenthesis, a comment takes its
   newline with it), checked against that reader on a corpus and by a
   differential fuzz. The one thing it cannot know is which Unicode spaces the
   reader skips between two elements (SWI-Prolog's `code_type(C, space)`, which
   depends on the build): it reads the text both ways and refuses a name either
   reading shows, so it can refuse a name hidden inside a string behind such a
   character, and cannot miss one. It is not a boundary and nothing relies on it
   being one.

Under hyperon the validator is unchanged. **Not done:** an operating-system
profile for the child (seccomp, `sandbox_init`) differs per platform and could
not be tested on more than one; a deployment that wants a third line should run
the API in a container with the platform's default seccomp profile, with a
memory limit on the container (below).

Any other host predicate is reachable only through one of the routes above, and
`shell`/`halt` are the only ones guarded by name as well: PeTTa and janus call
`open`, `getenv` and the like themselves on every load, so redefining them
breaks the engine and protects nothing a program can name.

**What the memory limit is, and is not.** A program the sandbox accepts in full
can still be made to take the machine's memory: about 900 bytes of `let*` and
`atom_concat` double a string 22 times, every builtin in it is allowed, and the
child held 1 GB after half a second under a 64 MB `PETTA_STACK_LIMIT_MB` (a
string is on the heap; the stack limit covers only Prolog's stacks). Each
PeTTa child is therefore bounded in memory, by `PETTA_MEMORY_LIMIT_MB`
(default 512: every PeTTa test in the suite, the PLN chainer lane included,
passes with 128, and all 33 `.metta` files of the repository loaded together
peak at about 116 MB. A deployment that loads much bigger ETL files raises it:
a knowledge base costs about 0.2 MB per KB of text):

- *A watchdog in the child, on every platform.* A thread samples the child's
  peak resident set every 5 ms and ends the process, with an exit code the
  parent reports as `kind="memory"` (`502 runtime_error`, "the PeTTa process
  used more than N MB of memory and was stopped"), once it has grown by more
  than the limit since the child was prepared. It needs no parent, so an
  orphaned child has it too. It is a sample, not a wall: it ends a child about
  5 ms and some tens of MB after the limit, and it cannot stop a single call
  that allocates and touches more than the limit between two samples. None
  of the allowed builtins tried does: `atom_concat`, the fastest allocator
  found, at most doubles a string per call, and big integers and lists live on
  the Prolog stacks, which `PETTA_STACK_LIMIT_MB` bounds.
- *The kernel's wall, on Linux only.* `RLIMIT_AS` is set at the child's
  address space when it was prepared plus the limit plus 1 GB (the libraries
  a child maps later and the allocator reserve address space nobody uses), so
  an allocation past that fails in the child. **This has not been run against
  a Linux kernel**: the development machine is a Mac, where the kernel refuses
  a finite `RLIMIT_AS` (EINVAL), and the calculation is checked against a
  double. On macOS only the watchdog applies.
- *Not covered, and not claimed.* The limit is per child. N concurrent
  children (`PLN_WORKER_POOL_SIZE`, plus the inline mode's one) can use N times
  it, and the hyperon runtime, which runs in the worker process itself, has no
  limit but the executor's kill at the deadline. The memory of the whole
  service has to be capped from outside: a cgroup (`MemoryMax=` under systemd,
  `docker run --memory`, a Kubernetes memory limit) around the API and its
  workers, so that the kernel kills one service before it takes the machine.
  Anyone who exposes the API to callers the operator does not otherwise trust
  should set that, and should treat `PETTA_MEMORY_LIMIT_MB` as what keeps one
  request from being the whole of it.

**How a refusal is reported.** `422`, code `refused_form`, with the refused
head and the reason in `message` (no filesystem path, no Prolog internals):
the program is at fault, not the service, and a retry gives the same answer
(a crash or a deadline stays `runtime_error`, 502). The literal spelling is
refused earlier, by the validator or the scan, with the same status. A refused
DYNAMICALLY-CONSTRUCTED head needs one more mechanism: PeTTa's own dynamic
dispatcher (`reduce/2`) calls the resolved goal inside a catch-all that turns
ANY exception into an ordinary Prolog failure, so the expression would have no
solution and `run_program` would answer empty, indistinguishable from a query
that found nothing. The guard also records the refused name in a side channel
(`nb_setval`, under a per-child random name) a `catch/3` cannot unwind;
`PettaRuntime`/`PettaSession` check it after every call and raise
`MettaRuntimeError(kind="refused")` instead, so a blocked form is never read as
"no answer" (not even when the program catches the exception itself).


## The pln chainer (optional, PeTTa only)

`infer` and `explain` multiply strengths and confidences along a path (`pln_deduction.metta`). With
`PLN_CHAINER=pln` the same two questions are answered through **patham9's PLN**: every answer is a conclusion of the fork's
`PLN.Derive` loop, run on the vendored library under `vendor/pln_fork/` (PeTTa's `lib/lib_pln.metta` @ fea83178, the fork's
code ported by its author, MIT; one hunk, the per-step trace, is removed; the rule set is restricted to Revision, Modus
Ponens and Negation-elimination by a form-level filter, `scripts/make_pln_restricted.py`). It is **opt-in,
needs `PLN_RUNTIME=petta`, and is not the default**: the owner and Ben Goertzel sign that off later. With the default
(`PLN_CHAINER=legacy`) nothing in this section applies and nothing changed.

**What that does and does not mean.** The mapping is built so that the answers EQUAL the legacy ones: the reported strength is
the product of the link strengths (recovered exactly from the difference of two Modus Ponens runs, whose fixed 0.02 leak
cancels) and the reported confidence is the library's `c1*c2*...` times the legacy 0.9 for every extra hop. So a strength or a
confidence under `pln` is the legacy number, not a new estimate. What the library contributes is the route enumeration (each
LINK is used once on a route, so a feedback edge terminates), the stamp rule (a link is never counted twice on one route), the
bounded, confidence-ranked queues and the proof that nothing was dropped. A piece of evidence behind two serial links (a paper
behind two hops) is counted twice, as in the legacy chainer: the evidence ids are one per link.

```bash
PLN_RUNTIME=petta PLN_CHAINER=pln python app.py
```

| setting | values, default | meaning |
|---|---|---|
| `PLN_CHAINER` | `legacy` (default), `pln` | `pln` on any runtime but `petta` is a configuration error, not a fall-back |
| `PLN_CHAIN_CONFIDENCE` | `legacy` (default), `native` | `legacy`: the library's confidence times `(chain-discount)` = 0.9 once per combination, so every pinned `(s, c)` and ordering holds. `native`: the library's own `c1*c2`; Patient001's personalised order then flips its 4th and 5th places and `diagnose`'s c(CellularSenescence) moves 0.625 to 0.696 |
| `PLN_QUEUE_SIZE` | integer >= 16, 256 | K, the size of BOTH queues of `PLN.Derive` for the first attempt. A source whose walks need more starts at the first of 256, 2048, 16384 that fits; one that still drops something fails the request; one whose walks cannot fit 16384 at all is refused before any derivation (below) |
| `PLN_MAX_STEPS` | integer, 0 | tasks one run may expand; 0 = 4 x K of the attempt; clamped to 1..1,000,000. Environment only: no request can set it |
| `PLN_RULESET` | `restricted` (default), `full` | `full` is a **research lane**: all seventeen rules with uniform node probabilities on a fixed 150/100/400 budget. It concludes things no link licenses and its tables are `partial` by design; do not serve with it |
| `PLN_TRACE` | `on` (default), `off` | record the reasoning trace of every query (below). Environment only |

These five are read only under `PLN_CHAINER=pln`. Under the default chainer a malformed value (an empty `PLN_QUEUE_SIZE=`, a typo) is
ignored with a logged warning, so it cannot stop the legacy service from starting; under `pln` it is a configuration error at start.

**The reasoning trace.** `trace_level` on `POST /query` and `POST /metta/run` (and "PLN trace" in the chat) says how much of it to
return: `0` none (default), `1` the route of every conclusion the program read, `2` plus every rule application along it with its
truth values, `3` plus the evidence behind each link (file:line, tier, hazard-ratio record, DrugAge rows and papers). `/query` puts it
in `answer`; both return it as `pln_trace`. Each Modus Ponens and Negation-elimination step shows the truth values `PLN.Derive` left in
its belief list, for both runs (the intervention at level 1 and 0), and is recomputed with the library's own `Truth_*` function
(`checked`; totals in `check`). `readout` is this application's conversion of the two levels into the reported `(stv s c)`, which is
not a PLN rule. `no_route` lists the pairs the program asked about that are not connected. The calls are recorded inside the engine, so a
ranking or a diagnosis is covered as far as it calls `infer`; what it does with the conclusions afterwards, and a plain `match`, is not PLN
inference and is not traced. The whole trace goes to the session log whatever the level. Under the legacy chainer there is none.

**What a request sees.** The same `(signed Pos|Neg (stv s c))` and `(Chain (n0 .. nk) (signed ..))` shapes, from the same
`(infer &self A C)` and `(explain &self A C)` calls: no consumer changed. Every pinned sign, strength, confidence, chain and
ordering holds (gate 6a: 100 patient, 86 LinAge2 and 101 generic pairs, and the 109 pairs with a feedback edge, each equal to
the legacy chainer to 1e-12, none extra, none missing; the 50 composite queries of the contract equal the legacy chainer on the
same runtime to 1.1e-16). What differs, and why:

* **The last digit.** Strengths and confidences agree to rounding (largest difference 2.2e-16), not digit for digit, so an
  exact-string golden of the legacy chainer cannot hold under `pln`. The pln goldens are separate files
  (`tests/fixtures/pln_chainer/`); the legacy ones are untouched.
* **The order of results.** Routes come back sorted by (hops, evidence ids), whatever order the atoms were written in. The legacy
  chainer returns them in the order it enumerates them (the engine's match order, which differs between hyperon and PeTTa). The SET
  of results is the same; the first one is not necessarily: with a Pos route and a Neg route to one target the two chainers can list them in
  opposite orders. **Do not take the first result of `infer` as the answer**; read all of them. (One consumer in the knowledge base does take a
  first result: `pos-transmission` uses the first positive route. A driver has one on the shipped graphs, so nothing changes; with a second positive
  route injected it takes the shorter one under `pln` and the engine's match order under the legacy chainer, where hyperon and PeTTa already differ.)
* **A cycle terminates, and costs.** The legacy chainer has no visited set and hangs on a feedback edge or a self-loop; here a derivation
  uses each link once and answers are node-simple routes (a record, which is terminal, may close a route on any node, the source included:
  `explain A A` over `A -> B` and a record `B -> A` is answered, as legacy answers it). The shipped graphs have no cycle; with the edge
  ChronicInflammation to CellularSenescence the 100 old answers are unchanged and 9 pairs are new. But the library derives every WALK that
  uses each link once, and on a cyclic graph those are far more than the routes: exponential in the number of cycles in the worst case (eight reversed
  edges of the patient graph: 11 routes, 262 walks; a complete digraph of 5 nodes: more than 16,384), so a handful of cycles can make a request refuse or run
  long. See "What a request costs".
* **`explain` answers DrugAge compounds** (`explain &self <compound> Mortality`); the legacy one never had an equation for
  them. Both read one table. `infer <compound> Lifespan` stays empty: a DrugAge link starts a chain, it is not an answer.
* **DrugAge rows are pooled by paper** (`ontology/drugage_fold.py`): at most one protective and one harmful item per
  compound, each with an evidence id of its own, in place of one result per row. A row that reports a change of exactly 0.0 (a reported
  null) counts in BOTH directions, at strength 0 and its own confidence (the repo's reading: a well-run null is evidence of no effect either
  way); a direction that would hold nothing but nulls pools to strength 0, adds nothing to the net and is not an item. A row stated twice with identical content is one row; one whose copies disagree is refused (below). `POST /drugage/rank` and
  `GET /drugage/top` follow the chainer: under `pln` they rank by THE NET of a compound's two items, once per compound, with every row of
  the compound (no row cap), and `/drugage/top` entries carry `papers_protective`, `papers_harmful`, `rows_protective`, `rows_harmful`
  (the entry's own species, percentage and PMID are then the lead row of the pooled item, not the evidence for the score) and the response a `fold` block.
  Under the default chainer both endpoints answer exactly what they always did, key for key.
* **One result per route.** A diamond gives two results, parallel links of opposite sign or duplicates give one each (the
  legacy chainer does the same).
* **A caller's fact that cannot be chained is refused, not skipped.** A strength or confidence outside [0, 1] or not a number, an unknown
  sign, a DrugAge row stated twice with different values, in the caller's `extra_atoms`: the request is `422 refused_form` naming the atoms
  ("the program's own facts cannot be chained"). The legacy chainer chains whatever number it finds (`(stv 1.5 0.5)` gives a strength of 0.75);
  silently leaving the link out would answer "no route", which this page defines as a real no. The same fault in a CURATED file is skipped and
  listed (`PLNSkipped`) and the other links still chain.

**How a request runs it.** `core.pln_runner` hands the assembled knowledge base and the program's expressions to `core.pln_chainer.prepare`, which
(1) refuses a text that already writes `PLNAnswer`, (2) filters the legacy `(= (infer ..) ..)` and `(= (explain ..) ..)`
equations out of the text (a form-level filter: under PeTTa an extra clause ADDS answers; `pln_deduction.metta` loses five forms,
`drugage_calibration.metta` its third `infer` equation, nothing else changes, and no stack list does), (3) appends
`pln_chainer.metta`, whose two equations read the answer table, and (4) hands `metta_runtime` a step to run in the PeTTa child
after the load and before the space is locked (`run_program(..., after_load=step)`). The step reads every link off the space with
the knowledge base's own functions (the `Effect` atoms, the hazard-ratio records through `calibrate-tv` and `hr->sign`, the DrugAge
rows through `drugage-effect`), refuses the caller's unchainable facts, and then:

* **works out which sources the program asks about.** Consumers bind the source while they evaluate (`(let $h (match $space (Inheritance
  $hh HallmarkOfAging) $hh) (infer $space $h $b))`) and the space is read-only once the request starts, so the answers have to exist
  before the first query. The step derives only the sources a program can ask about: the literal sources of its direct `infer`/`explain` calls;
  none if nothing in it can reach them; and EVERY source whenever it cannot tell (a consumer function such as `score-candidate` or
  `rank-interventions-for-patient`, an unbound or computed source, `infer` passed as a value, a program that reads `PLNAnswer` or `PLNStatus` itself). The functions
  that can reach `infer` are found from the knowledge-base text, over-approximated, so the doubt always goes toward "every source". A narrower table is the
  same answers, never fewer (checked source by source against the full table, and on the contract's 50 composite queries against the legacy chainer);
* **plans the derivation from the links alone** (before the library is loaded) and refuses, in milliseconds, what a request cannot afford (below);
* loads the library, and for every source runs `PLN.Derive` twice, with the intervention `(State A)` at strength 1.0 and at 0.0:
  * node X is `(State X)`; a link is `((Implication (State A) (State B)) (stv q c))` with an evidence id of its own (a Neg link has
    consequent `(Not (State B))`, a hazard-ratio record `(End B)`, so a record ends a chain and never continues one);
  * `q = e + (1 - e) p` with `e = 0.02` read from the library (`Truth_ModusPonens (stv 0 1) (stv 0 1)`), so the DIFFERENCE of the
    two runs is `(1 - e)^hops` times the product of the strengths, exact for every p in [0, 1] (the earlier `min(1, p + e)` shrinks
    the `Lifespan -> Mortality (stv 1.0 1.0)` link); the reported strength is that difference divided by `(1 - e)^hops`;
  * a route is named by its stamp (its set of evidence ids): the two runs are joined on it, the path is rebuilt from it, the sign is
    the parity of the Neg links (cross-checked against the sign of the difference), the confidence is the library's `c` times
    `0.9^(hops - 1)`;
* adds the answers to the space as `PLNAnswer` facts, with the evidence table, before the first query. A caller's `extra_atoms` need no precompile: they are
  part of the text the step reads.

Node names are sent to the engine as opaque `n0, n1, ..`, so no compound name can collide with a form the sandbox refuses.

**What a request costs, and what is refused up front.** One `PLN.Derive` run compares the selected task with every belief and walks the
stamps, so its time grows with the square of the sentences it holds times the length of a stamp: a chain of n links costs about n^3.7 for ONE source
(50 links 0.12 s, 100 links 1.4 s, 200 links 20 s), a layered graph with 1,092 routes 16 s, one with 3,279 routes 145 s. The step counts, from the links alone, how many
distinct walks (each link used once) leave each source and models the seconds (`docs/petta_migration/fork_design/fix/COST_MODEL.md`: within +12 and -50 percent of 19
measured graphs). In contract mode it **refuses with `422 refused_form`**, in milliseconds, a source whose walks cannot fit the largest queue ("more than 16,384
distinct walks over 20 reachable links ..."), and a table whose modelled time is more than 80 percent of the request's budget (`PLN_QUERY_TIMEOUT_SECONDS`). A table that
still runs out of time ends with a named `502` ("the derivation used up the request's time budget after n of m source(s)") before the 60 s kill. Measured here: a complete
digraph of 5 nodes (20 links, 650 bytes) was killed at the deadline and is now refused in 0.2 s; a question about one source of a 200-link chain at a 40 s budget likewise;
a 363-route layered graph with a question about one source took 15.5 s and takes 3.0 s (the two runs of that one source). On the patient stack (fresh PeTTa child per request, median of 9; the legacy chainer on the same runtime takes 0.395 s): a program with no `infer` costs +0.014 s, a question about one source +0.06 s, one that needs every source (a consumer, an unbound source) +0.12 s (ratio 1.04, 1.16 and 1.3; 44 ms of it is loading the library).

**Completeness, and what fails.** A run is `complete` iff its task queue ran empty and its belief queue never reached K - 1; both
queues have one size, otherwise a dropped task goes unseen. A source that is incomplete is retried at 8 K and 64 K; one that is
still incomplete fails the request: `502`, code `runtime_error`, message "the PLN chainer could not finish: the derivation for X did
not finish ...". No partial table is ever answered from. A caller text that writes `PLNAnswer` is `422` (`refused_form` from the
runner, an issue from the validator). A caller fact that cannot be chained, or a graph that cannot be derived, is `422` as above. A chainer
that raises anything else is a `502` naming its type.

**The audit atoms.** Next to the answers the step writes, for the request to query (`/metta/run` accepts these three heads under
`pln`; the queries are printed without their `!` because every `!(...)` line on this page is run against the default chainer by
`tests/test_prompt_size.py`, where these atoms do not exist):

```
(match &self (PLNEvidence $id $kind $where $tier) ($id $kind $where $tier))
;; (4 curated "mechanistic_bridges.metta:106" AnimalStudies_Replicated)  (1 record "grim_age_lu2019_evidence.metta:22" MultipleHumanTrials)
;; (1 caller "extra_atoms:22" None)  (3 drugage "P2 (PMID_1)" None)  (4 drugage "P0, P1 (PMID_1, PMID_2)" None)
(match &self (PLNStatus $source $status $k) ($source $status $k))      ;; (Spermidine complete 256)   -- one per source that was derived
(match &self (PLNSkipped $from $to $reason) ($from $to $reason))       ;; ("A" "B" StrengthOutOfRange)   -- a curated link that could not be chained
```

An evidence id is one link: a curated `Effect` atom (file:line and the evidence tier it was written with), a hazard-ratio record, a
DrugAge entry or pooled group (rows and PMIDs), or a caller fact. An id is never shared by two links: the library refuses to
combine premises that share one, so a shared id on two serial links would silently lose the chain. Each answer's `PLNAnswer` carries
the ids of its route. `PLNAnswer` may not be WRITTEN by a caller (the validator refuses the symbol and the step refuses a space that already holds one);
it can be read, for instance through a variable head next to an `infer` of the same program, and then returns the rows `infer` reads (a program that never asks for an answer has none derived). `PLNEvidence` and `PLNSkipped` are written for every
program; `PLNStatus` and `PLNAnswer` only for the sources that were derived.

**Not done.** `GET /health` does not report the chainer. A PeTTa `session()` (the test harness) and hyperon have no step: the
chainer runs in `run_program` only, which is every request. The default is untouched: `PLN_CHAINER=legacy` hands the runtime exactly
the text and the call it always got (`tests/test_pln_chainer.py` asserts it).

```bash
pytest tests/test_pln_chainer.py tests/test_pln_fixes.py tests/test_drugage_fold.py -q   # 274 tests, about 75 s; the PeTTa ones skip without PeTTa
python scripts/regen_pln_chainer_goldens.py                  # rewrite tests/fixtures/pln_chainer/ after a deliberate change
```


## The atlas ranker (`POST /atlas/rank`, PeTTa + pln only)

ALIS's Intervention Atlas sends, for one risk area, the disease, the sex, the contributing LinAge2 PC groups (strongest
first) and optionally the risk window. `POST /atlas/rank` returns the disease's candidate interventions ranked by PLN truth
values, each with the routes and evidence behind it. The contract is `docs/atlas_pln/CONTRACT.md`; the code is
`core/atlas_ranker.py`, the read-out rule `atlas_ranking.metta`, the stack `core.pln_runner.ATLAS_STACK` (its own; nothing
in it joins the shared stack, and hyperon never loads it).

```json
{"disease": "Cardiovascular disease including congestive cardiac failure",
 "sex": "M", "pc_groups": ["PC1M", "PC5M"], "pc_contributions": {"PC1M": 2.1, "PC5M": 0.7}, "risk_window": "early"}
```

**It always runs on PeTTa with the pln chainer, for its own run only.** It asks for the PeTTa runtime by name and builds
its own chainer settings; `PLN_RUNTIME` and `PLN_CHAINER` keep their defaults for every other route. Without PeTTa it
answers 503 `petta_unavailable`: there is no fallback to the legacy chainer's numbers.

How a score is made (the one read-out rule):

1. The relevant mechanisms are the `PCMechanism` of the requested PC groups in the requested window plus
   `UnspecifiedWindow` (the rows the LinAge2 table gives no window); every window when none is given. The targets are the
   disease and its subtypes (`Inheritance <subtype> <disease>`; Stroke is not one of CardiovascularDisease's). The
   relevant biomarkers (`relevant_biomarkers`) are those whose defining condition (`BiomarkerRelevance`,
   `atlas_biomarkers_cvd.metta`: LDL -> Hypercholesterolemia/Hyperlipidemia, systolic blood pressure -> Hypertension,
   BMI -> Obesity, HbA1c -> DiabetesMellitus; `atlas_layers_risks.metta`: bone mineral density -> Osteoporosis) the
   same rows list as a `PCAssociatedDisease` or a `PCMechanism`.
2. Per candidate, the graph is pre-filtered to the links that can lie on a counted route, and patham9's `PLN.Derive`
   derives the routes (the pln chainer, unchanged: same encoding, same completeness test, same queue schedule).
3. A route counts when it ends at a target and passes through a relevant mechanism or a relevant biomarker
   (`kind: "biomarker"`: compound -> biomarker, from a trial; biomarker -> disease, from Mendelian randomization), or is
   a direct compound -> disease link.
4. Routes of one sign with disjoint evidence units are revised with lib_pln's own `Truth_Revision`, evaluated by the
   library in the PeTTa child, best (strength x confidence) first; a route sharing a unit with one already taken is left
   out (`combined: false`): it is not independent evidence. A unit is a link's evidence id, the links that rest on one
   study (`(EvidenceId <from> <to> "<study>")`) counting as one: a drug's outcome trial behind both its disease link and
   its biomarker link is one piece of evidence. Each route reports `stamp` (the chainer's ids) and `units`; each
   evidence entry `study` when one is named; `engine.shared_evidence` lists the studies two or more links rest on.
5. A side's value is `max(s * c of its best single route, s * c of its revision)` (`atlas-side-value`): revision
   averages strengths, so a weaker route revised in could otherwise lower a side below its strongest route.
6. Human null outcome evidence (2026-11-29): `(HumanNull <candidate> <the disease or a subtype> "<pmid>" <tier>)`, a human
   outcome study that found no effect, is a protective-side truth value `(stv 0.0 (evidence-confidence <tier>))` whose
   evidence unit is its PMID (shared only with links resting on the same study; ids compared with a leading `PMID:`
   stripped). Each protective conclusion (best route, revision) is revised with every null it is stamp-disjoint from by
   lib_pln's `Truth_Revision` (`atlas-revise-nulls`), and the protective value is the larger s * c of the two results, so
   a null only lowers it; a null on the same trial as a direct route is not revised against it. A protective surrogate
   route (through a `Biomarker_` node) resting on a null's study is dropped (the study measured the outcome directly and
   found none) and listed in the item's `dropped_routes` with the reason. Nulls never touch the harmful side; a null whose
   tier has confidence 1.0 is left out by name (`engine.skipped`, `ConfidenceOne`).
7. `score = protective value - harmful value` (Neg = protective; a side with no route is 0), evaluated by the engine;
   items are sorted by it.

Animal lifespan evidence (DrugAge rows of the candidate, folded per paper) is a block of its own per item,
`animal_lifespan`. It reaches Mortality only through the animal -> human translation hop: `<candidate> -> AnimalLifespan`
(the pooled rows), `AnimalLifespan -> Lifespan` (strength 1.0, confidence `(evidence-confidence AnimalStudies_Replicated)`
when any row is in a vertebrate, else `AnimalStudies_Single`; `atlas-translation`), then `Lifespan -> Mortality`. It joins
the protective or harmful side only when the disease is a cause of death in a requested PC row (`PCCauseOfDeath`);
`in_score` and `note` say which, `engine.translation` gives each candidate's hop tier. `pc_contributions` is accepted and
not used.

The response carries, per item, `rank` (global), `section` (`treatment` when `(Approved <candidate> <the disease or a
subtype>)` holds, else `investigational`) and `section_rank` (within the section), `score`, `protective`/`harmful` (each
`value`, `read_out`, and both `best_route` and `revision`; `strength`/`confidence` are those of the one read out; the
protective side also `supportive_value`/`supportive_read_out`, its value before nulls, and `null_revision`, the two
conclusions revised with the nulls, or null), `human_nulls` (PMID, tier, truth value, units, whether `applied` and why
not), `dropped_routes`,
`routes` (nodes, sign, strength, confidence, the relevant mechanisms passed, whether the route was revised in, and per link
`from`, `to`, `source`, `reference`, `tier`, `file` as `file:line`), `approved`, `animal_lifespan` and `evidence_kinds`
(descriptive, what atlas v2 sorts on, not used by the score, sign-aware: `approved`, `human_trial`/`human_trial_harm`,
`human_null`, `human_cohort`/`human_cohort_harm`, `drugage`/`drugage_harm`, `mechanistic`/`mechanistic_harm`,
`biomarker`/`biomarker_harm`; a `_harm` kind is harmful evidence). `not_scored` lists the pool's candidates with no counted route, or whose derivation was refused or
failed, and why. The pool is `CandidateFor` of the disease and its subtypes; a disease with none is refused (422
`no_candidate_pool`).

**Plain-language explanations (2026-11-29).** Each item also carries `display_name` (the KB's `DisplayName` atom, e.g.
`Colchine` -> "Colchicine", else the symbol) and `explanation`: `{"summary": "<one sentence>", "bullets": [2-5 strings],
"sources": [{"pmid", "trial"}]}`, built by `core/atlas_explain.py` deterministically from the item's own fields and the
response's `pc_groups`/`relevance` (no model, no lookup, no fact the item does not hold). The summary gives the section
rank, the score as protective minus harmful, what the score rests on and what lowered it. Each bullet names its evidence:
trial name and PMID, design, and the effect where the reference holds it ("JUPITER (PMID 18997196), a randomized trial,
showed hazard ratio 0.56 (0.46-0.69) vs placebo"). A randomized design "showed"; a genetic (Mendelian randomization),
observational, animal or mechanistic source "suggests"; the text never says "proven" or "recommended". A human null, a
harmful finding and a dropped surrogate route are always named in the affected item; the animal bullet says whether the
DrugAge evidence counted (only through mortality, when a requested PC row lists the disease as a cause of death) and at which
translation tier; a biomarker or mechanism route names the PC row and condition that made it relevant ("PC1M lists
hypercholesterolemia"). `sources` lists every study the text cites; each is in the item's evidence, `human_nulls` or
`dropped_routes`. Each `not_scored` entry carries `display_name` and `explanation`, its reason in plain words. The response's
`relevance` (`mechanisms`, `biomarkers`, `cause_of_death`, each row with its `pc_group` and `window`) records which requested
row made each relevance decision. The Gradio UI's **Atlas** tab (`pln_chat/atlas_tab.py`) shows the same ranking, run through
the same `run_offloaded("atlas_rank", ...)` call, as two tables with an expandable explanation per item.

**DrugAge rows.** The service reads the candidates' DrugAge rows from `build/drugage_etl.metta`, which is git-ignored:
generate it with `bash scripts/run_etl.sh`. Without it the request fails with 503 `atlas_kb_missing` naming that command;
there is no silent fallback to the committed sample. `engine.drugage_source`, `engine.drugage_path` and
`engine.drugage_rows` say which file was read and how many of its rows the candidates have. A link with confidence 1.0
(contract rule 5; only the definitional `Lifespan -> Mortality` may carry it) is left out and named in `engine.warnings`
and `engine.skipped`; the rest is ranked. `lifestyle` lists the rows' `PCRecommends`, `screening` their
`PCScreening`. The disease may be the symbol, ALIS's label (`DiseaseLabel` in `atlas_ranking.metta`) or the table's own
text (`DiseaseText`). `trace_level` 1-3 adds each item's PLN reasoning trace
(`core/pln_trace.py`). `candidates` restricts the pool (the comparison harness uses it).

**Risk areas (2026-12-05).** The ranker covers every LinAge2 risk area of the ALIS risk list, 36 disease symbols
(`data/atlas/risk_areas.json`): `disease` may be any name ALIS sends ("Stroke", "Chronic kidney disease", "Congestive
cardiac failure", ...; punctuation and case are ignored, as ALIS normalises a risk name) or the symbol. The pools of the 35
areas besides the cardiovascular root are in `atlas_compounds_risks.metta` (`scripts/atlas/build_risk_pools.py`): an
approval needs ChEMBL phase 4 plus a second structured source (NLM MED-RT, or the indications section of the FDA label);
44 landmark outcome records, each checked against its PubMed abstract, grade the links; nulls revise the protective side
down. Where an area's approved drugs are tested on a measurement rather than on disease events (hypertension, lipids,
obesity, anaemia, thyroid, arthritis), every approved link keeps the default strength and the approved drugs tie.

**Layers of the other risk areas (2026-12-06).** The two layers the cardiovascular root had are built for the other 35
areas (`atlas_layers_risks.metta`, `scripts/atlas/build_risk_layers.py`; the mechanism -> disease links are in
`atlas_pathways.metta`): 23 biomarker -> disease links from Mendelian randomization (direction only), about 100
drug -> biomarker links from randomized evidence, 7 signed gene -> pathway roles and 32 mechanism -> disease links, every
quote checked against its PubMed record. So the PC groups of a request now decide more than whether the disease is a
cause of death: a compound with no evidence of its own for the area is ranked where the row lists the condition its
biomarker defines (inclisiran for stroke when the row lists hypercholesterolemia) and is not scored where it does not. An
approved drug's score does not move: a two-link surrogate route is worth about 0.12 to 0.14, the approval floor 0.425, and
the read-out rule never lets a weaker route lower a side. A biomarker link may now be protective (`Neg`: a higher bone
mineral density lowers fracture) and a drug may raise a marker (`Pos`); an item's explanation words each as it is.
Where a trial measured the outcome a surrogate route argues for, the trial is recorded and set against the route: five
neutral cardiovascular outcome trials of glucose-lowering drugs are nulls at the cardiovascular root, and semaglutide's
retinopathy signal is a harm. `docs/atlas_pln/pc_sensitivity/REPORT.md` measures the change per area; nobody with clinical
training has read the links.

**Candidate names and audit mode (2026-12-05).** `candidates` is free text: each name is normalised to a KB symbol by
tables (ChEMBL preferred names, synonyms, salt forms and ids, DrugAge names; no fuzzy match), and `candidate_resolution`
reports the result. With `"audit": true` the request scores the candidates ANOTHER system proposes (ALIS's atlas): every
name gets a verdict in `audit.candidates` (`status`: `scored` | `no_evidence_in_kb` | `derivation_failed`; `origin`:
`curated` | `kb` | `on_the_fly`). A compound the knowledge base has no record of gets its evidence built at request time
from ChEMBL, NLM MED-RT, the FDA label and DrugAge by the same rules and is scored by the same read-out
(`origin: on_the_fly`, also on the item); registered ClinicalTrials.gov results are listed (`lookup.registered_trials`) and
never scored. What has nothing countable is in `not_scored` with `status: no_evidence_in_kb` and the reason. Audit mode
works for a risk area with no curated pool. The first request that looks a name up waits for the sources (a few seconds
per new name, in parallel, within `ATLAS_AUDIT_BUDGET_S`); later requests read the cache.

```bash
curl -s -X POST http://127.0.0.1:8000/atlas/rank -H 'Content-Type: application/json' -H "X-API-Key: $KEY" -d '{
  "disease": "Chronic kidney disease", "sex": "M", "pc_groups": ["PC1M"], "audit": true,
  "candidates": ["dapagliflozin", "Farxiga", "atorvastatin calcium", "curcumin", "HMG-CoA reductase inhibitor"]}'
```

| Setting | Default | Meaning |
|---|---|---|
| `ATLAS_AUDIT_LOOKUP` | `online` | `online`: a name the knowledge base does not record may be looked up; `cache`: only answers already kept; `off`: never (such a name is `no_evidence_in_kb`, saying so) |
| `ATLAS_AUDIT_CACHE_DIR` | `<system temp>/pln_atlas_audit_cache` | where each source answer is kept, with its query and retrieval date |
| `ATLAS_AUDIT_BUDGET_S` | `20` | seconds all the lookups of one request may take together |
| `ATLAS_AUDIT_MAX_LOOKUPS` | `30` | names looked up per request |

The lookups go only to `www.ebi.ac.uk` (ChEMBL), `rest.uniprot.org`, `rxnav.nlm.nih.gov` (MED-RT), `api.fda.gov`,
`clinicaltrials.gov`, `id.nlm.nih.gov` and `eutils.ncbi.nlm.nih.gov`, over https, with the candidate name only in a query
parameter. No key, no paid API, no model.

**Patient safety** (`patient`, optional; docs/atlas_pln/CONTRACT.md, "Patient safety"). The caller-patient object of
`/metta/run` and My Patient, plus `conditions`, `labs`, `weight_kg`, `pregnant`, `breastfeeding`; `medications` here takes
any drug name. Each candidate's FDA-label and NLM MED-RT contraindications are matched against the patient's conditions,
medications (both directions: the candidate's label and the patient's drug's own label), eGFR (given, or by CKD-EPI 2021
from creatinine), creatinine clearance (Cockcroft-Gault), ALT / AST as multiples of the given ULN, potassium, age, pregnancy
and breastfeeding. A finding is harmful-side PLN evidence (`safety` per item: severity, the patient fact, the MED-RT
relation, the label sentence, file:line, trace) revised in by lib_pln's Truth_Revision; the read-out rule is unchanged, so a
patient can only lower a score. A contraindication moves the item to `blocked` (scored and explained, not in `items`).
`patient_safety` says what was checked and what was not (an unknown name is never looked up). Without `patient` the answer
is byte for byte what it was before the layer. List-level checks (a drug contraindicated with the risk area's own disease,
boxed-warning titles, withdrawn drugs) stay with ALIS. The request log never holds the patient block.

```bash
curl -s -X POST http://127.0.0.1:8000/atlas/rank -H 'Content-Type: application/json' -H "X-API-Key: $KEY" -d '{
  "disease": "Diabetes mellitus", "sex": "M", "pc_groups": ["PC1M"], "risk_window": "early",
  "patient": {"age": 72, "medications": ["Biaxin", "lisinopril"], "conditions": ["heart failure"],
              "labs": {"creatinine": {"value": 2.1, "unit": "mg/dL"}, "potassium": {"value": 5.7}}}}'
```

| code | status | meaning |
|---|---|---|
| `invalid_patient` | 422 | a patient the layer cannot read: sexes that disagree, pregnancy in a male request, a unit or a value outside its plausible range, an unknown lab |

For the comparison harness only, the Python entry point `core.atlas_ranker.rank(request, tier_overrides={Tier: c})`
replaces `(evidence-confidence <Tier>)` for that run (the tier table in the loaded text, and the literal confidence of every
link whose `EffectSource` names the tier); `engine.tier_overrides` says so. The HTTP request has no such field: one sent
is ignored.

**Truth-value policies** (`tv_policy`, `tv_k`, optional, added 2026-12-11; docs/atlas_pln/CONTRACT.md, "Truth-value
policies"). The rules that turn a route's links into one truth value are switchable per request, so rule sets can be
compared on the same routes. The default is `legacy`, today's numbers: a request without `tv_policy` (or with `"legacy"`)
returns byte for byte what it returned before the field existed. With another policy the chainer and every default field
stay as they are, and the same recorded routes are valued again in Python under the policy and read out by the same rule;
the result stands beside the default one.

```json
{"disease": "Cardiovascular disease including congestive cardiac failure", "sex": "M", "pc_groups": ["PC1M"],
 "tv_policy": "beta_variance", "tv_k": 800}
```

| `tv_policy` | Rules | `tv_k` |
|---|---|---|
| `legacy` (default) | product of the strengths; product of the confidences x 0.9 per extra hop; lib_pln revision | fixed at 1 |
| `libpln` | lib_pln's `Truth_ModusPonens` per link (0.02 leak, no per-hop discount); lib_pln revision | fixed at 1 |
| `beta_variance` | the variance-based Modus Ponens and count-adding revision of PeTTaChainer (`33cca34`), ported to Python; the "without" side of every link is unknown | any number > 0; default 800 |
| `uptake_v1` | deduction policy v1 and pooling of "Confidence at Uptake" (working draft); a multi-link strength is a range, scored at its lower end | fixed at 1 |

What comes back with a non-default policy, and only then:

- each item (and, with a patient, each `blocked` item) has `tv_policy`: `score`, `rank`, `section_rank`, both sides in the
  shape of `protective` / `harmful`, and every counted route with its truth value under the policy beside the default one
  (`default`); `strength_range` / `value_range` / `score_range` under `uptake_v1`, `variance` under `beta_variance`;
- the response has `tv_policy`: the policy (`name`, `version`, `label`, `k`, the "without" side, its formulas in words),
  `order` and `default_order`, and `comparison` (`kendall_tau`, `moved`, `max_rank_change`, `top10_changed`,
  `top10_entered`, `top10_left`); `errors` lists any item whose record could not be valued;
- `engine.tv_policy` repeats the policy's name, version, k and parameters, and with `trace_level` the trace names the
  policy at its head and gives each conclusion and each step its truth value under the policy beside the default one.

`items` stay in the default order: sort by `tv_policy.rank` (or read `tv_policy.order`) for the policy's. The Python side
is `core/tv_policy.py` (the formulas; no engine import) and `core/atlas_tv.py` (the read-out on a recorded response:
`atlas_tv.revalue_response(response, policy)` gives the same block from a stored response, offline). How far the orders
move on the 35 cardiovascular cases is in `docs/atlas_pln/eval/TV_POLICY_REPORT.md`
(`python -m scripts.atlas.eval.tv_policy_report`).

| code | status | meaning |
|---|---|---|
| `invalid_tv_policy` | 422 | `tv_policy` is not one of the four names |
| `invalid_tv_k` | 422 | `tv_k` is not a number above 0, or the policy's k is fixed and `tv_k` differs from it (refused, not ignored) |
| `invalid_tv_two_sided` | 422 | `tv_two_sided` with the default policy: the counts are reported inside the `tv_policy` block, so they need one |
| `two_sided_rules_missing` | 503 | `tv_two_sided` and `data/atlas/two_sided_rules.json` is not built (`python -m scripts.atlas.two_sided_rules build`); never answered silently from the tiers |

Over HTTP the field itself is validated first, so a wrong name or a `tv_k` of 0 comes back as the framework's 422 with
the field named; the two codes above are what the Python entry point and a fixed-k mismatch answer.

**Two-arm trials as rules on both sides** (`tv_two_sided`, optional, added 2026-12-18; docs/atlas_pln/CONTRACT.md,
"Two-arm trials as rules on both sides"). A link whose evidence is a two-arm trial can be valued from that trial's own
counts instead of the note's adjusted ratio and its evidence tier: the strength becomes the knowledge base's own
saturating map of the two arms' crude risk ratio, and the confidence becomes what their group sizes are worth under the
policy's `k` (`c = n / (n + k)`). 46 links of 27 papers have such a trial today (`data/atlas/two_sided_rules.json`, built
from the study records); a link without one keeps its stored pair, and the quantity, the sign, the routes and the
read-out are all unchanged.

```json
{"disease": "Cardiovascular disease including congestive cardiac failure", "sex": "M", "pc_groups": ["PC1M"],
 "tv_policy": "beta_variance", "tv_k": 800, "tv_two_sided": true}
```

- needs a non-default `tv_policy` (422 `invalid_tv_two_sided`), because the result is reported inside that block;
- per item, `tv_policy.two_sided`: `links_valued_from_counts` and one record per link replaced (its route, the stored
  pair, the pair the counts give, the trial's PMID, the outcome it rests on and its observations);
- on the response, `tv_policy.two_sided`: the file, its schema, how many trials it holds and the totals over the items;
- what it changes, measured without the engine: `docs/atlas_pln/eval/TWO_SIDED_REPORT.md`
  (`python -m scripts.atlas.eval.two_sided_report`). The strengths agree with the stored ones within 0.05 on 33 of 46
  links and never differ in sign; the confidences move either way depending on `k` (the tier's 0.85 is 5.7 observations
  at k = 1 and 4,533 at k = 800).

**Control and completeness.** The planner refuses a candidate whose derivation cannot fit the largest queue, and the whole
request when the modelled time is over 80 percent of its budget (422 `atlas_refused`). Every derivation reports
`complete` or `partial` (`engine.candidates`). `engine.complete` is true only when every derivation completed and none was
refused. By default (`require_complete: true`) an incomplete ranking is never returned: the request fails with 502
`atlas_incomplete`, naming the candidates. With `require_complete: false` a refused or failed candidate is listed in
`not_scored`, a `partial` one stays in `items`, scored from the routes it derived, with `complete: false`, and
`engine.complete` is false. `engine.kb_version` is the sha256 of the loaded text (the stack's files, the DrugAge slice,
the vendored library and `atlas_ranking.metta`, in load order).

| code                    | status | meaning |
|-------------------------|--------|---------|
| `unknown_disease`       | 422    | neither a disease symbol of the atlas nor a label of one (`DiseaseLabel`); the known ones are listed |
| `unknown_pc_group`      | 422    | no LinAge2 row for that PC group in the requested window |
| `no_candidate_pool`     | 422    | the disease is known but has no candidate pool (no `CandidateFor` of it or a subtype); the diseases with one are listed |
| `atlas_refused`         | 422    | the derivations would not fit the request's time; send fewer `candidates` |
| `atlas_incomplete`      | 502    | a candidate's derivation was refused or cut, and `require_complete` is true |
| `runtime_error`         | 502    | PeTTa failed (a load, a child that died) |
| `atlas_kb_missing`      | 503    | a file of the atlas stack, or `build/drugage_etl.metta` (`bash scripts/run_etl.sh`), is not on this server |
| `petta_unavailable`     | 503    | PeTTa is not installed or could not start |
| `pln_timeout`           | 504    | the PeTTa child passed its deadline |

Measured on this Mac (2026-11-29): the fixture (29 links, 8 candidates) 0.3 s a request, of which 0.02 s deriving; a
synthetic layered graph of 318 links and 60 candidates 1.6 s, one of 818 links and 100 candidates 6.1 s (5.4 s deriving,
the cost model said 5.9 s); every derivation complete at the first queue size (K = 256).

## Examples

```bash
curl localhost:7860/health

curl localhost:7860/ontology/files

curl localhost:7860/patients

curl -X POST localhost:7860/query \
  -H 'Content-Type: application/json' \
  -d '{"message": "What interventions might help reduce GrimAge acceleration?"}'
```

Multi-turn: pass the `history` array from a response back into the next
request's `history` field to keep the conversation going.

Ask about a specific patient (see `GET /patients` for valid IDs) — this
routes through the same dedicated MeTTa forms listed below:

```bash
curl -X POST localhost:7860/query \
  -H 'Content-Type: application/json' \
  -d '{"message": "What is Patient001'"'"'s 10-year CHD risk, and what drives it?"}'
```

If you already know the MeTTa you want to run — e.g. an agent iterating on
queries directly — skip the LLM translator with `/metta/run`:

```bash
curl -X POST localhost:7860/metta/run \
  -H 'Content-Type: application/json' \
  -d '{"metta_query": "!(predict-risk-patient &self Patient001)"}'
```

This only runs `validate` + `run_query` (no OpenAI call), so it's free and
instant. `ontology_files` (optional) scopes symbol validation; execution
always runs against the same runtime-safe file set either way.

Rank real compounds by lifespan/mortality effect — either ask in natural
language (`/query` detects a "rank X, Y by lifespan" question and routes it
automatically — see `routed` in the response) or call the dedicated endpoint
directly:

```bash
curl -X POST localhost:7860/drugage/rank \
  -H 'Content-Type: application/json' \
  -d '{"compounds": ["Rapamycin", "Metformin", "Resveratrol"]}'
```

This requires `build/drugage_etl.metta` to exist (`bash scripts/run_etl.sh`
generates it) — check `GET /health`'s `drugage_build_available` first. As of
this writing the engine does **not** fall back to the smaller committed
sample (`drugage_etl_short.metta`) when the build is missing; it returns a
clear `error` instead.

**Compound names are resolved, not just normalised.** DrugAge stores one
spelling per compound, so `sirolimus`, `NMN`, `NAD+`, `EGCG`, `NAC` and every
spelling of `17-alpha-estradiol` used to match nothing and vanish from the
ranking. Each requested name now goes through a shared resolver
(`pln_chat/ontology/compound_names.py`) and the response carries a
`resolutions` array saying what happened to it:

| `method`       | meaning                                                          |
|----------------|------------------------------------------------------------------|
| `exact`        | the string is a DrugAge symbol verbatim                           |
| `normalized`   | case / separator / unicode / Greek-letter difference only         |
| `synonym`      | a curated chemical identity (`sirolimus` is rapamycin)            |
| `etl_artifact` | the ETL prefixes a symbol starting with a digit with `N_`         |
| `fuzzy`        | an unambiguous near-miss accepted as a typo, with a warning       |
| `ambiguous`    | several candidates — **nothing is ranked**, candidates returned   |
| `unmatched`    | no match — **nothing is ranked**, nearest names returned          |

```json
{"query": "sirolimus", "matched": "Rapamycin", "method": "synonym",
 "score": 1.0, "note": "INN for rapamycin (Rapamune)", "suggestions": []}
```

`ambiguous` and `unmatched` never resolve to a compound: ranking the wrong
substance is worse than omitting one. The same table is injected into the LLM
translator's system prompt, so `/query` and `/drugage/rank` agree on what a
name means instead of each guessing separately.

### The ranking response, as data

`results` (the MeTTa atoms) is unchanged, but nothing needs to parse it any
more:

| field           | what it is                                                            |
|-----------------|------------------------------------------------------------------------|
| `ranked`        | most protective first: compound, score, sign, direction, strength, confidence |
| `rows`          | **every** matching DrugAge row — species, **sex**, significance, change %, PMID |
| `unscorable`    | compounds whose row reports no average lifespan change (no score exists) |
| `filtered_out`  | compounds that scored but fell below `confidence_threshold`             |
| `semantics`     | what the numbers mean (below)                                           |
| `strategy`      | `linear` (default) or `metta_sort`                                      |
| `source`        | which DrugAge file the rows came from                                   |

**Sign convention: `Neg` is the good direction.** The lift is on the lifespan
axis (extending lifespan is `Pos`), then chained through the curated
`(Effect Lifespan Mortality Neg)` adapter, so a life-extender reads as `Neg`
— protective — on the mortality axis every other ranking in this KB uses.
`score` is `strength x confidence`, signed so that **higher is better**.

**Strength** is `|change%| / (|change%| + 20)` — saturating, so +20 % reads
0.50 and +80 % reads 0.80.

**Confidence** is `evidence tier x significance gate x 0.9`, where the 0.9 is
the per-hop chain discount for the lifespan → mortality step. For a row whose
result was reported **Significant** the gate is 1.0, so the familiar numbers
hold: **0.81** ITP, **0.45** non-ITP vertebrate, **0.315** invertebrate,
**0.18** yeast. An **Unreported** row reads 0.6x those and a **NotSignificant**
row 0.4x. An ITP row folds significance into its tier, so its gate stays 1.0 —
a well-run null is high-confidence evidence of ~no effect, and it is the
near-zero STRENGTH that sinks it, not low confidence.

That gate used to be a CAP — `min(tier, gate)` — and a cap did almost nothing,
because every non-ITP tier already sits at or below every gate. Measured over
the full 3,423-row build: the cap changed the confidence of **101 rows out of
3,208** non-ITP ones, all of them vertebrate NotSignificant. The other 995
NotSignificant and 187 Unreported rows scored at *exactly* the confidence of a
significant result on the same species, so a compound whose only evidence found
no significant change sat in the whole-build ranking between two that did, at
the same number. Every Significant row keeps its old value under the
multiplier; only the weak rows moved, downward.

A score of exactly 0.0 is a reported null (metformin and resveratrol are ITP
negatives at confidence 0.81), never a missing value — and it now reads
`direction: "no_effect"`. `sign` is the MeTTa Effect convention and has no
zero, so a 0.0 % row is `Neg` because it is not negative; rendering that as
`"protective"` put `direction: "protective"` next to `score: 0.0` and a
`semantics.zero_score` note calling it a measured null, in one response.

A row the study itself reports as **NotSignificant** reads `no_effect` too,
whatever the sign of its point estimate. Fisetin used to come back `harmful` at
confidence 0.81 off a non-significant -1 % ITP row — a direction the experiment
declined to claim. For an ITP row the label is the whole story: the calibration
layer scores a well-run null at the *same* confidence as a well-run positive, on
purpose, so `direction` was the only field in which the two differed, and it
differed by reporting the sign of the noise. `Unreported` is deliberately left
alone — a study that never stated significance is an unknown, not a null, and
the 0.6 gate already prices that.

`GET /drugage/top?direction=none` lists all of them.

**One row per compound, and which one.** A compound usually has several rows —
rapamycin has 37, astaxanthin 6. The score uses one representative: the
highest evidence tier; within a tier a reported-significant result over an
unreported one over a reported null; remaining ties broken by the *median*
change, never the maximum. `rows` returns all of them so that choice is
auditable — astaxanthin's ITP study reports +12 % in males (significant) and
+3 % in females (not), and the response now shows both.

**`confidence_threshold` works.** A collapsed MeTTa result arrives as one atom
holding a tuple of entries, each with its own truth value; the filter used to
keep or drop the whole tuple on the leading entry's confidence. It now filters
entry by entry, on `/drugage/rank`, `/query` and `/metta/run` alike, and
`/query` reports the threshold it applied as `confidence_threshold_applied`
(`confidence_filter` is the LLM translator's suggestion, which is
informational only).

**Ranking is linear in the pool size.** `strategy: "linear"` (the default)
scores each compound separately and sorts in Python: ~70 ms per compound, and
each compound carries its own truth value. `strategy: "metta_sort"` is the
original single `rank-interventions` call, whose MeTTa insertion sort is
O(n^2) with a large constant — measured 1.1 s at n=5, 6.1 s at n=10, and the
115 s the evaluation saw at n=35. Both produce identical scores (asserted in
`tests/test_drugage_ranking_contract.py`); the compound list is capped at
`PLN_MAX_RANK_COMPOUNDS` (default 60) at every entrance to the engine, and
`metta_sort` additionally at `PLN_MAX_METTA_SORT_COMPOUNDS` (default 10),
because beyond that its O(n²) sort cannot finish inside the query deadline.

## Expanding the KB from a paper

```bash
curl -X POST localhost:7860/ontology/expand \
  -H 'Content-Type: application/json' \
  -d '{
        "paper_text": "<abstract or full text here>",
        "new_filename": "my_paper_extract",
        "apply": false
      }'
# review the returned metta_block, then either re-call with "apply": true,
# or POST it separately:
curl -X POST localhost:7860/ontology/apply \
  -H 'Content-Type: application/json' \
  -d '{"metta_block": "...", "target_file": "my_paper_extract.metta"}'
```

### What `/ontology/apply` will not do

The block arrives as text and nothing required it to be the one
`/ontology/expand` produced, so it faces that endpoint's own schema gate here:
predicates the rules consume, no hand-typed `(stv x y)`, no redefinition of a
calibration constant, a tier the table scores, and a PMID or DOI **in an atom**
— a `;;` comment is not provenance, because comments are never loaded into the
space, so nothing in the knowledge base would carry the citation. (The gate
searched the raw text, comments included, which is the exact failure its own
docstring lists as one of the four it exists to catch.) A refused
block comes back **422 `block_failed_schema_gate`** with a `refusals` list
naming what each entry broke — reported, never silently dropped.

Three further refusals, each with a measured reason:

* **403 `curated_file_is_read_only`.** The path was already confined to the two
  ontology roots; the CONTENT was not. One unauthenticated request appending
  `(= (evidence-confidence RCT_Human) 0.05)` to `epistemic_calibration.metta`
  re-tiers every human trial in the knowledge base, permanently, for every
  later caller — and the response says `applied: true` and nothing else.
  Caller-generated entries go to `pln_chat/ontology/metta_files/`. Set
  `PLN_ALLOW_CURATED_WRITES=1` to override, knowing what it means.
* **422 `block_too_large`** over `PLN_MAX_APPLY_BYTES` (32 KB; the canonical
  taurine block is ~2 KB).
* **422 `file_would_exceed_kb_cap`** when the append would push the file past
  `PLN_MAX_KB_FILE_BYTES`. Over that size the runtime stops loading the file —
  no error, the layer just leaves the knowledge base and answers get quietly
  thinner. A refusal is the better failure.

The Gradio "Apply to Ontology" button goes through the identical gate: it is
mounted on this same ASGI app, so "it is only the local UI" was never true.

### Written blocks are data, and written names are never a stack file's (2026-11)

A security review found that one unauthenticated request could run code on the
server. `POST /ontology/apply` with `target_file: "cellage_metadata.metta"` and
a block whose first line was `!((py-atom os.makedirs) "<dir>")` returned 200:
the schema gate never looked at `!` lines, `cellage_metadata.metta` was named in
the runtime stack but had no file in the repo root, so the custom file filled
its slot, and the next unrelated `/metta/run` loaded it with `metta.run`, which
executes a top-level `!`. The same review found `/ontology/expand` creating a
custom twin of `epistemic_calibration.metta` (names were compared before the
`.metta` suffix was added) and the Gradio expander writing
`../../../../GRADIO_ESCAPE.metta` outside the tree. All of it is closed in
depth, and every one of these is now refused before anything is written:

* **422 `block_is_not_data`** on every write (`/ontology/apply`,
  `/ontology/expand` with `apply: true`, the Gradio button), schema-checked or
  not: any `!`, any token ending in `!` (`import!`, `bind!`, `println!`, ...),
  any space reference (`&self`), any `py-` bridge, and `include`, `add-atom`,
  `remove-atom`, `match` and the other operations listed in
  `ontology/expansion_schema.py` (`SIDE_EFFECTING_OPERATIONS`). Strings may not
  hold a backslash or a line break and parentheses must balance, so no block
  reads one way to the gate and another to hyperon. The same check runs inside
  `check_entry`, so the extractor refuses such entries too.
* **One file-name rule for both surfaces** (`ontology/write_gate.py`): strip
  whitespace, remove one `.metta` suffix (any case), then the stem must match
  `[A-Za-z0-9_]+`; path separators, `..` and absolute paths are **422
  `invalid_ontology_filename`**. Names are compared case-insensitively. A name
  that exists in the repo root means that curated file (so 403 above, never a
  custom twin); a new name that any runtime stack lists is **403
  `reserved_ontology_filename`**; `new_filename` (and the UI's "create new file")
  must be new, else **409 `ontology_file_exists`**. Names with `-` or `.` in the
  stem, which the old rule allowed, are now refused.
* **The runtime never lets a custom file stand in for a stack file.** A stack
  entry is read from the repo root or not at all; a custom file of the same name
  is ignored with a logged warning. And any file from `metta_files/` that reaches
  execution is scanned with the same check and, if it holds code, is refused
  with a logged warning rather than loaded, so a file planted before this fix
  cannot run. Files in `metta_files/` are kept for review and for the prompt
  context; they are not part of the execution stack.
* **`cellage_metadata.metta` left the runtime stack.** It is a generated CellAge
  ETL output (type declarations only, written to `build/`), was never committed,
  is read by no rule of the shared stack, and when present in the root it
  aborted most synthesis forms; the CellAge forms run in their own
  `CELLAGE_STACK`, which never used it.
* **`/metta/run` `extra_atoms` is data too: 422 `extra_atoms_not_data`.** Found
  while fixing the above: a data atom naming `py-atom os makedirs` made those
  symbols known to the validator, and a `!((py-atom …) …)` line beside it ran.
  `extra_atoms` may not execute, reach the host or change the space (with
  `allow_definitions: true`, rule bodies may still `match` over `&self`), and
  any query that names a host-reaching operation is a validation failure.
* **Operator key.** When the deployment sets `PLN_API_KEY(S)`, the write routes
  (`/ontology/apply`, `/ontology/expand` with `apply: true`, the Gradio button)
  also need a key from `PLN_OPERATOR_KEYS` in an `X-Operator-Key` header: **403
  `operator_key_required`**, or **403 `ontology_writes_disabled`** when no
  operator key is configured. With no keys configured at all, writes stay open
  as before; setting `PLN_OPERATOR_KEYS` alone also gates them. The key files
  (`PLN_API_KEYS_FILE`, `PLN_OPERATOR_KEYS_FILE`, see "Revoking a key without a
  restart") count as set whenever they are configured, even when empty.

### Extracted knowledge now lands in a schema the rules read

**This is a behaviour change.** Fed the taurine abstract, this endpoint used to
return valid MeTTa that no rule could use: it minted `increases-life-span`,
`declines-with-aging` and `reduces` instead of the KB's own predicates, wrote
its own truth values (`(stv 0.93 0.9)`, plus a hand-rolled
`(= (study-confidence …) 0.92)`) straight past the calibration tables, and put
the PMID in a comment and nowhere else. Applied as-is, every atom in it was
inert — `infer`, `explain`, `rank-interventions`, `recommend-supplements`,
`patient-relevance` and `drugage-effect` all returned nothing for all of it.

Three things changed.

**The model is shown the schema, and only the schema.** The prompt used to
paste in `existing_raw_content[:6000]` — an *alphabetical* 6 KB slice of ~290 KB
of ontology, 2.1 % of the KB and not one example of the target form. It now
carries ~4 KB of verbatim canonical forms (a `Publication` record, a typed
intervention node, a raw `Experiment` row, a `HallmarkInterventionEvidence`
audit record, an `Effect` link, `TargetsHallmark`, `EvidenceLevel` /
`SafetyProfile`), a closed predicate list, and the
`EvidenceCategory` enum **read out of `epistemic_calibration.metta`** rather
than restated. The two prompt lines that asked for invented confidences are
gone.

**Confidence is never the model's to propose.** It may name a *study type*; the
emitted atom carries `(evidence-confidence <Tier>)` unevaluated, exactly as
`mechanistic_bridges.metta` writes it, so the calibration table stays the single
authority. Strength follows the same rule as everywhere else in this KB: when
the paper reports a percent lifespan change, it is *derived* with
`drugage_calibration.metta`'s own `|pct| / (|pct| + 20)` (the knob is read from
that file, so retuning it retunes generated blocks); when it does not, the
strength is a **curated prior** and says so, in the response and in a `;;`
comment above the atom.

**Nothing is refused quietly.** Every entry passes a gate before it can reach
`metta_block`, and a refusal comes back in `rejected_entries`:

| code                           | what tripped it                                     |
|--------------------------------|------------------------------------------------------|
| `unknown_predicate`            | a head no rule reads — including one nested inside `(Evaluation (pred …) …)`, or declared as a signature |
| `invented_truth_value`         | a two-float `(stv x y)`; the confidence slot must be the lookup |
| `invented_confidence_constant` | `(= (<name> …) <float>)` minting a new confidence knob |
| `redefines_calibration`        | a redefinition of `evidence-confidence`, `sig-gate`, `calibrate-tv`, … |
| `unknown_evidence_category`    | a tier `epistemic_calibration.metta` does not declare |
| `missing_identifier`           | no PMID and no DOI — the entry cannot be traced to a paper |

New response fields: `rejected_entries` (`kind`, `name`, `metta`, `codes`,
`reasons`), `unconsumed_predicates` (heads in the block the runtime KB grounds
nowhere else — not an error, but the difference between joining existing data
and starting a table of one), and, on each accepted entry, `identifier`,
`evidence_tier`, `effect_size_pct`, `provisional`, `provisional_fields` and
`notes`. `provisional` is true whenever a value was *proposed* rather than
derived; the same lines are written into the block as `PROVISIONAL` comments,
because the reviewer who needs them may only ever see the file.

The identifier reaches the atoms, not just the header comment: a measurement row
that arrives without one is given `(ReportedIn <row> PMID_<digits>)`, the same
provenance shape the DrugAge ETL emits, so
`!(match &self (ReportedIn $r PMID_37289866) $r)` answers.

Duplicate detection was fixed in the same pass, because the constrained output
walks into both of its holes: expressions are now compared whole (the canonical
`Effect` form is written over **two** lines, and the old line-anchored
STV-stripper matched neither half, so re-extracting an existing bridge looked
net-new), and the name fallback asks the runtime inventory instead of
regex-searching 290 KB of raw text — which included `;;` comments and the 107 KB
ETL dump the runtime excludes, so a symbol mentioned once in prose was reported
as an existing duplicate and discarded.

`tests/test_ontology_expansion.py` builds the canonical taurine block by hand
(Singh 2023, *Science*, PMID 37289866, doi 10.1126/science.abn9257), loads it
into hyperon beside the runtime KB and asserts that `infer`, `explain`,
`rank-interventions`, `hallmarks-of` and `drugage-effect` all consume it — and
that the evaluation's own block, in the same engine, still answers nothing.

## Demo query forms

These map to dedicated MeTTa functions rather than hand-built patterns — the
LLM translator already knows to emit them for matching natural-language
questions (`/query`), or write them directly for `/metta/run`. `<Patient>` is
a known ID from `GET /patients` (currently `Patient001` / `Patient002` /
`Patient003`); `<Lever>` is a cause (`ChronicInflammation`,
`CellularSenescence`, `InsulinResistance`, `SmokingPackYears`), an intervention
(`DasatinibPlusQuercetin`, `Metformin`, `SmokingCessation`), or a marker
(`CRP`).

| Ask (natural language)                                    | Dedicated form                                          |
|-------------------------------------------------------------|----------------------------------------------------------|
| "decompose/break down `<Patient>`'s GrimAge into components" | `(decompose-grimage &self <Patient>)`                    |
| "`<Component>`'s share of `<Patient>`'s GrimAge"             | `(grimage-share &self <Patient> <Component>)`             |
| "if `<Lever>` were normalized, expected change in GrimAge"   | `(counterfactual-patient &self <Patient> <Lever>)`         |
| "`<Patient>`'s 10-year CHD risk"                              | `(predict-risk-patient &self <Patient>)`                   |
| "what drives `<Patient>`'s CHD risk"                          | `(risk-decomposition-patient &self <Patient>)`             |
| "how much would `<Lever>` lower `<Patient>`'s CHD risk"       | `(project-risk-patient &self <Patient> <Lever>)`            |
| "what supplements should `<Patient>` take"                    | `(recommend-supplements-patient &self <Patient>)`           |
| "should `<Patient>` take `<Supplement>`"                       | `(supplement-for-patient &self <Patient> <Supplement>)`      |
| "rank omega3, fisetin and nmn for `<Patient>`"                | `(recommend-supplements &self <Patient> (<Supplement> …))`  |
| "which hallmarks does `<Intervention>` target"                | `(hallmarks-of &self <Intervention>)`                        |
| "which interventions target `<Hallmark>`"                     | `(interventions-for &self <Hallmark>)`                        |
| "what if `<Patient>` had never smoked / had quit"              | `(counterfactual-patient &self <Patient> SmokingCessation)`   |
| "what does the evidence say about `<Intervention>` in humans" | `(human-evidence &self <Intervention>)` — or just call `GET /evidence/human` |
| "rank rapamycin, metformin by lifespan benefit"               | `(rank-drugage-lifespan (<Compound1> <Compound2> …))` — or just call `POST /drugage/rank` |
| "which labs make me biologically older (LinAge2)"              | `(linage-decomposition-patient &self <Patient>)` — needs a `patient.linage2` block |
| "how much does my LinAge2 raise my mortality hazard"           | `(linage-hazard-patient &self <Patient>)` — absolute risk via `(linage-risk-patient …)` once a NHANES baseline is generated |
| "how many LinAge2 years would quitting smoking remove"          | `(linage-counterfactual-patient &self <Patient> SmokingCessation)` — 0 with an empty `Via` for a never smoker |
| "what could I do about my LinAge2 biological age"               | `(linage-scenarios-patient &self <Patient>)` — or just call `POST /linage2/analyze` |

A finding with no mechanistic path is omitted rather than invented; a
compound with a negative gold-standard trial (e.g. `Resveratrol`, ITP
negative) is still surfaced but flagged `NotRecommended`, never silently
dropped. The last two forms are lookups, not inference: they answer what an
intervention targets, and they deliberately do not make it rankable — see
"Discovery without an LLM" above for why rapamycin has hallmarks but no chain.

## Pointing an agent at it

Give the agent the base URL plus `/openapi.json` (or the `/docs` page) —
that's enough for most HTTP-capable agents to discover the endpoints and
call `/query` on their own. Good first calls: `/health` (confirms the server
is ready before it starts spending OpenAI calls) and `/patients` (valid
`<Patient>` IDs for the forms above).

This satisfies a local or otherwise network-reachable agent integration. A
shared-secret key check and a per-address rate limit ship with it, both off by
default — see "Operational controls" above for how to turn them on and what
they are worth. Neither replaces the rest of a deployment: a public URL, TLS,
process supervision and a reverse proxy are still yours to provide, and the
rate limit in particular is a per-process courtesy limit, not a defence. With
`PLN_API_KEY` unset the endpoints are unauthenticated by design, so keep the
listener within the intended private network.

## Testing

```bash
python3 -m pytest tests/ -q          # everything: ~470 tests, ~90 s
python3 -m pytest tests/ -q -m slow  # only the ones that drive a real engine
python3 -m pytest tests/ -q -m petta  # the real-PeTTa tests (skipped when PeTTa is not installed)
```

`tests/` is the matrix; each module's docstring says which finding it guards
and what was measured. The fast HTTP + combined-mount subset is
`pytest tests/test_api.py tests/test_combined_app.py -q`, and
`scripts/test_pln_api.py` is the black-box runner for a live deployment.

You need `hyperon==0.2.10`, `fastapi`, `httpx`, `pytest` and `pandas`. `gradio`
is optional — its tests skip without it — and `bash scripts/run_etl.sh`
generates `build/`, without which the DrugAge-ranking tests skip and the
endpoints answer 503 rather than guessing.

(This section used to link `docs/api_testing.md`, which has never existed in
this repository.)
