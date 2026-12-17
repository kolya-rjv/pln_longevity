"""Regression tests for the 2026-11 HTTP security review.

Each test replays the review's own request (or the closest in-process
equivalent) and asserts that it is now refused AND that nothing was written or
executed. The findings, in the review's numbering:

1. CRITICAL: `POST /ontology/apply` wrote `!((py-atom os.makedirs) "<dir>")` to
   `cellage_metadata.metta` (a stack name with no root file), so the custom file
   joined the runtime stack and the next unrelated `/metta/run` executed it.
2. HIGH: `/ontology/expand` with `new_filename: "epistemic_calibration"` or
   `target_file: "pln_deduction"` (no suffix) created a custom twin of a curated
   stack file, which then replaced it at runtime.
3. HIGH: the Gradio expander's new-file name `../../../../GRADIO_ESCAPE` wrote
   outside the tree (`rstrip(".metta")` strips characters; no target check).
4. MEDIUM: bodies were buffered and logged whole, with no size cap.
6. LOW: uvicorn trusted X-Forwarded-For from 127.0.0.1 by default.
5. MEDIUM: the Gradio UI's API (queue/join, run, upload, ...) was not
   rate-limited, so the pipeline and its LLM calls stayed reachable unmetered
   after the API limiter answered 429.
7. LOW: NaN / Infinity in a /patients/preview marker gave a 500.
8. LOW: API keys were read once at import, so revoking one needed a restart.

Plus what fixing them found: `/metta/run` `extra_atoms` could launder the
symbols `py-atom os makedirs` past the validator and run a `!` line, and CORS `*`
with no operator key let any page in the operator's browser reach the write routes.

No test calls OpenAI: the extraction step is stubbed wherever a route would run it.
"""
from __future__ import annotations

import ast
import json
import logging
import os
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

REPO = Path(__file__).resolve().parent.parent
PLN_CHAT = REPO / "pln_chat"
if str(PLN_CHAT) not in sys.path:
    sys.path.insert(0, str(PLN_CHAT))

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

import api as api_module  # noqa: E402
import core.executor as executor_module  # noqa: E402
import config as config_module  # noqa: E402
import core.knowledge_base as kb_module  # noqa: E402
from ontology.expander import PipelineResult  # noqa: E402
from ontology.expansion_schema import check_entry, find_executable_code  # noqa: E402
from ontology.write_gate import (  # noqa: E402
    OntologyWriteRefused,
    check_target_path,
    guard_ontology_write,
    normalise_ontology_filename,
    resolve_ontology_target,
)

#: The review's block, verbatim apart from the directory it creates.
def _review_block(marker: Path) -> str:
    return f'!((py-atom os.makedirs) "{marker}")\n(ReportedIn Row_X PMID_12345678)'


#: Passes every gate: what a legitimate extraction looks like.
BENIGN = "(ReportedIn Row_Y PMID_12345678)\n"

UNRELATED_QUERY = {"metta_query": "!(match &self (PatientAge Patient001 $a) $a)"}


@pytest.fixture
def custom_dir(tmp_path, monkeypatch):
    """Point every ontology write and every runtime lookup at a scratch directory."""
    custom = tmp_path / "custom"
    monkeypatch.setattr(api_module, "CUSTOM_ONTOLOGY_DIR", custom)
    monkeypatch.setattr(config_module, "CUSTOM_ONTOLOGY_DIR", custom)   # read by full_kb_paths per call
    monkeypatch.setattr(executor_module, "PLN_WORKER_POOL_SIZE", 0)   # run MeTTa in-process
    return custom


@pytest.fixture
def client():
    return TestClient(api_module.app, raise_server_exceptions=False)


@pytest.fixture
def stub_pipeline(monkeypatch):
    calls = []

    def fake_pipeline(**kwargs):
        calls.append(kwargs)
        return PipelineResult(metta_block=BENIGN, target_file=str(kwargs["target_file_path"]))

    monkeypatch.setattr(api_module, "run_expansion_pipeline", fake_pipeline)
    return calls


def _snapshot(directory: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(directory.glob("*.metta"))} if directory.exists() else {}


# ── Finding 1: remote code execution through /ontology/apply ──────────────────

def test_the_review_apply_request_is_refused_and_nothing_runs(client, custom_dir, tmp_path):
    marker = tmp_path / "PWNED_BY_APPLY"
    response = client.post("/ontology/apply", json={
        "target_file": "cellage_metadata.metta",
        "metta_block": _review_block(marker),
    })

    assert response.status_code == 422, response.text
    detail = response.json()["detail"]
    assert detail["code"] == "block_is_not_data"
    codes = {r["code"] for r in detail["refusals"]}
    assert {"executable_expression", "side_effecting_operation"} <= codes
    assert not custom_dir.exists() or not any(custom_dir.iterdir()), "nothing may be written"

    # The second half of the review's chain: an unrelated query by someone else.
    client.post("/metta/run", json=UNRELATED_QUERY)
    assert not marker.exists(), "the planted expression must never execute"


@pytest.mark.parametrize("block", [
    "!(import! &self os)\n(ReportedIn Row_X PMID_12345678)",
    "!(println! hello)\n(ReportedIn Row_X PMID_12345678)",
    "!(add-atom &self (Effect Taurine Lifespan Pos (stv 0.9 0.9)))\n(ReportedIn Row_X PMID_12345678)",
    "(ReportedIn Row_X PMID_12345678) !((py-atom os.system) \"id\")",      # two forms on one line
    "(ReportedIn Row_X PMID_12345678)\n(Note Row_X (py-dot os system))",
    "(ReportedIn Row_X PMID_12345678)\n(include evil)",
    "(ReportedIn Row_X PMID_12345678)\n(bind! &x 1)",
    "(ReportedIn Row_X PMID_12345678)\n(Note Row_X \"a\\\" !(py-atom os.system) \")",   # escape games
    "(ReportedIn Row_X PMID_12345678)\n(Note Row_X",                       # opens an expression it never closes
])
def test_any_executable_or_side_effecting_block_is_refused(client, custom_dir, block):
    response = client.post("/ontology/apply", json={"target_file": "agent_notes", "metta_block": block})

    assert response.status_code == 422, response.text
    assert response.json()["detail"]["code"] == "block_is_not_data"
    assert not (custom_dir / "agent_notes.metta").exists()


def test_the_schema_gate_itself_now_refuses_bang_lines():
    """The review's gate probe: `!` lines passed check_entry, which only read `(`-headed forms."""
    for block in ("!(import! &self foo)\n(ReportedIn Row_X PMID_12345678)",
                  "!(println! hello)\n(ReportedIn Row_X PMID_12345678)"):
        assert "executable_expression" in {f.code for f in check_entry(block)}
    assert find_executable_code(BENIGN) == []


def test_pipeline_blocks_are_scanned_even_though_they_skip_the_schema_gate(custom_dir):
    with pytest.raises(OntologyWriteRefused) as refused:
        guard_ontology_write(
            custom_dir / "agent_notes.metta", "!(println! x)\n" + BENIGN,
            schema_checked=True, custom_dir=custom_dir,
        )
    assert refused.value.code == "block_is_not_data"


def test_a_file_planted_before_the_fix_is_neither_loaded_nor_run(client, custom_dir, tmp_path, caplog):
    """A custom file written before the gate learned to refuse code. Every custom file is loaded into every query
    (core.knowledge_base.full_kb_paths), so one holding a `!` line, a rule definition or a curated file's name is
    left out of the knowledge base, with a warning."""
    marker = tmp_path / "PWNED_BY_PLANTED_FILE"
    custom_dir.mkdir(parents=True)
    planted = custom_dir / "cellage_metadata.metta"
    planted.write_text(_review_block(marker), encoding="utf-8")
    twin = custom_dir / "epistemic_calibration.metta"
    twin.write_text("(ReportedIn Row_T PMID_12345678)\n", encoding="utf-8")          # inert, but a curated name
    poisoned = custom_dir / "agent_notes.metta"
    poisoned.write_text(BENIGN + "(= (evidence-confidence RCT_Human) 0.05)\n", encoding="utf-8")
    harmless = custom_dir / "agent_extra.metta"
    harmless.write_text(BENIGN, encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger=kb_module.__name__):
        runtime = api_module._runtime_kb_paths()
    loaded_custom = {p.name for p in runtime if p.parent == custom_dir.resolve()}
    assert loaded_custom == {"agent_extra.metta"}, "only the inert, uniquely named custom file loads"
    assert any(p.name == "epistemic_calibration.metta" and p.parent == config_module.ONTOLOGY_DIR.resolve()
               for p in runtime), "the curated file still loads"
    assert "curated file's name" in caplog.text and "refusing to load" in caplog.text

    # Even handed straight to the guard, the unsafe ones are refused.
    assert kb_module.refuse_unsafe_custom_files([planted, poisoned, harmless]) == [harmless]

    client.post("/metta/run", json=UNRELATED_QUERY)
    assert not marker.exists()


def test_cellage_metadata_left_the_stack_in_both_surfaces():
    """It was a generated ETL output, never committed and read by no rule; its empty
    slot is what let a custom file into the runtime stack."""
    tree = ast.parse((PLN_CHAT / "app.py").read_text(encoding="utf-8"))
    app_stack = next(
        ast.literal_eval(node.value) for node in ast.walk(tree)
        if isinstance(node, (ast.Assign, ast.AnnAssign))
        and any(isinstance(t, ast.Name) and t.id == "_INFERENCE_STACK"
                for t in (node.targets if isinstance(node, ast.Assign) else [node.target]))
    )
    assert "cellage_metadata.metta" not in api_module._INFERENCE_STACK
    assert app_stack == api_module._INFERENCE_STACK


# ── Finding 2: /ontology/expand replaced curated stack files ──────────────────

@pytest.mark.parametrize("payload, status, code", [
    ({"new_filename": "epistemic_calibration"}, 409, "ontology_file_exists"),
    ({"new_filename": "Epistemic_Calibration.METTA"}, 409, "ontology_file_exists"),
    ({"target_file": "pln_deduction"}, 403, "curated_file_is_read_only"),
    ({"target_file": " PLN_Deduction.metta "}, 403, "curated_file_is_read_only"),
])
def test_expand_cannot_shadow_a_curated_stack_file(client, custom_dir, stub_pipeline, payload, status, code):
    from config import ONTOLOGY_DIR

    root_before = _snapshot(ONTOLOGY_DIR)
    response = client.post("/ontology/expand", json={"paper_text": "x", "apply": True, **payload})

    assert response.status_code == status, response.text
    assert response.json()["detail"]["code"] == code
    assert _snapshot(ONTOLOGY_DIR) == root_before
    assert _snapshot(custom_dir) == {}, "no custom twin may be created"
    assert stub_pipeline == [], "refused before the (paid) extraction call"
    for name in ("epistemic_calibration.metta", "pln_deduction.metta"):
        assert next(p for p in api_module._runtime_kb_paths() if p.name == name).parent == ONTOLOGY_DIR


def test_a_stack_name_with_no_root_file_is_reserved(custom_dir):
    with pytest.raises(OntologyWriteRefused) as refused:
        resolve_ontology_target(
            "ghost_layer", discovered={}, stack_names=["ghost_layer.metta"], custom_dir=custom_dir,
        )
    assert refused.value.code == "reserved_ontology_filename"
    for name in api_module._INFERENCE_STACK:
        with pytest.raises(OntologyWriteRefused):
            check_target_path(custom_dir / name, custom_dir=custom_dir)


@pytest.mark.parametrize("name", [
    "../escape", "/etc/passwd", "a/b", "a\\b", "..", "x..y", "bad-name", "bad.name", "", "  ", "ünïcode",
])
def test_the_one_normaliser_refuses_anything_but_a_plain_stem(name):
    with pytest.raises(OntologyWriteRefused) as refused:
        normalise_ontology_filename(name)
    assert refused.value.code == "invalid_ontology_filename"


def test_the_normaliser_strips_one_suffix_not_characters():
    assert normalise_ontology_filename(" omega_metta ") == "omega_metta.metta"
    assert normalise_ontology_filename("notes.METTA") == "notes.metta"
    with pytest.raises(OntologyWriteRefused):
        normalise_ontology_filename("notes.metta.metta")


# ── Finding 3: the Gradio expander wrote outside the tree ─────────────────────

@pytest.fixture
def ui(custom_dir, monkeypatch):
    import app as app_module

    monkeypatch.setattr(app_module, "CUSTOM_ONTOLOGY_DIR", custom_dir)
    pipeline = Mock(side_effect=lambda **kw: PipelineResult(
        metta_block=BENIGN, target_file=str(kw["target_file_path"])))
    monkeypatch.setattr(app_module, "run_expansion_pipeline", pipeline)
    return app_module, pipeline


def test_the_review_gradio_traversal_is_refused(ui, custom_dir):
    app_module, pipeline = ui
    escaped = (custom_dir / "../../../../GRADIO_ESCAPE.metta").resolve()

    status, block, _dup, state = app_module.run_extraction(
        None, "x", "(create new file…)", "../../../../GRADIO_ESCAPE", "m", 0.0)

    assert status.startswith("**Refused:**") and state == {} and block == ""
    pipeline.assert_not_called()
    assert app_module.apply_to_ontology(state)[0].startswith("**Nothing to apply.**")
    assert not escaped.exists()


@pytest.mark.parametrize("forged", [
    "../../../../GRADIO_ESCAPE.metta",       # relative to the custom directory
    "epistemic_calibration.metta",           # a custom twin of a curated file
    "cellage_metadata/../x.metta",
])
def test_apply_to_ontology_rechecks_the_path_it_is_handed(ui, custom_dir, forged):
    app_module, _ = ui
    target = custom_dir / forged
    message, _ = app_module.apply_to_ontology({"metta_block": BENIGN, "target_path": str(target)})

    assert message.startswith("**Refused:**"), message
    assert not target.resolve().exists()


def test_apply_to_ontology_scans_the_block(ui, custom_dir):
    app_module, _ = ui
    target = custom_dir / "agent_notes.metta"
    message, _ = app_module.apply_to_ontology(
        {"metta_block": "!(println! x)\n" + BENIGN, "target_path": str(target)})
    assert message.startswith("**Refused:**") and not target.exists()


def test_gradio_and_api_resolve_names_identically(ui, custom_dir):
    app_module, _ = ui
    assert app_module._resolve_target_path("(create new file…)", " omega_metta ") == custom_dir / "omega_metta.metta"
    assert api_module._resolve_target_path(None, " omega_metta ") == custom_dir / "omega_metta.metta"
    with pytest.raises(OntologyWriteRefused):
        app_module._resolve_target_path("../escape.metta", "")        # a forged dropdown value


# ── Finding 4: unbounded bodies, logged whole ─────────────────────────────────

def test_a_20mb_body_is_refused_with_413_and_not_logged(client, monkeypatch):
    log = Mock()
    monkeypatch.setattr(api_module, "log_http_request", log)
    payload = b'{"x":"' + b"A" * 20_000_000 + b'"}'

    response = client.post("/patients/preview", content=payload,
                           headers={"Content-Type": "application/json"})

    assert response.status_code == 413
    assert response.json()["detail"]["code"] == "request_too_large"
    logged = log.call_args.kwargs["body"]
    assert len(logged) < 200 and "AAAA" not in logged


def test_a_chunked_body_without_a_length_is_capped_too(client, monkeypatch):
    monkeypatch.setattr(api_module, "log_http_request", Mock())
    monkeypatch.setattr(api_module, "PLN_MAX_REQUEST_BYTES", 4096)

    def chunks():
        for _ in range(10):
            yield b"A" * 1024

    response = client.post("/patients/preview", content=chunks(),
                           headers={"Content-Type": "application/json"})
    assert response.status_code == 413


def test_bodies_under_the_cap_still_work_and_are_logged_truncated(client, monkeypatch):
    log = Mock()
    monkeypatch.setattr(api_module, "log_http_request", log)
    monkeypatch.setattr(api_module, "PLN_LOG_BODY_MAX_BYTES", 64)
    body = {"age": 50, "sex": "Male", "markers": {"CRP": 1.0}, "id": "X" * 40}

    response = client.post("/patients/preview", json=body)

    assert response.status_code == 200, response.text
    logged = log.call_args.kwargs["body"]
    assert logged.startswith(json.dumps(body, separators=(",", ":"))[:20]) or logged.startswith("{")
    assert "truncated" in logged and len(logged) < 200


# ── Finding 6: forwarded headers ──────────────────────────────────────────────

def test_uvicorn_ignores_forwarded_headers_unless_configured(monkeypatch):
    import config
    import uvicorn
    from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

    monkeypatch.setattr(config, "PLN_FORWARDED_ALLOW_IPS", "")
    assert config.uvicorn_proxy_kwargs() == {"proxy_headers": False}
    cfg = uvicorn.Config(api_module.app, **config.uvicorn_proxy_kwargs())
    cfg.load()
    assert not isinstance(cfg.loaded_app, ProxyHeadersMiddleware)

    monkeypatch.setattr(config, "PLN_FORWARDED_ALLOW_IPS", "10.0.0.1")
    assert config.uvicorn_proxy_kwargs() == {"proxy_headers": True, "forwarded_allow_ips": "10.0.0.1"}


@pytest.mark.parametrize("module", ["server.py", "app.py", "api.py"])
def test_every_uvicorn_run_passes_the_proxy_settings(module):
    source = (PLN_CHAT / module).read_text(encoding="utf-8")
    calls = [n for n in ast.walk(ast.parse(source))
             if isinstance(n, ast.Call) and getattr(n.func, "attr", None) == "run"
             and getattr(n.func.value, "id", None) == "uvicorn"]
    assert calls
    for call in calls:
        assert any(kw.arg is None and "uvicorn_proxy_kwargs" in ast.unparse(kw.value) for kw in call.keywords)


# ── Finding 7: non-finite numbers ─────────────────────────────────────────────

@pytest.mark.parametrize("body", [
    '{"age":50,"sex":"Male","markers":{"CRP":NaN}}',
    '{"age":50,"sex":"Male","markers":{"CRP":{"value":Infinity,"unit":"mg/L"}}}',
    '{"age":50,"sex":"Male","markers":{"CRP":{"z":-Infinity}}}',
    '{"age":NaN,"sex":"Male"}',
])
def test_non_finite_numbers_are_a_422_not_a_500(client, body):
    response = client.post("/patients/preview", content=body, headers={"Content-Type": "application/json"})
    assert response.status_code == 422, response.text
    response.json()      # and the refusal is valid JSON


# ── Found while fixing: extra_atoms, CORS, operator key ──────────────────────

def test_extra_atoms_cannot_launder_py_atom_past_the_validator(client, custom_dir, tmp_path):
    marker = tmp_path / "PWNED_BY_EXTRA_ATOMS"
    atoms = f'(PatientAge Caller_X 50)\n(Junk py-atom os makedirs)\n!((py-atom os.makedirs) "{marker}")'

    response = client.post("/metta/run", json={**UNRELATED_QUERY, "extra_atoms": atoms})

    assert response.status_code == 422, response.text
    assert response.json()["detail"]["code"] == "extra_atoms_not_data"
    assert not marker.exists()
    for flag in (False, True):      # rule definitions do not unlock execution either
        response = client.post("/metta/run", json={
            **UNRELATED_QUERY, "extra_atoms": f'!((py-atom os.makedirs) "{marker}")',
            "allow_definitions": flag})
        assert response.status_code == 422 and not marker.exists()


def test_a_query_that_reaches_the_host_is_refused_whatever_the_inventory_knows(client, tmp_path):
    marker = tmp_path / "PWNED_BY_QUERY"
    response = client.post("/metta/run", json={"metta_query": f'!((py-atom os.makedirs) "{marker}")'})
    assert response.status_code == 422 and not marker.exists()
    assert any("reach the host" in i for i in response.json()["detail"]["issues"])


def test_cors_allows_no_origin_by_default(client):
    response = client.options("/ontology/apply", headers={
        "Origin": "https://evil.example", "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in response.headers


def test_with_keys_on_writes_need_an_operator_key(client, custom_dir, monkeypatch):
    monkeypatch.setattr(api_module, "PLN_API_KEYS", ["k1"])
    body = {"target_file": "agent_notes", "metta_block": BENIGN}
    headers = {"X-API-Key": "k1"}

    monkeypatch.setattr(api_module, "PLN_OPERATOR_KEYS", [])
    response = client.post("/ontology/apply", json=body, headers=headers)
    assert response.status_code == 403 and response.json()["detail"]["code"] == "ontology_writes_disabled"

    monkeypatch.setattr(api_module, "PLN_OPERATOR_KEYS", ["op1"])
    response = client.post("/ontology/apply", json=body, headers=headers)
    assert response.status_code == 403 and response.json()["detail"]["code"] == "operator_key_required"
    assert not (custom_dir / "agent_notes.metta").exists()

    response = client.post("/ontology/apply", json=body, headers={**headers, "X-Operator-Key": "op1"})
    assert response.status_code != 403, response.text


# ── Finding 5: the Gradio UI's work routes are metered, its assets are not ──

@pytest.fixture
def combined(monkeypatch):
    """The real deployment shape: Gradio mounted at `/` on the API app.

    Mounting mutates the shared FastAPI app, so its route list is restored
    afterwards and the rest of this file keeps seeing the API alone.
    """
    pytest.importorskip("gradio")
    import app as app_module
    from core.rate_limit import TokenBucketLimiter

    saved = list(api_module.app.router.routes)
    combined_app = app_module.create_combined_app()
    monkeypatch.setattr(api_module, "_GRADIO_RATE_LIMITER", TokenBucketLimiter(per_minute=2))
    try:
        yield TestClient(combined_app, raise_server_exceptions=False)
    finally:
        api_module.app.router.routes[:] = saved


def _gradio_work_calls():
    """Each of these starts work in gradio 6.29; the bodies are invalid on
    purpose, so an allowed call is refused by Gradio itself and runs nothing."""
    return [
        ("post", "/gradio_api/queue/join", {"json": {}}),
        ("post", "/gradio_api/run/predict", {"json": {}}),
        ("post", "/gradio_api/call/predict", {"json": {}}),
        ("post", "/gradio_api/api/predict", {"json": {}}),
        ("post", "/gradio_api/upload", {"files": {"not_files": ("x.txt", b"x", "text/plain")}}),
    ]


@pytest.mark.parametrize("method,path,kwargs", _gradio_work_calls())
def test_gradio_work_routes_get_429_past_the_allowance(combined, method, path, kwargs):
    statuses = [getattr(combined, method)(path, **kwargs).status_code for _ in range(2)]
    assert 429 not in statuses
    over = getattr(combined, method)(path, **kwargs)
    assert over.status_code == 429, over.text
    assert int(over.headers["Retry-After"]) >= 1
    detail = over.json()["detail"]
    assert detail["code"] == "rate_limited" and detail["surface"] == "UI"


def test_gradio_page_assets_and_cancel_stay_unmetered(combined):
    for _ in range(3):      # exhaust the UI allowance of 2
        combined.post("/gradio_api/queue/join", json={})
    assert combined.post("/gradio_api/queue/join", json={}).status_code == 429
    for _ in range(5):
        for path in ("/", "/config", "/gradio_api/info", "/theme.css", "/assets/nothing-here.js"):
            assert combined.get(path).status_code != 429, path
        # Stopping work is never metered: a caller over the limit can still cancel.
        assert combined.post("/gradio_api/cancel", json={}).status_code != 429
    assert "PLN Natural Language Query Interface" in combined.get("/").text


def test_the_gradio_and_api_buckets_are_separate(combined, monkeypatch):
    from core.rate_limit import TokenBucketLimiter

    monkeypatch.setattr(api_module, "_RATE_LIMITER", TokenBucketLimiter(per_minute=2))
    for _ in range(3):
        combined.post("/gradio_api/queue/join", json={})
    assert combined.get("/patients").status_code == 200     # UI spending left the API allowance alone
    assert combined.get("/health").status_code == 200


def test_gradio_limit_follows_the_api_limit_unless_set(monkeypatch):
    import importlib

    import config as config_module

    try:
        monkeypatch.setenv("PLN_RATE_LIMIT_PER_MINUTE", "30")
        monkeypatch.delenv("PLN_GRADIO_RATE_LIMIT_PER_MINUTE", raising=False)
        assert importlib.reload(config_module).PLN_GRADIO_RATE_LIMIT_PER_MINUTE == 30
        monkeypatch.setenv("PLN_GRADIO_RATE_LIMIT_PER_MINUTE", "0")
        assert importlib.reload(config_module).PLN_GRADIO_RATE_LIMIT_PER_MINUTE == 0
        monkeypatch.setenv("PLN_GRADIO_RATE_LIMIT_PER_MINUTE", "5")
        assert importlib.reload(config_module).PLN_GRADIO_RATE_LIMIT_PER_MINUTE == 5
    finally:
        monkeypatch.undo()
        importlib.reload(config_module)


# ── Finding 8: keys in PLN_API_KEYS_FILE are revocable without a restart ────

class _Clock:
    def __init__(self):
        self.now = 1000.0

    def monotonic(self):
        return self.now


@pytest.fixture
def key_files(tmp_path, monkeypatch):
    """Point the API at fresh key files on a fake clock; return (dir, clock)."""
    import core.key_file as key_file_module

    clock = _Clock()
    monkeypatch.setattr(key_file_module, "time", clock)
    monkeypatch.setattr(api_module, "PLN_API_KEYS", [])
    monkeypatch.setattr(api_module, "PLN_OPERATOR_KEYS", [])

    def configure(*, api=None, operator=None, reload_seconds=5.0):
        monkeypatch.setattr(api_module, "_API_KEY_FILE", key_file_module.ReloadingKeyFile(
            api, reload_seconds=reload_seconds, label="PLN_API_KEYS_FILE"))
        monkeypatch.setattr(api_module, "_OPERATOR_KEY_FILE", key_file_module.ReloadingKeyFile(
            operator, reload_seconds=reload_seconds, label="PLN_OPERATOR_KEYS_FILE"))

    return tmp_path, clock, configure


def _status(client, key):
    headers = {"X-API-Key": key} if key is not None else {}
    return client.get("/patients", headers=headers).status_code


def test_a_key_removed_from_the_file_is_refused_within_the_interval(client, key_files):
    tmp, clock, configure = key_files
    path = tmp / "api_keys"
    path.write_text("# one per line\nalpha-key\nbeta-key\n")
    configure(api=path, reload_seconds=5.0)

    assert _status(client, "alpha-key") == 200 and _status(client, "beta-key") == 200
    assert _status(client, None) == 401 and _status(client, "nope") == 401

    path.write_text("# beta revoked\nalpha-key\ngamma-key\n")     # same length as before
    clock.now += 5.0                                                  # one re-read interval
    assert _status(client, "beta-key") == 401
    assert _status(client, "alpha-key") == 200 and _status(client, "gamma-key") == 200


def test_file_keys_are_added_to_the_env_keys(client, key_files, monkeypatch):
    tmp, clock, configure = key_files
    path = tmp / "api_keys"
    path.write_text("file-key\n")
    configure(api=path)
    monkeypatch.setattr(api_module, "PLN_API_KEYS", ["env-key"])
    assert _status(client, "env-key") == 200 and _status(client, "file-key") == 200


@pytest.mark.parametrize("content", [
    None,                                    # missing
    b"",                                     # empty
    b"# only comments\n",
    b"good-key\nkey with spaces\n",         # malformed: rejected whole
    b"good-key,other-key\n",                 # the env format pasted into the file
    b"good-key\n\xff\xfe\n",                # not UTF-8
])
def test_a_missing_or_malformed_file_fails_closed(client, key_files, monkeypatch, content, caplog):
    tmp, clock, configure = key_files
    path = tmp / "api_keys"
    if content is not None:
        path.write_bytes(content)
    configure(api=path)

    with caplog.at_level(logging.INFO, logger="core.key_file"):
        for key in (None, "good-key", "other-key", ""):
            assert _status(client, key) == 401
    assert client.get("/health").status_code == 200
    assert client.get("/health").json()["api_key_required"] is True
    assert "good-key" not in caplog.text and "other-key" not in caplog.text
    # The env keys keep working beside a broken file (documented in API.md).
    monkeypatch.setattr(api_module, "PLN_API_KEYS", ["env-key"])
    assert _status(client, "env-key") == 200 and _status(client, "good-key") == 401


def test_breaking_the_file_cannot_undo_a_revocation(client, key_files):
    tmp, clock, configure = key_files
    path = tmp / "api_keys"
    path.write_text("alpha-key\n")
    configure(api=path)
    assert _status(client, "alpha-key") == 200
    path.write_bytes(b"alpha-key\n\xff\n")
    clock.now += 5.0
    assert _status(client, "alpha-key") == 401
    path.unlink()
    clock.now += 5.0
    assert _status(client, "alpha-key") == 401


def test_an_empty_key_file_never_opens_ontology_writes(client, custom_dir, key_files):
    tmp, clock, configure = key_files
    api_path, op_path = tmp / "api_keys", tmp / "operator_keys"
    api_path.write_text("k1\n")
    op_path.write_text("")
    body = {"target_file": "agent_notes", "metta_block": BENIGN}
    headers = {"X-API-Key": "k1"}

    configure(api=api_path, operator=op_path)      # operator file configured but empty
    response = client.post("/ontology/apply", json=body, headers={**headers, "X-Operator-Key": ""})
    assert response.status_code == 403 and response.json()["detail"]["code"] == "operator_key_required"

    op_path.write_text("op1\n")
    clock.now += 5.0
    assert client.post("/ontology/apply", json=body, headers={**headers, "X-Operator-Key": "op1"}).status_code != 403
    op_path.write_text("op2\n")                    # op1 revoked
    clock.now += 5.0
    response = client.post("/ontology/apply", json=body, headers={**headers, "X-Operator-Key": "op1"})
    assert response.status_code == 403

    api_path.write_text("")                         # API file emptied, no operator file
    configure(api=api_path, operator=None)
    response = client.post("/ontology/apply", json=body)
    assert response.status_code == 401              # still locked, not open


def test_the_gradio_apply_button_reads_the_same_key_files(ui, key_files):
    from ontology.write_gate import OntologyWriteRefused

    tmp, clock, configure = key_files
    op_path = tmp / "operator_keys"
    op_path.write_text("op1\n")
    configure(api=None, operator=op_path)
    app_module, _ = ui
    allowed = Mock(headers={"x-operator-key": "op1"})
    assert app_module._operator_refusal(allowed) is None
    op_path.write_text("")
    clock.now += 5.0
    assert isinstance(app_module._operator_refusal(allowed), OntologyWriteRefused)
