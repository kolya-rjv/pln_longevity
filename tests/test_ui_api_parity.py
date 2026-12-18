"""The Gradio UI and the HTTP API must share the same hardening.

Gradio and the HTTP API share the worker pool, deadlines and admission limits.

The same is true of the fixes that are about honesty rather than load: the UI
validated against the symbol registry alone (so it inherited both the
false-positive and the false-negative halves of that bug) and pasted every
selected file into the prompt verbatim (so the 417,000-token failure was still
reachable through the file picker).

Most of these checks parse app.py with `ast` so they also run without Gradio.
The checkbox test inspects the live component configuration when Gradio is installed.

Run from the repository root:
    pytest tests/test_ui_api_parity.py -q
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
APP = REPO / "pln_chat" / "app.py"


@pytest.fixture(scope="module")
def app_source() -> str:
    return APP.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def app_tree(app_source: str) -> ast.Module:
    return ast.parse(app_source)


def _function(tree: ast.Module, name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"{name} not found in app.py")


def _called_names(node: ast.AST) -> set[str]:
    names: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            func = sub.func
            if isinstance(func, ast.Name):
                names.add(func.id)
            elif isinstance(func, ast.Attribute):
                names.add(func.attr)
    return names


# ── load: the UI must not block the API ──────────────────────────────────────

def test_the_chat_handler_runs_metta_through_the_worker_pool(app_tree):
    chat = _function(app_tree, "chat")
    called = _called_names(chat)
    assert "run_offloaded" in called, (
        "app.chat must route PLN execution through core.executor, or a UI query "
        "starves every REST caller in the same process"
    )


def test_the_chat_handler_makes_no_bare_metta_call(app_tree):
    """`run_query` / `route_drugage_ranking` may appear only inside the thunk."""
    chat = _function(app_tree, "chat")
    bare: list[str] = []
    for node in ast.walk(chat):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.id if isinstance(func, ast.Name) else None
        if name not in {"run_query", "route_drugage_ranking"}:
            continue
        # A call inside a lambda is the inline fallback run_offloaded takes when
        # the pool is disabled — that one is correct.
        inside_lambda = any(
            isinstance(parent, ast.Lambda) and node in ast.walk(parent)
            for parent in ast.walk(chat)
            if isinstance(parent, ast.Lambda)
        )
        if not inside_lambda:
            bare.append(name)
    assert not bare, f"unoffloaded MeTTa call(s) in app.chat: {bare}"


def test_the_chat_handler_reports_an_execution_failure_as_a_failure(app_tree, app_source):
    """A UI cannot return 504, but it must not render a timeout as 'no results'.

    Read off the handler's own `except` clause, not scanned for in the file.
    The three names are imported at the top of app.py, so a substring check was
    satisfied by the import block alone — narrowing the except tuple to one
    exception would have left it green while the UI silently stopped handling
    the other two.
    """
    chat = _function(app_tree, "chat")
    caught: set[str] = set()
    for node in ast.walk(chat):
        if not isinstance(node, ast.ExceptHandler) or node.type is None:
            continue
        kinds = (
            node.type.elts if isinstance(node.type, ast.Tuple) else [node.type]
        )
        caught.update(k.id for k in kinds if isinstance(k, ast.Name))
    assert {"PLNExecutionTimeout", "PLNOverloaded", "PLNWorkerCrashed"} <= caught, (
        f"app.chat does not catch every execution failure; it catches {sorted(caught)}"
    )
    assert 'status="error"' in app_source


# ── honesty: the UI must see the same knowledge base the API does ────────────

def test_the_ui_validates_against_the_runtime_inventory(app_tree, app_source):
    chat = _function(app_tree, "chat")
    for node in ast.walk(chat):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id == "validate":
            assert len(node.args) >= 3, (
                "app.chat must pass the runtime inventory to validate(), or the "
                "UI keeps reporting real symbols as unknown and waving empty "
                "predicates through"
            )
            break
    else:
        raise AssertionError("no validate() call found in app.chat")


def test_the_ui_prompt_carries_the_grounded_schema_card(app_tree):
    chat = _function(app_tree, "chat")
    for node in ast.walk(chat):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id == "build_system_prompt":
            assert len(node.args) >= 3, "the UI prompt must include the inventory"
            return
    raise AssertionError("no build_system_prompt() call found in app.chat")


def test_the_ui_summarises_an_oversized_file_like_the_api_does(app_tree):
    build_context = _function(app_tree, "_build_context")
    assert "summarise_oversized" in _called_names(build_context), (
        "selecting a gene ETL file in the UI's picker must not rebuild the "
        "417,000-token prompt the API was fixed for"
    )


# ── the two modules must not drift ───────────────────────────────────────────

def test_ui_and_api_use_the_same_prompt_defaults():
    import api

    pytest.importorskip("gradio")
    import app

    choices = list(api._discover_metta_files())
    checkboxes = [
        component["props"] for component in app.demo.get_config_file()["components"]
        if component["type"] == "checkboxgroup"
    ]
    (ontology_picker,) = [props for props in checkboxes if props["label"] == "Active .metta files"]
    assert ontology_picker["value"] == api._default_selection(choices)
    assert "epistemic_calibration.metta" in ontology_picker["value"]
    assert "drugage_etl_short.metta" in choices
    assert "drugage_etl_short.metta" not in ontology_picker["value"]


def test_no_debug_printing_of_user_queries_remains(app_source):
    """The handler used to print every generated query to stdout."""
    assert "TEMPORARY DEBUG" not in app_source
    assert "GENERATED METTA QUERY" not in app_source
