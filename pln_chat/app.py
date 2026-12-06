"""PLN Natural Language Query Interface — combined Gradio + HTTP entry point."""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

# Ensure the pln_chat package root is on sys.path so submodule imports work
# whether the file is run directly or via `python -m`.
_ROOT = Path(__file__).parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import gradio as gr

from config import (
    AVAILABLE_MODELS,
    CUSTOM_ONTOLOGY_DIR,
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_MODEL,
    DEFAULT_TEMPERATURE,
    ONTOLOGY_DIR,
    PLN_MAX_KB_FILE_BYTES,
    PLN_PROMPT_FILE_MAX_BYTES,
    SHOW_DEBUG_DEFAULT,
    SHOW_EXPLANATION_DEFAULT,
    SHOW_METTA_DEFAULT,
)
from ontology.loader import load_specific_files, read_raw
from ontology.registry import OntologyRegistry, BUILTIN_REGISTRY
from ontology.expander import run_expansion_pipeline
from ontology.lever_gate import lever_warnings
from ontology.scoped_forms import scoped_form_warnings
from ontology.write_gate import (
    OntologyWriteRefused,
    guard_ontology_write,
    OPERATOR_KEY_HEADER_NAME,
    resolve_ontology_target,
)
from ontology.inventory import inventory_for, summarise_oversized
from core.context_builder import build_system_prompt
from core.drugage_router import (
    DrugAgePoolTooLarge,
    guard_compound_pool,
    parse_drugage_query,
    route_drugage_ranking,
)
from core.patient_builder import PatientSpecError
from core.patient_context import (
    build_caller_patient,
    patient_atoms_for,
    patient_form_warnings,
    reads_patients,
    patient_prompt_section,
    validation_text,
    with_injected,
)
from core.executor import (
    PLNExecutionTimeout,
    PLNOverloaded,
    PLNWorkerCrashed,
    run_offloaded,
)
from core.llm_translator import translate
from core.metta_validator import ValidationResult, merge_validation_results, validate
from core.linage2_router import (
    linage2_form_warnings,
    nesting_warnings,
    split_linage2_program,
)
from core.pln_runner import (
    PLNRunResult,
    curated_stack_file,
    linage2_patient_kb,
    merge_run_results,
    generic_stack,
    human_evidence_stack,
    is_human_evidence_program,
    needs_patient_layers,
    patient_stack,
    run_query,
    run_query_parts,
)
from core.pln_trace import LEVEL_LABELS
from atlas_tab import build_tab as build_atlas_tab
from patient_tab import build_tab as build_patient_tab, render_banner as render_patient_banner
from utils.formatting import format_bot_response
from utils.logging import log_query, log_turn
from utils.metta_highlight import highlight_metta


# ── Discover available .metta files ───────────────────────────────────────────

def _discover_metta_files() -> dict[str, Path]:
    """Return {filename: absolute_path} for every .metta file in the project."""
    files: dict[str, Path] = {}
    search_roots = [
        ONTOLOGY_DIR,         # pln_longevity/ repo root (primary)
        CUSTOM_ONTOLOGY_DIR,  # drop-in directory for extra files
    ]
    for base in search_roots:
        if base.exists():
            for p in sorted(base.glob("*.metta")):
                # The root (curated) file wins a name collision: a custom file
                # never stands in for a curated one, in the prompt or anywhere.
                files.setdefault(p.name, p)
    return files


_METTA_FILES = _discover_metta_files()
_ONTOLOGY_CHOICES = list(_METTA_FILES.keys()) or ["(no .metta files found)"]

# The coherent inference stack (calibration -> curated bridges -> deduction ->
# intervention ranking + abductive diagnosis + patient grounding + counterfactual +
# risk prediction + supplement recommendations) plus the ontology and evidence it
# reads. Selected by default so the LLM translator SEES the inference functions
# (calibrate-tv / infer / explain / rank-interventions / diagnose-patient /
# decompose-grimage / counterfactual / predict-risk / recommend-supplements) and the
# entity names they operate on, and so the symbol validator recognises them. Execution
# runs against the full KB (_ALL_KB_PATHS) regardless of this selection, minus any
# file too large for the runtime (see _ALL_KB_PATHS below). pln_counterfactual,
# pln_risk_prediction and pln_supplement_recommendation are small and on this focused
# stack, so Demos 4, 5 & 6 ride the ordinary run_query path — no scoped space needed
# (unlike the DrugAge slice); see docs/counterfactual_analysis.md,
# docs/risk_prediction.md and docs/supplement_recommendations.md.
_INFERENCE_STACK: list[str] = [
    "system_types.metta",
    "logical_predicates.metta",
    "measurement_types.metta",
    "epistemic_calibration.metta",
    "species_taxonomy.metta",

    "drugage_entries.metta",
    # cellage_metadata.metta was listed here; see api.py's copy for why it is not.

    "grim_age_core.metta",
    "grim_age_lu2019_evidence.metta",
    "evidence_calibration.metta",

    "hallmarks_core.metta",
    "hallmarks_lopezotin2023_anchors.metta",
    "hallmarks_lopezotin2023_intervention_evidence.metta",
    "hallmark_targeting.metta",

    "mechanistic_bridges.metta",
    "pln_deduction.metta",
    "pln_intervention_ranking.metta",
    "pln_abductive_diagnosis.metta",

    "drugage_calibration.metta",

    "patient_profile.metta",
    # The NHANES grounding and baseline layers are NOT here. They run in their own
    # query-scoped space (core.pln_runner.NHANES_PATIENT_STACK), for the reason measured
    # below _runtime_kb_paths: this shared space is saturated on DISTINCT HEAD SYMBOLS,
    # 201 of them, with no margin — adding the ~9 those layers introduce aborts the
    # process. Narrowing execution to this stack bought thousands of rule definitions of
    # headroom but no head-symbol headroom, which is a different budget.
    "pln_counterfactual.metta",
    "pln_risk_prediction.metta",

    "lifestyle_evidence.metta",

    "supplement_evidence.metta",
    "pln_supplement_recommendation.metta",

    "human_evidence.metta",
]
_DEFAULT_SELECTION = (
    [f for f in _INFERENCE_STACK if f in _METTA_FILES]
    or [k for k in _ONTOLOGY_CHOICES if "epistemic" in k.lower()]
    or _ONTOLOGY_CHOICES[:1]
)


# ── Registry helper ────────────────────────────────────────────────────────────

# KB files loaded into the hyperon space for EXECUTION. The full discovered set
# MINUS any file over PLN_MAX_KB_FILE_BYTES: hyperon 0.2.10 panics (or silently
# mis-matches) once a space exceeds a few thousand atoms, and the ~107 KB
# drugage_etl_short.metta dump trips it — which otherwise crashes the whole app
# on the first query. Excluded files stay available for queries in stub mode.
# EXECUTION RUNS THE CURATED STACK, not every .metta in the repo root.
#
# This used to load every discovered file under PLN_MAX_KB_FILE_BYTES, and that left the
# engine with almost no room: hyperon 0.2.10 aborts the process — a non-unwinding Rust
# panic in its space trie, uncatchable from Python — once one space holds too many rule
# definitions. Measured on this KB, appending trivial definitions to the full root set:
#
#     full repo root (26 files)   -> aborts with NO padding at all
#     curated stack  (25 files)   -> still answering at +4,096 definitions
#
# Three orders of magnitude, from ONE file: cellage_calibration.metta was in the root set
# but not in the curated stack, so execution paid for it while the translator never saw
# it. It does not need to be here — the CellAge feature builds its own query-scoped space
# (core.pln_runner.CELLAGE_STACK) and loads that file itself, which is exactly the
# pattern that makes this safe.
#
# A per-file byte limit cannot express this constraint, because the failure belongs to the
# whole space rather than to any one file. Scoping execution to the stack the translator
# is shown is both the smaller space and the more honest one: what runs is now what the
# LLM was told exists. The byte filter is kept as a second line of defence.
#
# Files outside the stack stay discoverable and queryable in stub mode, and any feature
# needing one at runtime should follow CELLAGE_STACK and scope its own space.
def _runtime_kb_paths() -> list[Path]:
    kept: list[Path] = []
    oversized: list[str] = []
    for name in _INFERENCE_STACK:
        # The repo-root file only; a custom file never takes a stack file's place.
        path = curated_stack_file(name, ontology_dir=ONTOLOGY_DIR, custom_dir=CUSTOM_ONTOLOGY_DIR)
        if path is None:
            continue                      # a stack entry that is not on disk (generated)
        try:
            too_big = path.stat().st_size > PLN_MAX_KB_FILE_BYTES
        except OSError:
            too_big = False
        if too_big:
            oversized.append(path.name)
        else:
            kept.append(path)
    if oversized:
        print(
            f"PLN runtime: skipping {len(oversized)} .metta file(s) over "
            f"{PLN_MAX_KB_FILE_BYTES} bytes that destabilise hyperon 0.2.10 "
            f"({', '.join(oversized)}) — query this data in stub mode."
        )
    return kept


_ALL_KB_PATHS: list[Path] = _runtime_kb_paths()


_LINAGE2_CONTEXT: Optional[tuple] = None


def _linage2_context() -> tuple:
    """Registry + inventory over the LinAge2 scoped stack, built once.

    The UI's patient is the one built in the My Patient tab (patient_tab.py), held in
    the session state and injected per query exactly as the API injects `patient`;
    without one, a LinAge2 form can only name a curated patient — none of whom
    carries a LinAge2 result — and the honest answer is empty, and warned.
    """
    global _LINAGE2_CONTEXT
    if _LINAGE2_CONTEXT is None:
        paths = linage2_patient_kb()
        registry, _ = load_specific_files(paths)
        _LINAGE2_CONTEXT = (registry, inventory_for(paths))
    return _LINAGE2_CONTEXT


def _generic_kb(metta_query: str) -> list[Path]:
    """As api._generic_kb: the human-evidence stack, the patient stack, or the generic
    stack — never the full shared space (core.pln_runner, "Generic stack")."""
    if is_human_evidence_program(metta_query):
        return human_evidence_stack(_ALL_KB_PATHS)
    if reads_patients(metta_query) or needs_patient_layers(metta_query, _ALL_KB_PATHS):
        return patient_stack(_ALL_KB_PATHS)
    return generic_stack(_ALL_KB_PATHS)


def _build_context(selected_files: list[str]) -> tuple[OntologyRegistry, dict[str, str]]:
    """Load selected .metta files for the LLM system prompt context.

    The UI selection controls what the LLM sees (system prompt / symbol index).
    Execution always uses the full KB (_ALL_KB_PATHS) regardless of selection.

    Mirrors api.py's `_build_context`, INCLUDING the oversized-file guard: a
    selected file over PLN_PROMPT_FILE_MAX_BYTES is replaced by its schema card
    rather than pasted verbatim. Without that, selecting a gene ETL file in the
    UI's file picker builds a ~417,000-token prompt and the call comes back as a
    billed upstream 400 — the same failure the HTTP API was fixed for.
    """
    paths = [_METTA_FILES[f] for f in selected_files if f in _METTA_FILES]
    if not paths:
        return BUILTIN_REGISTRY, {}
    registry, raw_contents = load_specific_files(paths)
    raw_contents, _ = summarise_oversized(
        raw_contents, paths, max_bytes=PLN_PROMPT_FILE_MAX_BYTES
    )
    return registry, raw_contents


def _runtime_inventory():
    """What the EXECUTION KB actually holds (see ontology/inventory.py)."""
    return inventory_for(_ALL_KB_PATHS)


# ── Core chat handler ──────────────────────────────────────────────────────────

def chat(
    user_message: str,
    history: list[dict],
    selected_files: list[str],
    model: str,
    temperature: float,
    confidence_threshold: float,
    show_metta: bool,
    show_explanation: bool,
    show_debug: bool,
    patient_state: Optional[dict] = None,
    trace_level: int = 0,
) -> tuple[list[dict], str]:
    if not user_message.strip():
        return history, ""

    log_query(user_message)

    registry, raw_contents = _build_context(selected_files)
    inventory = _runtime_inventory()
    system_prompt = build_system_prompt(registry, raw_contents, inventory)

    # The "My Patient" tab's patient: a plain dict in this browser session's state,
    # rebuilt into atoms for this one query — exactly what /query does with a
    # `patient` object (core.patient_context), so the two surfaces agree. The
    # LinAge2 atoms go only to the LinAge2 space; the shared space gets the rest.
    patient = None
    patient_note = None
    if patient_state:
        try:
            patient = build_caller_patient(patient_state, ())
        except PatientSpecError as exc:
            # /query would refuse with a 422; a chat answers, and says it went without.
            patient_note = (f"Your session patient could not be rebuilt ({exc.message}); this "
                            f"answer did not use it. Rebuild it in **My Patient**.")
    full_atoms = patient.atoms if patient is not None else None
    shared_atoms = patient.shared_atoms if patient is not None else None
    if patient is not None:
        system_prompt += patient_prompt_section(patient)

    # Gradio 6 history is already a list of {role, content} dicts
    history_msgs: list[dict] = list(history)

    translation = translate(
        user_message=user_message,
        system_prompt=system_prompt,
        history=history_msgs,
        model=model,
        temperature=temperature,
    )

    # ── DrugAge lifespan/mortality ranking — dedicated scoped route ────────────
    # A `(rank-drugage-lifespan (C1 C2 …))` query must NOT go through the generic
    # run_query: that space excludes the DrugAge build/ rows and includes the
    # colliding CHD bridges (and would risk the hyperon panic). Detect the form
    # and dispatch to the scoped run_drugage_ranking instead; everything else
    # keeps the existing path. See core/drugage_router.py + docs §8.5.
    # Every MeTTa call below goes through core.executor, exactly as the HTTP API
    # does. It is the SAME PROCESS: Gradio is mounted on the FastAPI app, and
    # hyperon holds the GIL for the whole of MeTTa.run() — so a query typed into
    # this UI froze every REST caller, and a REST ranking froze this UI. Routing
    # both through the worker pool is what makes the deadline, the admission
    # limit and the abort containment apply to all of the traffic instead of
    # half of it.
    drugage_compounds = parse_drugage_query(translation.metta_query)
    try:
        if drugage_compounds is not None:
            # The routed form is validated by the selector (does a row match?), not by
            # the generic symbol index, which lacks the scoped DrugAge symbols/names.
            validation = ValidationResult(valid=True)
            # Cap the pool HERE, in the parent: the guard inside
            # route_drugage_ranking would otherwise fire in the worker process
            # and come back as an opaque crash instead of a usable message.
            guard_compound_pool(drugage_compounds)
            pln_result = run_offloaded(
                "route_drugage_ranking",
                {"compounds": drugage_compounds,
                 "confidence_threshold": confidence_threshold},
                lambda: route_drugage_ranking(
                    drugage_compounds,
                    confidence_threshold=confidence_threshold,
                ),
            )
        elif (split := split_linage2_program(translation.metta_query)).linage2:
            # A LinAge2 form (pln_linage2.metta). Its layer cannot join the shared
            # space — hyperon's head-symbol budget, linage2_core.metta header — so
            # it runs in core.pln_runner.LINAGE2_PATIENT_STACK, validated against
            # that space, exactly as the HTTP API does (tests/test_ui_api_parity).
            # A program that also asks for something else is split, that part runs
            # in the shared space, both in ONE offloaded task, answers in program
            # order (api._run_linage2_program).
            linage_registry, linage_inventory = with_injected(*_linage2_context(), full_atoms)
            shared_registry, shared_inventory = with_injected(registry, inventory, shared_atoms)
            linage_kb = linage2_patient_kb()
            if split.mixed:
                validation = merge_validation_results(
                    validate(validation_text(full_atoms, split.linage2),
                             linage_registry, linage_inventory),
                    validate(validation_text(shared_atoms, split.generic),
                             shared_registry, shared_inventory),
                    labels=("LinAge2 space", "shared space"),
                )
                parts = [
                    {"metta_query": split.linage2, "kb_files": linage_kb,
                     "extra_atoms": full_atoms},
                    {"metta_query": split.generic, "kb_files": _generic_kb(split.generic),
                     "extra_atoms": patient_atoms_for(split.generic, shared_atoms)},
                ]
                pln_result = merge_run_results(
                    run_offloaded(
                        "run_query_parts",
                        {"parts": parts, "confidence_threshold": confidence_threshold},
                        lambda: run_query_parts(parts, confidence_threshold=confidence_threshold),
                    ),
                    split.positions(),
                )
            else:
                validation = validate(validation_text(full_atoms, translation.metta_query),
                                      linage_registry, linage_inventory)
                pln_result = run_offloaded(
                    "run_query",
                    {"metta_query": translation.metta_query,
                     "confidence_threshold": confidence_threshold,
                     "kb_files": linage_kb,
                     "extra_atoms": full_atoms},
                    lambda: run_query(
                        metta_query=translation.metta_query,
                        confidence_threshold=confidence_threshold,
                        kb_files=linage_kb,
                        extra_atoms=full_atoms,
                    ),
                )
            validation.warnings.extend(nesting_warnings(split))
        else:
            # The inventory is what tells a real symbol (MTORC1, Mouse) from an
            # invented one, and a populated predicate from a declared-but-empty
            # one — the UI used the registry alone and inherited both errors.
            # The patient enters only a program that reads patients (patient_atoms_for):
            # the full shared space aborts holding a caller when one enumerates them.
            generic_atoms = patient_atoms_for(translation.metta_query, shared_atoms)
            shared_registry, shared_inventory = with_injected(registry, inventory, generic_atoms)
            validation = validate(validation_text(generic_atoms, translation.metta_query),
                                  shared_registry, shared_inventory)
            generic_kb = _generic_kb(translation.metta_query)
            pln_result = run_offloaded(
                "run_query",
                {"metta_query": translation.metta_query,
                 "confidence_threshold": confidence_threshold,
                 "kb_files": generic_kb,
                 "extra_atoms": generic_atoms},
                lambda: run_query(
                    metta_query=translation.metta_query,
                    confidence_threshold=confidence_threshold,
                    kb_files=generic_kb,
                    extra_atoms=generic_atoms,
                ),
            )
    except (
        PLNExecutionTimeout,
        PLNOverloaded,
        PLNWorkerCrashed,
        DrugAgePoolTooLarge,
    ) as exc:
        # A chat UI cannot return a status code, so the failure is rendered as
        # the answer — but it is still a FAILURE, not an empty result.
        validation = ValidationResult(valid=True)
        pln_result = PLNRunResult(
            status="error", mode="runtime", error=str(exc),
            error_code=type(exc).__name__,
        )

    bot_response = format_bot_response(
        translation=translation,
        validation=validation,
        pln_result=pln_result,
        show_metta=show_metta,
        show_explanation=show_explanation,
        show_debug=show_debug,
        trace_level=int(trace_level or 0),
    )
    # The same qualification the REST surfaces attach. A lever the named patient
    # cannot pull returns a number the engine cannot gate
    # (pln_counterfactual.metta §3b), so the gate is applied here — and it has
    # to be applied on BOTH surfaces or they answer the same question
    # differently, which is the whole point of this file's parity tests.
    if patient_note:
        bot_response += f"\n\n> **Note.** {patient_note}"
    known = {patient.patient_id} if patient is not None else ()
    for warning in (
        lever_warnings(translation.metta_query, extra_atoms=full_atoms, known_patients=known)
        + scoped_form_warnings(translation.metta_query, _ALL_KB_PATHS, inventory)
        + linage2_form_warnings(translation.metta_query, full_atoms)
        + patient_form_warnings(translation.metta_query, patient)
    ):
        bot_response += f"\n\n> **Note.** {warning}"

    log_turn(user_message, translation, pln_result)

    history = history + [
        {"role": "user",      "content": user_message},
        {"role": "assistant", "content": bot_response},
    ]
    return history, ""


# ── Ontology Expander helpers ──────────────────────────────────────────────────

def _expander_target_choices() -> list[str]:
    """Collect all known .metta target paths, adding a 'Create new…' sentinel."""
    choices = list(_METTA_FILES.keys())
    choices.append("(create new file…)")
    return choices


_EXPANDER_CHOICES = _expander_target_choices()


def _resolve_target_path(dropdown_val: str, new_name_val: str) -> Path:
    """Return the Path for the chosen target .metta file, or raise OntologyWriteRefused.

    The same normaliser and resolver POST /ontology/expand uses
    (ontology.write_gate). This used to be `strip().rstrip(".metta")`, which
    strips CHARACTERS rather than a suffix and refused nothing, so a new name of
    `../../../../GRADIO_ESCAPE` wrote outside the tree. Both values come from
    the browser (a dropdown value is just a string in the request), so both are
    resolved, never trusted.
    """
    creating = dropdown_val == "(create new file…)"
    value = ((new_name_val or "").strip() or "expanded_ontology") if creating else dropdown_val
    return resolve_ontology_target(
        value,
        discovered=_discover_metta_files(),
        stack_names=_INFERENCE_STACK,
        ontology_dir=ONTOLOGY_DIR,
        custom_dir=CUSTOM_ONTOLOGY_DIR,
        must_be_new=creating,
        field_name="new file name" if creating else "target file",
    )


def run_extraction(
    paper_file,          # gr.File value: dict with 'name' (tmp path) and 'orig_name'
    paper_text: str,
    target_dropdown: str,
    new_filename: str,
    exp_model: str,
    exp_temperature: float,
) -> tuple[str, str, str, dict]:
    """Handler for the 'Extract from Paper' button.

    Returns
    -------
    status_md : str   — Markdown status message shown to the user.
    new_preview : str — Proposed MeTTa block (for the code preview box).
    dup_preview : str — Human-readable list of duplicate entries.
    state : dict      — Serialisable state passed to the apply handler.
    """
    # Determine input source: uploaded file takes priority over pasted text
    if paper_file is not None:
        tmp_path = Path(paper_file["name"] if isinstance(paper_file, dict) else paper_file.name)
        orig_name = (
            paper_file.get("orig_name", tmp_path.name)
            if isinstance(paper_file, dict)
            else getattr(paper_file, "orig_name", tmp_path.name)
        )
        try:
            raw_bytes = tmp_path.read_bytes()
        except OSError as exc:
            return f"**Error reading uploaded file:** {exc}", "", "", {}
    elif paper_text.strip():
        raw_bytes = paper_text.encode("utf-8")
        orig_name = "pasted_text.txt"
    else:
        return "**Please upload a file or paste paper text before extracting.**", "", "", {}

    try:
        target_path = _resolve_target_path(target_dropdown, new_filename)
    except OntologyWriteRefused as exc:
        return f"**Refused:** {exc}", "", "", {}

    result = run_expansion_pipeline(
        paper_data=raw_bytes,
        filename=orig_name,
        target_file_path=target_path,
        model=exp_model,
        temperature=exp_temperature,
        apply=False,
    )

    if not result.ok:
        return f"**Extraction error:** {result.error}", "", "", {}

    n_new = len(result.new_entries)
    n_dup = len(result.duplicate_entries)
    n_rej = len(result.rejected_entries)

    status_lines = [
        f"### Extraction complete",
        f"**Paper:** {result.paper_title}",
        f"> {result.paper_summary}" if result.paper_summary else "",
        f"",
        f"- **{n_new}** new entries ready to add",
        f"- **{n_dup}** duplicate(s) skipped (already in ontology)",
        f"- **{n_rej}** refused by the schema gate (see the list below)",
        f"- Target file: `{target_path.name}`",
    ]
    if n_new == 0:
        status_lines.append(
            "\n_No new entries found — everything extracted already exists in the ontology._"
        )
    if result.unconsumed_predicates:
        status_lines.append(
            "\n_Predicates with no existing facts to join: "
            + ", ".join(f"`{p}`" for p in result.unconsumed_predicates) + "._"
        )

    dup_lines: list[str] = []
    for e in result.duplicate_entries:
        dup_lines.append(f"[{e.kind}] {e.name}")
        if e.description:
            dup_lines.append(f"  → {e.description}")
        dup_lines.append("")

    # Refusals are SHOWN, never dropped: a reviewer has to be able to see what
    # the extractor proposed and why the knowledge base would not take it.
    for r in result.rejected_entries:
        dup_lines.append(f"[REJECTED {r.kind}] {r.name}")
        for reason in r.reasons:
            dup_lines.append(f"  ✗ {reason}")
        dup_lines.append("")

    state = {
        "metta_block": result.metta_block,
        "target_path":  str(target_path),
        "n_new":  n_new,
        "n_dup":  n_dup,
        "n_rejected": n_rej,
        "paper_title": result.paper_title,
    }

    return (
        "\n".join(l for l in status_lines if l is not None),
        result.metta_block,
        "\n".join(dup_lines) if dup_lines else "(none)",
        state,
    )


def _operator_refusal(request: Optional[gr.Request]) -> Optional[OntologyWriteRefused]:
    """The HTTP routes' operator-key rule, for the button mounted beside them."""
    headers = getattr(request, "headers", None) or {}
    presented = headers.get(OPERATOR_KEY_HEADER_NAME.lower()) or headers.get(OPERATOR_KEY_HEADER_NAME)
    # The API module owns the key state (env keys plus the re-read key files of
    # core/key_file.py), so the button and POST /ontology/apply cannot disagree.
    from api import operator_refusal

    return operator_refusal(presented)


def apply_to_ontology(state: dict, request: Optional[gr.Request] = None) -> tuple[str, gr.Button]:
    """Handler for the 'Apply to Ontology' button.

    Writes the previously-extracted MeTTa block to disk.
    """
    if not state or not state.get("metta_block"):
        return "**Nothing to apply.** Run extraction first.", gr.update(interactive=False)

    metta_block: str = state["metta_block"]
    target_path = Path(state["target_path"])

    # The same gate POST /ontology/apply passes. This button is mounted on the
    # public ASGI app, so "it is only the local UI" was never true: appending to
    # a curated file here changes every future answer for every REST caller too.
    # schema_checked, because these entries came from the extraction pipeline.
    # It also re-checks the path (state is server-held, but the check is cheap
    # and is the one place both surfaces share) and scans the block for code.
    refusal = _operator_refusal(request)
    if refusal is not None:
        return f"**Refused:** {refusal}", gr.update(interactive=False)
    try:
        guard_ontology_write(
            target_path, metta_block, schema_checked=True,
            stack_names=_INFERENCE_STACK,
            ontology_dir=ONTOLOGY_DIR, custom_dir=CUSTOM_ONTOLOGY_DIR,
        )
    except OntologyWriteRefused as exc:
        return f"**Refused:** {exc}", gr.update(interactive=True)

    try:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        with open(target_path, "a", encoding="utf-8") as fh:
            if target_path.exists() and target_path.stat().st_size > 0:
                fh.write("\n\n")
            fh.write(metta_block)
    except OSError as exc:
        return f"**Write error:** {exc}", gr.update(interactive=True)

    n = state.get("n_new", "?")
    return (
        f"**Applied successfully!** {n} new entr{'y' if n == 1 else 'ies'} "
        f"written to `{target_path.name}`.",
        gr.update(interactive=False),
    )


# ── File Browser helpers ────────────────────────────────────────────────────

def _scan_metta_files() -> dict[str, str]:
    """Re-scan disk for .metta files.

    Kept independent of the startup-time `_METTA_FILES` global so files
    created after launch (e.g. via the Ontology Expander tab) can be picked
    up with the "Refresh" button instead of requiring a server restart.
    """
    return {name: str(p) for name, p in _discover_metta_files().items()}


def _render_metta_file(path_str: str | None) -> tuple[str, str]:
    """Return (metadata markdown, syntax-highlighted HTML) for one .metta file."""
    if not path_str:
        return "_No .metta files found._", '<pre class="metta-viewer">(nothing to show)</pre>'

    path = Path(path_str)
    if not path.exists():
        return (
            f"_`{path.name}` no longer exists on disk — try Refresh._",
            '<pre class="metta-viewer">(file missing)</pre>',
        )

    text = read_raw(path)
    stat = path.stat()
    n_lines = len(text.splitlines())
    size_kb = stat.st_size / 1024
    modified = datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M")
    meta = (
        f"**{path.name}**  ·  {n_lines:,} lines  ·  {size_kb:.1f} KB  ·  "
        f"modified {modified}  ·  `{path}`"
    )
    body = highlight_metta(text) if text.strip() else "<em>(empty file)</em>"
    return meta, f'<pre class="metta-viewer">{body}</pre>'


def browse_selected_file(filename: str, files_state: dict[str, str]) -> tuple[str, str]:
    """Handler for selecting a file in the Browse Ontology Files tab."""
    return _render_metta_file(files_state.get(filename))


def refresh_file_browser(current_selection: str):
    """Handler for the 'Refresh file list' button.

    Re-scans disk and keeps the current selection if it still exists,
    otherwise falls back to the first available file.
    """
    files_state = _scan_metta_files()
    choices = list(files_state.keys())
    selection = current_selection if current_selection in files_state else (choices[0] if choices else None)
    meta, view = _render_metta_file(files_state.get(selection) if selection else None)
    return (
        gr.update(
            choices=choices or ["(no .metta files found)"],
            value=selection,
            label=f".metta files ({len(choices)} found)",
        ),
        files_state,
        meta,
        view,
    )


# ── Styling ──────────────────────────────────────────────────────────────────

_APP_CSS = """
.metta-viewer {
    background: #1e1e2e;
    color: #cdd6f4;
    font-family: ui-monospace, "SFMono-Regular", Consolas, "Liberation Mono", Menlo, monospace;
    font-size: 13px;
    line-height: 1.55;
    padding: 14px 16px;
    border-radius: 8px;
    overflow: auto;
    white-space: pre;
    max-height: 65vh;
    margin: 0;
}
.mh-comment  { color: #6c7086; font-style: italic; }
.mh-string   { color: #a6e3a1; }
.mh-number   { color: #fab387; }
.mh-variable { color: #f38ba8; }
.mh-head     { color: #89b4fa; font-weight: 600; }
.mh-symbol   { color: #cdd6f4; }
.mh-paren    { color: #7f849c; }
"""


# ── Gradio UI ──────────────────────────────────────────────────────────────────

with gr.Blocks(
    title="PLN Natural Language Query Interface",
    css=_APP_CSS,
) as demo:
    gr.Markdown(
        "# PLN Natural Language Query Interface\n"
        "Ask questions about the longevity knowledge base in plain English, "
        "describe yourself in **My Patient** and ask about you, "
        "or expand the PLN ontology from a research paper."
    )

    # The "My Patient" tab's patient — one per browser session, never stored.
    patient_state = gr.State(None)

    with gr.Tabs() as tabs:

        # ════════════════════════════════════════════════════════════════════
        # Tab 1 — PLN Query chat
        # ════════════════════════════════════════════════════════════════════
        with gr.Tab("PLN Query", id="query"):
            with gr.Row():
                # ── Main chat panel ────────────────────────────────────────
                with gr.Column(scale=3):
                    patient_banner = gr.Markdown(render_patient_banner(None))
                    chatbot = gr.Chatbot(
                        label="Conversation",
                        height=540,
                        buttons=["copy"],
                        render_markdown=True,
                    )
                    with gr.Row():
                        user_input = gr.Textbox(
                            placeholder="Ask a question about the PLN knowledge base…",
                            label="",
                            scale=8,
                            lines=1,
                            max_lines=5,
                        )
                        send_btn = gr.Button("Send", variant="primary", scale=1)
                    clear_btn = gr.Button("Clear conversation", variant="secondary", size="sm")

                # ── Sidebar ────────────────────────────────────────────────
                with gr.Column(scale=1, min_width=270):
                    gr.Markdown("### Ontology Scope")
                    ontology_checkboxes = gr.CheckboxGroup(
                        choices=_ONTOLOGY_CHOICES,
                        value=_DEFAULT_SELECTION,
                        label="Active .metta files",
                        info="Only selected files are injected into the LLM context.",
                    )

                    gr.Markdown("### LLM Settings")
                    model_dropdown = gr.Dropdown(
                        choices=AVAILABLE_MODELS,
                        value=DEFAULT_MODEL,
                        label="Model",
                    )
                    temperature_slider = gr.Slider(
                        minimum=0.0, maximum=1.0, step=0.05,
                        value=DEFAULT_TEMPERATURE,
                        label="Temperature",
                        info="Lower = more deterministic MeTTa output.",
                    )

                    gr.Markdown("### Result Filtering")
                    confidence_slider = gr.Slider(
                        minimum=0.0, maximum=1.0, step=0.05,
                        value=DEFAULT_CONFIDENCE_THRESHOLD,
                        label="Min confidence threshold",
                        info="PLN results with lower confidence are hidden.",
                    )

                    gr.Markdown("### Display Options")
                    show_metta_toggle       = gr.Checkbox(value=SHOW_METTA_DEFAULT,       label="Show MeTTa query")
                    show_explanation_toggle = gr.Checkbox(value=SHOW_EXPLANATION_DEFAULT, label="Show explanation")
                    show_debug_toggle       = gr.Checkbox(value=SHOW_DEBUG_DEFAULT,        label="Show debug info")
                    trace_level_dropdown    = gr.Dropdown(
                        choices=list(LEVEL_LABELS),
                        value=0,
                        label="PLN trace",
                        info="How each PLN conclusion was derived: its path, the rule applied at every step, the evidence.",
                    )

            # ── Chat event wiring ──────────────────────────────────────────
            _chat_inputs = [
                user_input, chatbot,
                ontology_checkboxes, model_dropdown, temperature_slider,
                confidence_slider, show_metta_toggle, show_explanation_toggle, show_debug_toggle,
                patient_state, trace_level_dropdown,
            ]
            _chat_outputs = [chatbot, user_input]

            send_btn.click(fn=chat, inputs=_chat_inputs, outputs=_chat_outputs)
            user_input.submit(fn=chat, inputs=_chat_inputs, outputs=_chat_outputs)
            clear_btn.click(fn=lambda: ([], ""), outputs=_chat_outputs)

        # ════════════════════════════════════════════════════════════════════
        # Tab 2 — My Patient: plain text -> a patient for this session only
        # ════════════════════════════════════════════════════════════════════
        with gr.Tab("My Patient", id="patient"):
            patient_text_inputs = build_patient_tab(patient_state, patient_banner, user_input, tabs, "query")

        # ════════════════════════════════════════════════════════════════════
        # Tab — Atlas: the /atlas/rank ranking with plain-language explanations
        # ════════════════════════════════════════════════════════════════════
        with gr.Tab("Atlas", id="atlas"):
            build_atlas_tab()

        # ════════════════════════════════════════════════════════════════════
        # Tab 3 — Browse Ontology Files
        # ════════════════════════════════════════════════════════════════════
        with gr.Tab("Browse Ontology Files"):
            gr.Markdown(
                "## Browse Ontology Files\n"
                "Inspect the raw `.metta` files that make up the knowledge base — "
                "every file discovered under the repo root and the custom ontology "
                "drop-in folder (`pln_chat/ontology/metta_files/`)."
            )

            _initial_files_state = _scan_metta_files()
            _initial_selection = _ONTOLOGY_CHOICES[0] if _METTA_FILES else None
            _initial_meta, _initial_view = _render_metta_file(
                _initial_files_state.get(_initial_selection) if _initial_selection else None
            )

            with gr.Row():
                with gr.Column(scale=1, min_width=260):
                    file_radio = gr.Radio(
                        choices=_ONTOLOGY_CHOICES,
                        value=_initial_selection,
                        label=f".metta files ({len(_METTA_FILES)} found)",
                    )
                    browser_refresh_btn = gr.Button("↻ Refresh file list", size="sm")
                with gr.Column(scale=3):
                    file_meta_md = gr.Markdown(value=_initial_meta)
                    file_view_html = gr.HTML(value=_initial_view)

            file_browser_state = gr.State(value=_initial_files_state)

            file_radio.change(
                fn=browse_selected_file,
                inputs=[file_radio, file_browser_state],
                outputs=[file_meta_md, file_view_html],
            )
            browser_refresh_btn.click(
                fn=refresh_file_browser,
                inputs=file_radio,
                outputs=[file_radio, file_browser_state, file_meta_md, file_view_html],
            )

        # ════════════════════════════════════════════════════════════════════
        # Tab 4 — Ontology Expander
        # ════════════════════════════════════════════════════════════════════
        with gr.Tab("Ontology Expander"):
            gr.Markdown(
                "## Expand PLN Ontology from a Research Paper\n"
                "Upload a paper (PDF or plain text) or paste an abstract. "
                "An LLM will extract new types, functions, rules, and facts for the "
                "PLN knowledge base, skipping anything already present in the ontology."
            )

            with gr.Row():
                # ── Input panel ────────────────────────────────────────────
                with gr.Column(scale=2):
                    paper_upload = gr.File(
                        label="Upload paper (PDF / .txt / .metta)",
                        file_types=[".pdf", ".txt", ".metta"],
                        file_count="single",
                    )
                    paper_text_input = gr.Textbox(
                        label="Or paste paper text / abstract here",
                        lines=8,
                        placeholder=(
                            "Paste the abstract or full text of the paper as an alternative "
                            "to uploading a file…"
                        ),
                    )

                # ── Config panel ───────────────────────────────────────────
                with gr.Column(scale=1, min_width=260):
                    gr.Markdown("### Target File")
                    exp_target_dropdown = gr.Dropdown(
                        choices=_EXPANDER_CHOICES,
                        value=_EXPANDER_CHOICES[0] if _EXPANDER_CHOICES else None,
                        label="Append to .metta file",
                        info="New entries will be appended to this file.",
                    )
                    exp_new_filename = gr.Textbox(
                        label="New filename (without .metta extension)",
                        placeholder="e.g. rapamycin_study",
                        visible=False,
                    )

                    gr.Markdown("### LLM Settings")
                    exp_model_dropdown = gr.Dropdown(
                        choices=AVAILABLE_MODELS,
                        value=DEFAULT_MODEL,
                        label="Model",
                    )
                    exp_temperature_slider = gr.Slider(
                        minimum=0.0, maximum=1.0, step=0.05,
                        value=0.1,
                        label="Temperature",
                        info="Lower = more consistent MeTTa syntax.",
                    )

            # Show/hide the "new filename" box based on dropdown selection
            def _toggle_new_filename(choice: str):
                return gr.update(visible=(choice == "(create new file…)"))

            exp_target_dropdown.change(
                fn=_toggle_new_filename,
                inputs=exp_target_dropdown,
                outputs=exp_new_filename,
            )

            # ── Action buttons ─────────────────────────────────────────────
            with gr.Row():
                exp_extract_btn = gr.Button("Extract from Paper", variant="primary")
                exp_apply_btn   = gr.Button("Apply to Ontology",  variant="secondary",
                                            interactive=False)
                exp_clear_btn   = gr.Button("Clear", variant="stop")

            exp_status = gr.Markdown(
                "_Upload a paper (or paste text) and click **Extract from Paper** to begin._"
            )

            # ── Preview panels ─────────────────────────────────────────────
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### Proposed New Entries")
                    exp_new_preview = gr.Textbox(
                        label="Generated MeTTa (review before applying)",
                        lines=20,
                        interactive=False,
                    )
                with gr.Column():
                    gr.Markdown("### Skipped — Already in Ontology")
                    exp_dup_preview = gr.Textbox(
                        label="Duplicate entries (not written)",
                        lines=20,
                        interactive=False,
                    )

            # Holds serialisable result between Extract and Apply steps
            exp_state = gr.State(value={})

            # ── Expander event wiring ──────────────────────────────────────
            _exp_extract_inputs = [
                paper_upload, paper_text_input,
                exp_target_dropdown, exp_new_filename,
                exp_model_dropdown, exp_temperature_slider,
            ]
            _exp_extract_outputs = [exp_status, exp_new_preview, exp_dup_preview, exp_state]

            def _on_extract(*args):
                status, new_prev, dup_prev, state = run_extraction(*args)
                apply_interactive = bool(state.get("metta_block"))
                return (
                    status,
                    new_prev,
                    dup_prev,
                    state,
                    gr.update(interactive=apply_interactive),
                )

            exp_extract_btn.click(
                fn=_on_extract,
                inputs=_exp_extract_inputs,
                outputs=_exp_extract_outputs + [exp_apply_btn],
            )

            exp_apply_btn.click(
                fn=apply_to_ontology,
                inputs=exp_state,
                outputs=[exp_status, exp_apply_btn],
            )

            exp_clear_btn.click(
                fn=lambda: (
                    "_Upload a paper (or paste text) and click **Extract from Paper** to begin._",
                    "", "", {}, gr.update(interactive=False),
                ),
                outputs=[exp_status, exp_new_preview, exp_dup_preview, exp_state, exp_apply_btn],
            )


def create_combined_app():
    """Mount Gradio at `/` after the REST routes on the shared FastAPI app.

    Route order matters: FastAPI's `/query`, `/metta/run`, `/docs`, and other
    concrete routes are registered before Gradio's catch-all root mount.
    Consequently one ngrok origin serves both interfaces without changing the
    existing REST paths.

    The request log withholds the UI's patient data (api._loggable_ui_body): the My
    Patient text and the session's patient, and the chat's earlier replies, which
    are about that patient whenever the session has one. The chat's question is
    logged. Registered after mounting, so every event the mounted UI has is known.
    """
    from api import app as api_app, register_ui_log_redaction

    combined = gr.mount_gradio_app(api_app, demo, path="/")
    register_ui_log_redaction(demo, patient=(patient_state, *patient_text_inputs), replies=(chatbot,))
    return combined


if __name__ == "__main__":
    import uvicorn

    from config import PLN_SERVER_HOST, PLN_SERVER_PORT, uvicorn_proxy_kwargs

    uvicorn.run(
        create_combined_app(),
        host=PLN_SERVER_HOST,
        port=PLN_SERVER_PORT,
        **uvicorn_proxy_kwargs(),     # X-Forwarded-For is ignored unless PLN_FORWARDED_ALLOW_IPS is set
    )
