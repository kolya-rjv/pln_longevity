"""GrimAge exposure decomposition and cessation applicability in PeTTa."""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path
from typing import Iterator

import pytest

REPO = Path(__file__).resolve().parent.parent
PLN_CHAT = REPO / "pln_chat"
if str(PLN_CHAT) not in sys.path:
    sys.path.insert(0, str(PLN_CHAT))

LIFESTYLE = REPO / "lifestyle_evidence.metta"
PROFILE = REPO / "patient_profile.metta"

# Dependency-ordered load, matching the header in each .metta file. The lifestyle
# layer loads last, on top of the whole patient + counterfactual + risk stack.
BASE_FILES = [
    "system_types.metta",
    "logical_predicates.metta",
    "epistemic_calibration.metta",
    "grim_age_core.metta",
    "grim_age_lu2019_evidence.metta",
    "evidence_calibration.metta",
    "hallmarks_core.metta",
    "hallmarks_lopezotin2023_intervention_evidence.metta",
    "mechanistic_bridges.metta",
    "pln_deduction.metta",
    "pln_intervention_ranking.metta",
    "pln_abductive_diagnosis.metta",
    "patient_profile.metta",
    "pln_counterfactual.metta",
    "pln_risk_prediction.metta",
    "supplement_evidence.metta",
    "pln_supplement_recommendation.metta",
]

_NUM = r"([-\d.eE]+)"
_CF_RE = re.compile(
    r"\(Counterfactual\s+(\S+)\s+(\S+)\s+"
    r"\(expected-delta\s+" + _NUM + r"\)\s+"
    r"\(signed\s+(Pos|Neg)\s+\(stv\s+" + _NUM + r"\s+" + _NUM + r"\)\)\s+"
    r"\(Via\s+\(([^)]*)\)\)"
)
# ── the file's own contract, checkable without an engine ─────────────────────

def _body(path: Path) -> str:
    """The file with its `;;` commentary removed — only the atoms."""
    return "\n".join(line.split(";;")[0] for line in path.read_text(encoding="utf-8").splitlines())


def _facts(path: Path, head: str) -> list[list[str]]:
    from ontology.inventory import iter_top_level, split_args

    out = []
    for expr in iter_top_level(path.read_text(encoding="utf-8")):
        if not (expr.startswith("(") and expr.endswith(")")):
            continue
        parts = split_args(expr[1:-1].strip())
        if parts and parts[0] == head:
            out.append(parts[1:])
    return out


def test_no_confidence_in_this_layer_is_a_bare_number():
    """Confidence is an (evidence-confidence <Tier>) lookup, never a literal."""
    for args in _facts(LIFESTYLE, "Effect"):
        stv = args[-1]
        assert "(evidence-confidence " in stv, stv
        # ...and the strength beside it IS a literal, because a curated prior is
        # exactly that. This asserts the pairing, not just the presence.
        assert re.match(r"^\(stv\s+[\d.]+\s+\(evidence-confidence\s+\w+\)\)$", stv), stv


def test_the_tiers_used_exist_in_the_single_calibration_authority():
    declared = {
        args[0] for args in _facts(REPO / "epistemic_calibration.metta", ":")
        if len(args) >= 2 and args[1] == "EvidenceCategory"
    }
    used = set(re.findall(r"\(evidence-confidence\s+(\w+)\)", _body(LIFESTYLE)))
    assert used == {"Epidemiological"}, (
        "an observational study must not be tiered onto a trials rung; if a "
        "MetaAnalysis_Human tier is added, give it a value first"
    )
    assert used <= declared


def test_only_the_observed_exposure_has_an_edge_to_the_clock():
    edges = {(a[0], a[1], a[2]) for a in _facts(LIFESTYLE, "Effect")}
    assert edges == {
        ("SmokingPackYears", "DNAmPACKYRS", "Pos"),
    }
    # The shortcut this layer refuses: no direct edge into an outcome.
    assert "CoronaryHeartDisease" not in _body(LIFESTYLE)


def test_every_pmid_cited_is_attached_to_a_full_publication_record():
    pmids = {args[1].strip('"') for args in _facts(LIFESTYLE, "PubMedID")}
    assert pmids == {"27651444", "31429895"}          # Joehanes 2016, Duncan 2019
    subjects = {args[0] for args in _facts(LIFESTYLE, "PubMedID")}
    assert subjects == {args[0] for args in _facts(LIFESTYLE, "PublicationTitle")}
    assert subjects == {args[0] for args in _facts(LIFESTYLE, "DOI")}


def test_the_cessation_caveat_is_a_fact_not_only_a_comment():
    limits = {args[0]: args[1] for args in _facts(LIFESTYLE, "Limitation")}
    note = limits["SmokingCessation"]
    assert "GrimAge" in note
    assert _facts(LIFESTYLE, "CessationCohortFinding") == [
        ["DuncanEtAl2019_CessationCVD", "IncidentCardiovascularDisease", "HeavyEverSmokers",
         "QuitWithinFiveYears", "ContinuedSmoking", "(HazardRatio 0.61)"]
    ]


def test_patient002_was_not_edited_to_make_this_demo_work():
    """His numbers are quoted in the evaluation and pinned by another test."""
    profile = _body(PROFILE)
    assert "DNAmPACKYRS" not in profile
    assert "Patient003" not in profile          # the new patient lives elsewhere


# ── both API stacks load it ──────────────────────────────────────────────────

def _stack_literal(module_path: Path) -> list[str]:
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id == "_INFERENCE_STACK":
                return ast.literal_eval(node.value)
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "_INFERENCE_STACK":
                    return ast.literal_eval(node.value)
    raise AssertionError(f"no _INFERENCE_STACK in {module_path}")


def test_both_inference_stacks_load_the_layer_and_still_agree():
    api_stack = _stack_literal(PLN_CHAT / "api.py")
    app_stack = _stack_literal(PLN_CHAT / "app.py")
    assert "lifestyle_evidence.metta" in api_stack
    assert api_stack == app_stack


# ── and the engine agrees (real MeTTa) ───────────────────────────────────────

from runtime_harness import Kb, new_kb, require_runtime  # noqa: E402

require_runtime()


def _space(files: list[str]) -> Kb:
    return new_kb(files)


@pytest.fixture(scope="module")
def before() -> Iterator[Kb]:
    """The stack WITHOUT the new layer — the regression baseline."""
    with _space(BASE_FILES) as m:
        yield m


@pytest.fixture(scope="module")
def kb() -> Iterator[Kb]:
    """The stack WITH lifestyle_evidence.metta."""
    with _space(BASE_FILES + ["lifestyle_evidence.metta"]) as m:
        yield m


def _run(m: Kb, query: str) -> list[str]:
    return sorted(str(atom) for result in m.run(query) for atom in result)


def _one(m: Kb, query: str) -> str:
    out = _run(m, query)
    assert len(out) == 1, f"{query} -> {out}"
    return out[0]


@pytest.mark.parametrize(("status", "reason"), [
    ("CurrentSmoker", "ApplicableEffectUnquantified"),
    ("FormerSmoker", "(Inapplicable FormerSmoker)"),
    ("NeverSmoker", "(Inapplicable NeverSmoker)"),
    (None, "SmokingStatusNeeded"),
    ("Unknown", "SmokingStatusNeeded"),
])
def test_status_controls_cessation_and_projection_but_preserves_the_marker(status, reason):
    facts = "(MeasuredZ Example DNAmPACKYRS 2.1)\n(MeasuredZ Example AgeAccelGrim 1.6)"
    if status:
        facts += f"\n(PatientSmoking Example {status})"
    with new_kb(BASE_FILES + ["lifestyle_evidence.metta"], extra_text=facts) as kb:
        assert _one(kb, "!(counterfactual-patient &self Example SmokingCessation)") == (
            f"(CounterfactualStatus SmokingCessation AgeAccelGrim {reason})")
        assert _one(kb, "!(project-risk-patient &self Example SmokingCessation)") == (
            f"(ProjectedRiskStatus SmokingCessation CoronaryHeartDisease {reason})")
        assert "(contribution 0.2625)" in _one(kb, "!(decompose-grimage &self Example)")


@pytest.mark.slow
def test_the_decomposition_credits_the_component_and_names_no_hallmark(kb):
    """`component-cause` searches hallmarks; smoking is an EXPOSURE, not one.

    An empty (DrivenBy ()) is the honest answer. Inventing a hallmark to fill it
    is exactly the failure this KB exists to avoid.
    """
    out = _one(kb, "!(decompose-grimage &self Patient003)")
    assert "(Component DNAmPACKYRS (z 2.1) (weight 0.125) (contribution 0.2625) (DrivenBy ()))" in out
    assert "(attributed 0.2625)" in out
    # He presents nothing else elevated, so the rest of the clock is residual.
    assert out.count("(Component ") == 1


@pytest.mark.slow
def test_the_smoking_patient_is_not_a_senescence_or_metabolic_patient(kb):
    """The contrast that makes the profile legible: the other levers reach nothing."""
    for lever in ("CellularSenescence", "ChronicInflammation", "InsulinResistance"):
        m = _CF_RE.search(_one(kb, f"!(counterfactual-patient &self Patient003 {lever})"))
        assert float(m.group(3)) == 0.0, lever
        assert m.group(7).strip() == "", lever
    assert _one(kb, "!(patient-observations &self Patient003)") == \
        "(AgeAccelGrim DNAmPACKYRS)"


@pytest.mark.slow
def test_the_smoking_axis_still_does_not_reach_chd_through_infer(kb):
    """No curated DNAmPACKYRS -> CHD record exists, so no chain is manufactured."""
    assert _run(kb, "!(infer &self SmokingCessation CoronaryHeartDisease)") == []
    assert _run(kb, "!(infer &self SmokingCessation DNAmPACKYRS)") == []


@pytest.mark.slow
@pytest.mark.parametrize("patient", ["Patient001", "Patient002"])
@pytest.mark.parametrize("query", [
    "(decompose-grimage &self {p})",
    "(predict-risk-patient &self {p})",
    "(risk-decomposition-patient &self {p})",
    "(counterfactual-scenarios &self {p})",
    "(risk-scenarios &self {p})",
    "(patient-observations &self {p})",
    "(diagnose-patient &self {p} (CellularSenescence MitochondrialDysfunction ChronicInflammation))",
    "(rank-interventions-for-patient &self {p} "
    "(DasatinibPlusQuercetin Fisetin Spermidine Elamipretide Metformin Berberine) "
    "CoronaryHeartDisease)",
    "(recommend-supplements-patient &self {p})",
])
def test_the_existing_patients_answers_are_byte_identical(before, kb, patient, query):
    """The regression that matters: a new Effect edge must not move old answers.

    It cannot, and here is why: the only new incoming edge lands on DNAmPACKYRS,
    which neither curated patient measures, so `patient-elevated-z` yields
    nothing for it and the component drops out of every fold.
    """
    q = "!" + query.format(p=patient)
    assert _run(before, q) == _run(kb, q)
