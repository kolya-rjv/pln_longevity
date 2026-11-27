"""Patient inference against the complete application KB."""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
PLN_CHAT = REPO / "pln_chat"
if str(PLN_CHAT) not in sys.path:
    sys.path.insert(0, str(PLN_CHAT))

from runtime_harness import require_runtime
from runtime_compare import (  # noqa: E402
    assert_same_answers, contains, on_petta, petta_only, startswith,
)

CALLER = ("(InstanceOf Caller_Me PatientProfile)\n(PatientAge Caller_Me 58)\n(PatientSex Caller_Me Male)\n"
          "(PatientSmoking Caller_Me CurrentSmoker)\n(MeasuredZ Caller_Me AgeAccelGrim 0.9375)\n"
          "(MeasuredZ Caller_Me CRP {z})\n(MeasuredZ Caller_Me HbA1c {z})")
DIAGNOSE = "!(diagnose-patient &self {P} (CellularSenescence ChronicInflammation InsulinResistance))"
SUPPLEMENTS = "!(recommend-supplements-patient &self {P})"
RANK = "!(rank-interventions-for-patient &self {P} (Metformin Berberine CaloricRestriction DasatinibPlusQuercetin) CoronaryHeartDisease)"
RISK = "!(predict-risk-patient &self {P})"


def _run(query: str, extra: str = "") -> dict:
    """Run one query in a fresh process; {'rc', 'status', 'atoms'}."""
    require_runtime()
    probe = "\n".join([
        "import sys, json",
        f"sys.path.insert(0, {str(PLN_CHAT)!r})",
        "from core.pln_runner import run_query",
        "r = run_query(sys.argv[1], extra_atoms=sys.argv[2] or None)",
        "from core.metta_runtime import get_runtime",
        "queries_s = getattr(get_runtime(), 'last_run', {}).get('queries_s')       # PeTTa only; hyperon has none",
        "print('RESULT ' + json.dumps({'status': r.status, 'atoms': [x.atom for x in r.results], 'queries_s': queries_s}))",
    ])
    started = time.monotonic()
    done = subprocess.run([sys.executable, "-c", probe, query, extra],
                          capture_output=True, text=True, timeout=600, cwd=str(REPO))
    line = [ln for ln in done.stdout.splitlines() if ln.startswith("RESULT ")]
    out = json.loads(line[0][7:]) if line else {"status": "abort", "atoms": []}
    out["rc"] = done.returncode
    out["secs"] = time.monotonic() - started      # wall clock of the whole process
    return out


# ═══════════════════════════ it changes no answer ═════════════════════════════

@pytest.mark.slow
@pytest.mark.parametrize("patient, form", [
    ("Patient001", DIAGNOSE), ("Patient001", RISK), ("Patient002", DIAGNOSE),
    ("Patient002", RISK), ("Patient003", RANK), ("Patient003", SUPPLEMENTS),
    ("Patient001", "!(counterfactual-patient &self {P} CellularSenescence)"),
    ("Patient001", "!(decompose-grimage &self {P})"),
])
def test_patient_programs_answer_on_the_full_kb(patient, form):
    out = _run(form.format(P=patient))
    assert out["rc"] == 0 and out["status"] == "ok", out


@pytest.mark.slow
def test_patient001s_captured_outputs_are_what_a_patient_now_sees():
    """tests/test_hallmark_targeting.py captured these three outputs on an earlier
    commit and asserts them in the FULL stack, where the ranking now aborts the
    process. Routed as production routes them, they are reproduced to the digit."""
    risk = _run(RISK.format(P="Patient001"))["atoms"][0]
    assert "(point 0.12605177716424967)" in risk
    dx = _run("!(diagnose-patient &self Patient001 "
                         "(CellularSenescence MitochondrialDysfunction ChronicInflammation))")["atoms"][0]
    assert re.findall(r"\(Hypothesis (\w+)", dx) == ["CellularSenescence", "ChronicInflammation",
                                                     "MitochondrialDysfunction"]
    rank = _run("!(rank-interventions-for-patient &self Patient001 (DasatinibPlusQuercetin "
                           "Fisetin Spermidine Elamipretide) CoronaryHeartDisease)")["atoms"][0]
    scored = re.findall(r"\(scored (\w+) ([-\d.eE]+)", rank)
    assert [n for n, _ in scored] == ["DasatinibPlusQuercetin", "Fisetin", "Spermidine"]
    assert float(scored[0][1]) == pytest.approx(0.2306046747621094, abs=1e-12)


@pytest.mark.slow
@pytest.mark.parametrize("z", ["1.2", "2.0", "0.31"])
@pytest.mark.parametrize("form", [DIAGNOSE, SUPPLEMENTS, RANK])
def test_a_caller_patient_is_answered_whatever_its_values(z, form):
    out = _run(form.format(P="Caller_Me"), CALLER.format(z=z))
    assert out["rc"] == 0 and out["status"] == "ok"


LISTING = "!(match &self (MeasuredZ $p CRP $z) ($p $z))"


@petta_only
@pytest.mark.slow
def test_patient_listing_includes_the_request_patient():
    result = _run(LISTING, CALLER.format(z="1.2"))
    assert result["rc"] == 0 and result["status"] == "ok", result
    assert any("Caller_Me" in atom for atom in result["atoms"])


# ═══════════════════════════ the marker set: one dedupe, no latency wall ══════
#
# patient_profile.metta's `patient-markers` runs once per candidate in the ranking and
# supplement forms. Its dedupe used to be the interpreted, quadratic `unique-tuple`:
# a supplement plan cost 1.4 s with no extra lab, 13 s with 8 and 50 s with 16 (104 s on
# the cloud box, past the 60 s query timeout). The grounded `unique-atom` costs 5 s at
# 16 — if it is let-forced (the bare call dedupes the unevaluated expression and every
# observation silently disappears). docs/kb_quick_wins/REPORT.md S2.

GOLDEN = json.loads(
    (REPO / "tests" / "fixtures" / "patient_stack_builtin_golden.json").read_text(encoding="utf-8"))["cases"]

TAB_SMOKER = ("(InstanceOf Caller_Me PatientProfile)\n(PatientAge Caller_Me 58)\n(PatientSex Caller_Me Male)\n"
              "(PatientSmoking Caller_Me CurrentSmoker)\n(MeasuredZ Caller_Me CRP 0.438255)\n"
              "(MeasuredZ Caller_Me FastingGlucose 1.41667)\n(MeasuredZ Caller_Me HbA1c 1.8)")
#: labs no curated edge reaches, under names no future bridge can claim
INERT_LABS = "\n".join(f"(MeasuredZ Caller_Me InertLab{i:02d} 0.3)" for i in range(1, 17))


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(GOLDEN))
def test_a_built_in_patient_is_answered_to_the_digit_as_it_was_recorded(name):
    """Patient001-003 through diagnosis, observations, marker set, ranking, supplements and
    risk, against outputs recorded before the dedupe changed (and to be moved only with an
    intended change to a built-in patient or to what a form says)."""
    case = GOLDEN[name]
    out = _run(case["query"])
    assert out["rc"] == 0 and out["status"] == ("ok" if case["atoms"] else "empty")     # empty: nothing relevant
    assert_same_answers(out["atoms"], case["atoms"], what=name)         # == on hyperon (tests/runtime_compare.py)


@petta_only
@pytest.mark.slow
@pytest.mark.parametrize("patient, form, golden", [
    ("Patient001", RANK, "Patient001_rank"), ("Patient001", SUPPLEMENTS, "Patient001_supp"),
    ("Patient002", SUPPLEMENTS, "Patient002_supp"),
])
def test_builtin_patient_forms_keep_their_recorded_answers(patient, form, golden):
    result = _run(form.format(P=patient))
    assert result["rc"] == 0 and result["status"] == "ok", result
    assert_same_answers(result["atoms"], GOLDEN[golden]["atoms"], what=golden)


@pytest.mark.slow
def test_a_marker_recorded_twice_is_one_marker_and_its_observations_survive():
    """A MeasuredZ and a MeasuredRaw for one marker are ONE marker (counting it twice
    would double its weight in diagnose and in patient-relevance), the explicit z wins,
    and the observations are the elevated ones — an un-forced unique-atom returns ()."""
    atoms = ("(InstanceOf Caller_X PatientProfile)\n(PatientAge Caller_X 58)\n(PatientSex Caller_X Male)\n"
             "(MeasuredZ Caller_X HbA1c 1.0)\n(MeasuredZ Caller_X CRP 0.5)\n(MeasuredRaw Caller_X HbA1c 6.0)\n"
             "(MeasuredZ Caller_X FastingGlucose 1.5)\n(MeasuredRaw Caller_X CRP 3.0)")
    markers = _run("!(patient-markers &self Caller_X)", atoms)
    assert markers["rc"] == 0 and sorted(re.findall(r"\w+", markers["atoms"][0])) == [
        "CRP", "FastingGlucose", "HbA1c"]
    obs = _run("!(patient-observations &self Caller_X)", atoms)
    assert obs["atoms"] == ["(FastingGlucose)"]


@pytest.mark.slow
def test_sixteen_more_markers_make_the_supplement_plan_neither_slow_nor_different():
    base = _run(SUPPLEMENTS.format(P="Caller_Me"), TAB_SMOKER)
    wide = _run(SUPPLEMENTS.format(P="Caller_Me"), TAB_SMOKER + "\n" + INERT_LABS)
    assert base["status"] == wide["status"] == "ok"
    assert wide["atoms"] == base["atoms"], "labs no edge reaches must not change the plan"
    # before the fix: 50 s here, 104 s on the cloud box, 35x the no-extra-lab run
    assert wide["secs"] < 30, f"{wide['secs']:.1f} s for 16 extra markers (limit 30; the query timeout is 60)"
    assert wide["secs"] < 15 * base["secs"], (
        f"16 extra markers cost {wide['secs'] / base['secs']:.0f}x the plan without them")


# ═══════════════════════════ "what drives my abnormal labs?": the default causes ══
#
# The 3-argument diagnose-patient needs a typed list of candidate causes. The tab's own
# question names none, and a translator that copies the only example it has seen hands in
# three hallmarks that do not reach HbA1c or glucose — () for the patient whose witnesses
# those are. The 2-argument form carries the knowledge base's default list.

DEFAULT_CAUSES = ("(CellularSenescence ChronicInflammation MitochondrialDysfunction "
                  "InsulinResistance DeregulatedNutrientSensing SmokingPackYears)")
THREE_HALLMARKS = "(CellularSenescence MitochondrialDysfunction ChronicInflammation)"
HEALTHY_WOMAN = ("(InstanceOf Caller_Me PatientProfile)\n(PatientAge Caller_Me 45)\n(PatientSex Caller_Me Female)\n"
                 "(PatientSmoking Caller_Me NeverSmoker)\n(MeasuredZ Caller_Me CRP -1.20397)\n"
                 "(MeasuredZ Caller_Me FastingGlucose -0.583333)\n(MeasuredZ Caller_Me HbA1c -0.6)")


@pytest.mark.slow
def test_diagnosing_with_no_cause_list_searches_the_default_causes_and_finds_the_metabolic_one():
    two = _run("!(diagnose-patient &self Caller_Me)", TAB_SMOKER)
    assert two["rc"] == 0 and two["status"] == "ok"
    assert two["atoms"] == _run(f"!(diagnose-patient &self Caller_Me {DEFAULT_CAUSES})",
                                TAB_SMOKER)["atoms"]
    assert re.findall(r"\(Hypothesis (\w+) ", two["atoms"][0])[0] == "InsulinResistance"
    assert contains(two["atoms"][0], "(Hypothesis InsulinResistance (stv 0.8 0.8775) 2.0 ")
    assert contains(two["atoms"][0], "(SupportedBy (HbA1c FastingGlucose))")
    # the control: the list the translator used to copy does not reach these two labs
    assert _run(f"!(diagnose-patient &self Caller_Me {THREE_HALLMARKS})",
                TAB_SMOKER)["atoms"] == ["()"]


@pytest.mark.slow
@pytest.mark.parametrize("patient, first", [("Patient001", "CellularSenescence"),
                                            ("Patient002", "InsulinResistance"),
                                            ("Patient003", "SmokingPackYears")])
def test_the_default_causes_answer_each_built_in_patient_and_leave_the_three_argument_form_alone(patient, first):
    two = _run(f"!(diagnose-patient &self {patient})")
    assert re.findall(r"\(Hypothesis (\w+) ", two["atoms"][0])[0] == first
    assert two["atoms"] == _run(f"!(diagnose-patient &self {patient} {DEFAULT_CAUSES})")["atoms"]
    three = GOLDEN[f"{patient}_dx"]
    assert_same_answers(_run(three["query"])["atoms"], three["atoms"], what=f"{patient}_dx")


@pytest.mark.slow
def test_a_patient_with_nothing_elevated_gets_an_honest_empty_not_a_cause():
    out = _run("!(diagnose-patient &self Caller_Me)", HEALTHY_WOMAN)
    assert out["rc"] == 0 and out["atoms"] == ["()"]


# ═══════════════ what the builder says about "nothing to work from" is what the engine does ═

from core.patient_builder import kb_effect_markers  # noqa: E402

NOTHING_ELEVATED_WITH_AN_EDGE = (
    "(InstanceOf Caller_Me PatientProfile)\n(PatientAge Caller_Me 58)\n(PatientSex Caller_Me Male)\n"
    "(MeasuredZ Caller_Me AgeAccelGrim 2.0)\n(MeasuredZ Caller_Me DNAmADM 1.5)\n"
    "(MeasuredZ Caller_Me CRP 0.2)\n(MeasuredZ Caller_Me HbA1c -2.0)")
POOL = "(Metformin Berberine CaloricRestriction DasatinibPlusQuercetin)"


@pytest.mark.slow
def test_a_patient_with_nothing_the_kb_can_use_gets_exactly_what_the_builder_says():
    """No elevated marker with an edge: the diagnosis is (), every supplement tier is empty,
    the single-supplement form returns nothing and the ranking IS the population ranking
    (core.patient_builder.no_witness_note, core.patient_context.patient_form_warnings)."""
    atoms = NOTHING_ELEVATED_WITH_AN_EDGE
    assert _run("!(diagnose-patient &self Caller_Me)", atoms)["atoms"] == ["()"]
    plan = _run(SUPPLEMENTS.format(P="Caller_Me"), atoms)["atoms"]
    assert plan == ["(SupplementRecommendation Caller_Me (Tier1HighConfidence ()) (Tier2Promising ()) "
                    "(NotRecommended ()) (Interactions ()))"]
    one = _run("!(supplement-for-patient &self Caller_Me Berberine)", atoms)
    assert one["status"] == "empty" and one["atoms"] == []
    ranked = _run(f"!(rank-interventions-for-patient &self Caller_Me {POOL} CoronaryHeartDisease)", atoms)
    population = _run(f"!(rank-interventions &self {POOL} CoronaryHeartDisease)")
    assert ranked["atoms"] == population["atoms"] and ranked["atoms"]


@pytest.mark.slow
@pytest.mark.parametrize("marker", sorted(kb_effect_markers()))
def test_the_default_causes_reach_every_marker_the_kb_has_an_edge_into(marker):
    """The drift guard of #1 and #4: a marker counts as a witness only if it has an edge
    into it, and the default cause list must then be able to explain it. A new bridge that
    lands on a cause outside the list fails here."""
    atoms = ("(InstanceOf Caller_Me PatientProfile)\n(PatientAge Caller_Me 58)\n"
             f"(PatientSex Caller_Me Male)\n(MeasuredZ Caller_Me {marker} 2.0)")
    out = _run("!(diagnose-patient &self Caller_Me)", atoms)
    assert out["rc"] == 0 and out["atoms"] != ["()"], f"the default causes do not reach {marker}"


@pytest.mark.slow
def test_an_elevated_rdw_and_a_low_albumin_are_witnesses_for_chronic_inflammation():
    """#7: two readouts of one cause are coverage 2, and the supplement plan reads them like a raised CRP. Nothing
    else is elevated here, so everything below comes from these two."""
    atoms = ("(InstanceOf Caller_Me PatientProfile)\n(PatientAge Caller_Me 58)\n(PatientSex Caller_Me Male)\n"
             "(MeasuredZ Caller_Me RDW 2.7)\n(MeasuredZ Caller_Me LowSerumAlbumin 1.7)")
    diag = _run("!(diagnose-patient &self Caller_Me)", atoms)
    assert diag["rc"] == 0 and diag["atoms"][0].startswith("((Hypothesis ChronicInflammation (stv 0.5")
    first = diag["atoms"][0].split("(Hypothesis CellularSenescence")[0]
    assert contains(first, " 2.0 ")                                  # coverage 2
    assert set(re.search(r"\(SupportedBy \(([^)]*)\)\)", first).group(1).split()) == {"RDW", "LowSerumAlbumin"}
    plan = _run(SUPPLEMENTS.format(P="Caller_Me"), atoms)["atoms"][0]
    assert "(SuppRec Omega3" in plan
    low = _run("!(diagnose-patient &self Caller_Me)", atoms.replace("RDW 2.7", "RDW 0.9").replace("LowSerumAlbumin 1.7", "LowSerumAlbumin 0.9"))
    assert low["atoms"] == ["()"]                                   # not above the threshold: nothing to explain


@pytest.mark.slow
def test_the_heart_risk_model_has_no_input_without_a_grimage_value():
    """What the no-GrimAge note claims: predict-risk-patient returns nothing for the tab's
    default patient, and answers the moment a GrimAge acceleration is added (z 1.07143 =
    4.5 years / 4.2)."""
    without = _run(RISK.format(P="Caller_Me"), TAB_SMOKER)
    assert without["rc"] == 0 and without["status"] == "empty" and without["atoms"] == []
    clock = _run(RISK.format(P="Caller_Me"), TAB_SMOKER + "\n(MeasuredZ Caller_Me AgeAccelGrim 1.07143)")
    assert clock["status"] == "ok"
    assert re.match(r"\(RiskPrediction Caller_Me CoronaryHeartDisease \(point 0\.108", clock["atoms"][0])


# ═══════════════ a current medication reaches the supplement forms and nothing else ══

MED_LINE = "\n(CurrentMedication Caller_Me Metformin)"
FLAG = '(InteractionFlag Berberine Metformin "Shared AMPK activation — additive glucose lowering; monitor and consult MD")'


@pytest.mark.slow
def test_metformin_makes_the_supplement_plan_and_the_single_supplement_answer_flag_berberine():
    plan = _run(SUPPLEMENTS.format(P="Caller_Me"), TAB_SMOKER + MED_LINE)["atoms"][0]
    assert f"(Interactions ({FLAG}))" in plan
    plain = _run(SUPPLEMENTS.format(P="Caller_Me"), TAB_SMOKER)["atoms"][0]
    assert plain.endswith("(Interactions ()))")
    assert plan.replace(f"(Interactions ({FLAG}))", "(Interactions ())") == plain      # nothing else moved
    one = _run("!(supplement-for-patient &self Caller_Me Berberine)", TAB_SMOKER + MED_LINE)["atoms"]
    bare = _run("!(supplement-for-patient &self Caller_Me Berberine)", TAB_SMOKER)["atoms"]
    assert len(bare) == 1 and one == bare + [FLAG]             # the record is unchanged, the flag comes beside it
    for supp in ("Omega3", "Resveratrol"):                     # irrelevant to this patient: still omitted
        assert _run(f"!(supplement-for-patient &self Caller_Me {supp})", TAB_SMOKER + MED_LINE)["atoms"] == []


@pytest.mark.slow
def test_a_medication_changes_no_ranking_and_a_drug_with_no_interaction_is_inert():
    rank = f"!(rank-interventions-for-patient &self Caller_Me {POOL} CoronaryHeartDisease)"
    assert _run(rank, TAB_SMOKER + MED_LINE)["atoms"] == _run(rank, TAB_SMOKER)["atoms"]
    inert = _run(SUPPLEMENTS.format(P="Caller_Me"), TAB_SMOKER + "\n(CurrentMedication Caller_Me Lisinopril)")["atoms"]
    assert inert == _run(SUPPLEMENTS.format(P="Caller_Me"), TAB_SMOKER)["atoms"]


@pytest.mark.slow
def test_the_built_in_patient_with_a_medication_now_carries_the_flag_in_the_single_supplement_form():
    one = _run("!(supplement-for-patient &self Patient002 Berberine)")["atoms"]
    assert len(one) == 2 and one[0].startswith("(SuppRec Berberine") and one[1] == FLAG
    assert len(_run("!(supplement-for-patient &self Patient001 Resveratrol)")["atoms"]) == 1


@pytest.mark.slow
def test_a_flag_needs_a_recommended_supplement_and_a_relevant_supplement_needs_no_flag():
    """The guard of the single supplement-for-patient equation: the flag is looked up for the record only."""
    met = "\n(CurrentMedication Caller_Me Metformin)"
    # Patient001-like: only CRP elevated. Berberine is irrelevant -> nothing, and so no flag
    crp_only = ("(InstanceOf Caller_Me PatientProfile)\n(PatientAge Caller_Me 58)\n(PatientSex Caller_Me Male)\n"
                "(MeasuredZ Caller_Me CRP 2.0)")
    assert _run("!(supplement-for-patient &self Caller_Me Berberine)", crp_only + met)["atoms"] == []
    # Omega3 is relevant and has no interaction with metformin: exactly the record, as without the drug
    with_drug = _run("!(supplement-for-patient &self Caller_Me Omega3)", crp_only + met)["atoms"]
    assert len(with_drug) == 1 and with_drug[0].startswith("(SuppRec Omega3")
    assert with_drug == _run("!(supplement-for-patient &self Caller_Me Omega3)", crp_only)["atoms"]


@pytest.mark.slow
def test_the_single_supplement_form_costs_one_evaluation_not_two():
    """A second equation re-ran supplement-rec for every call: double the latency for every patient, with or
    without a medication. One let-forced equation costs a fraction of the five-supplement plan.

    What is measured is the evaluation, as a ratio to the five-supplement plan. On hyperon the evaluation is
    seconds (5.1 s for the plan, 2.1 s for one supplement, 4.1 s with the old second equation: ratios 0.42
    and 0.81) and dominates the process, so the wall clock of the whole process is the measure, unchanged.
    On PeTTa the evaluation is a few milliseconds beside 0.4 s of process start and KB load, so the
    wall clock cannot show it (0.8 s against 0.8 s); the child's own evaluation time (`queries_s`, the
    adapter's `last_run`) is used instead, with enough inert labs for it to be measurable (3000: 32 ms
    for the plan, 11 ms for one supplement, 22 ms with the old second equation: ratios 0.36 and 0.68).
    Hence a 0.55 threshold there, and the best of four interleaved runs of each form."""
    if on_petta():
        atoms = TAB_SMOKER + "\n" + "\n".join(f"(MeasuredZ Caller_Me InertLab{i:04d} 0.3)" for i in range(1, 3001))
        plan_runs, one_runs = [], []
        for _ in range(4):                  # interleaved, so a busy machine slows both forms alike
            plan_runs.append(_run(SUPPLEMENTS.format(P="Caller_Me"), atoms))
            one_runs.append(_run("!(supplement-for-patient &self Caller_Me Berberine)", atoms))
        for r in plan_runs + one_runs:
            assert r["status"] == "ok" and r["queries_s"] is not None, r
        assert all(len(r["atoms"]) == 1 for r in one_runs)
        plan, one = min(r["queries_s"] for r in plan_runs), min(r["queries_s"] for r in one_runs)
        assert one < 0.55 * plan, f"one supplement {one * 1000:.1f} ms vs the plan {plan * 1000:.1f} ms of evaluation"
        return
    atoms = TAB_SMOKER + "\n" + INERT_LABS
    plan = _run(SUPPLEMENTS.format(P="Caller_Me"), atoms)
    one = _run("!(supplement-for-patient &self Caller_Me Berberine)", atoms)
    assert one["status"] == "ok" and len(one["atoms"]) == 1
    assert one["secs"] < 0.7 * plan["secs"], f"one supplement {one['secs']:.1f} s vs the plan {plan['secs']:.1f} s"


@pytest.mark.slow
def test_an_elevated_fasting_triglyceride_is_explained_by_insulin_resistance():
    """#12: triglycerides hang on insulin resistance, like HbA1c, so alone they give the metabolic hypothesis."""
    atoms = ("(InstanceOf Caller_Me PatientProfile)\n(PatientAge Caller_Me 58)\n(PatientSex Caller_Me Male)\n"
             "(MeasuredZ Caller_Me Triglycerides 1.58)")
    diag = _run("!(diagnose-patient &self Caller_Me)", atoms)
    assert diag["rc"] == 0 and diag["atoms"][0].startswith("((Hypothesis InsulinResistance (stv 0.5")
    assert "(SupportedBy (Triglycerides))" in diag["atoms"][0] and "DeregulatedNutrientSensing" in diag["atoms"][0]
    plan = _run(SUPPLEMENTS.format(P="Caller_Me"), atoms)["atoms"][0]
    assert "(SuppRec Berberine" in plan or "(SuppRec Metformin" in plan


# ═══════════ a reported CHD is an observation for the diagnosis ONLY (#11, the narrow form) ═══════════

CHD_LINE = "\n(PatientCondition Caller_Me CoronaryHeartDisease)"


@pytest.mark.slow
def test_a_reported_chd_changes_the_diagnosis_and_nothing_else():
    """The supplement plan, the single-supplement form and the intervention ranking read `patient-observations`,
    which does not include a PatientCondition: they are byte-identical with and without it."""
    plain = _run("!(diagnose-patient &self Caller_Me)", TAB_SMOKER)
    chd = _run("!(diagnose-patient &self Caller_Me)", TAB_SMOKER + CHD_LINE)
    assert plain["rc"] == chd["rc"] == 0 and plain["atoms"] != chd["atoms"]
    assert "CoronaryHeartDisease" in chd["atoms"][0] and "CoronaryHeartDisease" not in plain["atoms"][0]
    for query in (SUPPLEMENTS.format(P="Caller_Me"), "!(supplement-for-patient &self Caller_Me Berberine)",
                  f"!(rank-interventions-for-patient &self Caller_Me {POOL} CoronaryHeartDisease)"):
        assert _run(query, TAB_SMOKER)["atoms"] == _run(query, TAB_SMOKER + CHD_LINE)["atoms"], query


@pytest.mark.slow
def test_a_reported_chd_alone_gives_the_diagnosis_something_to_explain_and_the_plan_nothing():
    """A patient whose only finding is the report: the diagnosis answers (a population-level association with
    insulin resistance and senescence); the plan stays empty, as for an unknown patient."""
    atoms = "(InstanceOf Caller_Me PatientProfile)\n(PatientAge Caller_Me 58)\n(PatientSex Caller_Me Male)"
    assert _run("!(diagnose-patient &self Caller_Me)", atoms)["atoms"] == ["()"]
    diag = _run("!(diagnose-patient &self Caller_Me)", atoms + CHD_LINE)
    assert diag["rc"] == 0 and diag["atoms"][0].startswith("((Hypothesis InsulinResistance")
    assert "(SupportedBy (CoronaryHeartDisease))" in diag["atoms"][0]
    plan = _run(SUPPLEMENTS.format(P="Caller_Me"), atoms + CHD_LINE)["atoms"]
    assert plan == ["(SupplementRecommendation Caller_Me (Tier1HighConfidence ()) (Tier2Promising ()) "
                    "(NotRecommended ()) (Interactions ()))"]


@pytest.mark.slow
def test_the_condition_is_counted_once_however_often_the_atom_is_repeated():
    once = _run("!(diagnose-patient &self Caller_Me)", TAB_SMOKER + CHD_LINE)
    twice = _run("!(diagnose-patient &self Caller_Me)", TAB_SMOKER + CHD_LINE + CHD_LINE)
    assert once["atoms"] == twice["atoms"]


@pytest.mark.slow
@pytest.mark.parametrize("cause", ["CellularSenescence", "ChronicInflammation", "MitochondrialDysfunction",
                                   "InsulinResistance", "DeregulatedNutrientSensing", "SmokingPackYears"])
def test_the_causes_that_reach_a_reported_chd_are_the_ones_the_notes_name(cause):
    from core.patient_context import CHD_REACHING_CAUSES
    atoms = ("(InstanceOf Caller_Me PatientProfile)\n(PatientAge Caller_Me 58)\n(PatientSex Caller_Me Male)" + CHD_LINE)
    out = _run(f"!(diagnose-patient &self Caller_Me ({cause}))", atoms)
    assert out["rc"] == 0
    assert (out["atoms"] != ["()"]) is (cause in CHD_REACHING_CAUSES), (cause, out["atoms"])


@pytest.mark.slow
def test_a_reported_condition_is_only_ever_one_patients():
    """patient-conditions matches the patient it is asked about: Caller_A's report never reaches Caller_B's diagnosis,
    nor a built-in patient's (the caller's atoms are injected into any program that names a patient)."""
    a = ("(InstanceOf Caller_A PatientProfile)\n(PatientAge Caller_A 58)\n(PatientSex Caller_A Male)\n"
         "(PatientCondition Caller_A CoronaryHeartDisease)\n")
    b = "(InstanceOf Caller_B PatientProfile)\n(PatientAge Caller_B 58)\n(PatientSex Caller_B Male)"
    assert _run("!(diagnose-patient &self Caller_B)", a + b)["atoms"] == ["()"]
    mine = _run("!(diagnose-patient &self Patient002)", a)
    alone = _run("!(diagnose-patient &self Patient002)")
    assert mine["atoms"] == alone["atoms"] and "CoronaryHeartDisease" not in mine["atoms"][0]


@pytest.mark.slow
def test_a_single_new_marker_gives_exactly_the_weak_prior_and_tier_of_its_edge():
    """Epidemiological tier (confidence 0.6), strength 0.5: a diagnosis from one witness alone is stv 0.5 0.6,
    mass 0.3. A stronger tier or a different strength changes these numbers."""
    base = "(InstanceOf Caller_Me PatientProfile)\n(PatientAge Caller_Me 58)\n(PatientSex Caller_Me Male)\n"
    for line, cause in (("(MeasuredZ Caller_Me Triglycerides 1.58)", "InsulinResistance"),
                        ("(MeasuredZ Caller_Me RDW 2.7)", "ChronicInflammation")):
        out = _run("!(diagnose-patient &self Caller_Me)", base + line)["atoms"][0]
        assert startswith(out, f"((Hypothesis {cause} (stv 0.5 0.6) 1.0 0.3"), (cause, out)
