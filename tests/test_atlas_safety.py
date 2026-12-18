"""The atlas ranker's patient-safety layer (core/atlas_safety.py, atlas_safety.metta, scripts/atlas/build_safety.py;
docs/atlas_pln/CONTRACT.md "Patient safety") on the fixture KB tests/fixtures/atlas/ and on the committed real data.

What is pinned:

* a request WITHOUT a patient is answered byte for byte as at 4023917, the merged branch without the layer (the recorded responses
  in tests/fixtures/atlas/no_patient_responses_4023917.json, timing aside), and loads neither safety file;
* the build rules: a label section sets the severity (contraindications > boxed warning > MED-RT only), a narrower
  descriptor the label names gets its own severity under the same relation, hypersensitivity / own-class / allergy-sentence
  / physiologic-effect relations are left out, a qualified or conditional drug contraindication is a Warning, the reverse
  direction (the patient's drug's own label), an unverified curated record is not rendered; the generated files are current;
* the patient reader: conditions by MeSH term / id / NHANES item and their ancestors, medications by ingredient / salt /
  brand / combination, labs with units and ranges, eGFR (CKD-EPI 2021) and creatinine clearance (Cockcroft-Gault) derived,
  ALT / AST only with a ULN, refusals (422) for a contradiction or a unit mistake; nothing unknown is looked up;
* the engine: a finding's truth value is the severity table's (atlas-safety-tier), it is revised into the harmful side by
  lib_pln's Truth_Revision with its own evidence unit, the read-out rule is unchanged (score = protective - harmful), a
  patient never raises a score, a Contraindicated finding moves the item to `blocked` (scored, explained), one relation
  counts once, a lab value supersedes the condition form of the same relation;
* privacy: the patient's facts are never in the loaded knowledge base text and never change kb_version; the request log
  holds a placeholder instead of the patient block, and no other route or UI event logs patient data either (a patient
  object, a patient's own words, a LinAge2 block, an earlier reply), while the rest of each body is logged;
* explanations name each finding and its source; audit verdicts mark a blocked candidate; the HTTP contract.

    pytest tests/test_atlas_safety.py -q
"""
from __future__ import annotations

import asyncio
import importlib.util
import json
import re
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

REPO = Path(__file__).resolve().parent.parent
PLN_CHAT = REPO / "pln_chat"
if str(PLN_CHAT) not in sys.path:
    sys.path.insert(0, str(PLN_CHAT))

from core import atlas_ranker as ar  # noqa: E402
from core import atlas_safety as sf  # noqa: E402
from core import pln_chainer as pc  # noqa: E402
from core import pln_runner  # noqa: E402
from core.metta_runtime import PettaRuntime  # noqa: E402

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "atlas"
ROWS = FIXTURE / "atlas_drugage_rows.metta"
LABEL = "Cardiovascular disease including congestive cardiac failure"
GOLDEN = FIXTURE / "no_patient_responses_4023917.json"
VOCAB = sf.load_vocabulary(FIXTURE / "safety_vocabulary.json")

_spec = importlib.util.spec_from_file_location("build_safety", REPO / "scripts" / "atlas" / "build_safety.py")
build_safety = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(build_safety)


def _real_petta_available() -> bool:
    try:
        return PettaRuntime().available() and PettaRuntime().run_program("", ["!(+ 1 2)"]) == [["3"]]
    except Exception:
        return False


REAL_PETTA = _real_petta_available()
requires_petta = pytest.mark.skipif(not REAL_PETTA, reason="PeTTa is not installed here (bash scripts/setup_petta.sh)")


def real_petta(fn):
    return pytest.mark.petta(requires_petta(fn))


#: a patient who triggers every kind of finding of the fixture: a condition (and its ancestors), two medications (one by
#: brand, one through a class), a lab derived from creatinine, an ALT with its ULN, the age
PATIENT = {"age": 70, "sex": "Male", "medications": ["Vfend", "Biaxin"], "conditions": ["acute liver failure", "heart failure"],
           "labs": {"creatinine": {"value": 2.0, "unit": "mg/dL"}, "alt": {"value": 150, "unit": "U/L", "uln": 40}},
           "weight_kg": 80}


def _rank(patient=None, groups=("PC1M", "PC5M"), window="early", **kwargs) -> dict:
    fetcher = kwargs.pop("fetcher", None)
    req = ar.AtlasRequest(kwargs.pop("disease", LABEL), kwargs.pop("sex", "M"), tuple(groups), window, patient=patient,
                          **kwargs)
    return ar.rank_atlas(req, data_dir=FIXTURE, drugage_source=ROWS, **({"fetcher": fetcher} if fetcher else {}))


_CACHE: dict = {}


def _with_patient() -> dict:
    if "patient" not in _CACHE:
        _CACHE["patient"] = _rank(PATIENT)
    return _CACHE["patient"]


def _without() -> dict:
    if "none" not in _CACHE:
        _CACHE["none"] = _rank()
    return _CACHE["none"]


def _library_revision(pairs: list[tuple[float, float]]) -> tuple[float, float]:
    """A left fold of lib_pln's Truth_Revision, evaluated by the library itself on PeTTa."""
    expr = f"(stv {pc.fnum(pairs[0][0])} {pc.fnum(pairs[0][1])})"
    for s, c in pairs[1:]:
        expr = f"(Truth_Revision {expr} (stv {pc.fnum(s)} {pc.fnum(c)}))"
    out = PettaRuntime().run_program(pc.library_text(), ["!" + expr])
    return pc._stv_of(out[0][0])


def _entry(result: dict, name: str) -> dict:
    return next(e for e in result["items"] + result.get("blocked", []) + result["not_scored"] if e["name"] == name)


# ══════════════════════════════ the build rules (no engine) ══════════════════════════════

def _built() -> dict:
    snap = json.loads((FIXTURE / "safety.json").read_text(encoding="utf-8"))
    labels = json.loads((FIXTURE / "safety_labels.json").read_text(encoding="utf-8"))
    pool = {m.group(1) for f in FIXTURE.glob("atlas_compounds_*.metta")
            for m in re.finditer(r"^\(CandidateFor \S+ (\S+)\)", f.read_text(encoding="utf-8"), re.M)}
    return sf.build_facts(snap, labels, pool)


def _facts(built: dict, kind: str, cand: str) -> dict:
    return {row[1]: row[2] for row in built[kind] if row[0] == cand}


def test_the_generated_files_are_current():
    """The fixture's and the repository's facts and tables are what the build renders from their snapshots."""
    text, vocab, _ = build_safety.rendered(FIXTURE, FIXTURE)
    assert (FIXTURE / pln_runner.ATLAS_SAFETY_FACTS_FILE).read_text(encoding="utf-8") == text
    assert (FIXTURE / "safety_vocabulary.json").read_text(encoding="utf-8") == vocab
    text, vocab, _ = build_safety.rendered(REPO / "data" / "atlas", REPO)
    assert (REPO / pln_runner.ATLAS_SAFETY_FACTS_FILE).read_text(encoding="utf-8") == text, \
        "atlas_safety_facts.metta is stale: python scripts/atlas/build_safety.py render"
    assert (REPO / "data" / "atlas" / "safety_vocabulary.json").read_text(encoding="utf-8") == vocab


def test_a_label_section_sets_the_severity():
    built = _built()
    # warfarin: the contraindications section names pregnancy; the boxed warning names bleeding (a Hemorrhage term)
    assert _facts(built, "condition", "Warfarin") == {"MeSH_D011247": "Contraindicated", "MeSH_D006470": "BoxedWarning"}
    # rosiglitazone: the boxed warning names congestive heart failure
    assert _facts(built, "condition", "Rosiglitazone") == {"MeSH_D006333": "BoxedWarning"}
    # navitoclax has no label: MED-RT alone is a Warning
    assert _facts(built, "condition", "Navitoclax") == {"MeSH_D013921": "Warning"}


def test_a_narrower_descriptor_the_label_names_is_its_own_severity_under_the_same_relation():
    """MED-RT says Liver Diseases, the label says acute liver failure: Liver Failure (and Acute) are Contraindicated, the rest
    of Liver Diseases (a fatty liver) a Warning, all one relation (one unit). Pregnancy, which the label no longer names,
    is a Warning."""
    built = _built()
    rows = [r for r in built["condition"] if r[0] == "Atorvastatin"]
    sev = {r[1]: r[2] for r in rows}
    assert sev == {"MeSH_D008107": "Warning", "MeSH_D017093": "Contraindicated", "MeSH_D017114": "Contraindicated",
                   "MeSH_D011247": "Warning"}
    units = {r[1]: r[3] for r in rows}
    assert units["MeSH_D008107"] == units["MeSH_D017093"] == units["MeSH_D017114"] != units["MeSH_D011247"]


def test_hypersensitivity_own_class_allergy_and_effect_relations_are_left_out_with_the_reason():
    dropped = {(d["candidate"], (d.get("medrt") or {}).get("class_name") or d.get("record")): d["reason"]
               for d in _built()["dropped"]}
    assert "allergy list" in dropped[("Atorvastatin", "Drug Hypersensitivity")]
    assert "itself in" in dropped[("Atorvastatin", "Hydroxymethylglutaryl-CoA Reductase Inhibitors")]
    assert "hypersensitivity sentence" in dropped[("Warfarin", "Sulfonamides")]
    assert "physiologic-effect" in dropped[("Warfarin", "Hematologic Activity Alteration")]
    assert "not verified" in dropped[("Warfarin", "warfarin-unverified")]
    assert not any(r[0] == "Warfarin" and r[1] == "Potassium" for r in _built()["lab"])


def test_a_conditional_or_qualified_drug_contraindication_is_a_warning_and_the_reverse_direction_counts():
    """Colchicine's label contraindicates CYP3A4 and P-gp inhibitors only in patients with renal or hepatic impairment: a
    rule that does not combine two patient facts makes that a Warning. Voriconazole's own label contraindicates sirolimus
    (rapamycin): the reverse fact is Contraindicated, sourced to voriconazole's label."""
    built = _built()
    assert _facts(built, "drug", "Colchicine") == {"MoA_N0000182141": "Warning", "MoA_N0000185503": "Warning",
                                                   "Rx_21212": "Warning"}
    basis = {f["trigger"]: f["basis"] for u in built["units"].values() if u["candidate"] == "Colchicine" for f in u["facts"]}
    assert basis["Rx_21212"] == "label_conditional"
    assert _facts(built, "drug", "Rapamycin") == {"Rx_121243": "Contraindicated"}
    rev = next(u for u in built["units"].values() if u["candidate"] == "Rapamycin" and u["direction"] == "medication_label")
    assert rev["medrt"]["drug"] == "voriconazole" and rev["facts"][0]["label"]["set_id"] == "fx-voriconazole"


def test_curated_records_restate_their_relation_and_share_its_unit():
    built = _built()
    labs = [r for r in built["lab"] if r[0] == "Metformin"]
    cond = [r for r in built["condition"] if r[0] == "Metformin"]
    assert {(r[1], r[2], r[3], r[4]) for r in labs} == {("EGFR", "Below", 30, "Contraindicated"), ("EGFR", "Below", 45, "Warning")}
    assert {r[5] for r in labs} == {cond[0][3]}
    assert built["lab_units"][cond[0][3]] == ["EGFR"]
    assert ("Rapamycin", "AtLeast", 75, "Warning") in {r[:4] for r in built["age"]}


def test_a_qualified_condition_is_a_warning_and_an_unqualified_later_section_still_counts():
    label = {"contraindications": "4 CONTRAINDICATIONS Initiation in patients with established NYHA Class III or IV heart "
                                  "failure. Decompensated cirrhosis.",
             "boxed_warning": "WARNING: Thiazolidinediones cause or exacerbate congestive heart failure."}
    hit = sf.section_hit(label, ["Heart Failure", "Congestive Heart Failure"], condition=True)
    assert hit["severity"] == "BoxedWarning" and "qualifier" not in hit
    no_box = sf.section_hit({**label, "boxed_warning": ""}, ["Heart Failure"], condition=True)
    assert no_box["severity"] == "Warning" and no_box["qualifier"] == "class iii"
    assert sf.section_hit(label, ["Liver Cirrhosis", "cirrhosis"], condition=True)["qualifier"] == "decompensated"
    assert sf.section_hit({"contraindications": "Acute liver failure."}, ["Acute Liver Failure"], condition=True)["severity"] \
        == "Contraindicated"                                   # a qualifier inside the term is the term itself
    # a drug sentence "in patients who are taking" is the interaction itself, not a condition on another patient state
    assert sf._drug_severity({"severity": "Contraindicated", "sentence": "Do not use in patients who are taking PDE-5 "
                                                                           "inhibitors such as sildenafil."}) == ("Contraindicated", "label")
    assert sf._drug_severity({"severity": "Contraindicated", "sentence": "P-gp inhibitors in patients with renal impairment."}) \
        == ("Warning", "label_conditional")


def test_the_severity_names_are_the_tables_strongest_first():
    text = (REPO / pln_runner.ATLAS_SAFETY_RULES_FILE).read_text(encoding="utf-8")
    rows = re.findall(r"^\(= \(atlas-safety-tier (\w+)\) \(SafetyTier ([0-9.]+) (\w+) (True|False)\)\)", text, re.M)
    assert [r[0] for r in rows] == list(sf.SEVERITIES)
    strengths = [float(r[1]) for r in rows]
    assert strengths == sorted(strengths, reverse=True) and len(set(strengths)) == len(strengths)
    assert [r[3] for r in rows] == ["True", "False", "False", "False"]          # only a contraindication blocks


# ══════════════════════════════ the patient reader (no engine) ═══════════════════════════

def test_conditions_resolve_by_term_id_and_questionnaire_item_with_their_ancestors():
    pf = sf.read_patient({"conditions": ["acute liver failure", "D006333", "MCQ160L", "gout"]}, "M", VOCAB)
    got = {c["input"]: (c["mesh_id"], c["match"]) for c in pf.conditions}
    assert got == {"acute liver failure": ("D017114", "mesh_term"), "D006333": ("D006333", "mesh_id"),
                   "MCQ160L": ("D008107", "nhanes_item")}
    acute = next(c for c in pf.conditions if c["mesh_id"] == "D017114")
    assert acute["ancestors"] == ["D008107", "D017093"]
    assert [x["input"] for x in pf.not_checked] == ["gout"] and "not checked" in pf.not_checked[0]["reason"]


def test_medications_resolve_by_ingredient_salt_brand_and_combination_and_unknown_ones_are_not_looked_up():
    pf = sf.read_patient({"medications": ["Biaxin", "diltiazem hydrochloride", "Janumet", "metformin 500 mg tablet",
                                          "clarithromycin/verapamil", "Zzyzx"]}, "M", VOCAB)
    got = {m["input"]: sorted(i["name"] for i in m["ingredients"]) for m in pf.medications}
    assert got == {"Biaxin": ["clarithromycin"], "diltiazem hydrochloride": ["diltiazem"],
                   "Janumet": ["metformin", "sitagliptin"], "metformin 500 mg tablet": ["metformin"],
                   "clarithromycin/verapamil": ["clarithromycin", "verapamil"]}
    assert pf.not_checked == [{"input": "Zzyzx", "kind": "medication", "reason": pf.not_checked[0]["reason"]}]
    assert "not looked up" in pf.not_checked[0]["reason"]


def test_kidney_function_is_derived_by_the_cited_equations():
    # CKD-EPI 2021 (Inker 2021): a 60-year-old man with creatinine 1.2 mg/dL has an eGFR of about 69
    assert sf.egfr_ckd_epi_2021(1.2, 60, female=False) == pytest.approx(69.2, abs=0.3)
    assert sf.egfr_ckd_epi_2021(0.7, 50, female=True) == pytest.approx(142 * 0.9938 ** 50 * 1.012)
    assert sf.crcl_cockcroft_gault(2.0, 70, 80, female=False) == pytest.approx(70 * 80 / 144)
    pf = sf.read_patient({"age": 60, "labs": {"creatinine": {"value": 106.08, "unit": "umol/L"}}, "weight_kg": 70}, "M", VOCAB)
    labs = {lab["lab"]: lab for lab in pf.labs}
    assert labs["egfr"]["value"] == pytest.approx(69.2, abs=0.3) and "CKD-EPI 2021" in labs["egfr"]["derived_from"]
    assert labs["creatinine_clearance"]["value"] == pytest.approx(80 * 70 / (72 * 1.2), abs=0.1)
    given = sf.read_patient({"age": 60, "labs": {"egfr": {"value": 40}, "creatinine": {"value": 1.2}}}, "M", VOCAB)
    assert [x["value"] for x in given.labs if x["lab"] == "egfr"] == [40.0]          # a given eGFR is never replaced


def test_alt_without_its_upper_limit_of_normal_is_not_checked():
    pf = sf.read_patient({"labs": {"alt": {"value": 150, "unit": "U/L"}, "ast": {"value": 90, "uln": 30}}}, "M", VOCAB)
    assert [x["lab"] for x in pf.labs] == ["ast"] and pf.labs[0]["value"] == 3.0
    assert pf.not_checked[0]["kind"] == "lab" and "upper limit of normal" in pf.not_checked[0]["reason"]


@pytest.mark.parametrize("patient, words", [
    ({"sex": "Female"}, "not the request's sex"),
    ({"pregnant": True}, "male request"),
    ({"labs": {"egfr": {"value": 40, "unit": "mg/dL"}}}, "unit"),
    ({"labs": {"potassium": {"value": 45}}}, "unit mistake"),
    ({"labs": {"sodium": {"value": 140}}}, "not a lab"),
    ({"age": 200}, "between 0 and 130"),
    ({"conditions": ["x" * 300]}, "200 characters"),
])
def test_a_patient_that_cannot_be_read_is_refused(patient, words):
    with pytest.raises(sf.SafetyError) as err:
        sf.read_patient(patient, "M", VOCAB)
    assert words in str(err.value)


def test_the_loaded_facts_keep_their_line_numbers():
    text = (FIXTURE / pln_runner.ATLAS_SAFETY_FACTS_FILE).read_text(encoding="utf-8")
    pruned = sf.prune_facts(text, ["Metformin"], ["Rx_21212"])
    assert pruned.count("\n") == text.count("\n")
    kept = [line for line in pruned.split("\n") if line]
    assert all(line.startswith(("(SafetyLab Metformin", "(SafetyCondition Metformin", "(SafetyMember Rx_21212")) for line in kept)
    def facts(t: str, head: str = "(Safety") -> int:
        return sum(1 for line in t.split("\n") if line.startswith(head))
    assert facts(sf.prune_facts(text, None, [])) == facts(text) - facts(text, "(SafetyMember")


# ══════════════════════════════ the engine ══════════════════════════════════════════════

def _masked(body: bytes) -> str:
    return re.sub(rb'"timing_s":\{[^}]*\}', b'"timing_s":{}', body).decode()


def _post(monkeypatch, body: dict, log: Mock = None):
    monkeypatch.setattr(ar, "ATLAS_DATA_DIR", FIXTURE)
    monkeypatch.setattr(ar, "ATLAS_DRUGAGE_SOURCE", ROWS)
    return _post_to(monkeypatch, "/atlas/rank", body, log)


def _post_to(monkeypatch, path: str, body, log: Mock = None, *, app=None):
    """POST `body` (a dict as JSON, or bytes as they are) through the real middleware (httpx.ASGITransport: TestClient
    does not work in every environment this suite runs in)."""
    pytest.importorskip("fastapi")
    httpx = pytest.importorskip("httpx")
    import api
    import core.executor as executor_module

    monkeypatch.setattr(api, "log_http_request", log or Mock())
    monkeypatch.setattr(executor_module, "PLN_WORKER_POOL_SIZE", 0)
    kwargs = ({"content": body, "headers": {"Content-Type": "application/json"}} if isinstance(body, bytes)
              else {"json": body})

    async def send():
        transport = httpx.ASGITransport(app=app or api.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.post(path, **kwargs)

    return asyncio.run(send())


@real_petta
def test_a_request_without_a_patient_is_answered_byte_for_byte_as_before_the_layer(monkeypatch):
    """The four answers recorded at 4023917, the merged branch without the safety layer (a ranking, a traced ranking, a
    second risk area, a candidates filter)."""
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    for case in golden["responses"]:
        response = _post(monkeypatch, case["request"])
        assert response.status_code == case["status"]
        assert _masked(response.content) == case["body"], case["request"]


@real_petta
def test_without_a_patient_neither_safety_file_is_loaded(monkeypatch):
    seen: list[str] = []
    real = ar.engine_text
    monkeypatch.setattr(ar, "engine_text", lambda blocks: seen.extend(n for n, _ in blocks) or real(blocks))
    out = _rank()
    assert pln_runner.ATLAS_SAFETY_FACTS_FILE not in seen and pln_runner.ATLAS_SAFETY_RULES_FILE not in seen
    assert pln_runner.ATLAS_SAFETY_FACTS_FILE not in out["engine"]["kb_files"]
    assert "blocked" not in out and "patient_safety" not in out
    assert all("safety" not in it and "blocked" not in it for it in out["items"])


@real_petta
def test_findings_are_harmful_evidence_with_the_tables_truth_values_and_the_read_out_is_unchanged():
    out = _with_patient()
    table = out["engine"]["safety"]["severity_table"]
    assert table["Contraindicated"] == {"strength": 1.0, "confidence": 0.85, "blocks": True}
    assert table["Warning"] == {"strength": 0.5, "confidence": 0.85, "blocks": False}
    for it in out["items"] + out["blocked"]:
        harmful = it["harmful"]["value"] if it["harmful"] else 0.0
        protective = it["protective"]["value"] if it["protective"] else 0.0
        assert it["score"] == pytest.approx(protective - harmful, abs=1e-12)
        for f in it["safety"]:
            assert (f["strength"], f["confidence"]) == (table[f["severity"]]["strength"], table[f["severity"]]["confidence"])
    colchicine = _entry(out, "Colchicine")
    live = [f for f in colchicine["safety"] if not f.get("superseded")]
    assert {f["severity"] for f in live} == {"Warning"} and len({f["unit"] for f in live}) == len(live) == 3
    # three independent relations, no harmful route: the revision is lib_pln's own Truth_Revision of the three findings
    s, c = _library_revision([(0.5, 0.85)] * 3)
    assert colchicine["harmful"]["revision"]["strength"] == pytest.approx(s) and colchicine["harmful"]["revision"]["confidence"] == pytest.approx(c)
    assert colchicine["harmful"]["value"] == pytest.approx(max(0.5 * 0.85, s * c))
    assert all(f["combined"] for f in live)


@real_petta
def test_a_patient_never_raises_a_score_and_a_contraindication_moves_the_item_to_blocked():
    before = {it["name"]: it["score"] for it in _without()["items"]}
    out = _with_patient()
    after = {it["name"]: it["score"] for it in out["items"] + out["blocked"]}
    assert set(after) == set(before)                         # nothing vanished
    assert all(after[n] <= before[n] + 1e-12 for n in before)
    assert [it["name"] for it in out["blocked"]] == ["Atorvastatin", "Rapamycin"]
    for rank, it in enumerate(out["blocked"], start=1):
        assert it["blocked"] and it["section"] == "blocked" and it["rank"] == it["section_rank"] == rank
        assert any(f["blocks"] and f["severity"] == "Contraindicated" for f in it["safety"])
    assert _entry(out, "Atorvastatin")["section_if_not_blocked"] == "treatment"
    assert [it["rank"] for it in out["items"]] == list(range(1, len(out["items"]) + 1))
    assert all(not it["blocked"] for it in out["items"])
    assert out["patient_safety"]["blocked"] == ["Atorvastatin", "Rapamycin"]


@real_petta
def test_one_relation_counts_once_whichever_way_the_patient_reached_it():
    """Acute liver failure reaches atorvastatin's Liver Diseases relation three ways (itself, Liver Failure, Liver
    Diseases): one finding, the strongest and most specific."""
    atorva = _entry(_with_patient(), "Atorvastatin")
    liver = [f for f in atorva["safety"] if f["trigger"].startswith("MeSH_")]
    assert len(liver) == 1 and liver[0]["trigger"] == "MeSH_D017114" and liver[0]["severity"] == "Contraindicated"
    assert liver[0]["patient_fact"]["input"] == "acute liver failure"
    assert liver[0]["detail"]["label"]["quote"].startswith("4 CONTRAINDICATIONS Acute liver failure")
    assert liver[0]["file"].startswith(pln_runner.ATLAS_SAFETY_FACTS_FILE + ":")


@real_petta
def test_a_lab_value_decides_the_relation_the_label_states_as_a_lab_limit():
    def metformin(patient):
        return _entry(_rank(patient), "Metformin")
    # the label contraindicates SEVERE renal impairment: the diagnosis alone is a Warning that names the qualifier
    alone = metformin({"conditions": ["renal insufficiency"]})
    assert not alone["blocked"] and alone["safety"][0]["severity"] == "Warning"
    assert alone["safety"][0]["detail"]["qualifier"] == "severe" and "severe form" in alone["safety"][0]["finding"]
    mild = metformin({"conditions": ["renal insufficiency"], "labs": {"egfr": {"value": 50}}})
    assert not mild["blocked"] and [f["superseded"] is not None for f in mild["safety"]] == [True]
    assert mild["score"] == pytest.approx(_entry(_without(), "Metformin")["score"])
    moderate = metformin({"conditions": ["renal insufficiency"], "labs": {"egfr": {"value": 35}}})
    live = [f for f in moderate["safety"] if not f["superseded"]]
    assert not moderate["blocked"] and [f["trigger"] for f in live] == ["(Lab EGFR Below 45)"]
    severe = metformin({"labs": {"egfr": {"value": 25}}})
    assert severe["blocked"] and [f["trigger"] for f in severe["safety"]] == ["(Lab EGFR Below 30)"]


@real_petta
def test_age_pregnancy_and_a_not_scored_candidate(tmp_path):
    import shutil
    out = _rank({"age": 80}, disease="Stroke", groups=("PC1M",), window=None)
    rapa = _entry(out, "Rapamycin")
    assert [f["trigger"] for f in rapa["safety"]] == ["(Age AtLeast 75)"]
    # the fixture has male rows only; a copy with one female row (the golden pins the fixture itself)
    copy = tmp_path / "atlas"
    shutil.copytree(FIXTURE, copy)
    with (copy / "atlas_compounds_risks.metta").open("a", encoding="utf-8") as fh:
        fh.write("\n(PCGroupWindow PC1F EarlyWindow)\n(PCAssociatedDisease PC1F EarlyWindow Stroke)\n")
    female = ar.rank_atlas(ar.AtlasRequest("Stroke", "F", ("PC1F",), None, patient={"pregnant": True}),
                           data_dir=copy, drugage_source=ROWS)
    warfarin = _entry(female, "Warfarin")
    assert warfarin["blocked"] and warfarin["safety"][0]["patient_fact"]["heading"] == "Pregnancy"
    out = _rank({"conditions": ["thrombocytopenia"]})
    navi = _entry(out, "Navitoclax")
    assert navi in out["not_scored"] and navi["safety"][0]["severity"] == "Warning" and "combined" not in navi["safety"][0]
    assert "For this patient it would also be" in navi["explanation"]


@real_petta
def test_the_patient_is_never_in_the_loaded_text_and_never_changes_kb_version(monkeypatch):
    texts: list[str] = []
    real = ar.engine_text
    monkeypatch.setattr(ar, "engine_text", lambda blocks: texts.append(real(blocks)) or texts[-1])
    one = _rank(PATIENT)
    two = _rank({"age": 41, "medications": ["diltiazem"], "conditions": ["fatty liver"]})
    for text in texts:
        for secret in ("Vfend", "Biaxin", "acute liver failure", "diltiazem", "fatty liver", "150", "2.0"):
            assert secret not in text
    assert one["engine"]["kb_version"] == two["engine"]["kb_version"] != _without()["engine"]["kb_version"]
    assert one["engine"]["curated_kb_version"] == one["engine"]["kb_version"]


@real_petta
def test_explanations_name_each_finding_and_its_source():
    out = _with_patient()
    atorva = _entry(out, "Atorvastatin")
    assert atorva["explanation"]["summary"].startswith("Atorvastatin is blocked for this patient")
    first = atorva["explanation"]["bullets"][0]
    assert first.startswith("Blocked for this patient: contraindicated with the patient's liver failure, acute")
    assert "FDA label of FIXTURE-ATORVA (Contraindications)" in first and "NLM MED-RT (ci_with Liver Diseases)" in first
    rapa = _entry(out, "Rapamycin")
    assert "voriconazole, which the patient takes" in rapa["explanation"]["bullets"][0]
    assert "FDA label of VORICONAZOLE" in rapa["explanation"]["bullets"][0]
    rosi = _entry(out, "Rosiglitazone")
    assert "lowered by safety findings for this patient" in rosi["explanation"]["summary"]
    for it in out["items"] + out["blocked"]:
        assert 2 <= len(it["explanation"]["bullets"]) <= 5
        for f in it["safety"]:
            assert f["trace"]["premises"][0]["fact"] == f["atom"] and f["trace"]["rule"].startswith(pln_runner.ATLAS_SAFETY_RULES_FILE)


@real_petta
def test_audit_verdicts_mark_a_blocked_candidate():
    from core.atlas_sources import Fetcher
    out = _rank(PATIENT, candidates=("atorvastatin", "colchicine"), audit=True, fetcher=Fetcher("off"))
    verdicts = {v["input"]: v for v in out["audit"]["candidates"]}
    assert verdicts["atorvastatin"]["status"] == "scored" and verdicts["atorvastatin"]["blocked"] is True
    assert "blocked" not in verdicts["colchicine"]


# ══════════════════════════════ HTTP and the log ═══════════════════════════════════════

_BODY = {"disease": LABEL, "sex": "M", "pc_groups": ["PC1M", "PC5M"], "risk_window": "early"}


@real_petta
def test_http_with_a_patient(monkeypatch):
    log = Mock()
    response = _post(monkeypatch, {**_BODY, "patient": PATIENT}, log)
    assert response.status_code == 200, response.text
    body = response.json()
    assert [it["name"] for it in body["blocked"]] == ["Atorvastatin", "Rapamycin"]
    assert body["patient_safety"]["checked"]["medications"][0]["ingredients"][0]["name"] == "voriconazole"
    assert all("safety" in it and "blocked" in it for it in body["items"])
    logged = log.call_args.kwargs["body"]
    assert "Vfend" not in logged and "acute liver failure" not in logged and "<patient block not logged" in logged


def test_http_refuses_a_patient_it_cannot_read_and_never_logs_it(monkeypatch):
    log = Mock()
    response = _post(monkeypatch, {**_BODY, "patient": {"medications": ["Zzyzxicillin"], "labs": {"egfr": "high"}}}, log)
    assert response.status_code == 422
    assert "Zzyzxicillin" not in log.call_args.kwargs["body"]
    broken = b'{"disease": "x", "patient": {"medications": ["Zzyzxicillin"'
    import api
    assert "Zzyzxicillin" not in api._loggable_api_body("/atlas/rank", broken)
    assert api._loggable_api_body("/atlas/rank", b'{"disease": "x", "sex": "M"}') == '{"disease": "x", "sex": "M"}'


# ── The same rule on every route that takes patient data, the UI's included ─────────────────────────────────────────

#: a caller patient (the /patients/preview shape) whose values are strings no logged body may hold
_LINAGE2_BLOCK = json.loads((REPO / "tests" / "fixtures" / "linage2_response.json").read_text(encoding="utf-8"))
_CALLER = {"id": "Zebedee", "age": 58, "sex": "Male", "smoking": "CurrentSmoker", "markers": {"CRP": 1.2345},
           "linage2": _LINAGE2_BLOCK}
_CALLER_SECRETS = ("Zebedee", "Male", "CurrentSmoker", "1.2345", "LBXCOT", str(_LINAGE2_BLOCK["biological_age"])[:8])
_REPLY = "Caller_Zebedee is 8.28 years older than his age: CRP 1.2345 adds 0.4 of them."

#: (route, body, status, what must still be logged); each body reaches validation or the route, and runs no inference
_PATIENT_ROUTES = [
    ("/patients/preview", _CALLER, 200, ['"id": "<not logged>"', '"linage2": "<not logged>"', '"markers": "<not logged>"']),
    ("/linage2/analyze", {**_CALLER, "levers": ["NoSuchLever"]}, 422, ['"levers": ["NoSuchLever"]', '"age": "<not logged>"']),
    ("/patients/from-text", {"text": "Zebedee\n58 year old male\nCRP 1.2345 mg/L\ncurrent smoker", "id": "Zebedee",
                             "reader": "lines"}, 200, ['"reader": "lines"', '"text": "<not logged>"']),
    ("/query", {"message": "what is my risk?", "patient": _CALLER, "model": "no-such-model",
                "history": [{"role": "user", "content": "how old am I biologically?"},
                            {"role": "assistant", "content": _REPLY}]}, 422,
     ['"message": "what is my risk?"', '"model": "no-such-model"', '"patient": "<patient block not logged>"',
      '{"role": "user", "content": "how old am I biologically?"}', '{"role": "assistant", "content": "<reply not logged>"}']),
    ("/metta/run", {"metta_query": "!(linage-decomposition Caller_Me)", "patient": _CALLER, "trace_level": 9,
                    "extra_atoms": "(PatientMarker Caller_Zebedee CRP 1.2345)"}, 422,
     ['"metta_query": "!(linage-decomposition', '"extra_atoms": "<not logged>"', '"trace_level": 9']),
    ("/atlas/rank", {**_BODY, "trace_level": 9, "pc_contributions": {"PC1M": 1.2345},
                     "patient": {**{k: _CALLER[k] for k in ("id", "age", "sex")}, "conditions": ["Zebedee syndrome"]}}, 422,
     [f'"disease": "{LABEL}"', '"pc_groups": ["PC1M", "PC5M"]', '"pc_contributions": "<not logged>"']),
]


@pytest.mark.parametrize("path, body, status, kept", _PATIENT_ROUTES, ids=[r[0] for r in _PATIENT_ROUTES])
def test_no_route_logs_the_patient_and_every_route_logs_the_rest(monkeypatch, path, body, status, kept):
    log = Mock()
    response = _post_to(monkeypatch, path, body, log)
    assert response.status_code == status, response.text
    logged = log.call_args.kwargs["body"]
    for secret in _CALLER_SECRETS:
        assert secret not in logged, (secret, logged)
    for fragment in kept:
        assert fragment in logged, (fragment, logged)


@pytest.mark.parametrize("path", [r[0] for r in _PATIENT_ROUTES])
def test_a_patient_route_body_that_does_not_parse_is_not_logged(monkeypatch, path):
    log = Mock()
    response = _post_to(monkeypatch, path, b'{"text": "Zebedee, 58, CRP 1.2345', log)
    assert response.status_code == 422
    logged = log.call_args.kwargs["body"]
    assert logged.startswith("<body not logged: ") and "Zebedee" not in logged
    import api
    assert api._loggable_api_body(path, b'["Zebedee"]').startswith("<body not logged: ")


def test_a_body_with_nothing_to_withhold_is_logged_byte_for_byte(monkeypatch):
    """What tests/test_api.py::test_every_http_request_is_logged_with_raw_body pins, through httpx.ASGITransport."""
    log = Mock()
    raw = b'{"message":"   ","history":[{"role":"user","content":"hi"}]}'
    assert _post_to(monkeypatch, "/query", raw, log).status_code == 422
    assert log.call_args.kwargs["body"] == raw.decode()
    import api
    assert api._loggable_api_body("/drugage/rank", b'{"compounds": ["Zebedee"]}') == '{"compounds": ["Zebedee"]}'


def test_a_patient_sent_to_a_path_the_api_does_not_have_is_not_logged(monkeypatch):
    """A trailing slash is not an API route: the body goes the UI's way, and an event the log cannot place keeps only
    its envelope."""
    log = Mock()
    response = _post_to(monkeypatch, "/patients/preview/", _CALLER, log)
    assert response.status_code in (307, 404)
    logged = log.call_args.kwargs["body"]
    assert not any(secret in logged for secret in _CALLER_SECRETS) and '"markers": "<not logged>"' in logged


def test_every_route_that_takes_a_patient_says_what_it_logs():
    """A route whose request model carries a caller patient (PatientIn, at any depth) must be in _LOGGED_KEYS, and what
    _LOGGED_KEYS logs must be fields of the model and never a patient."""
    import typing

    import api
    from fastapi.routing import APIRoute
    from pydantic import BaseModel

    def models(tp) -> set:
        if isinstance(tp, type) and issubclass(tp, BaseModel):
            return {tp}
        return {m for arg in typing.get_args(tp) for m in models(arg)}

    def carries_patient(model, seen=()) -> bool:
        if issubclass(model, api.PatientIn):
            return True
        return any(carries_patient(m, (*seen, model)) for f in model.model_fields.values()
                   for m in models(f.annotation) if m not in seen)

    bodies = {}
    for route in api.app.routes:
        if isinstance(route, APIRoute) and "POST" in route.methods:
            hints = typing.get_type_hints(route.endpoint)
            bodies[route.path] = next(m for name, tp in hints.items() if name != "return" for m in models(tp))
    takes_patient = {path for path, model in bodies.items() if carries_patient(model)}
    assert takes_patient == {"/patients/preview", "/linage2/analyze", "/query", "/metta/run", "/atlas/rank"}
    assert set(api._LOGGED_KEYS) == takes_patient | {"/patients/from-text"}    # + the patient in their own words
    for path, logged in api._LOGGED_KEYS.items():
        model = bodies[path]
        assert logged <= set(model.model_fields), path
        assert not any(carries_patient(m) for key in logged for m in models(model.model_fields[key].annotation)), path
        if issubclass(model, api.PatientIn):
            assert not logged & set(api.PatientIn.model_fields), path


@pytest.fixture
def ui(monkeypatch):
    """The UI mounted on the API app, as deployed; the app's routes are restored afterwards."""
    pytest.importorskip("gradio")
    import api
    import app as app_module
    from core.rate_limit import TokenBucketLimiter

    saved = list(api.app.router.routes)
    combined = app_module.create_combined_app()
    monkeypatch.setattr(api, "_GRADIO_RATE_LIMITER", TokenBucketLimiter(per_minute=0))
    events = {fn.api_name: fn_id for fn_id, fn in app_module.demo.fns.items()}
    try:
        yield combined, events
    finally:
        api.app.router.routes[:] = saved


def test_the_ui_never_logs_the_patient_text_the_session_patient_or_a_reply(monkeypatch, ui):
    combined, events = ui
    # no session_hash: Gradio refuses the join (400) and nothing runs
    chat = {"fn_index": events["chat"], "trigger_id": 7, "data": [
        "what is my risk?",
        [{"role": "user", "content": [{"type": "text", "text": "how old am I biologically?"}]},
         {"role": "assistant", "content": [{"type": "text", "text": _REPLY}], "metadata": None}],
        ["patient_profile.metta"], "gpt-5.4-mini", 0.2, 0.0, True, True, False, _CALLER, 0]}
    log = Mock()
    assert _post_to(monkeypatch, "/gradio_api/queue/join", chat, log, app=combined).status_code == 400
    logged = log.call_args.kwargs["body"]
    assert not any(secret in logged for secret in _CALLER_SECRETS), logged
    for fragment in ('"what is my risk?"', '"how old am I biologically?"', '{"role": "assistant", "content": '
                     '"<reply not logged>"}', '"patient_profile.metta"', f'"fn_index": {events["chat"]}'):
        assert fragment in logged, fragment

    text = "Zebedee\n58 year old male\nCRP 1.2345 mg/L"
    for name, data in (("on_read_model", [text]), ("on_build", [text, None, None])):
        log = Mock()
        body = {"fn_index": events[name], "data": data, "event_data": None}
        assert _post_to(monkeypatch, "/gradio_api/queue/join", body, log, app=combined).status_code == 400
        logged = log.call_args.kwargs["body"]
        assert "Zebedee" not in logged and "1.2345" not in logged and '"data": ["<not logged>"' in logged, logged


def test_the_ui_logs_an_event_without_patient_data_as_sent_and_withholds_what_it_cannot_place(ui):
    _, events = ui
    import api
    import atlas_tab
    # the seven inputs of the Rank button: sex, PC groups, window, rule set, k, two-arm counts, derivation level
    atlas = json.dumps({"fn_index": events["on_rank"], "session_hash": "s1", "data": [
        "M", ["PC1M"], "early", atlas_tab.DEFAULT_POLICY_LABEL, atlas_tab.DEFAULT_K, False, "Steps"]})
    assert api._loggable_ui_body("/gradio_api/queue/join", atlas.encode()) == atlas
    # a call by name: by position (run/...) or by parameter name (call/v2/...)
    by_position = api._loggable_ui_body("/gradio_api/run/on_read_model", b'{"data": ["Zebedee, CRP 1.2345"]}')
    assert by_position == '{"data": ["<not logged>"]}'
    by_name = api._loggable_ui_body("/gradio_api/call/v2/on_read_model", b'{"text": "Zebedee, CRP 1.2345"}')
    assert by_name == '{"text": "<not logged>"}'
    # an event the UI does not have, and a body that is not JSON (a login form)
    unknown = api._loggable_ui_body("/gradio_api/queue/join", b'{"fn_index": 99999, "data": ["Zebedee"], "x": 1}')
    assert unknown == '{"fn_index": 99999, "data": "<not logged>", "x": "<not logged>"}'
    assert api._loggable_ui_body("/login", b"username=a&password=Zebedee").startswith("<body not logged: ")
    assert api._loggable_ui_body("/gradio_api/heartbeat/s1", b"") == ""


@real_petta
def test_http_refuses_a_contradiction_with_invalid_patient(monkeypatch):
    response = _post(monkeypatch, {**_BODY, "patient": {"pregnant": True}})
    assert response.status_code == 422 and response.json()["detail"]["code"] == "invalid_patient"


def test_the_my_patient_payload_posts_unchanged():
    """The caller-patient payload of /metta/run and My Patient (core/patient_text.ParsedPatient.to_patient) is a valid
    atlas patient: the shared schema."""
    import api
    payload = {"id": "Me", "age": 58, "sex": "Male", "smoking": "CurrentSmoker", "markers": {"CRP": {"value": 1.2, "unit": "mg/L"}},
               "prevalent_chd": ["angina"], "medications": ["Metformin"]}
    patient = api.AtlasPatientIn(**payload)
    pf = sf.read_patient(patient.model_dump(exclude_none=True), "M", VOCAB)
    assert pf.age == 58 and [m["ingredients"][0]["name"] for m in pf.medications] == ["metformin"]


# ══════════════════════════════ the real data ═════════════════════════════════════════

def test_the_real_facts_hold_the_textbook_cases():
    """Spot checks on the committed snapshot: what a clinician would expect the layer to know."""
    text = (REPO / pln_runner.ATLAS_SAFETY_FACTS_FILE).read_text(encoding="utf-8")
    vocab = sf.load_vocabulary()

    def facts(cand: str) -> set[tuple[str, str]]:
        return {(m.group(1), m.group(2)) for m in re.finditer(rf"^\(Safety(?:Condition|Drug) {cand} (\S+) (\S+) ", text, re.M)}

    rx = {v: k for k, v in vocab["drugs"].items()}
    simva = facts("Simvastatin")
    for strong in ("clarithromycin", "itraconazole", "ketoconazole", "cyclosporine", "gemfibrozil", "danazol"):
        assert (f"Rx_{rx[strong]}", "Contraindicated") in simva, strong          # its label's contraindications
    assert (f"Rx_{rx['diltiazem']}", "Contraindicated") not in simva              # a moderate inhibitor: a dose limit
    # clarithromycin's own label contraindicates the statins "extensively metabolized by CYP3A4 (lovastatin or simvastatin)"
    assert (f"Rx_{rx['clarithromycin']}", "Contraindicated") in facts("Lovastatin")
    assert (f"Rx_{rx['clarithromycin']}", "Warning") in facts("Atorvastatin")
    assert (f"Rx_{rx['sildenafil']}", "Contraindicated") in facts("Nitroglycerin")  # named in nitroglycerin's label
    # a qualified contraindication ("NYHA Class III or IV heart failure", "decompensated heart failure") is a Warning, and
    # pioglitazone's unqualified boxed warning (congestive heart failure) is what counts for it
    assert ("MeSH_D006333", "BoxedWarning") in facts("Pioglitazone")
    assert ("MeSH_D006333", "Warning") in facts("Carvedilol") and ("MeSH_D006333", "Warning") in facts("Metoprolol")
    # metformin: MED-RT's renal insufficiency is "severe renal impairment (eGFR below 30)" in the label: the eGFR record
    # decides it, the condition alone is a Warning
    assert ("MeSH_D051437", "Warning") in facts("Metformin") and ("MeSH_D000138", "Contraindicated") in facts("Metformin")
    assert re.search(r"^\(SafetyLab Metformin EGFR Below 30 Contraindicated ", text, re.M)
    assert re.search(r"^\(SafetyAge Prasugrel AtLeast 75 BoxedWarning ", text, re.M)
    labels = json.loads((REPO / "data" / "atlas" / "safety_labels.json").read_text(encoding="utf-8"))
    assert all(r["verified"]["quote_in_section"] for r in labels["records"])
    for item, (mesh_id, heading) in sf.NHANES_MESH.items():
        if mesh_id in vocab["mesh"]:
            assert vocab["mesh"][mesh_id]["heading"] == heading, item


@real_petta
def test_the_atlas_stack_with_the_safety_files_fits_half_the_child_memory_limit():
    """PeTTa's peak at load grows in steps with the text it parses (tests/test_petta_sandbox.py): the atlas stack with both
    safety files, every fact line kept, stays under half the default child limit."""
    import core.metta_runtime as mr
    blocks = ar.read_stack(pln_runner.atlas_stack() + pln_runner.atlas_safety_files())
    rt = PettaRuntime()
    assert rt.run_program(ar.engine_text(blocks), ["!(+ 1 2)"], deadline_s=120) == [["3"]]
    assert rt.last_run["peak_rss_mb"] < mr.DEFAULT_MEMORY_LIMIT_MB / 2, rt.last_run
