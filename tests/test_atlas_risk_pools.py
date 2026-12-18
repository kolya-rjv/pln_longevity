"""The risk-area pools (atlas_compounds_risks.metta, scripts/atlas/build_risk_pools.py, data/atlas/risk_areas.json).

What is pinned (docs/atlas_pln/CONTRACT.md, "Risk areas"):

* the generated files are what a fresh, offline build writes;
* every risk area is a disease of the PC layer, carries the names ALIS sends, and (but for Falls and Cancer, which have no
  drug indication heading) a MeSH descriptor set; every area has a candidate pool;
* the file follows the contract: every Effect has its EffectSource, the confidence is its category's tier, none is 1.0;
  no compound -> gene link is stated in both compound files; a candidate has a compound record;
* the rules are the cardiovascular build's (the constants of the two builders agree, one k);
* an approval rests on two structured sources and names them; every approval link carries an evidence id written in its
  own reference, and one compound's approval links share it across a disease and its subtypes;
* every curated outcome record was checked against its PubMed abstract, its numbers are in its quote, an `indication`
  grade is a significant protective primary endpoint of a randomized design, a null spans 1, a harm lies above 1;
* on the real knowledge base (PeTTa): every risk area that a PC row lists ranks, complete, with no engine warning; the
  cardiovascular root's original candidates keep their pinned scores; a subtype's untried approval never outranks the
  compound's own measured cardiovascular effect; nulls and harms lower a score.

    pytest tests/test_atlas_risk_pools.py -q
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
PLN_CHAT = REPO / "pln_chat"
for p in (str(PLN_CHAT), str(REPO / "scripts" / "atlas")):
    if p not in sys.path:
        sys.path.insert(0, p)

import build_compounds as bc  # noqa: E402
import build_risk_pools as brp  # noqa: E402
from core import atlas_evidence as ev  # noqa: E402
from core import atlas_ranker as ar  # noqa: E402
from core.metta_runtime import PettaRuntime  # noqa: E402
from ontology.drugage_selector import BUILD_DRUGAGE  # noqa: E402

RISKS = REPO / "atlas_compounds_risks.metta"
CVD = REPO / "atlas_compounds_cvd.metta"
PC = REPO / "atlas_linage2_pc.metta"


def _real_petta_available() -> bool:
    try:
        return PettaRuntime().available()
    except Exception:
        return False


real_kb = pytest.mark.skipif(not (_real_petta_available() and BUILD_DRUGAGE.is_file()),
                             reason="needs PeTTa and build/drugage_etl.metta (bash scripts/run_etl.sh)")


@pytest.fixture(scope="module")
def text() -> str:
    return RISKS.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def areas_doc() -> dict:
    return json.loads(brp.AREAS_JSON.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def outcomes() -> dict:
    return json.loads(brp.OUTCOMES.read_text(encoding="utf-8"))


def _atoms(text: str, head: str) -> list[list[str]]:
    return [m.group(1).split(" ", 3) for m in re.finditer(rf"^\(({head} [^\n]*)\)$", text, flags=re.M)]


# ── the build ───────────────────────────────────────────────────────────────────

def test_the_generated_files_are_a_fresh_offline_build():
    snapshot, outcomes, areas_doc = brp.load(brp.SNAPSHOT), brp.load(brp.OUTCOMES), brp.load(brp.AREAS_JSON)
    cvd = brp.cvd_facts()
    assert brp.render(snapshot, outcomes, areas_doc, ev.load_confidences(), ev.read_k(), cvd) == RISKS.read_text(encoding="utf-8")
    assert json.dumps(brp.name_index(snapshot, cvd), indent=1, ensure_ascii=False) + "\n" == brp.NAMES.read_text(encoding="utf-8")


def test_the_rules_are_the_cardiovascular_builds():
    for name in ("ACTION_SIGN", "LINKABLE_TARGET_TYPES", "STRENGTH", "FLOOR", "INDICATION_CATEGORY", "DESIGN_CATEGORY",
                 "RANDOMIZED_DESIGNS", "DESIGN_LABEL", "DIRECTION_SIGN"):
        assert getattr(ev, name) == getattr(bc, name), name
    for hr in (0.3, 0.61, 0.936, 1.39):
        assert ev.hr_strength_saturating(hr, 0.217) == bc.hr_strength_saturating(hr, 0.217)
    for phase in (None, 0.5, 2.0, 4.0):
        assert ev.mechanism_category(phase) == bc.mechanism_category(phase)
    assert ev.gene_symbol("HLA-DRB1") == bc.gene_symbol("HLA-DRB1") and ev.mstr('a "b" \\ c') == bc.mstr('a "b" \\ c')
    assert ev.load_confidences() == bc.load_confidences()
    assert ev.read_k() == bc.saturation_k(json.loads(bc.SNAPSHOT.read_text(encoding="utf-8")))["k"]     # one k for every area
    assert ev.compound_symbol("ZOLEDRONIC ACID") == "ZoledronicAcid" and ev.compound_symbol("17-alpha estradiol") == "C17AlphaEstradiol"


def test_every_risk_area_is_a_pc_layer_disease_with_alis_names_and_a_pool(areas_doc, text):
    pc = PC.read_text(encoding="utf-8")
    diseases = {m.group(1) for m in re.finditer(r"^\(DiseaseText (\S+) ", pc, flags=re.M)}
    pooled = {a[1] for a in _atoms(text, "CandidateFor")} | {brp.CVD_ROOT}
    labels = {(a[1], json.loads(" ".join(a[2:]))) for a in _atoms(text, "DiseaseLabel")}
    symbols = [a["symbol"] for a in areas_doc["areas"]]
    assert len(symbols) == len(set(symbols)) == 36
    for a in areas_doc["areas"]:
        assert a["symbol"] in diseases, a["symbol"]
        assert a["symbol"] in pooled, a["symbol"]
        assert a["alis_names"] and all((a["symbol"], n) in labels for n in a["alis_names"])
        if a["symbol"] not in ("Falls", "Cancer"):
            assert a["roots"] and a["descriptors"] and a["terms"], a["symbol"]
            assert {r["id"] for r in a["roots"]} <= {d["id"] for d in a["descriptors"]}
        gone = {i for e in a["excluded"] for i in e["descriptors"]}
        assert not gone & {d["id"] for d in a["descriptors"]}
    # every disease the PC rows associate or list as a cause of death is a risk area (so no ALIS risk is uncovered)
    listed = {m.group(1) for m in re.finditer(r"^\(PC(?:AssociatedDisease|CauseOfDeath) \S+ \S+ (\S+)\)", pc, flags=re.M)}
    assert listed <= set(symbols), sorted(listed - set(symbols))
    hyper = next(a for a in areas_doc["areas"] if a["symbol"] == "Hypertension")
    assert "pulmonary arterial hypertension" in hyper["exclude_terms"] and "hypertension" in hyper["terms"]
    assert areas_doc["alis_disease_terms"]["commit"] and "Stroke" in areas_doc["alis_disease_terms"]["terms"]


def test_the_file_follows_the_contract(text):
    sources, problems = ar.effect_sources([(RISKS.name, text)])
    assert problems == []
    effects = [l for l in text.split("\n") if l.startswith("(Effect ")]
    assert len(sources) == len(effects) > 1000
    conf = ev.load_confidences()
    lines = text.split("\n")
    for i, line in enumerate(lines):
        if not line.startswith("(Effect "):
            continue
        m = re.match(r"\(Effect (\S+) (\S+) (Pos|Neg) \(stv ([0-9.]+) ([0-9.]+)\)\)$", line)
        assert m, line
        src = sources[f"{RISKS.name}:{i + 1}"]
        assert 0.0 <= float(m.group(4)) <= 1.0 and 0.0 < float(m.group(5)) < 1.0
        assert float(m.group(5)) == conf[src.category], line
    assert not re.search(r"^!", text, flags=re.M)                                 # facts only: nothing is evaluated on load
    # every atom is one line and balanced even for a reader that counts parentheses without reading strings (the ontology
    # inventory does): a label sentence cut mid-parenthesis must not swallow the atoms after it
    from ontology.inventory import iter_top_level
    atoms = [l for l in text.split("\n") if l.startswith("(")]
    assert all(l.count("(") == l.count(")") for l in atoms)
    assert len(list(iter_top_level(text))) == len(atoms)
    assert ev.mstr("1) first (cut") == '"1] first [cut"' and ev.mstr("ratio 0.61 (0.51-0.72)") == '"ratio 0.61 (0.51-0.72)"'


def test_no_link_is_stated_twice_and_every_candidate_has_a_record(text):
    cvd = CVD.read_text(encoding="utf-8")
    pair = re.compile(r"^\(Effect (\S+) (Gene_\S+) ", re.M)
    assert not set(pair.findall(text)) & set(pair.findall(cvd))
    direct = re.findall(r"^\(Effect (\S+) (\S+) (?:Pos|Neg) ", text, flags=re.M)
    keyed = [(a, b) for a, b in direct if b.startswith("Gene_")]
    assert len(keyed) == len(set(keyed))
    snapshot = json.loads(brp.SNAPSHOT.read_text(encoding="utf-8"))
    cvd_names = {c["name"] for c in json.loads(bc.SNAPSHOT.read_text(encoding="utf-8"))["candidates"]}
    cands = {a[2] for a in _atoms(text, "CandidateFor")}
    assert cands <= set(snapshot["compounds"]) | cvd_names
    assert all(ev.SYMBOL_RE.match(c) for c in cands)


def test_an_approval_names_two_sources_and_shares_one_evidence_id(text):
    approved = {(a[1], a[2]) for a in _atoms(text, "Approved")}
    assert len(approved) > 600
    refs = {(m.group(1), m.group(2)): (m.group(3), m.group(4))
            for m in re.finditer(r'^\(EffectSource (\S+) (\S+) (ChEMBLIndication|FDALabelIndication) "([^"]*)" ', text, flags=re.M)}
    assert set(refs) == approved                                                  # one indication link per approval
    for (comp, dis), (kind, ref) in refs.items():
        if kind == "ChEMBLIndication":                                            # ChEMBL AND a second source, both named
            assert ":phase4:" in ref and ("; MED-RT may_" in ref or ("; FDA set_id:" in ref and "; label: " in ref)), (comp, dis)
        else:
            assert ref.startswith("FDA set_id:")
    labelled = {(m.group(1), m.group(2)) for m in re.finditer(r'^\(ApprovedSource (\S+) (\S+) FDALabel "', text, flags=re.M)}
    assert labelled == {k for k, (kind, _) in refs.items() if kind == "FDALabelIndication"} == {("Colchine", "CoronaryHeartDisease"), ("Raloxifene", "Cancer")}
    ids: dict[tuple, set] = {}
    for m in re.finditer(r'^\(EvidenceId (\S+) (\S+) "([^"]*)"\)$', text, flags=re.M):
        ids.setdefault((m.group(1), m.group(2)), set()).add(m.group(3))
    units: dict[str, set] = {}
    for (comp, dis), (_, ref) in refs.items():
        mine = {i for i in ids[(comp, dis)] if i.endswith(":phase4") or i.startswith("FDA set_id:")}
        assert len(mine) == 1 and next(iter(mine)) in ref, (comp, dis)            # the id is written in the link's own reference
        units.setdefault(comp, set()).update(mine)
    assert all(len(u) <= 2 for u in units.values())                               # one approval source per compound (ChEMBL, or a label)
    excluded = _atoms(text, "CandidateExcluded")
    assert any("no second source confirms" in " ".join(e) for e in excluded) and ("Stroke", "Celecoxib") in {(e[1], e[2]) for e in excluded}
    assert ("AlzheimersDisease", "Florbetapir") in {(e[1], e[2]) for e in excluded}
    # the file stays lean: PeTTa's memory at load grows with the text, and the engine never reads provenance strings
    assert len(text) < 500_000 and max(len(l) for l in text.split("\n")) < 700
    assert sum(1 for l in ar.engine_text([("f", text)]).split("\n") if l.startswith(ar.PROVENANCE_HEADS)) == 0
    assert ar.engine_text([("f", text)]).count("\n") == text.count("\n")           # line numbers unchanged


def test_every_outcome_record_is_verified_and_fits_its_use(outcomes):
    records = outcomes["records"]
    assert len(records) >= 44
    for r in records:
        who = f"{r['compound']} {r['trial']}"
        assert r["verified"]["ok"] is True and r["verified"]["problems"] == [], who
        assert re.fullmatch(r"[0-9]{6,9}", r["pmid"]) and r["quote"] and r["diseases"], who
        assert brp.verify_numbers(r) == [], who                                   # the numbers are in the quote (offline re-check)
        if r["hr"] is None:
            assert r["use"] == "indication_floor", who
            continue
        lo, hi = r["ci95"]
        assert 0 < lo <= r["hr"] <= hi, who
        if r["use"] == "indication":
            assert hi < 1.0 and r["endpoint_role"] == "primary" and r["design"] in ev.RANDOMIZED_DESIGNS, who
        if r["use"] == "link":
            assert {"null": lo <= 1.0 <= hi, "harm": lo > 1.0 or r["hr"] > 1.0, "benefit": hi < 1.0}[r["direction"]], who
    areas = {d for r in records for d in r["diseases"]}
    assert {"Stroke", "ChronicKidneyDisease", "DiabetesMellitus", "Osteoporosis", "HipFracture", "Asthma", "ChronicLungDisease",
            "CognitiveImpairment", "Cancer", "PeripheralArterialDisease"} <= areas


def test_nulls_and_harms_are_filed_as_such(text):
    nulls = {(a[1], a[2]) for a in _atoms(text, "HumanNull")}
    assert {("Cholecalciferol", "Fracture"), ("Cholecalciferol", "Cancer"), ("Donepezil", "CognitiveImpairment"),
            ("Ramipril", "DiabetesMellitus"), ("Aspirin", "CognitiveImpairment")} <= nulls
    harm = set(re.findall(r"^\(Effect (\S+) (\S+) Pos \(stv 0\.5 0\.7\)\)$", text, flags=re.M))
    assert {("EstrogensConjugated", "Stroke"), ("EstrogensConjugated", "CognitiveImpairment"), ("Aspirin", "Cancer")} <= harm
    # 2026-12-06, with the per-area biomarker layer: the results that a glycaemic surrogate route is set against
    assert ("Semaglutide", "DiabeticRetinopathy") in harm                       # SUSTAIN-6: more retinopathy complications
    assert {("Sitagliptin", "CardiovascularDisease"), ("SaxagliptinAnhydrous", "CardiovascularDisease"),
            ("Linagliptin", "CardiovascularDisease"), ("Lixisenatide", "CardiovascularDisease"),
            ("InsulinGlargine", "CardiovascularDisease")} <= nulls              # the neutral cardiovascular outcome trials


def test_a_study_can_be_filed_at_the_cardiovascular_root_only_for_a_compound_outside_its_file(text, outcomes):
    """The cardiovascular root's pool and approvals are the cardiovascular file's. This builder adds to the root only a
    human outcome study of a compound that file does not hold; the compound joins the root's pool with the study as its
    reason, and gets no approval there."""
    root = {a[2] for a in _atoms(text, "CandidateFor") if a[1] == brp.CVD_ROOT}
    assert root == {"Sitagliptin", "SaxagliptinAnhydrous", "Linagliptin", "Lixisenatide", "InsulinGlargine"}
    assert not root & set(brp.cvd_facts()["candidates"])
    assert not [a for a in _atoms(text, "Approved") if a[2] == brp.CVD_ROOT]
    reasons = {a[2]: a[3] for a in _atoms(text, "CandidateReason") if a[1] == brp.CVD_ROOT}
    assert set(reasons) == root and all(r.startswith("HumanEvidence") for r in reasons.values())
    snapshot, areas_doc, cvd = brp.load(brp.SNAPSHOT), brp.load(brp.AREAS_JSON), brp.cvd_facts()
    sita = next(r for r in outcomes["records"] if r["compound"] == "Sitagliptin")
    def build(record: dict) -> None:
        brp.assemble_all(snapshot, {**outcomes, "records": [record]}, areas_doc, ev.load_confidences(), ev.read_k(), cvd)
    with pytest.raises(SystemExit, match="belongs in"):                         # metformin is a candidate of that file
        build({**sita, "compound": "Metformin"})
    with pytest.raises(SystemExit, match="only a study of its own"):            # no approval grade at the root from here
        build({**sita, "use": "indication_floor"})
    # the one trial of the six whose abstract gives no two-sided interval is named as not curated, not bent into a record
    assert not [r for r in outcomes["records"] if r["pmid"] == "23992602"]
    assert any("23992602" in x and "one-sided" in x for x in outcomes["not_curated"])


# ── on the real knowledge base ──────────────────────────────────────────────────

def _row_for(symbol: str):
    pc = json.loads((REPO / "data" / "atlas" / "pc_groups.json").read_text(encoding="utf-8"))
    for r in pc["rows"]:
        syms = [s for d in r["diseases"] for s in pc["disease_map"].get(d, {}).get("diseases", [])]
        if symbol in syms and r["risk_window"] in ("early", "late"):
            return r
    return None


@real_kb
def test_every_listed_risk_area_ranks_on_the_real_knowledge_base(areas_doc):
    ranked = 0
    for a in areas_doc["areas"]:
        row = _row_for(a["symbol"])
        if row is None:
            continue
        r = ar.rank({"disease": a["alis_names"][0], "sex": row["pc_group"][-1], "pc_groups": [row["pc_group"]],
                     "risk_window": row["risk_window"]})
        assert r["disease_symbol"] == a["symbol"], a["symbol"]
        assert r["engine"]["complete"] is True and r["engine"]["warnings"] == [], (a["symbol"], r["engine"]["warnings"][:2])
        assert len(r["items"]) + len(r["not_scored"]) >= 21, a["symbol"]
        assert all(it["origin"] == "curated" and it["explanation"]["bullets"] for it in r["items"])
        ranked += 1
    assert ranked >= 30


@real_kb
def test_subtype_evidence_never_moves_the_cardiovascular_root_and_trials_order_the_subtypes():
    root = ar.rank({"disease": "Cardiovascular disease including congestive cardiac failure", "sex": "M", "pc_groups": ["PC1M"],
                    "risk_window": "early"})
    scores = {it["name"]: it["score"] for it in root["items"]}
    # pinned from the cardiovascular build before the other risk areas existed (branch atlas-pln, cdce90b)
    for name, score in {"Rosuvastatin": 0.619, "Carvedilol": 0.565, "Ticagrelor": 0.37875235, "Captopril": 0.4188273,
                        "Evolocumab": 0.364055, "Valsartan": 0.3323262, "Ezetimibe": 0.19860246}.items():
        assert scores[name] == pytest.approx(score, abs=1e-3 if name in ("Rosuvastatin", "Carvedilol") else 1e-6), name
    hf = ar.rank({"disease": "Congestive cardiac failure", "sex": "M", "pc_groups": ["PC1M"]})
    top = [it["name"] for it in hf["items"][:5]]
    assert {"Carvedilol", "Metoprolol", "Spironolactone", "Dapagliflozin", "Empagliflozin"} == set(top)   # the heart-failure trials
    hf_scores = {it["name"]: it["score"] for it in hf["items"]}
    assert hf_scores["Atorvastatin"] == pytest.approx(0.425)                      # no heart-failure trial: the floor, not ASCOT
    # a subtype's protective side never exceeds the root's (the root also counts the subtype's links; its score can be
    # lower only through evidence the subtype request does not count, e.g. harmful animal lifespan results)
    root_prot = {it["name"]: (it["protective"] or {}).get("value", 0.0) for it in root["items"]}
    assert all((it["protective"] or {}).get("value", 0.0) <= root_prot[it["name"]] + 1e-9
               for it in hf["items"] if it["name"] in root_prot)


@real_kb
def test_trials_nulls_and_harms_decide_the_new_areas():
    ckd = ar.rank({"disease": "Chronic kidney disease", "sex": "M", "pc_groups": ["PC1M"], "risk_window": "early"})
    order = [it["name"] for it in ckd["items"]]
    assert order[:2] == ["Dapagliflozin", "Empagliflozin"]
    dapa = ckd["items"][0]
    assert "DAPA-CKD" in dapa["routes"][0]["evidence"][0]["reference"] and {"pmid": "32970396", "trial": "DAPA-CKD"} in dapa["explanation"]["sources"]
    dm = ar.rank({"disease": "Diabetes mellitus", "sex": "M", "pc_groups": ["PC1M"], "risk_window": "early"})
    items = {it["name"]: it for it in dm["items"]}
    assert [n["pmid"] for n in items["Nateglinide"]["human_nulls"]] == ["20228402"] and items["Nateglinide"]["human_nulls"][0]["applied"]
    assert items["Nateglinide"]["score"] < 0.425 < items["Metformin"]["score"]    # a null revises the approval's side down
    stroke = ar.rank({"disease": "Stroke", "sex": "M", "pc_groups": ["PC1M"], "risk_window": "early",
                      "candidates": ["conjugated estrogens", "warfarin sodium", "atorvastatin"]})
    by = {it["name"]: it for it in stroke["items"]}
    assert by["EstrogensConjugated"]["score"] < 0 and "human_trial_harm" in by["EstrogensConjugated"]["evidence_kinds"]
    assert by["Warfarin"]["score"] > by["Atorvastatin"]["score"] > 0
    assert [c["symbol"] for c in stroke["candidate_resolution"]] == ["EstrogensConjugated", "Warfarin", "Atorvastatin"]


def test_generic_hypertension_language_does_not_confirm_specific_approvals(text):
    assert "Lowering blood pressure reduces the risk of fatal and nonfatal cardiovascular" not in text
    assert "Lowering blood pressure lowers the risk of fatal and non-fatal cardiovascular" not in text
    assert "(Approved Ramipril Stroke)" not in text
    assert "(Approved Atorvastatin Stroke)" in text
    for target in ("AcuteMyocardialInfarction", "CoronaryHeartDisease"):
        assert f'(EvidenceId Valsartan {target} "PMID:11759645")' not in text
        assert f"(Effect Valsartan {target} " not in text
    assert '(EvidenceId Valsartan CongestiveHeartFailure "PMID:11759645")' in text
