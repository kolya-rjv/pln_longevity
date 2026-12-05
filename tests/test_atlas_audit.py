"""Audit mode of the atlas ranker and the layers under it (docs/atlas_pln/CONTRACT.md, "Audit mode").

What is pinned:

* names (core/atlas_names.py): a KB symbol, a ChEMBL name / synonym / salt form / id, a stated alias, a trailing salt
  word dropped, a DrugAge name; an ambiguous name and an unknown one stay unresolved; nothing is guessed;
* sources (core/atlas_sources.py): only the allowed hosts, the cache, the `off` and `cache` modes, the lookup budget, the
  ChEMBL name ladder, the registry reader's conditions, the label-sentence search (plural, negation, excluded terms);
* the plan (core/atlas_audit.py): which candidates are curated, which are in the KB outside the pool, which are looked up,
  and what is said when lookups are off or the name is unknown;
* end to end on the fixture KB with a mock transport (PeTTa): a compound the KB has no record of is scored from evidence
  built at request time BY THE SAME RULE (its score equals a curated candidate's with the same facts), an unknown name
  and a compound with nothing countable are `no_evidence_in_kb` with the reason, a risk area with no curated pool can be
  audited, and a plain `candidates` filter never looks anything up.

No test reaches the network: every Fetcher here has a mock transport or is off. No test calls a model.

    pytest tests/test_atlas_audit.py -q
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx
import pytest

REPO = Path(__file__).resolve().parent.parent
PLN_CHAT = REPO / "pln_chat"
if str(PLN_CHAT) not in sys.path:
    sys.path.insert(0, str(PLN_CHAT))

from core import atlas_audit as audit  # noqa: E402
from core import atlas_evidence as ev  # noqa: E402
from core import atlas_names as names  # noqa: E402
from core import atlas_ranker as ar  # noqa: E402
from core import atlas_sources as src  # noqa: E402
from core import pln_runner  # noqa: E402
from core.metta_runtime import PettaRuntime  # noqa: E402

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "atlas"
ROWS = FIXTURE / "atlas_drugage_rows.metta"
LABEL = "Cardiovascular disease including congestive cardiac failure"


def _real_petta_available() -> bool:
    try:
        return PettaRuntime().available()
    except Exception:
        return False


real_petta = pytest.mark.skipif(not _real_petta_available(), reason="PeTTa is not installed")


# ── a mock of the public sources ───────────────────────────────────────────────

MOLECULES = {
    "CHEMBL9001": {"molecule_chembl_id": "CHEMBL9001", "pref_name": "NEWDRUG", "max_phase": "4.0", "molecule_type": "Small molecule",
                   "molecule_hierarchy": {"parent_chembl_id": "CHEMBL9001"}, "withdrawn_flag": False, "therapeutic_flag": True,
                   "molecule_synonyms": [{"molecule_synonym": "Newdrugum"}], "atc_classifications": ["B01AC99"]},
    "CHEMBL9002": {"molecule_chembl_id": "CHEMBL9002", "pref_name": "NEWDRUG SODIUM", "max_phase": "4.0", "molecule_type": "Small molecule",
                   "molecule_hierarchy": {"parent_chembl_id": "CHEMBL9001"}, "withdrawn_flag": False, "therapeutic_flag": True,
                   "molecule_synonyms": [], "atc_classifications": []},
    "CHEMBL9003": {"molecule_chembl_id": "CHEMBL9003", "pref_name": "LABELONLY", "max_phase": "4.0", "molecule_type": "Small molecule",
                   "molecule_hierarchy": {"parent_chembl_id": "CHEMBL9003"}, "withdrawn_flag": False, "therapeutic_flag": True,
                   "molecule_synonyms": [], "atc_classifications": []},
    "CHEMBL9004": {"molecule_chembl_id": "CHEMBL9004", "pref_name": "WARNINGONLY", "max_phase": "4.0", "molecule_type": "Small molecule",
                   "molecule_hierarchy": {"parent_chembl_id": "CHEMBL9004"}, "withdrawn_flag": False, "therapeutic_flag": True,
                   "molecule_synonyms": [], "atc_classifications": []},
    "CHEMBL9005": {"molecule_chembl_id": "CHEMBL9005", "pref_name": "TRACERIUM", "max_phase": "4.0", "molecule_type": "Small molecule",
                   "molecule_hierarchy": {"parent_chembl_id": "CHEMBL9005"}, "withdrawn_flag": False, "therapeutic_flag": False,
                   "molecule_synonyms": [], "atc_classifications": ["V09AX01"]},
    "CHEMBL1487": {"molecule_chembl_id": "CHEMBL1487", "pref_name": "ATORVASTATIN", "max_phase": "4.0", "molecule_type": "Small molecule",
                   "molecule_hierarchy": {"parent_chembl_id": "CHEMBL1487"}, "withdrawn_flag": False, "therapeutic_flag": True,
                   "molecule_synonyms": [{"molecule_synonym": "Zarator"}], "atc_classifications": []},
}
STROKE_IND = {"drugind_id": 1, "mesh_id": "D020521", "mesh_heading": "Stroke", "efo_id": None, "efo_term": None, "max_phase_for_ind": "4.0"}
INDICATIONS = {"CHEMBL9001": [STROKE_IND], "CHEMBL9003": [dict(STROKE_IND, drugind_id=3)], "CHEMBL9004": [dict(STROKE_IND, drugind_id=4)],
               "CHEMBL9005": [dict(STROKE_IND, drugind_id=5)]}
MECHANISMS = {"CHEMBL9001": [{"action_type": "INHIBITOR", "direct_interaction": 1, "disease_efficacy": 1, "max_phase": 4, "mec_id": 77,
                              "mechanism_of_action": "Fixture kinase inhibitor", "molecule_chembl_id": "CHEMBL9001",
                              "parent_molecule_chembl_id": "CHEMBL9001", "target_chembl_id": "CHEMBL8001"}]}
MEDRT = {"NEWDRUG": [("may_prevent", "D002544", "Cerebral Infarction")]}
LABELS = {"LABELONLY": "LABELONLY is indicated to reduce the risk of strokes in adults with atrial fibrillation.",
          "WARNINGONLY": "WARNINGONLY is indicated for arthritis. It is not indicated to reduce the risk of stroke."}
TRIAL = {"protocolSection": {
    "identificationModule": {"nctId": "NCT00000001", "briefTitle": "Newdrug in stroke", "acronym": "NEWS"},
    "statusModule": {"overallStatus": "COMPLETED"},
    "designModule": {"studyType": "INTERVENTIONAL", "phases": ["PHASE3"], "designInfo": {"allocation": "RANDOMIZED"},
                     "enrollmentInfo": {"count": 4000}},
    "armsInterventionsModule": {"armGroups": [{"label": "Newdrug", "type": "EXPERIMENTAL", "interventionNames": ["Drug: Newdrug"]},
                                              {"label": "Placebo", "type": "PLACEBO_COMPARATOR", "interventionNames": ["Drug: Placebo"]}]},
    "referencesModule": {"references": [{"pmid": "123", "type": "RESULT"}, {"pmid": "9", "type": "DERIVED"}]}},
    "derivedSection": {"conditionBrowseModule": {"meshes": [{"id": "D020521", "term": "Stroke"}], "ancestors": [{"id": "D002561"}]}},
    "hasResults": True,
    "resultsSection": {"outcomeMeasuresModule": {"outcomeMeasures": [
        {"type": "PRIMARY", "title": "Time to first stroke", "groups": [{"id": "OG000", "title": "Newdrug 10 mg"}, {"id": "OG001", "title": "Placebo"}],
         "analyses": [{"groupIds": ["OG000", "OG001"], "paramType": "Hazard Ratio (HR)", "paramValue": "0.80", "ciPctValue": "95",
                       "ciLowerLimit": "0.70", "ciUpperLimit": "0.91", "nonInferiorityType": "SUPERIORITY"},
                      {"groupIds": ["OG000", "OG001"], "paramType": "Odds Ratio (OR)", "paramValue": "0.5", "ciPctValue": "95",
                       "ciLowerLimit": "0.4", "ciUpperLimit": "0.6"}]},
        {"type": "SECONDARY", "title": "Death", "groups": [{"id": "OG000", "title": "Newdrug 10 mg"}, {"id": "OG001", "title": "Placebo"}],
         "analyses": [{"groupIds": ["OG000", "OG001"], "paramType": "Hazard Ratio (HR)", "paramValue": "0.9", "ciPctValue": "95",
                       "ciLowerLimit": "0.8", "ciUpperLimit": "1.1"}]}]}}}


def handler(request: httpx.Request) -> httpx.Response:
    url, q = request.url, dict(request.url.params)
    host, path = url.host, url.path
    if host == "www.ebi.ac.uk":
        if path.endswith("/molecule.json"):
            if "pref_name__iexact" in q:
                hits = [m for m in MOLECULES.values() if (m["pref_name"] or "").casefold() == q["pref_name__iexact"].casefold()]
            elif "molecule_synonyms__molecule_synonym__iexact" in q:
                want = q["molecule_synonyms__molecule_synonym__iexact"].casefold()
                hits = [m for m in MOLECULES.values() if any(s["molecule_synonym"].casefold() == want for s in m["molecule_synonyms"])]
            else:
                hits = [MOLECULES[i] for i in q.get("molecule_chembl_id__in", "").split(",") if i in MOLECULES]
            return httpx.Response(200, json={"molecules": hits})
        if "/molecule/" in path:
            mid = path.rsplit("/", 1)[-1].removesuffix(".json")
            return httpx.Response(200, json=MOLECULES[mid]) if mid in MOLECULES else httpx.Response(404)
        if path.endswith("/molecule_form.json"):
            p = q["parent_chembl_id"]
            return httpx.Response(200, json={"molecule_forms": [{"molecule_chembl_id": m["molecule_chembl_id"]} for m in MOLECULES.values()
                                                                 if m["molecule_hierarchy"]["parent_chembl_id"] == p]})
        if path.endswith("/mechanism.json"):
            ids = q["molecule_chembl_id__in"].split(",")
            return httpx.Response(200, json={"mechanisms": [m for i in ids for m in MECHANISMS.get(i, [])]})
        if path.endswith("/drug_indication.json"):
            return httpx.Response(200, json={"drug_indications": INDICATIONS.get(q.get("parent_molecule_chembl_id"), []), "page_meta": {"next": None}})
        if path.endswith("/target.json"):
            return httpx.Response(200, json={"targets": [{"target_chembl_id": "CHEMBL8001", "pref_name": "Fixture kinase", "organism": "Homo sapiens",
                                                          "target_type": "SINGLE PROTEIN", "target_components": [{"accession": "P00001"}]}]})
    if host == "rest.uniprot.org":
        return httpx.Response(200, json={"results": [{"primaryAccession": "P00001", "genes": [{"geneName": {"value": "FIXK1"}}]}]})
    if host == "rxnav.nlm.nih.gov":
        uses = MEDRT.get(q["drugName"].upper(), [])
        return httpx.Response(200, json={"rxclassDrugInfoList": {"rxclassDrugInfo": [
            {"rela": r, "rxclassMinConceptItem": {"classId": m, "className": n}} for r, m, n in uses]}} if uses else {})
    if host == "api.fda.gov":
        name = q["search"].split('"')[1].upper()
        if name not in LABELS:
            return httpx.Response(404, json={"error": {"code": "NOT_FOUND"}})
        return httpx.Response(200, json={"results": [{"set_id": f"set-{name.lower()}", "effective_time": "20260101",
                                                      "indications_and_usage": [LABELS[name]],
                                                      "openfda": {"generic_name": [name], "brand_name": [name.title()]}}]})
    if host == "clinicaltrials.gov":
        return httpx.Response(200, json={"studies": [TRIAL] if q.get("query.intr", "").casefold() == "newdrug" else []})
    return httpx.Response(500)


def fetcher(mode: str = "online", **kw) -> src.Fetcher:
    return src.Fetcher(mode, transport=httpx.MockTransport(handler), cache={}, retries=0, **kw)


# ── names ───────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def index() -> names.NameIndex:
    return names.NameIndex.load(FIXTURE / "compound_names.json", kb_symbols={"IcosapentEthyl"}, drugage_source=ROWS)


@pytest.mark.parametrize("text, symbol, how", [
    ("Atorvastatin", "Atorvastatin", "kb_symbol"),
    ("atorvastatin", "Atorvastatin", "name"),
    ("LIPITOR", "Atorvastatin", "name"),
    ("atorvastatin calcium", "Atorvastatin", "salt_form"),
    ("Sortis", "Atorvastatin", "salt_form"),
    ("chembl393220", "Atorvastatin", "chembl_id"),
    ("sirolimus", "Rapamycin", "name"),
    ("warfarin potassium", "Warfarin", "salt_stripped"),
    ("  metformin   hydrochloride ", "Metformin", "salt_form"),
    ("Icosapent ethyl", "IcosapentEthyl", None),
])
def test_names_resolve_by_tables(index, text, symbol, how):
    r = index.resolve(text)
    assert r.symbol == symbol
    if how:
        assert r.how == how


def test_names_never_guess(index):
    assert index.resolve("atorvastatine").symbol is None                 # one letter off: no fuzzy match
    assert index.resolve("statin").symbol is None
    amb = index.resolve("twinname")
    assert amb.symbol is None and amb.how == "ambiguous" and set(amb.candidates) == {"Colchicine", "Metformin"}
    assert index.resolve("x" * 500).symbol is None
    assert names.strip_salt("calcium carbonate") == "calcium carbonate"   # the ion is the compound
    assert names.strip_salt("zoledronic acid anhydrous") == "zoledronic acid"
    assert names.strip_salt("metoprolol succinate") == "metoprolol"


def test_the_real_name_tables_resolve_what_alis_sends():
    """Over the committed tables: the forms ALIS's ChEMBL lookups produce (base names, salts), trade names, ids, DrugAge."""
    if not names.NAMES_JSON.is_file():
        pytest.skip("data/atlas/compound_names.json is not built")
    idx = names.NameIndex.load()
    for text, symbol in [("atorvastatin calcium", "Atorvastatin"), ("colchicine", "Colchine"), ("sirolimus", "Rapamycin"),
                         ("rapamycin", "Rapamycin"), ("zoledronic acid", "ZoledronicAcidAnhydrous"), ("CHEMBL1431", "Metformin"),
                         ("metoprolol succinate", "Metoprolol"), ("Farxiga", "Dapagliflozin"), ("alendronate sodium", "AlendronicAcid")]:
        assert idx.resolve(text, drugage=False).symbol == symbol, text
    assert idx.resolve("HMG-CoA reductase inhibitor", drugage=False).symbol is None


# ── sources ─────────────────────────────────────────────────────────────────────

def test_the_fetcher_talks_only_to_allowed_hosts_and_obeys_its_mode():
    f = fetcher()
    with pytest.raises(ValueError):
        f.get("https://example.org/x.json")
    with pytest.raises(ValueError):
        f.get("http://www.ebi.ac.uk/chembl/api/data/molecule.json")     # https only
    got = f.get(src.CHEMBL + "/molecule/CHEMBL9001.json")
    assert got["pref_name"] == "NEWDRUG" and f.fetched == 1
    f.get(src.CHEMBL + "/molecule/CHEMBL9001.json")
    assert f.fetched == 1 and f.log[-1]["cached"] is True              # the second read is the cache
    off = src.Fetcher("off", transport=httpx.MockTransport(handler), cache={})
    with pytest.raises(src.SourceUnavailable):
        off.get(src.CHEMBL + "/molecule/CHEMBL9001.json")
    cached = src.Fetcher("cache", transport=httpx.MockTransport(handler), cache=f.cache)
    assert cached.get(src.CHEMBL + "/molecule/CHEMBL9001.json")["pref_name"] == "NEWDRUG"
    with pytest.raises(src.SourceUnavailable):
        cached.get(src.CHEMBL + "/molecule/CHEMBL9003.json")


def test_the_lookup_budget_stops_further_lookups():
    now = [0.0]
    f = src.Fetcher("online", transport=httpx.MockTransport(handler), cache={}, budget_s=5.0, clock=lambda: now[0], retries=0)
    assert f.get(src.CHEMBL + "/molecule/CHEMBL9001.json")
    now[0] = 6.0
    with pytest.raises(src.SourceUnavailable, match="budget"):
        f.get(src.CHEMBL + "/molecule/CHEMBL9003.json")
    assert f.get(src.CHEMBL + "/molecule/CHEMBL9001.json")              # a cached answer costs nothing


def test_the_cache_directory_keeps_the_query_and_the_date(tmp_path):
    f = src.Fetcher("online", transport=httpx.MockTransport(handler), cache_dir=tmp_path)
    f.get(src.CHEMBL + "/molecule/CHEMBL9001.json")
    files = list(tmp_path.glob("*.json"))
    assert len(files) == 1
    entry = json.loads(files[0].read_text())
    assert entry["url"].endswith("CHEMBL9001.json") and entry["retrieved"] == src.today()
    again = src.Fetcher("cache", cache_dir=tmp_path)
    assert again.get(src.CHEMBL + "/molecule/CHEMBL9001.json")["pref_name"] == "NEWDRUG"


def test_chembl_names_are_found_by_id_preferred_name_synonym_and_salt_form():
    f = fetcher()
    assert src.chembl_find_molecule(f, "chembl9001")["matched_by"] == "chembl_id"
    assert src.chembl_find_molecule(f, "newdrug")["matched_by"] == "pref_name"
    assert src.chembl_find_molecule(f, "Newdrugum")["matched_by"] == "synonym"
    salt = src.chembl_find_molecule(f, "newdrug sodium")
    assert salt["molecule_chembl_id"] == "CHEMBL9001" and salt["matched_form"] == "CHEMBL9002"   # the parent of the salt
    assert src.chembl_find_molecule(f, "nothing at all") is None


def test_the_registry_reader_takes_only_placebo_controlled_primary_ratios():
    rows = src.ctgov_outcome_results(fetcher(), "Newdrug", "Stroke")
    assert [(r["nct"], r["measure"], r["ratio"], r["ci95"]) for r in rows] == [("NCT00000001", "hazard ratio", 0.8, [0.7, 0.91])]
    assert rows[0]["condition_mesh_ids"] == ["D020521"] and rows[0]["result_pmids"] == ["123"]
    assert src.ctgov_outcome_results(fetcher(), "Otherdrug", "Stroke") == []


def test_a_label_sentence_names_the_condition_without_a_negation_before_it():
    find = src.find_term_sentence
    assert find("X is indicated to reduce the risk of strokes.", ["stroke"])["term"] == "stroke"          # plural
    assert find("To treat chronic kidney disease.", ["chronic kidney diseases"]) is not None               # singular
    assert find("X is not indicated to reduce the risk of stroke.", ["stroke"]) is None
    assert find("Anemia due to chronic kidney disease in patients not on dialysis.", ["chronic kidney disease"]) is not None
    assert find("Treatment of pulmonary arterial hypertension.", ["hypertension"], ["pulmonary arterial hypertension"]) is None
    assert find("Treatment of hypertension.", ["hypertension"], ["pulmonary arterial hypertension"]) is not None
    assert find("Used after MI.", ["mi"]) is None                                                          # too short to search


# ── the evidence rules ──────────────────────────────────────────────────────────

AREA = ev.RiskArea("Stroke", ("Stroke",), ("D020521",), frozenset({"D020521", "D002544"}), "Stroke")
CONF = {"MultipleHumanTrials": 0.85, "SingleHumanTrial": 0.7, "InVitro": 0.35, "Epidemiological": 0.6}


def _rec(**kw):
    base = {"molecule_chembl_id": "CHEMBL1", "max_phase": 4.0, "mechanisms": [], "indications": [STROKE_IND], "medrt": [], "fda": []}
    return {**base, **kw}


def test_an_approval_needs_two_structured_sources():
    assert ev.approval(_rec(), AREA)[0] is None                                               # ChEMBL alone: a warning mention
    assert "no second source" in ev.approval(_rec(), AREA)[1]
    assert ev.approval(_rec(medrt=[{"rela": "may_prevent", "mesh_id": "D002544", "name": "Cerebral Infarction"}]), AREA)[0]
    assert ev.approval(_rec(fda=[{"area": "Stroke", "set_id": "s", "brand": "B", "quote": "reduce the risk of stroke"}]), AREA)[0]
    assert ev.approval(_rec(indications=[], medrt=[{"rela": "may_treat", "mesh_id": "D020521"}]), AREA)[0] is None   # MED-RT alone
    assert ev.approval(_rec(medrt=[{"rela": "may_treat", "mesh_id": "D999999"}]), AREA)[0] is None            # another condition
    label = {"compound": "X", "diseases": ["Stroke"], "use": "approval", "set_id": "abc", "brand": "B", "effective_time": "2026",
             "indication_quote": "to reduce the risk of stroke"}
    assert ev.approval(_rec(indications=[]), AREA, [label])[0]["kind"] == "FDALabel"
    assert ev.is_diagnostic({"therapeutic": False}) and ev.is_diagnostic({"atc": ["V09AX01"]})
    assert not ev.is_diagnostic({"atc": ["V03AE02"], "therapeutic": True}) and ev.is_diagnostic({"fda_classes": ["Radioactive Diagnostic Agent [EPC]"]})


def test_one_compound_assembles_to_the_contract_links():
    rec = _rec(mechanisms=MECHANISMS["CHEMBL9001"], medrt=[{"rela": "may_treat", "mesh_id": "D020521", "name": "Stroke"}])
    targets = {"CHEMBL8001": {"pref_name": "K", "organism": "Homo sapiens", "target_type": "SINGLE PROTEIN",
                              "components": [{"accession": "P00001", "hgnc_symbol": "FIXK1"}]}}
    trial = {"compound": "X", "diseases": ["Stroke"], "trial": "T", "pmid": "1", "design": "RandomizedControlledTrial", "use": "indication",
             "hr": 0.8, "ci95": [0.7, 0.9], "endpoint_role": "primary", "measure": "hazard ratio", "comparator_kind": "placebo"}
    a = ev.assemble_compound("X", rec, targets, [AREA], CONF, 0.217)
    by = {(e["from"], e["to"]): e for e in a["effects"]}
    assert by[("X", "Gene_FIXK1")]["sign"] == "Neg" and by[("X", "Gene_FIXK1")]["s"] == 0.9 and by[("X", "Gene_FIXK1")]["c"] == 0.85
    assert by[("X", "Stroke")]["s"] == ev.FLOOR and by[("X", "Stroke")]["c"] == 0.85 and by[("X", "Stroke")]["sign"] == "Neg"
    assert a["evidence_ids"] == [{"from": "X", "to": "Stroke", "id": "CHEMBL1:phase4"}]
    assert "CHEMBL1:phase4" in by[("X", "Stroke")]["ref"]                       # the unit is written in the link's reference
    graded = ev.assemble_compound("X", rec, targets, [AREA], CONF, 0.217, outcomes=[trial])
    link = next(e for e in graded["effects"] if e["to"] == "Stroke")
    assert link["s"] == pytest.approx(ev.hr_strength_saturating(0.8, 0.217)) and link["c"] == 0.85 and "PMID:1; T; RCT" in link["ref"]
    assert {x["id"] for x in graded["evidence_ids"]} == {"CHEMBL1:phase4", "PMID:1"}
    text = "\n".join(ev.render_evidence(graded))
    assert "(Approved X Stroke)" in text and '(EvidenceId X Stroke "PMID:1")' in text
    sources, problems = ar.effect_sources([("block", text)])
    assert problems == [] and len(sources) == 2                                # every Effect has its EffectSource sibling


def test_the_rules_refuse_what_the_sources_do_not_state():
    rec = _rec()                                                                # not approved: ChEMBL alone
    trial = {"compound": "X", "diseases": ["Stroke"], "trial": "T", "pmid": "1", "design": "RandomizedControlledTrial", "use": "indication",
             "hr": 0.8, "ci95": [0.7, 0.9], "endpoint_role": "primary", "measure": "hazard ratio", "comparator_kind": "placebo"}
    with pytest.raises(ev.EvidenceRuleError, match="not Approved"):
        ev.assemble_compound("X", rec, {}, [AREA], CONF, 0.217, outcomes=[trial])
    ok = _rec(medrt=[{"rela": "may_treat", "mesh_id": "D020521"}])
    with pytest.raises(ev.EvidenceRuleError, match="significant protective"):
        ev.assemble_compound("X", ok, {}, [AREA], CONF, 0.217, outcomes=[dict(trial, ci95=[0.7, 1.05])])
    with pytest.raises(ev.EvidenceRuleError, match="primary"):
        ev.assemble_compound("X", ok, {}, [AREA], CONF, 0.217, outcomes=[dict(trial, endpoint_role="secondary")])
    with pytest.raises(ev.EvidenceRuleError):
        ev.assemble_compound("Bad Symbol", ok, {}, [AREA], CONF, 0.217)
    null = dict(trial, use="link", direction="null", hr=1.0, ci95=[0.9, 1.1])
    harm = dict(trial, use="link", direction="harm", hr=1.4, ci95=[1.1, 1.8], pmid="2")
    a = ev.assemble_compound("X", rec, {}, [AREA], CONF, 0.217, outcomes=[null, harm])
    assert a["nulls"] == [{"compound": "X", "disease": "Stroke", "id": "1", "cat": "SingleHumanTrial", "kind": "PubMedRandomizedControlledTrial"}]
    assert [(e["sign"], e["c"]) for e in a["effects"]] == [("Pos", 0.7)]
    for weak in (dict(harm, endpoint_role="secondary"), dict(harm, combination=True), dict(harm, design="ObservationalCohort")):
        assert ev.study_strength(weak, 0.217) == ev.FLOOR                       # direction only
    assert ev.mstr('a "quoted" \\ thing\n(x)') == '"a \'quoted\' / thing (x)"'    # nothing breaks out of a MeTTa string


# ── the plan ────────────────────────────────────────────────────────────────────

def _blocks():
    return ar.read_stack(pln_runner.atlas_stack(FIXTURE))


def _plan(cands, disease="Stroke", **kw):
    kw.setdefault("fetcher", fetcher())
    return audit.plan(cands, disease, _blocks(), names_path=FIXTURE / "compound_names.json",
                      areas_path=FIXTURE / "risk_areas.json", drugage_source=ROWS, **kw)


def test_the_plan_says_where_each_candidate_stands():
    p = _plan(["atorvastatin calcium", "Lipitor", "colchicine", "newdrug sodium", "nothing at all", "twinname"])
    by = {v["input"]: v for v in p.verdicts}
    assert p.disease == "Stroke" and p.targets == ["Stroke"]
    assert by["atorvastatin calcium"]["origin"] == by["Lipitor"]["origin"] == "curated"
    assert by["colchicine"]["origin"] == "kb" and by["colchicine"]["symbol"] == "Colchicine"   # another pool's compound
    assert by["newdrug sodium"]["origin"] == "on_the_fly" and by["newdrug sodium"]["symbol"] == "Newdrug"
    assert by["nothing at all"]["symbol"] is None and "no source knows" in by["nothing at all"]["reason"]
    assert by["twinname"]["symbol"] is None and "more than one compound" in by["twinname"]["reason"]
    assert p.symbols == ["Atorvastatin", "Colchicine", "Newdrug"]               # two names of one compound: one item
    name, text = p.block
    assert name == audit.AUDIT_BLOCK
    assert "(CandidateFor Stroke Newdrug)" in text and "(CandidateFor Stroke Colchicine)" in text
    assert "(CandidateFor Stroke Atorvastatin)" not in text                       # already in the curated pool
    assert "(Approved Newdrug Stroke)" in text and "(Effect Newdrug Gene_FIXK1 Neg (stv 0.9 0.85))" in text
    assert "(Effect Newdrug Stroke Neg (stv 0.5 0.85))" in text                  # the floor: no hand-verified outcome record
    look = by["newdrug sodium"]["lookup"]
    assert look["chembl_id"] == "CHEMBL9001" and look["approved_for"] == ["Stroke"] and look["mechanism_links"] == 1
    assert [t["nct"] for t in look["registered_trials"]] == ["NCT00000001"] and "NOT scored" in look["registered_trials_note"]
    assert "NCT00000001" not in text                                              # a registered ratio is reported, never a link
    assert not any("!" in line[:1] for line in text.split("\n"))


def test_a_label_confirms_an_approval_and_a_warning_does_not():
    p = _plan(["labelonly", "warningonly", "tracerium"])
    by = {v["input"]: v for v in p.verdicts}
    assert by["labelonly"]["lookup"]["approved_for"] == ["Stroke"]
    assert by["warningonly"]["lookup"]["approved_for"] == [] and "no second source" in by["warningonly"]["lookup"]["not_approved"]["Stroke"]
    assert by["tracerium"]["lookup"]["approved_for"] == [] and any("diagnostic" in n for n in by["tracerium"]["lookup"]["notes"])


def test_lookups_off_or_capped_are_said_so():
    off = _plan(["newdrug", "Warfarin"], fetcher=fetcher("off"))
    by = {v["input"]: v for v in off.verdicts}
    assert by["newdrug"]["symbol"] is None and "lookups are off" in by["newdrug"]["reason"]
    assert by["Warfarin"]["origin"] == "curated" and off.block is None and off.info["lookup"] == "off"
    capped = _plan(["newdrug", "labelonly"], max_lookups=1)
    reasons = [v.get("reason") or "" for v in capped.verdicts]
    assert sum("lookup cap" in r for r in reasons) == 1 and capped.info["looked_up"] == 1
    plain = _plan(["newdrug", "Lipitor"], add_to_pool=False)                     # a plain filter: tables only
    assert plain.block is None and plain.symbols == ["Atorvastatin"] and "audit=true" in plain.verdicts[0]["reason"]


def test_the_disease_is_resolved_as_the_ranker_resolves_it():
    blocks = _blocks()
    assert audit.resolve_disease(blocks, "Stroke") == "Stroke"
    assert audit.resolve_disease(blocks, "cardiovascular disease, including congestive cardiac failure") == "CardiovascularDisease"
    assert audit.resolve_disease(blocks, "No Such Disease") is None
    assert audit.disease_targets(blocks, "CardiovascularDisease") == ["CardiovascularDisease", "CoronaryHeartDisease", "CongestiveHeartFailure"]


# ── end to end (PeTTa) ──────────────────────────────────────────────────────────

def _audit(cands, disease="Stroke", groups=("PC1M",), f=None, **kw):
    req = ar.AtlasRequest(disease, "M", tuple(groups), "early", candidates=tuple(cands), audit=True, **kw)
    return ar.rank_atlas(req, data_dir=FIXTURE, drugage_source=ROWS, fetcher=f or fetcher())


@real_petta
def test_an_audited_candidate_is_scored_by_the_same_rule_as_a_curated_one():
    r = _audit(["warfarin sodium", "newdrug", "atorvastatin calcium", "colchicine", "nothing at all"])
    items = {it["name"]: it for it in r["items"]}
    assert set(items) == {"Warfarin", "Newdrug", "Atorvastatin"}
    # the same facts (an approval link at the floor, MultipleHumanTrials), the same score: curated Warfarin, on-the-fly Newdrug
    assert items["Newdrug"]["score"] == pytest.approx(items["Warfarin"]["score"]) == pytest.approx(0.5 * 0.85)
    assert items["Newdrug"]["origin"] == "on_the_fly" and items["Warfarin"]["origin"] == "curated"
    assert items["Newdrug"]["section"] == "treatment" and items["Newdrug"]["approved"] is True
    assert items["Newdrug"]["routes"][0]["evidence"][0]["file"].startswith(audit.AUDIT_BLOCK + ":")
    assert any("built at request time" in b for b in items["Newdrug"]["explanation"]["bullets"])
    verdicts = {v["input"]: v for v in r["audit"]["candidates"]}
    assert verdicts["newdrug"]["status"] == "scored" and verdicts["newdrug"]["rank"] == items["Newdrug"]["rank"]
    assert verdicts["warfarin sodium"]["origin"] == "curated" and verdicts["warfarin sodium"]["match"] == "salt_form"
    assert verdicts["colchicine"]["status"] == "no_evidence_in_kb" and "Stroke" in verdicts["colchicine"]["reason"]
    assert verdicts["nothing at all"]["status"] == "no_evidence_in_kb" and "no source knows" in verdicts["nothing at all"]["reason"]
    unscored = {n["name"]: n for n in r["not_scored"]}
    assert unscored["Colchicine"]["status"] == unscored["nothing at all"]["status"] == "no_evidence_in_kb"
    assert unscored["nothing at all"]["explanation"]
    assert r["audit"]["statuses"] == {"scored": 3, "no_evidence_in_kb": 2, "derivation_failed": 0}
    assert r["engine"]["kb_version"] != r["engine"]["curated_kb_version"] and audit.AUDIT_BLOCK in r["engine"]["kb_files"]
    assert r["engine"]["complete"] is True and r["engine"]["warnings"] == []


@real_petta
def test_the_curated_ranking_does_not_depend_on_the_audit_block():
    plain = ar.rank_atlas(ar.AtlasRequest("Stroke", "M", ("PC1M",), "early"), data_dir=FIXTURE, drugage_source=ROWS)
    r = _audit(["Atorvastatin", "Warfarin", "Rapamycin", "newdrug"])
    base = {it["name"]: it["score"] for it in plain["items"]}
    assert {n: s for n, s in ((it["name"], it["score"]) for it in r["items"]) if n in base} == base
    assert r["engine"]["curated_kb_version"] == plain["engine"]["kb_version"]


@real_petta
def test_a_risk_area_with_no_curated_pool_can_be_audited():
    with pytest.raises(ar.AtlasError) as err:
        ar.rank_atlas(ar.AtlasRequest("CoronaryHeartDisease", "M", ("PC5M",), "early"), data_dir=FIXTURE, drugage_source=ROWS)
    assert err.value.code == "no_candidate_pool"
    r = _audit(["Atorvastatin", "nothing at all"], disease="CoronaryHeartDisease", groups=("PC5M",))
    assert r["disease_symbol"] == "CoronaryHeartDisease" and r["items"] == []   # its links end at the parent, which does not count
    assert {v["status"] for v in r["audit"]["candidates"]} == {"no_evidence_in_kb"}
    empty = _audit(["nothing at all"], disease="CoronaryHeartDisease", groups=("PC5M",))
    assert empty["items"] == [] and empty["not_scored"][0]["status"] == "no_evidence_in_kb"


@real_petta
def test_a_plain_candidate_filter_never_looks_anything_up():
    calls = []

    def counting(request):
        calls.append(str(request.url))
        return handler(request)

    f = src.Fetcher("online", transport=httpx.MockTransport(counting), cache={})
    req = ar.AtlasRequest("Stroke", "M", ("PC1M",), "early", candidates=("newdrug", "Lipitor"))
    r = ar.rank_atlas(req, data_dir=FIXTURE, drugage_source=ROWS, fetcher=f)
    assert calls == [] and [it["name"] for it in r["items"]] == ["Atorvastatin"] and "audit" not in r
    assert r["candidate_resolution"] == [{"input": "newdrug", "symbol": None, "match": "unresolved", "matched_name": None},
                                         {"input": "Lipitor", "symbol": "Atorvastatin", "match": "name", "matched_name": "Lipitor"}]


def test_the_http_model_carries_audit_and_the_settings_default_to_safe_values(monkeypatch):
    import api
    with pytest.raises(ar.AtlasError) as err:                                    # an audit request takes at most 100 names
        ar.AtlasRequest("Stroke", "M", ("PC1M",), "early", candidates=tuple(f"n{i}" for i in range(101)), audit=True).validate()
    assert err.value.code == "invalid_candidates" and "audit mode" in err.value.message
    ar.AtlasRequest("Stroke", "M", ("PC1M",), "early", candidates=tuple(f"n{i}" for i in range(101))).validate()
    req = api.AtlasRankRequest(disease="Stroke", sex="M", pc_groups=["PC1M"], candidates=["atorvastatin calcium"], audit=True)
    assert req.audit is True and api.AtlasRankRequest(disease="Stroke", sex="M", pc_groups=["PC1M"]).audit is False
    monkeypatch.setenv("ATLAS_AUDIT_LOOKUP", "nonsense")
    assert audit.lookup_mode() == "off"                                          # an unknown setting never means "online"
    monkeypatch.setenv("ATLAS_AUDIT_LOOKUP", "cache")
    assert audit.lookup_mode() == "cache" and audit.make_fetcher().mode == "cache"
    monkeypatch.delenv("ATLAS_AUDIT_LOOKUP")
    assert audit.lookup_mode() == "online"
    out = api.AtlasNotScoredOut(name="x", reason="r", status="no_evidence_in_kb", audit_inputs=["x"])
    assert out.status == "no_evidence_in_kb"
