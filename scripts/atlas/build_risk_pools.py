#!/usr/bin/env python3
"""Build the candidate pools and compound evidence of every LinAge2 risk area other than the cardiovascular root.

The cardiovascular pool is `atlas_compounds_cvd.metta` (scripts/atlas/build_compounds.py), hand-picked and unchanged.
This script covers the rest of the ALIS risk list with the same rules (`pln_chat/core/atlas_evidence.py`):

    areas    data/atlas/risk_areas.json     the risk areas: KB symbol, the names ALIS sends, the MeSH descriptor set
                                            (root descriptors and everything under them) and its vocabulary. ONLINE.
    fetch    data/atlas/compounds_risks.json  per risk area, every molecule ChEMBL files at phase 4 for a descriptor of
                                            the set, with its mechanisms, targets, MED-RT uses and FDA-label indication
                                            sentence; plus the cardiovascular pool's compounds, re-read the same way. ONLINE.
    verify   data/atlas/outcomes_risks.json   check every curated outcome record: its quote is in the PubMed abstract of
                                            its PMID and the ratio and interval are in the quote. ONLINE; stamps each record.
    render   atlas_compounds_risks.metta, data/atlas/compound_names.json   OFFLINE and deterministic: reads only the
                                            committed snapshots, sorts everything, writes no timestamp of its own.
    render --check                          exit 1 if a generated file differs from a fresh build

What this script DECIDES (the rules themselves are in core/atlas_evidence.py):

* The risk areas and their MeSH roots (`AREAS`): ALIS's own terminology table where it has one
  (chatbot-ALIS app/services/disease_terms.py, read as data), each deviation stated in the entry's note.
* The pool of a risk area: (a) every ChEMBL phase-4 molecule of its descriptor set that the approval rule confirms
  (MED-RT or the FDA label's indications section), that is not withdrawn and not a diagnostic product; (b) the
  cardiovascular build's geroprotector part (the same DrugAge / ITP compounds are candidates for every risk area); (c)
  a compound with a curated human outcome record for the area. A ChEMBL phase-4 molecule the rule does not confirm is
  listed with the reason (`excluded` in the snapshot), never silently dropped.
* A compound's symbol: the cardiovascular pool's symbol when it is the same ChEMBL parent, else the DrugAge build's name
  when `drugage_router.resolve_compounds` knows it, else CamelCase of the ChEMBL preferred name.
* Compound -> gene links are written here only for compounds the cardiovascular file does not hold (it already states
  the others'), so no link is stated twice.
* The cardiovascular subtypes (heart failure, coronary disease, ...): a cardiovascular-pool compound's verified landmark
  trial grades its link at the subtype the trial's population has (`CVD_RECORD_SUBTYPES`): the indication link where the
  compound is Approved there, else the trial's own link. At its other approved subtypes the link keeps the floor, bounded
  from above by that landmark ratio, so no subtype link outranks the measured root link merely by having no trial of its
  own. The study id is shared: a root request counts the trial once.

    python scripts/atlas/build_risk_pools.py areas  --alis-terms <disease_terms.py> --alis-commit <sha>
    python scripts/atlas/build_risk_pools.py fetch  [--cache-dir DIR] [--workers 6]
    python scripts/atlas/build_risk_pools.py verify
    python scripts/atlas/build_risk_pools.py render [--check]
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "pln_chat"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from core import atlas_evidence as ev          # noqa: E402
from core.atlas_names import norm_name, strip_salt   # noqa: E402
from core import atlas_sources as src          # noqa: E402

DATA = ROOT / "data" / "atlas"
AREAS_JSON = DATA / "risk_areas.json"
SNAPSHOT = DATA / "compounds_risks.json"
OUTCOMES = DATA / "outcomes_risks.json"
NAMES = DATA / "compound_names.json"
CVD_SNAPSHOT = DATA / "compounds_cvd.json"
TARGET = ROOT / "atlas_compounds_risks.metta"
CVD_ROOT = "CardiovascularDisease"

# ── the risk areas ──────────────────────────────────────────────────────────────────────────────────────────────
# symbol, the names ALIS sends (app/services/disease_terms.py keys and data/pc_chunks.py disease strings), root MeSH
# headings (closure: the descriptor and everything under it; "=Heading": that descriptor alone), excluded subtrees.
# `alis`: the disease_terms.py key the roots are taken from ("" = no ALIS entry: the roots are this file's choice).
AREAS: list[dict] = [
    {"symbol": "CardiovascularDisease", "alis": "Cardiovascular disease",
     "names": ["Cardiovascular disease including congestive cardiac failure", "Cardiovascular disease"],
     "roots": ["Cardiovascular Diseases"], "exclude": ["Cerebrovascular Disorders"], "trial_condition": "Cardiovascular Diseases",
     "note": "the cardiovascular build's own rule (a MeSH C14 descriptor, cerebrovascular excluded), not ALIS's three headings; "
             "its pool is atlas_compounds_cvd.metta, built by scripts/atlas/build_compounds.py"},
    {"symbol": "CoronaryHeartDisease", "alis": "Ischemic heart disease", "names": ["Ischemic heart disease"],
     "roots": ["Myocardial Ischemia"], "note": "ALIS: Myocardial Ischemia, Coronary Artery Disease (the second lies under the first)"},
    {"symbol": "AcuteMyocardialInfarction", "alis": "Acute myocardial infarction", "names": ["Acute myocardial infarction"],
     "roots": ["Myocardial Infarction"]},
    {"symbol": "Angina", "alis": "Angina", "names": ["Angina"], "roots": ["Angina Pectoris"]},
    {"symbol": "CongestiveHeartFailure", "alis": "Congestive cardiac failure", "names": ["Congestive cardiac failure"],
     "roots": ["Heart Failure"]},
    {"symbol": "PeripheralArterialDisease", "alis": "Peripheral arterial disease", "names": ["Peripheral arterial disease"],
     "roots": ["Peripheral Arterial Disease", "Intermittent Claudication"]},
    {"symbol": "Stroke", "alis": "Stroke", "names": ["Stroke"], "roots": ["Stroke"],
     "note": "ALIS: Stroke, Ischemic Stroke (the second lies under the first)"},
    {"symbol": "Hypertension", "alis": "Hypertension", "names": ["Hypertension"], "roots": ["Hypertension"],
     "exclude": ["Hypertension, Pulmonary", "Hypertension, Pregnancy-Induced", "Retinal Arterial Macroaneurysm",
                 "Persistent Fetal Circulation Syndrome"],
     "note": "systemic hypertension: pulmonary and pregnancy-induced hypertension are other conditions (ALIS excludes "
             "'pulmonary', 'ocular', 'portal', 'intracranial' label terms)"},
    {"symbol": "Hypercholesterolemia", "alis": "Hypercholesterolemia", "names": ["Hypercholesterolemia"],
     "roots": ["Hypercholesterolemia", "Hyperlipidemias"]},
    {"symbol": "Hyperlipidemia", "alis": "", "names": ["Hyperlipidemia"], "roots": ["Hyperlipidemias"],
     "note": "no ALIS entry; the table names it in two PC rows; the MeSH heading of the same name"},
    {"symbol": "DiabetesMellitus", "alis": "Diabetes mellitus",
     "names": ["Diabetes mellitus", "Diabetes mellitus and insulin use", "Insulin use"], "roots": ["Diabetes Mellitus, Type 2"]},
    {"symbol": "DiabeticComplications", "alis": "Diabetic complications", "names": ["Diabetic complications"],
     "roots": ["Diabetic Nephropathies", "Diabetic Neuropathies", "Diabetic Retinopathy"]},
    {"symbol": "DiabeticPeripheralNeuropathy", "alis": "Diabetic peripheral neuropathy", "names": ["Diabetic peripheral neuropathy"],
     "roots": ["Diabetic Neuropathies"]},
    {"symbol": "DiabeticRetinopathy", "alis": "Diabetic retinopathy", "names": ["Diabetic retinopathy"], "roots": ["Diabetic Retinopathy"]},
    {"symbol": "DiabeticFootUlcer", "alis": "Diabetic foot ulcers", "names": ["Diabetic foot ulcers"], "roots": ["Diabetic Foot"]},
    {"symbol": "Obesity", "alis": "Obesity", "names": ["Obesity"], "roots": ["Obesity"]},
    {"symbol": "ChronicKidneyDisease", "alis": "Chronic kidney disease", "names": ["Chronic kidney disease"],
     "roots": ["Renal Insufficiency, Chronic"]},
    {"symbol": "ChronicLungDisease", "alis": "Chronic lung disease",
     "names": ["Chronic lung disease", "Chronic lung diseases (asthma, chronic bronchitis, emphysema)"],
     "roots": ["Pulmonary Disease, Chronic Obstructive"],
     "note": "asthma, chronic bronchitis and emphysema are its subtypes in the PC layer, so a request for it also takes their pools"},
    {"symbol": "Asthma", "alis": "Asthma", "names": ["Asthma"], "roots": ["Asthma"]},
    {"symbol": "Emphysema", "alis": "Emphysema", "names": ["Emphysema"],
     "roots": ["Pulmonary Emphysema", "=Pulmonary Disease, Chronic Obstructive"],
     "note": "ALIS: Pulmonary Emphysema and COPD (a COPD indication covers emphysema; the COPD descriptor alone, not chronic bronchitis)"},
    {"symbol": "ChronicBronchitis", "alis": "Chronic bronchitis", "names": ["Chronic bronchitis"],
     "roots": ["Bronchitis, Chronic", "=Pulmonary Disease, Chronic Obstructive"]},
    {"symbol": "Pneumonia", "alis": "Pneumonia", "names": ["Pneumonia"], "roots": ["Pneumonia"],
     "exclude": ["COVID-19", "Pneumonia of Swine, Mycoplasmal", "Pneumonia of Calves, Enzootic"],
     "note": "ALIS: Pneumonia; Pneumonia, Pneumococcal. COVID-19 is filed under viral pneumonia in MeSH and left out here"},
    {"symbol": "CognitiveImpairment", "alis": "Cognitive impairment", "names": ["Cognitive impairment"],
     "roots": ["Cognitive Dysfunction", "Alzheimer Disease"]},
    {"symbol": "AlzheimersDisease", "alis": "Alzheimer's disease", "names": ["Alzheimer's disease"], "roots": ["Alzheimer Disease"]},
    {"symbol": "ChronicLiverDisease", "alis": "Chronic liver disease", "names": ["Chronic liver disease"],
     "roots": ["Non-alcoholic Fatty Liver Disease", "Liver Cirrhosis, Biliary"]},
    {"symbol": "Anemia", "alis": "Anemia", "names": ["Anemia"], "roots": ["=Anemia", "Anemia, Iron-Deficiency"],
     "note": "ALIS's two headings; the Anemia descriptor alone, because its MeSH subtree is the inherited and haemolytic "
             "anaemias (sickle cell, thalassaemia, aplastic), which the risk area does not mean"},
    {"symbol": "ThyroidDisease", "alis": "Thyroid disease", "names": ["Thyroid disease"], "roots": ["Hypothyroidism", "Hyperthyroidism"]},
    {"symbol": "Arthritis", "alis": "Arthritis", "names": ["Arthritis"], "roots": ["Osteoarthritis", "Arthritis, Rheumatoid"]},
    {"symbol": "Osteoporosis", "alis": "Osteoporosis", "names": ["Osteoporosis"], "roots": ["Osteoporosis"]},
    {"symbol": "HipFracture", "alis": "Hip fracture", "names": ["Hip fracture"], "roots": ["Hip Fractures", "Osteoporosis"],
     "note": "ALIS: Hip Fractures, Osteoporosis: no drug is labelled for a fracture site; an osteoporosis indication is fracture prevention"},
    {"symbol": "SpineFracture", "alis": "Spine fracture", "names": ["Spine fracture"], "roots": ["Spinal Fractures", "Osteoporosis"]},
    {"symbol": "WristFracture", "alis": "Wrist fracture", "names": ["Wrist fracture"], "roots": ["Wrist Fractures", "Osteoporosis"]},
    {"symbol": "Fracture", "alis": "", "names": ["Fracture"], "roots": ["Osteoporotic Fractures", "Osteoporosis"],
     "note": "no ALIS entry; the parent of the three fracture sites in the PC layer"},
    {"symbol": "VisualImpairment", "alis": "Visual impairment", "names": ["Visual impairment"],
     "roots": ["Macular Degeneration", "Glaucoma, Open-Angle", "Macular Edema"]},
    {"symbol": "Falls", "alis": "", "names": ["Falls"], "roots": [],
     "note": "no drug indication exists for falls (MeSH Accidental Falls is not a disease): the pool is the geroprotector part only"},
    {"symbol": "Cancer", "alis": "Cancer", "names": ["Cancer"], "roots": [], "trial_condition": "Cancer Prevention",
     "note": "ALIS lists no treatment heading for Cancer (prevention only): no MeSH root, so nothing is Approved from ChEMBL; "
             "risk-reduction approvals enter through curated FDA-label records"},
]
#: ALIS names with no risk area here, and why
UNMAPPED_ALIS = {"General Age-Related Decline": "not a disease of the LinAge2 table; ALIS gives it no MeSH heading (trial condition 'Aging')"}

#: The cardiovascular build's landmark records whose trial population is a subtype, read off each record's `population`
#: in data/atlas/compounds_cvd.json (the trial's own enrolment criterion). The record grades the compound's link at that
#: subtype (see `assemble_all`).
CVD_RECORD_SUBTYPES: dict[str, list[str]] = {
    "Candesartan_cilexetil": ["CongestiveHeartFailure"], "Carvedilol": ["CongestiveHeartFailure"],
    "Dapagliflozin": ["CongestiveHeartFailure"], "Empagliflozin": ["CongestiveHeartFailure"],
    "Enalapril": ["CongestiveHeartFailure"], "Ivabradine": ["CongestiveHeartFailure"],
    "Metoprolol": ["CongestiveHeartFailure"], "Nebivolol": ["CongestiveHeartFailure"],
    "Spironolactone": ["CongestiveHeartFailure"], "Valsartan": ["CongestiveHeartFailure"],
    "Alirocumab": ["CoronaryHeartDisease"], "Amlodipine": ["CoronaryHeartDisease"], "Clopidogrel": ["CoronaryHeartDisease"],
    "Ezetimibe": ["CoronaryHeartDisease"], "Simvastatin": ["CoronaryHeartDisease"], "Ticagrelor": ["CoronaryHeartDisease"],
    "Warfarin": ["CoronaryHeartDisease"], "Colchine": ["CoronaryHeartDisease"], "Captopril": ["CoronaryHeartDisease"],
    "Eplerenone": ["CoronaryHeartDisease"],
}
GEROPROTECTOR_PARTS = frozenset({"Geroprotector", "CardiovascularDrugClass"})
#: the subtypes of the cardiovascular root in the PC layer (atlas_linage2_pc.metta, Inheritance)
CVD_SUBTYPES = ("CoronaryHeartDisease", "AcuteMyocardialInfarction", "Angina", "CongestiveHeartFailure", "PeripheralArterialDisease")


def dump(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False, sort_keys=False) + "\n", encoding="utf-8")


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


# ── areas ───────────────────────────────────────────────────────────────────────────────────────────────────────

def read_alis_terms(path: Path) -> dict:
    """ALIS's DISEASE_TERMS as data: the dict literal and the literal passed to `.update(...)`, never executed."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out: dict = {}
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") == "DISEASE_TERMS":
            out.update(ast.literal_eval(node.value))
        elif isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "DISEASE_TERMS" for t in node.targets):
            out.update(ast.literal_eval(node.value))
        elif (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute)
              and node.value.func.attr == "update" and getattr(node.value.func.value, "id", "") == "DISEASE_TERMS"):
            out.update(ast.literal_eval(node.value.args[0]))
    return out


def build_areas(args) -> int:
    f = src.Fetcher("online", cache_dir=args.cache_dir, timeout_s=90, retries=4)
    alis = read_alis_terms(Path(args.alis_terms)) if args.alis_terms else (load(AREAS_JSON)["alis_disease_terms"]["terms"])
    areas = []
    for a in AREAS:
        roots, descriptors, terms, excluded, ex_terms = [], {}, set(), [], set()
        for raw in a.get("exclude", []):
            d = src.mesh_descriptor(f, raw)
            if d is None:
                raise SystemExit(f"{a['symbol']}: no MeSH descriptor {raw!r}")
            sub = src.mesh_descendants(f, d["id"])
            excluded.append({"id": d["id"], "heading": d["heading"], "descriptors": [x["id"] for x in sub]})
            ex_terms.update(src.mesh_terms(f, d["id"]))
        gone = {i for e in excluded for i in e["descriptors"]}
        for raw in a["roots"]:
            closure = not raw.startswith("=")
            d = src.mesh_descriptor(f, raw.lstrip("="))
            if d is None:
                raise SystemExit(f"{a['symbol']}: no MeSH descriptor {raw!r}")
            roots.append({"id": d["id"], "heading": d["heading"], "closure": closure})
            for x in src.mesh_descendants(f, d["id"], closure=closure):
                if x["id"] not in gone:
                    descriptors.setdefault(x["id"], {**x, "under": d["id"]})
            terms.update(src.mesh_terms(f, d["id"], closure=closure))
        alis_entry = alis.get(a["alis"]) if a["alis"] else None
        if a["alis"] and alis_entry is None:
            raise SystemExit(f"{a['symbol']}: ALIS has no disease_terms entry {a['alis']!r}")
        areas.append({
            "symbol": a["symbol"], "alis_names": a["names"], "alis_entry": a["alis"] or None,
            "alis_mesh_headings": (alis_entry or {}).get("mesh_headings"),
            "trial_condition": a.get("trial_condition") or (alis_entry or {}).get("trial_condition") or a["names"][0],
            "roots": roots, "excluded": excluded,
            "descriptors": [descriptors[k] for k in sorted(descriptors)],
            "terms": sorted(terms - ex_terms), "exclude_terms": sorted(ex_terms), "note": a.get("note")})
        print(f"{a['symbol']}: {len(roots)} root(s), {len(descriptors)} descriptor(s), {len(terms - ex_terms)} term(s)")
    data = {
        "schema": "atlas-risk-areas/1", "retrieved": src.today(),
        "sources": {
            "ALIS": f"rejuve-bio/chatbot-ALIS @ {args.alis_commit or load(AREAS_JSON)['alis_disease_terms']['commit']} "
                    "app/services/disease_terms.py (DISEASE_TERMS), read as data with ast.literal_eval, never executed",
            "MeSH": "NLM MeSH: descriptor lookup https://id.nlm.nih.gov/mesh/lookup/descriptor (exact heading); descendants "
                    "and terms from the SPARQL endpoint https://id.nlm.nih.gov/mesh/sparql (meshv:broaderDescriptor closure)",
            "PCLayer": "atlas_linage2_pc.metta (the disease symbols and their DiseaseText)"},
        "rule": "A risk area's descriptor set is its root descriptors and every descriptor under them in the MeSH tree (a root "
                "marked closure false counts alone), minus the excluded subtrees. `terms` is every MeSH term of the set, lower "
                "case, minus the excluded subtrees' terms: the vocabulary an FDA label's indications section is searched with.",
        "alis_disease_terms": {"commit": args.alis_commit or load(AREAS_JSON)["alis_disease_terms"]["commit"], "terms": alis},
        "unmapped_alis_names": UNMAPPED_ALIS,
        "areas": areas}
    dump(AREAS_JSON, data)
    print(f"wrote {AREAS_JSON.relative_to(ROOT)} ({len(areas)} risk areas)")
    return 0


# ── fetch ───────────────────────────────────────────────────────────────────────────────────────────────────────

def _trim(rec: dict, covered: set[str]) -> dict:
    """The record without what no rule reads: indications outside every risk area's descriptor set are counted, not kept."""
    kept = [i for i in rec["indications"] if i.get("mesh_id") in covered and float(i.get("max_phase_for_ind") or 0) >= 4]
    return {**rec, "indications": kept, "indications_total": len(rec["indications"]),
            "indications_note": "phase-4 indications inside a risk area's descriptor set only"}


def fetch_compound(f: src.Fetcher, parent_id: str, areas: list[dict], covered: set[str]) -> dict:
    rec = src.chembl_compound(f, parent_id)
    pref = rec.get("chembl_pref_name") or ""
    base = strip_salt(norm_name(pref))                 # "ZOLEDRONIC ACID ANHYDROUS" -> "zoledronic acid"
    names = list(dict.fromkeys(n for n in [pref, base if base != norm_name(pref) else None]
                               + [n for n in rec.get("synonyms") or []][:6] if n))
    medrt = src.medrt_uses(f, names)
    rec["medrt"] = medrt["uses"]
    rec["medrt_name"] = medrt["name"]
    hits = [a for a in areas if any(float(i.get("max_phase_for_ind") or 0) >= 4 and i.get("mesh_id") in a["ids"]
                                    for i in rec["indications"])]
    rec["fda"], rec["fda_classes"], rec["fda_labels_seen"], rec["fda_error"] = [], [], 0, None
    if hits:
        tried = list(dict.fromkeys(n for n in [pref, base, medrt["name"]] + names[1:3] if n))
        try:
            labels = src.fda_label_indications(f, tried[:4])
        except src.SourceUnavailable as exc:           # recorded, not fatal: the approval rule then has MED-RT only
            labels, rec["fda_error"] = [], str(exc)
        rec["fda_labels_seen"] = len(labels)
        rec["fda_classes"] = sorted({c for l in labels for c in l.get("pharm_class_epc") or []})
        for a in hits:
            for lab in labels:
                hit = src.find_term_sentence(lab["text"], a["terms"], a["exclude_terms"])
                if hit:
                    rec["fda"].append({"area": a["symbol"], "set_id": lab["set_id"], "brand": lab["brand"],
                                       "effective_time": lab["effective_time"], "term": hit["term"], "quote": hit["sentence"]})
                    break
    return _trim(rec, covered)


def build_fetch(args) -> int:
    from core.drugage_router import resolve_compounds
    from core.atlas_names import DRUGAGE_TABLE_METHODS
    areas_doc = load(AREAS_JSON)
    areas = [{"symbol": a["symbol"], "ids": {d["id"] for d in a["descriptors"]}, "terms": a["terms"],
              "exclude_terms": a["exclude_terms"]} for a in areas_doc["areas"]]
    covered = set().union(*(a["ids"] for a in areas))
    cvd = load(CVD_SNAPSHOT)
    f = src.Fetcher("online", cache_dir=args.cache_dir, timeout_s=30, retries=4)
    # the phase-4 molecules of every area (the cardiovascular root's pool is its own build's)
    phase4: dict[str, dict[str, list]] = {}
    for a in areas:
        if a["symbol"] == CVD_ROOT:
            continue
        phase4[a["symbol"]] = src.chembl_phase4_molecules(f, sorted(a["ids"])) if a["ids"] else {}
        print(f"{a['symbol']}: {len(phase4[a['symbol']])} phase-4 molecule(s) in ChEMBL", flush=True)
    cvd_ids = {name: rec["molecule_chembl_id"] for name, rec in cvd["chembl"].items()}
    parents = sorted(set(cvd_ids.values()) | {p for m in phase4.values() for p in m})
    print(f"{len(parents)} distinct molecules to read", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        recs = dict(zip(parents, pool.map(lambda p: fetch_compound(f, p, areas, covered), parents)))
    # symbols
    by_cvd = {v: k for k, v in cvd_ids.items()}
    symbols: dict[str, str] = {}
    resolution: dict[str, dict] = {}
    taken: set[str] = set(cvd_ids)
    for p in parents:
        rec = recs[p]
        if p in by_cvd:
            symbols[p] = by_cvd[p]
            resolution[p] = {"method": "cardiovascular_pool", "matched": by_cvd[p]}
            continue
        pref = rec.get("chembl_pref_name") or p
        res = resolve_compounds([pref.lower()])[0]
        matched = getattr(res, "matched", None) if getattr(res, "method", "") in DRUGAGE_TABLE_METHODS else None
        sym = matched or ev.compound_symbol(pref)
        if not sym or not ev.SYMBOL_RE.match(sym) or sym in taken:
            sym = f"{ev.compound_symbol(pref) or 'Compound'}_{p}"
        taken.add(sym)
        symbols[p] = sym
        resolution[p] = {"query": pref.lower(), "method": getattr(res, "method", None), "matched": matched,
                         "source": "pln_chat/core/drugage_router.py:resolve_compounds over the DrugAge build"}
    targets = src.chembl_targets(f, {m["target_chembl_id"] for r in recs.values() for m in r["mechanisms"] if m.get("target_chembl_id")})
    snapshot = {
        "schema": "atlas-compounds-risks/1", "retrieved": src.today(),
        "sources": {
            "ChEMBL": "EBI ChEMBL REST API (https://www.ebi.ac.uk/chembl/api/data): drug_indication by mesh_id at "
                      "max_phase_for_ind 4; molecule, molecule_form, mechanism, target",
            "UniProt": "UniProtKB REST search (https://rest.uniprot.org/uniprotkb/search): primary gene name of each target component",
            "MED-RT": "NLM RxClass (https://rxnav.nlm.nih.gov/REST/rxclass/class/byDrugName.json, relaSource MEDRT, relas "
                      "may_treat may_prevent): the diseases the drug may treat or prevent, as MeSH descriptors",
            "openFDA": "openFDA drug label API (https://api.fda.gov/drug/label.json, public, no key): indications_and_usage "
                       "of the single-ingredient labels of the generic name; the sentence naming a MeSH term of the risk area",
            "KB": "pln_chat/core/drugage_router.py:resolve_compounds over build/drugage_etl.metta (compound names)",
            "RiskAreas": "data/atlas/risk_areas.json"},
        "notes": ["Every phase-4 molecule ChEMBL files under a risk area's descriptor set is read; the approval rule "
                  "(core/atlas_evidence.py `approval`) decides which are Approved, and `render` lists the rest with the reason.",
                  "A compound record keeps only the phase-4 indications inside a risk area's descriptor set (indications_total "
                  "is how many ChEMBL lists)."],
        "phase4": {a: {symbols[p]: v for p, v in sorted(m.items(), key=lambda kv: symbols[kv[0]])} for a, m in sorted(phase4.items())},
        "compounds": {symbols[p]: {"symbol": symbols[p], "kb_resolution": resolution[p], "chembl": recs[p]}
                      for p in sorted(parents, key=lambda p: symbols[p])},
        "targets": {k: targets[k] for k in sorted(targets)},
        "queries": len(f.log), "fetched": f.fetched}
    dump(SNAPSHOT, snapshot)
    print(f"wrote {SNAPSHOT.relative_to(ROOT)}: {len(parents)} compounds, {len(targets)} targets, {f.fetched} requests")
    return 0


# ── verify (curated outcome records against PubMed) ─────────────────────────────────────────────────────────────

def _flat(text: str) -> str:
    return " ".join(text.split())


def verify_numbers(r: dict) -> list[str]:
    """The ratio and both interval bounds are written in the record's quote: as the stated forms when the abstract states
    the ratio another way (a percentage reduction), else as the numbers themselves, compared as numbers (0.70 is 0.7).
    Offline; `verify_record` adds the check of the quote against PubMed."""
    problems: list[str] = []
    if r.get("hr") is None:
        return problems
    quote = r["quote"].replace("\u00b7", ".")
    if r.get("stated_forms"):
        for s in r["stated_forms"]:
            if not re.search(rf"(?<![0-9.]){re.escape(str(s))}(?![0-9])", quote):
                problems.append(f"{s} is not written in the quote")
    else:
        written = {float(x) for x in re.findall(r"(?<![0-9.])[0-9]+\.[0-9]+(?![0-9])", quote)}
        for x in (r["hr"], r["ci95"][0], r["ci95"][1]):
            if float(x) not in written:
                problems.append(f"{x} is not written in the quote")
    return problems


def verify_record(f: src.Fetcher, r: dict) -> dict:
    """{"ok", "problems", "date"}: the quote is in the PubMed record of the PMID, and the ratio and both interval bounds
    are written in the quote (`verify_numbers`)."""
    problems = []
    abstract = _flat(src.pubmed_abstract(f, r["pmid"]))
    if _flat(r["quote"]) not in abstract:
        problems.append("the quote is not in the PubMed record")
    problems += verify_numbers(r)
    return {"ok": not problems, "problems": problems, "date": src.today(),
            "method": "NCBI efetch (db=pubmed, rettype=abstract, retmode=text): quote found verbatim (whitespace collapsed); "
                      "ratio and interval bounds found in the quote"}


def build_verify(args) -> int:
    doc = load(OUTCOMES)
    f = src.Fetcher("online", cache_dir=args.cache_dir, timeout_s=30, retries=4)
    bad = 0
    for r in doc["records"]:
        if not r.get("pmid"):
            continue
        r["verified"] = verify_record(f, r)
        if not r["verified"]["ok"]:
            bad += 1
            print(f"FAIL {r['compound']} {r['trial']} PMID {r['pmid']}: {'; '.join(r['verified']['problems'])}")
    dump(OUTCOMES, doc)
    print(f"{len(doc['records'])} record(s), {bad} failed")
    return 1 if bad else 0


# ── render ──────────────────────────────────────────────────────────────────────────────────────────────────────

def cvd_facts() -> dict:
    """What the cardiovascular build already states: its candidates, which are Approved, which compound -> gene pairs it
    links, and the landmark records that grade its indication links."""
    import build_compounds as bc
    snap = load(CVD_SNAPSHOT)
    a = bc.assemble(snap, bc.load_confidences())
    graded = {r["compound"]: r for r in snap["outcome_effects"]["records"] if r["use"] == "indication"}
    return {"snap": snap, "candidates": {c["name"]: c for c in a["candidates"]},
            "approved": {x["compound"] for x in a["approved"]},
            "gene_pairs": {(e["from"], e["to"]) for e in a["effects"] if e["layer"] == "compound_gene"},
            "linked_compounds": {e["from"] for e in a["effects"] if e["layer"] == "compound_gene"},
            "graded": graded, "display": {d["symbol"]: d["display"] for d in a["display"]},
            "principal": snap.get("complex_principal_subunits") or {}}


def display_name(pref: str) -> str:
    return pref[:1].upper() + pref[1:].lower() if pref else pref


def assemble_all(snapshot: dict, outcomes: dict, areas_doc: dict, conf: dict, k: float, cvd: dict) -> dict:
    areas = ev.load_risk_areas(AREAS_JSON)
    order = [a["symbol"] for a in areas_doc["areas"] if a["symbol"] != CVD_ROOT]
    comps = snapshot["compounds"]
    records = [dict(r) for r in outcomes.get("records", [])]
    labels = outcomes.get("fda_labels", [])
    # The cardiovascular landmark records, at the subtypes. A record grades a subtype link only where its trial's
    # population IS that subtype (CVD_RECORD_SUBTYPES): as the indication link's grade where the compound is Approved
    # there, else as the trial's own link. At every other cardiovascular subtype the compound is Approved for, the link
    # keeps the floor, bounded from above by the same record (`indication_ceiling`): an assumed typical effect never
    # outranks the compound's own measured cardiovascular effect, so a root request reads the measured link. The study
    # id is shared, so the root counts the trial once.
    subtypes_of_root = [s for s in order if s in CVD_SUBTYPES]
    for name, r in sorted(cvd["graded"].items()):
        mine = [l for l in labels if l["compound"] == name]
        own = {d for x in outcomes.get("records", []) if x["compound"] == name and x["use"] == "indication" for d in x["diseases"]}
        approved_at = [s for s in subtypes_of_root
                       if s not in own and name in comps and ev.approval(comps[name]["chembl"], areas[s], mine)[0] is not None]
        mapped = CVD_RECORD_SUBTYPES.get(name, [])
        graded_at = [s for s in approved_at if s in mapped]
        if graded_at:
            records.append({**r, "diseases": graded_at, "use": "indication", "from_cvd_snapshot": True})
        # Do not transfer a parent trial to an endpoint explicitly excluded in the source audit.
        excluded_bounds = set(r.get("exclude_ceiling_for", ()))
        if excluded_bounds and (not r.get("exclusion_reason") or not excluded_bounds <= set(subtypes_of_root)):
            raise ValueError(f"{name}: a ceiling exclusion needs known subtypes and a reason")
        bounded_at = [s for s in approved_at if s not in mapped and s not in excluded_bounds]
        if bounded_at:
            records.append({**r, "diseases": bounded_at, "use": "indication_ceiling", "from_cvd_snapshot": True})
        rest = [s for s in mapped if s not in approved_at and s not in own]
        if rest:
            records.append({**r, "diseases": rest, "use": "link", "direction": "benefit", "from_cvd_snapshot": True})
    for name in CVD_RECORD_SUBTYPES:
        if name not in cvd["graded"]:
            raise SystemExit(f"CVD_RECORD_SUBTYPES names {name}, which has no grading record in the cardiovascular snapshot")
    by_compound: dict[str, list] = {}
    for r in records:
        by_compound.setdefault(r["compound"], []).append(r)
    labels_by: dict[str, list] = {}
    for l in labels:
        labels_by.setdefault(l["compound"], []).append(l)
    gero = sorted(n for n, c in cvd["candidates"].items() if c["part"] in GEROPROTECTOR_PARTS)

    pools: dict[str, list[dict]] = {a: [] for a in [*order, CVD_ROOT]}
    excluded: dict[str, list[dict]] = {a: [] for a in order}
    out = {"effects": [], "approved": [], "nulls": [], "evidence_ids": [], "not_linked_mech": []}
    display: dict[str, str] = {}
    used: set[str] = set()
    # which areas each compound is a candidate of
    cand_areas: dict[str, list[str]] = {}
    reasons: dict[tuple[str, str], tuple[str, str]] = {}
    for area in order:
        for sym in sorted(snapshot["phase4"].get(area, {})):
            rec = comps[sym]["chembl"]
            if rec.get("withdrawn"):
                excluded[area].append({"compound": sym, "why": "ChEMBL flags the molecule as withdrawn"})
                continue
            if ev.is_diagnostic(rec):
                excluded[area].append({"compound": sym, "why": "not a treatment (ChEMBL therapeutic flag false, or a diagnostic / contrast product)"})
                continue
            ap, why = ev.approval(rec, areas[area], labels_by.get(sym, ()))
            if ap is None:
                excluded[area].append({"compound": sym, "why": why})
                continue
            cand_areas.setdefault(sym, []).append(area)
            reasons[(area, sym)] = ("ApprovedDrug", None)
        for l in labels:
            if l.get("use") == "approval" and area in (l.get("diseases") or ()) and (area, l["compound"]) not in reasons:
                cand_areas.setdefault(l["compound"], []).append(area)
                reasons[(area, l["compound"])] = ("ApprovedDrug", None)
        for r in records:
            if area in (r.get("diseases") or ()) and r["use"] == "link" and (area, r["compound"]) not in reasons:
                cand_areas.setdefault(r["compound"], []).append(area)
                reasons[(area, r["compound"])] = ("HumanEvidence", f"a human outcome study of it for the risk area ({ev.study_id(r)})")
        for sym in gero:
            if (area, sym) not in reasons:
                cand_areas.setdefault(sym, []).append(area)
                reasons[(area, sym)] = ("Geroprotector", None)
    # The cardiovascular root's pool and approvals are the cardiovascular file's. One thing is filed at the root here: a
    # human outcome study (use 'link') of a compound that file does not hold, such as the neutral cardiovascular outcome
    # trial of a glucose-lowering drug. The compound joins the root's pool with that study as its reason (2026-12-06).
    for r in records:
        if CVD_ROOT in (r.get("diseases") or ()) and not r.get("from_cvd_snapshot"):
            sym = r["compound"]
            if r["use"] != "link":
                raise SystemExit(f"{sym} {ev.study_id(r)}: only a study of its own (use 'link') is filed at {CVD_ROOT} here")
            if sym in cvd["candidates"]:
                raise SystemExit(f"{sym}: a candidate of the cardiovascular file; its cardiovascular evidence belongs in "
                                 f"data/atlas/compounds_cvd.json")
            if (CVD_ROOT, sym) not in reasons:
                cand_areas.setdefault(sym, []).append(CVD_ROOT)
                reasons[(CVD_ROOT, sym)] = ("HumanEvidence", f"a human outcome study of it for the risk area ({ev.study_id(r)})")
    unknown = sorted(s for s in cand_areas if s not in comps and s not in cvd["candidates"])
    if unknown:
        raise SystemExit(f"candidates with no compound record: {', '.join(unknown)} (add them to the fetch)")
    for sym in sorted(cand_areas):
        rec = comps[sym]["chembl"] if sym in comps else None
        mine = [areas[a] for a in [*order, CVD_ROOT] if a in cand_areas[sym]]
        a = ev.assemble_compound(sym, rec, snapshot["targets"], mine, conf, k, outcomes=by_compound.get(sym, ()),
                                 labels=labels_by.get(sym, ()), principal_subunits=cvd["principal"],
                                 gene_links=sym not in cvd["candidates"])
        if any(x["disease"] == CVD_ROOT for x in a["approved"]):
            raise SystemExit(f"{sym}: the approval rule holds for {CVD_ROOT}, whose approvals are the cardiovascular file's; "
                             f"add the compound there instead of filing a study at the root here")
        for key in out:
            out[key] += a[key]
        used.add(sym)
        for area in cand_areas[sym]:
            part, why = reasons[(area, sym)]
            pools[area].append({"disease": area, "name": sym, "part": part, "why": why})
        if sym not in cvd["candidates"] and rec is not None:
            shown = display_name(rec.get("chembl_pref_name") or sym)
            if shown != sym:
                display[sym] = shown
    # the cardiovascular root's own links join the same evidence units (its file states the links; the ids are added here)
    units: dict[str, set] = {}
    for x in out["evidence_ids"]:
        if x["id"].endswith(":phase4") or x["id"].startswith("FDA set_id:"):
            units.setdefault(x["from"], set()).add(x["id"])
    linked = {e["from"] for e in out["effects"] if e["layer"] == "compound_disease"}
    for sym in sorted(used & cvd["approved"]):
        for unit in sorted(units.get(sym, ())):
            out["evidence_ids"].append({"from": sym, "to": CVD_ROOT, "id": unit})
        g = cvd["graded"].get(sym)
        if g is not None and sym in linked:
            out["evidence_ids"].append({"from": sym, "to": CVD_ROOT, "id": f"PMID:{g['pmid']}"})
    labels_used = [l for l in labels if l.get("use") == "approval"]
    return {"order": order, "pools": pools, "excluded": excluded, "evidence": out, "display": display, "records": records,
            "labels": labels_used, "gero": gero}


def render(snapshot: dict, outcomes: dict, areas_doc: dict, conf: dict, k: float, cvd: dict) -> str:
    a = assemble_all(snapshot, outcomes, areas_doc, conf, k, cvd)
    cats = ["AnimalStudies_Replicated", "Epidemiological", "InVitro", "MultipleHumanTrials", "SingleHumanTrial"]
    out = [
        ";; atlas_compounds_risks.metta",
        ";; GENERATED by scripts/atlas/build_risk_pools.py from data/atlas/risk_areas.json, compounds_risks.json and",
        ";; outcomes_risks.json -- do not edit by hand.",
        ";; Regenerate:  python scripts/atlas/build_risk_pools.py render      Check:  ... render --check",
        ";;",
        ";; The candidate pools and compound evidence of every LinAge2 risk area other than the cardiovascular root",
        ";; (atlas_compounds_cvd.metta), by the same rules (pln_chat/core/atlas_evidence.py). Sources:",
    ]
    for key in sorted(snapshot["sources"]):
        out.append(f";;   {key}: {snapshot['sources'][key]}")
    out += [
        f";; Snapshots retrieved: risk areas {areas_doc['retrieved']}, compounds {snapshot['retrieved']}, outcome records "
        f"{outcomes.get('retrieved')}.",
        ";;",
        ";; Own stack only (pln_runner.ATLAS_DATA_FILES). Non-chaining facts: DiseaseLabel, CandidateFor, CandidateReason,",
        ";;   DisplayName, Approved, ApprovedSource, EvidenceId, HumanNull, MechanismNotLinked, CandidateExcluded.",
        ";; Kept short on purpose (PeTTa's memory at load grows with the text it parses): a candidate's reason is written only",
        ";;   where no other fact states it (an approved drug has its Approved fact, a geroprotector the cardiovascular pool's",
        ";;   CandidateReason); a ChEMBL approval's sources are in the EffectSource reference of its indication link (the",
        ";;   ChEMBL id and descriptors, then the MED-RT relation or the FDA label's set id and sentence), and ApprovedSource",
        ";;   is written only for a curated label approval.",
        ";; Chaining links: (Effect <from> <to> <Pos|Neg> (stv s c)), each followed by its EffectSource.",
        ";;",
        ";; Truth values: confidence = (evidence-confidence <Category>) of epistemic_calibration.metta ("
        + ", ".join(f"{c} {conf[c]}" for c in cats) + ").",
        ";;   Compound -> Gene: as the cardiovascular file (ChEMBL action type -> sign; s 0.9 direct / 0.7 indirect; tier by",
        ";;     max phase). Written here only for compounds that file does not hold.",
        ";;   Approved: a ChEMBL phase-4 indication whose MeSH descriptor is in the risk area's set (risk_areas.json),",
        ";;     confirmed by NLM MED-RT (may_treat / may_prevent in the set) or by the indications section of the FDA label",
        ";;     naming a MeSH term of the set; or a curated FDA-label record. ChEMBL alone is not taken (its label text",
        ";;     mining also files a disease named in a warning).",
        ";;   Compound -> Disease: the approved indication, Neg, MultipleHumanTrials; s = the floor 0.5, or",
        f";;     (hr->strength-saturating ratio k) with the cardiovascular file's k = {ev.num(k)} when a hand-verified outcome",
        ";;     record grades it (a randomized primary endpoint, interval below 1; PMID and ratio in the EffectSource).",
        ";;     A human study of a compound not approved for the disease: its own link at its design's tier, s by the same",
        ";;     rule; a reported null is a HumanNull fact and no link.",
        ";;   (EvidenceId <C> <D> \"Approval:<ChEMBL id>\"): every approval link of one compound is one piece of evidence,",
        ";;     however many disease nodes it is filed under; a trial-graded link also carries its study id. The",
        ";;     cardiovascular root's links get the same ids here, so a root request counts an approval once.",
        "",
        ";; ================================================================",
        ";; 0. Risk-area labels (the names ALIS sends)",
        ";; ================================================================",
    ]
    for area in areas_doc["areas"]:
        for name in area["alis_names"]:
            out.append(f"(DiseaseLabel {area['symbol']} {ev.mstr(name)})")
    out.append("")
    for area in a["order"]:
        pool = sorted(a["pools"][area], key=lambda c: c["name"])
        out += [";; ================================================================",
                f";; Pool: {area} ({len(pool)} candidates; "
                f"{sum(1 for c in pool if c['part'] == 'ApprovedDrug')} approved, "
                f"{sum(1 for c in pool if c['part'] == 'HumanEvidence')} with a human outcome study only, "
                f"{sum(1 for c in pool if c['part'] == 'Geroprotector')} geroprotectors)",
                ";; ================================================================"]
        out += ev.render_evidence({"approved": [], "effects": [], "evidence_ids": [], "nulls": [], "not_linked_mech": []},
                                  candidates=pool)
        for x in sorted(a["excluded"][area], key=lambda x: x["compound"]):
            out.append(f"(CandidateExcluded {area} {x['compound']} {ev.mstr(x['why'])})")
        out.append("")
    root_pool = sorted(a["pools"][CVD_ROOT], key=lambda c: c["name"])
    if root_pool:
        out += [";; ================================================================",
                f";; Pool: {CVD_ROOT}, additions to the cardiovascular file's pool ({len(root_pool)} candidates with a human",
                ";; outcome study only: a study of a compound that file does not hold, filed at the root)",
                ";; ================================================================"]
        out += ev.render_evidence({"approved": [], "effects": [], "evidence_ids": [], "nulls": [], "not_linked_mech": []},
                                  candidates=root_pool)
        out.append("")
    out += [";; ================================================================",
            ";; Display names, approvals, links, evidence ids, nulls",
            ";; ================================================================"]
    out += ev.render_evidence(a["evidence"], display=[{"symbol": s, "display": d} for s, d in sorted(a["display"].items())])
    out.append("")
    return "\n".join(out)


def name_index(snapshot: dict, cvd: dict) -> dict:
    """data/atlas/compound_names.json: every way the sources name a compound of the knowledge base -> its symbol."""
    entries = []
    for sym in sorted(set(snapshot["compounds"]) | set(cvd["candidates"])):
        rec = (snapshot["compounds"].get(sym) or {}).get("chembl") or {}
        names = {sym, cvd["display"].get(sym) or ""}
        if rec.get("chembl_pref_name"):
            names.add(rec["chembl_pref_name"])
        names.update(rec.get("synonyms") or [])
        salts = set()
        for fid, fn in sorted((rec.get("form_names") or {}).items()):
            if fn.get("pref_name"):
                salts.add(fn["pref_name"])
            salts.update(fn.get("synonyms") or [])
        ids = sorted(set(rec.get("forms") or []) | ({rec["molecule_chembl_id"]} if rec.get("molecule_chembl_id") else set()))
        entries.append({"symbol": sym, "chembl_id": rec.get("molecule_chembl_id"), "chembl_ids": ids,
                        "names": sorted(n for n in names if n), "salt_form_names": sorted(salts - names)})
    return {"schema": "atlas-compound-names/1",
            "source": "generated by scripts/atlas/build_risk_pools.py render from data/atlas/compounds_risks.json (ChEMBL preferred "
                      "names, synonyms, salt and other forms, ChEMBL ids) and the cardiovascular snapshot's display names",
            "aliases": [{"name": "rapamycin", "symbol": "Rapamycin", "why": "ChEMBL's preferred name is sirolimus; DrugAge and the KB say rapamycin"},
                        {"name": "colchicine", "symbol": "Colchine", "why": "Colchine is DrugAge's spelling, kept as the KB symbol"}],
            "compounds": entries}


def build_render(args) -> int:
    snapshot, outcomes, areas_doc = load(SNAPSHOT), load(OUTCOMES), load(AREAS_JSON)
    cvd = cvd_facts()
    conf = ev.load_confidences()
    text = render(snapshot, outcomes, areas_doc, conf, ev.read_k(), cvd)
    names = json.dumps(name_index(snapshot, cvd), indent=1, ensure_ascii=False) + "\n"
    if args.check:
        same = (TARGET.exists() and TARGET.read_text(encoding="utf-8") == text
                and NAMES.exists() and NAMES.read_text(encoding="utf-8") == names)
        print("up to date" if same else "a generated file differs from a fresh build")
        return 0 if same else 1
    TARGET.write_text(text, encoding="utf-8")
    NAMES.write_text(names, encoding="utf-8")
    print(f"wrote {TARGET.relative_to(ROOT)} ({text.count(chr(10))} lines) and {NAMES.relative_to(ROOT)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("areas", "fetch", "verify", "render"):
        p = sub.add_parser(name)
        p.add_argument("--cache-dir", default=None, help="keep every source answer here (re-runs then read the cache)")
        if name == "areas":
            p.add_argument("--alis-terms", default=None, help="chatbot-ALIS app/services/disease_terms.py (read as data)")
            p.add_argument("--alis-commit", default=None)
        if name == "fetch":
            p.add_argument("--workers", type=int, default=6)
        if name == "render":
            p.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    return {"areas": build_areas, "fetch": build_fetch, "verify": build_verify, "render": build_render}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
