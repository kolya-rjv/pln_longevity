"""Patient safety findings of the atlas ranker (POST /atlas/rank with a `patient` block; docs/atlas_pln/CONTRACT.md,
"Patient safety").

What it is for
--------------
ALIS's atlas checks safety at the LIST level: a drug MED-RT contraindicates with the risk area's own disease is dropped,
a withdrawn drug is dropped, and an FDA boxed-warning title is shown (chatbot-ALIS `atlas_v2.py`, `rxclass_service.py`,
`openfda_service.py`). Nothing there reads the patient. This layer adds what only a patient makes checkable: the
patient's OTHER conditions, current medications, kidney and liver labs, potassium, age, pregnancy and breastfeeding,
against each ranked or audited candidate. A finding is not a filter: it is PLN evidence on the candidate's harmful side
(a truth value from the one severity table in atlas_safety.metta, revised in with lib_pln's Truth_Revision like any
harmful route), with the relation, the label sentence, the patient fact that triggered it and the rule that applied.
A contraindication also blocks the item: it moves to the response's `blocked` section, scored and explained, instead of
vanishing.

Two halves, one module
----------------------
* The BUILD side (scripts/atlas/build_safety.py render): which NLM MED-RT relation counts, the severity the candidate's FDA
  label gives it, what is left out and why -> the facts (atlas_safety_facts.metta) and the request-time tables
  (data/atlas/safety_vocabulary.json).
* The REQUEST side (core/atlas_ranker.py): read the patient block, resolve conditions and medications with the tables
  (offline: no condition name and no medication name is ever looked up), derive eGFR / creatinine clearance, ask the
  engine which candidates each patient fact triggers, and turn the answers into findings.

Privacy: the patient's facts are never written into the loaded knowledge base text, a cache, a log or a lookup. They are
the arguments of the engine calls in the PeTTa child and the caller's own response.

The rules (build side)
----------------------
* A MED-RT relation of the candidate (RxClass, relaSource MEDRT): `ci_with` a disease (MeSH), `ci_moa` a mechanism class,
  `ci_chemclass` a drug (an RxNorm ingredient of the same name) or a chemical class. `ci_pe` (a physiologic-effect class
  such as "Increased Blood Pressure") is left out: it names no co-medication a patient could be matched by.
* Hypersensitivity is left out: `ci_with` Drug Hypersensitivity / Hypersensitivity, a relation with the candidate's own
  class (a sulfonamide drug with Sulfonamides, sildenafil with Pyrazoles: an allergy to its own chemistry), and a class
  relation whose only label sentence speaks of hypersensitivity or allergy. The patient block carries no allergy list.
* Severity, from the candidate's FDA label (openFDA): the CONTRAINDICATIONS section names the condition or drug ->
  Contraindicated; else the BOXED WARNING names it -> BoxedWarning; else Warning ("MED-RT lists it; the current label's
  contraindications and boxed warning do not name it"). Naming = a MeSH term (heading or entry term) of the descriptor,
  an RxNorm name of the drug, or a term of the class, as whole words, singular and plural alike, the sentence quoted.
  A narrower descriptor the label names gets its own, higher severity under the same relation (MED-RT "Liver Diseases",
  label "decompensated cirrhosis").
* A drug MED-RT names (`ci_chemclass` Clarithromycin for simvastatin) is Contraindicated also when the contraindications
  section names a class that drug is a member of ("strong CYP3A4 inhibitors"): MED-RT's curators listed this drug.
* A class (`ci_moa` CYP3A4 inhibitors) matches every member of it (RxClass has_moa / has_chemical_structure, FDA SPL,
  DailyMed, MED-RT). Membership tables do not grade strength, so when the label qualifies the class ("strong", "potent",
  "moderate"), a member is Contraindicated only when the label names it; the class itself is Warning.
* The reverse direction: a drug the patient takes whose OWN label (and MED-RT) contraindicates the candidate's ingredient
  or class (isosorbide mononitrate, ci_moa PDE5 inhibitors, for a PDE5 inhibitor candidate) gives the same kind of fact,
  sourced to that drug's label.
* A curated label record (data/atlas/safety_labels.json: a lab threshold or an age limit, the sentence quoted and checked
  against the label by `build_safety.py verify`) gives a SafetyLab / SafetyAge fact. A record that restates a MED-RT
  relation (metformin: "severe renal impairment (eGFR below 30)" is MED-RT's Renal Insufficiency) shares its evidence unit,
  and when the patient's lab value is given, it decides that relation: the condition finding is superseded by the value.

Every relation is one evidence unit, whichever trigger reached it; two relations are two units. Units are disjoint from
every link's (a label's contraindication is not the study behind a disease route), so findings are revised into the
harmful side as independent evidence, and a relation reached twice counts once.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

__all__ = [
    "SEVERITIES", "FACTS_FILE", "RULES_FILE", "VOCABULARY_PATH", "SafetyError", "PatientFacts", "read_patient",
    "build_facts", "render_facts", "vocabulary", "load_vocabulary", "egfr_ckd_epi_2021", "crcl_cockcroft_gault",
    "engine_findings", "prune_facts", "SEMANTICS",
]

ROOT = Path(__file__).resolve().parent.parent.parent
RULES_FILE = "atlas_safety.metta"
FACTS_FILE = "atlas_safety_facts.metta"
VOCABULARY_PATH = ROOT / "data" / "atlas" / "safety_vocabulary.json"

#: the severity names, strongest first. Their numbers are ONLY in atlas_safety.metta (atlas-safety-tier); this order is
#: for sorting and naming, and a test checks it is the order of the engine's strengths
SEVERITIES = ("Contraindicated", "BoxedWarning", "Warning", "DoseLimit")
_RANK = {s: i for i, s in enumerate(SEVERITIES)}

HYPERSENSITIVITY = frozenset({"D004342", "D006967"})          # Drug Hypersensitivity, Hypersensitivity
PREGNANCY, LACTATION = "D011247", "D007774"
#: a label sentence about an allergy to the drug or its class, not about a co-medication or a condition
_ALLERGY_RE = re.compile(r"hypersensitiv|allerg|anaphyla", re.I)
#: a qualifier that a class membership table cannot check ("strong CYP3A4 inhibitors")
_QUALIFIER_RE = re.compile(r"\b(strong|potent|moderate|weak)\b", re.I)
#: a drug-drug contraindication the label makes conditional on another patient state ("P-gp inhibitors in patients with
#: renal or hepatic impairment"): this rule does not combine two patient facts, so such a relation is a Warning
_CONDITIONAL_RE = re.compile(r"\bpatients (with|who have)\b", re.I)


def _drug_severity(hit: Optional[dict], *, member_named: bool = True, others_named: bool = False) -> tuple[str, str]:
    """(severity, basis) of a drug relation from the label sentence that names it: the section's severity, unless the
    sentence makes it conditional on another patient state ("in patients with renal impairment"), or names the class
    and the patient's drug is not named in it while the sentence qualifies the class (strong / potent / moderate) or
    names other members ("statins extensively metabolized by CYP3A4 (lovastatin or simvastatin)"): a membership table
    cannot tell whether this drug is in the part of the class the label means."""
    if hit is None:
        return "Warning", "medrt_only"
    if _CONDITIONAL_RE.search(hit["sentence"]):
        return "Warning", "label_conditional"
    if not member_named and _QUALIFIER_RE.search(hit["sentence"]):
        return "Warning", "label_qualified"
    if not member_named and others_named:
        return "Warning", "label_names_other_members"
    return hit["severity"], "label"

#: The short forms labels use for a MED-RT / FDA mechanism class, which its name alone would not match. Curated from the
#: way the FDA labels in data/atlas/safety.json write them; a class not here is searched by its name only.
CLASS_TERMS: dict[str, tuple[str, ...]] = {
    "N0000182141": ("CYP3A4 inhibitor", "CYP 3A4 inhibitor", "CYP3A inhibitor", "inhibitor of CYP3A4", "inhibitors of CYP3A4"),
    "N0000190114": ("CYP3A inhibitor", "CYP3A4 inhibitor", "inhibitor of CYP3A", "inhibitors of CYP3A"),
    "N0000190118": ("CYP3A inducer", "CYP3A4 inducer", "inducer of CYP3A", "inducers of CYP3A"),
    "N0000187062": ("CYP2C8 inhibitor", "inhibitor of CYP2C8"),
    "N0000185503": ("P-gp inhibitor", "P-glycoprotein inhibitor", "inhibitor of P-gp", "inhibitors of P-gp"),
    "N0000000184": ("MAO inhibitor", "MAOI", "monoamine oxidase inhibitor", "MAO-inhibitor"),
    "N0000020026": ("PDE5 inhibitor", "PDE-5 inhibitor", "phosphodiesterase-5 inhibitor", "phosphodiesterase type 5 inhibitor",
                    "phosphodiesterase 5 inhibitor"),
    "N0000191727": ("neprilysin inhibitor",),
    "N0000000181": ("ACE inhibitor", "angiotensin-converting enzyme inhibitor", "angiotensin converting enzyme inhibitor"),
    "N0000175899": ("renin inhibitor", "aliskiren"),
    "N0000000246": ("HIV protease inhibitor", "protease inhibitor"),
    "N0000000161": ("beta-blocker", "beta blocker", "beta-adrenergic blocking agent", "beta-adrenergic blocker"),
    "N0000000121": ("HMG-CoA reductase inhibitor", "statin"),
    "N0000190484": ("guanylate cyclase stimulator", "riociguat"),
    "N0000000120": ("nitric oxide donor", "nitrate", "organic nitrate"),
    "N0000009962": ("glycoprotein IIb/IIIa inhibitor", "GP IIb/IIIa inhibitor"),
    "N0000000069": ("calcium channel blocker", "calcium channel antagonist"),
    "N0000000122": ("adrenergic agonist", "sympathomimetic"),
    "N0000000235": ("carbonic anhydrase inhibitor",),
}

#: NHANES questionnaire items (the My Patient reader's 23 conditions, core/patient_vocabulary.py) and the prevalent_chd
#: phrases of PatientIn -> the MeSH descriptor they name. Curated; each heading is checked against MeSH by
#: tests/test_atlas_safety.py where the snapshot holds it.
NHANES_MESH: dict[str, tuple[str, str]] = {
    "BPQ020": ("D006973", "Hypertension"), "DIQ010": ("D003920", "Diabetes Mellitus"),
    "KIQ020": ("D051437", "Renal Insufficiency"), "MCQ010": ("D001249", "Asthma"), "MCQ053": ("D000740", "Anemia"),
    "MCQ160A": ("D001168", "Arthritis"), "MCQ160B": ("D006333", "Heart Failure"),
    "MCQ160C": ("D003327", "Coronary Disease"), "MCQ160D": ("D000787", "Angina Pectoris"),
    "MCQ160E": ("D009203", "Myocardial Infarction"), "MCQ160F": ("D020521", "Stroke"),
    "MCQ160G": ("D011656", "Pulmonary Emphysema"), "MCQ160I": ("D013959", "Thyroid Diseases"),
    "MCQ160J": ("D050177", "Overweight"), "MCQ160K": ("D029481", "Bronchitis, Chronic"),
    "MCQ160L": ("D008107", "Liver Diseases"), "MCQ220": ("D009369", "Neoplasms"),
    "OSQ010A": ("D006620", "Hip Fractures"), "OSQ010C": ("D016103", "Spinal Fractures"),
    "OSQ060": ("D010024", "Osteoporosis"), "PFQ056": ("D060825", "Cognitive Dysfunction"),
}
PREVALENT_CHD_MESH = {"coronary heart disease": "D003327", "angina": "D000787", "heart attack": "D009203"}

SEMANTICS = (
    "With a `patient` block, each candidate's FDA label and NLM MED-RT contraindications are matched against the patient's "
    "conditions (MeSH, a contraindication in a descriptor covering everything under it), current medications (RxNorm "
    "ingredients and the classes they belong to, in both directions), labs (eGFR, creatinine clearance, ALT / AST as "
    "multiples of the upper limit of normal, potassium), age, pregnancy and breastfeeding. A finding is a truth value on "
    "the harmful side, (stv <strength of its severity> (evidence-confidence <category>)) from atlas-safety-tier in "
    "atlas_safety.metta, with one evidence unit per contraindication relation; it is revised into the harmful side with "
    "lib_pln's Truth_Revision like a harmful route, and the side is read out by atlas-side-value, unchanged. A severity "
    "that blocks (Contraindicated) moves the item to `blocked`, scored and explained; `items` is ranked without it. "
    "List-level checks (a drug contraindicated with the risk area's own disease, boxed-warning titles, withdrawn drugs) "
    "stay with ALIS's atlas.")


class SafetyError(ValueError):
    """A patient block that cannot be read (the API answers 422 `invalid_patient`)."""


# ═══════════════════════════════ text matching ════════════════════════════════════════════════════════════════════

def _singular(text: str) -> str:
    """Lower case, every non-alphanumeric a space, a trailing "s" dropped from each word longer than three letters
    (core.atlas_sources._singular, the approval rule's normaliser): "CYP3A4 Inhibitors" == "cyp3a4 inhibitor"."""
    words = "".join(ch if ch.isalnum() else " " for ch in (text or "").lower()).split()
    return " ".join(w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words)


norm = _singular

_SENTENCE_RE = re.compile(r"(?<=[.;:])\s+|\s+[•*]\s+|\n+")


def sentences(text: str) -> list[str]:
    return [s for s in (" ".join(raw.split()) for raw in _SENTENCE_RE.split(text or "")) if s]


def name_sentence(text: str, terms: Iterable[str], min_len: int = 4) -> Optional[dict]:
    """The first sentence of `text` that names one of `terms` as whole words (singular and plural alike), as {"term",
    "sentence"}; None when none does. Unlike the indication matcher (atlas_sources.find_term_sentence) a negation does
    not void a match: "do not use in patients with ..." IS a contraindication. Terms shorter than `min_len` characters
    are not searched."""
    usable = sorted({norm(t) for t in terms if t and len(norm(t)) >= min_len}, key=lambda t: (-len(t), t))
    if not usable or not text:
        return None
    for sentence in sentences(text):
        low = f" {norm(sentence)} "
        for term in usable:
            if f" {term} " in low:
                return {"term": term, "sentence": sentence[:600]}
    return None


def _all_sentences(text: str, terms: Iterable[str], min_len: int = 4) -> list[dict]:
    usable = sorted({norm(t) for t in terms if t and len(norm(t)) >= min_len}, key=lambda t: (-len(t), t))
    out = []
    for sentence in sentences(text):
        low = f" {norm(sentence)} "
        term = next((t for t in usable if f" {t} " in low), None)
        if term:
            out.append({"term": term, "sentence": sentence[:600]})
    return out


#: words that, just before a condition the label names, make the contraindication a part of that condition ("decompensated
#: heart failure", "severe hepatic impairment", "NYHA Class III or IV heart failure"): a patient's diagnosis does not say
#: which part, so such a sentence gives a Warning, quoted (a curated lab record decides it where the label gives a number)
_COND_QUALIFIERS = ("decompensated", "uncompensated", "overt", "severe", "advanced", "active", "unstable", "uncontrolled",
                    "symptomatic", "nyha", "class iii", "class iv", "class 3", "class 4", "stage 4", "stage 5", "moderate",
                    "significant", "marked", "end stage")


def _qualifier(hit: dict) -> Optional[str]:
    """The qualifier among the four words before the term in its sentence, when one is there and is not part of the term."""
    low = f" {norm(hit['sentence'])} "
    at = low.find(f" {hit['term']} ")
    before = " " + " ".join(low[:at].split()[-4:]) + " "
    for q in _COND_QUALIFIERS:
        qn = norm(q)                       # the same normaliser as the sentence ("class iii" -> "clas iii")
        if f" {qn} " in before and f" {qn} " not in f" {hit['term']} ":
            return q
    return None


def section_hit(label: Optional[dict], terms: Iterable[str], *, skip_allergy: bool = False,
                condition: bool = False) -> Optional[dict]:
    """{severity, section, term, sentence}: the strongest label section that names one of `terms`
    (contraindications -> Contraindicated, boxed_warning -> BoxedWarning), or None. With `skip_allergy`, a sentence that
    speaks of hypersensitivity or allergy does not count. With `condition`, a sentence that names the condition with a
    qualifier before it (`_COND_QUALIFIERS`) counts only as a Warning (`qualifier` set), and an unqualified sentence of a
    later section is taken when it gives more."""
    if not label:
        return None
    terms = list(terms)
    qualified: Optional[dict] = None
    for section, severity in (("contraindications", "Contraindicated"), ("boxed_warning", "BoxedWarning")):
        for hit in _all_sentences(label.get(section) or "", terms):
            if skip_allergy and _ALLERGY_RE.search(hit["sentence"]):
                continue
            q = _qualifier(hit) if condition else None
            if q:
                qualified = qualified or {"severity": "Warning", "section": section, **hit, "qualifier": q}
                continue
            return {"severity": severity, "section": section, **hit}
    return qualified


def allergy_only(label: Optional[dict], terms: Iterable[str]) -> Optional[str]:
    """The sentence, when every label sentence that names `terms` speaks of hypersensitivity or allergy (and one does)."""
    if not label:
        return None
    hits = [h for sec in ("contraindications", "boxed_warning") for h in _all_sentences(label.get(sec) or "", list(terms))]
    if hits and all(_ALLERGY_RE.search(h["sentence"]) for h in hits):
        return hits[0]["sentence"]
    return None


# ═══════════════════════════════ build side ═══════════════════════════════════════════════════════════════════════

def rx_symbol(rxcui: str) -> str:
    return f"Rx_{rxcui}"


def class_symbol(class_id: str, class_type: str) -> str:
    return f"{'MoA' if class_type == 'MOA' else 'Chem'}_{class_id}"


def mesh_symbol(descriptor: str) -> str:
    return f"MeSH_{descriptor}"


def _label_ref(label: Optional[dict], hit: Optional[dict]) -> Optional[dict]:
    if not label or not hit:
        return None
    return {"source": "FDALabel", "set_id": label["set_id"], "effective_time": label.get("effective_time"),
            "product": label.get("brand"), "generic": label.get("generic"), "section": hit["section"],
            "term": hit["term"], "quote": hit["sentence"]}


def _drug_terms(rxcui: str, drug_names: dict) -> list[str]:
    d = drug_names.get(rxcui) or {}
    return sorted({d.get("name") or ""} | set(d.get("in") or ()) | set(d.get("pin") or ()), key=str.casefold) if d else []


def _class_terms(cls: dict, chem_terms: dict) -> list[str]:
    terms = {cls["name"]} | set(CLASS_TERMS.get(cls["class_id"], ()))
    if cls.get("type") == "CHEM":
        terms |= set(chem_terms.get(cls["class_id"]) or ())
    return sorted(t for t in terms if t)


def _own_ids(rec: dict) -> set[str]:
    return {oc["class_id"] for oc in rec.get("own_classes") or ()}


def _names_other_drug(sentence: str, exclude: set, drug_names: dict) -> bool:
    """Whether the sentence names a drug (an RxNorm ingredient of the snapshot) other than those in `exclude`."""
    low = f" {norm(sentence)} "
    for rx, d in drug_names.items():
        if rx in exclude:
            continue
        for n in {d.get("name") or ""} | set(d.get("in") or ()):
            k = norm(n)
            if len(k) >= 5 and f" {k} " in low:
                return True
    return False


def build_facts(snapshot: dict, labels: dict, pool: Iterable[str]) -> dict:
    """The facts and their provenance, from the committed snapshots (deterministic: everything sorted).

    Returns {"condition": [(cand, D, sev, unit)], "drug": [(cand, trigger, sev, unit)], "member": [(rx, class)],
    "lab": [(cand, lab, op, threshold, sev, unit)], "age": [(cand, op, years, sev, unit)], "units": {unit: provenance},
    "dropped": [...], "lab_units": {unit: [lab]}, "stats": {...}}."""
    pool = set(pool)
    comps = {c["symbol"]: c for c in snapshot["compounds"] if c["symbol"] in pool}
    classes = {c["class_id"]: c for c in snapshot["classes"]}
    mesh, roots = snapshot["mesh"], snapshot["mesh_roots"]
    chem_terms, drug_names = snapshot.get("chem_terms") or {}, snapshot.get("drug_names") or {}
    members_of: dict[str, set[str]] = {}                 # rxcui -> the class ids (of the snapshot's classes) it is in
    for cls in classes.values():
        for m in cls["members"]:
            members_of.setdefault(m["rxcui"], set()).add(cls["class_id"])

    cond: list[tuple] = []
    drug: list[tuple] = []
    member: set[tuple] = set()
    units: dict[str, dict] = {}
    dropped: list[dict] = []
    keys: dict[tuple, str] = {}

    def unit_for(key: tuple, prov: dict) -> str:
        if key not in keys:
            keys[key] = f"U{len(keys) + 1}"
            units[keys[key]] = {**prov, "facts": []}
        return keys[key]

    def add(kind: str, row: tuple, unit: str, why: dict) -> None:
        (cond if kind == "condition" else drug).append(row)
        units[unit]["facts"].append({"kind": kind, "trigger": row[1], "severity": row[2], **why})

    for sym in sorted(comps):
        c = comps[sym]
        label, own = c.get("label"), _own_ids(c)
        own_rx = (c.get("ingredient") or {}).get("rxcui")
        for rel in sorted(c["relations"], key=lambda r: (r["rela"], r["class_id"])):
            rela, cid, cname = rel["rela"], rel["class_id"], rel["class_name"]
            base = {"candidate": sym, "direction": "candidate_label",
                    "medrt": {"rela": rela, "class_id": cid, "class_name": cname, "class_type": rel["class_type"],
                              "drug": (c.get("ingredient") or {}).get("name")}}
            if rela == "ci_pe":
                dropped.append({**base, "reason": "physiologic-effect class: it names no co-medication a patient could be "
                                                  "matched by"})
                continue
            if rela == "ci_with":
                if cid in HYPERSENSITIVITY:
                    dropped.append({**base, "reason": "hypersensitivity to the drug itself: the patient block carries no "
                                                      "allergy list"})
                    continue
                if cid not in mesh:
                    dropped.append({**base, "reason": "the MeSH descriptor was not retrieved"})
                    continue
                hit = section_hit(label, mesh[cid]["terms"] + [mesh[cid]["heading"]], condition=True)
                sev = hit["severity"] if hit else "Warning"
                u = unit_for((sym, rela, cid), {**base, "label": label and {k: label.get(k) for k in
                                                                              ("set_id", "effective_time", "brand", "generic")}})
                add("condition", (sym, mesh_symbol(cid), sev, u), u,
                    {"descriptor": cid, "heading": mesh[cid]["heading"], "label": _label_ref(label, hit),
                     "basis": ("label_qualified_condition" if hit.get("qualifier") else "label") if hit else "medrt_only",
                     **({"qualifier": hit["qualifier"]} if hit and hit.get("qualifier") else {})})
                for sub in roots.get(cid, ()):
                    if sub == cid or sub not in mesh:
                        continue
                    h2 = section_hit(label, mesh[sub]["terms"] + [mesh[sub]["heading"]], condition=True)
                    if h2 and _RANK[h2["severity"]] < _RANK[sev]:
                        add("condition", (sym, mesh_symbol(sub), h2["severity"], u), u,
                            {"descriptor": sub, "heading": mesh[sub]["heading"], "label": _label_ref(label, h2),
                             "basis": "label_narrower"})
                continue
            cls = classes.get(cid)
            if cls is None:
                dropped.append({**base, "reason": "the class was not retrieved"})
                continue
            ing = cls.get("ingredient")
            if cid in own or (ing and ing["rxcui"] == own_rx):
                dropped.append({**base, "reason": f"{sym} is itself in {cname}: a contraindication with its own chemistry or "
                                                  f"class is a hypersensitivity, and the patient block carries no allergy list"})
                continue
            prov = {**base, "label": label and {k: label.get(k) for k in ("set_id", "effective_time", "brand", "generic")}}
            if ing:
                terms = _drug_terms(ing["rxcui"], drug_names) or [ing["name"]]
                allergy = allergy_only(label, terms)
                if allergy:
                    dropped.append({**base, "reason": f"the label names {ing['name']} only in a hypersensitivity sentence: "
                                                      f"{allergy[:200]}"})
                    continue
                hit = section_hit(label, terms)
                basis = "label"
                if hit is None:
                    # the contraindications section names a class this drug is in ("strong CYP3A4 inhibitors"): MED-RT
                    # lists this very drug, so the label's class covers it
                    for k in sorted(members_of.get(ing["rxcui"], ())):
                        hk = section_hit(label, _class_terms(classes[k], chem_terms), skip_allergy=True)
                        if hk and hk["severity"] == "Contraindicated":
                            hit, basis = hk, f"label_class:{classes[k]['name']}"
                            break
                sev, why = _drug_severity(hit)
                u = unit_for((sym, rela, cid), prov)
                add("drug", (sym, rx_symbol(ing["rxcui"]), sev, u), u,
                    {"drug": ing["name"], "rxcui": ing["rxcui"], "label": _label_ref(label, hit),
                     "basis": basis if why == "label" else why})
                continue
            terms = _class_terms(cls, chem_terms)
            allergy = allergy_only(label, terms)
            if allergy:
                dropped.append({**base, "reason": f"the label names {cname} only in a hypersensitivity sentence: {allergy[:200]}"})
                continue
            hit = section_hit(label, terms, skip_allergy=True)
            if hit is None and cls["type"] == "CHEM":
                dropped.append({**base, "reason": f"a chemical-structure class ({cname}, {len(cls['members'])} drugs) the label "
                                                  f"does not name: MED-RT uses it for an allergy to that chemistry or for the "
                                                  f"chemistry of an interacting drug a more specific relation names; it names "
                                                  f"no co-medication"})
                continue
            others = bool(hit) and any(name_sentence(hit["sentence"], _drug_terms(m["rxcui"], drug_names) or [m["name"]])
                                       for m in cls["members"] if m["rxcui"] != own_rx)
            sev, why = _drug_severity(hit, member_named=False, others_named=others)
            u = unit_for((sym, rela, cid), prov)
            csym = class_symbol(cid, cls["type"])
            add("drug", (sym, csym, sev, u), u,
                {"class": cname, "class_id": cid, "label": _label_ref(label, hit), "basis": why,
                 "members": len(cls["members"])})
            for m in cls["members"]:
                member.add((rx_symbol(m["rxcui"]), csym))
                if m["rxcui"] == own_rx:
                    continue
                hm = section_hit(label, _drug_terms(m["rxcui"], drug_names) or [m["name"]], skip_allergy=True)
                msev, mwhy = _drug_severity(hm)
                if hm and _RANK[msev] < _RANK[sev]:
                    add("drug", (sym, rx_symbol(m["rxcui"]), msev, u), u,
                        {"drug": m["name"], "rxcui": m["rxcui"], "class": cname, "label": _label_ref(label, hm),
                         "basis": "label_names_member"})

    # the reverse direction: the patient's drug's own label contraindicates the candidate's ingredient or class
    for p in snapshot.get("reverse") or ():
        prx, pname, plabel, pown = p["ingredient"]["rxcui"], p["ingredient"]["name"], p.get("label"), _own_ids(p)
        for rel in p["relations"]:
            cid, cname = rel["class_id"], rel["class_name"]
            if cid in pown:
                continue                                   # its own class: an allergy relation
            for sym in sorted(comps):
                c = comps[sym]
                if cid not in _own_ids(c) or (c.get("ingredient") or {}).get("rxcui") == prx:
                    continue
                cing = (c.get("ingredient") or {})
                terms = sorted(set(_drug_terms(cing.get("rxcui", ""), drug_names) or [cing.get("name") or sym])
                               | {cname} | set(CLASS_TERMS.get(cid, ())) | set(chem_terms.get(cid) or ()))
                base = {"candidate": sym, "direction": "medication_label",
                        "medrt": {"rela": rel["rela"], "class_id": cid, "class_name": cname, "class_type": rel["class_type"],
                                  "drug": pname}}
                allergy = allergy_only(plabel, terms)
                if allergy:
                    dropped.append({**base, "reason": f"{pname}'s label names it only in a hypersensitivity sentence"})
                    continue
                hit = section_hit(plabel, terms, skip_allergy=True)
                named = bool(hit and name_sentence(hit["sentence"], _drug_terms(cing.get("rxcui", ""), drug_names) or [sym]))
                others = bool(hit) and not named and _names_other_drug(hit["sentence"], {prx, cing.get("rxcui")}, drug_names)
                sev, why = _drug_severity(hit, member_named=named, others_named=others)
                u = unit_for((sym, "reverse", prx, cid), {**base, "label": plabel and {
                    k: plabel.get(k) for k in ("set_id", "effective_time", "brand", "generic")}})
                add("drug", (sym, rx_symbol(prx), sev, u), u,
                    {"drug": pname, "rxcui": prx, "class": cname, "label": _label_ref(plabel, hit), "basis": why})

    # curated label records: lab thresholds and age limits
    lab: list[tuple] = []
    age: list[tuple] = []
    lab_units: dict[str, list[str]] = {}
    for rec in labels.get("records") or ():
        sym = rec["compound"]
        if sym not in comps or not (rec.get("verified") or {}).get("quote_in_section"):
            if sym in comps:
                dropped.append({"candidate": sym, "record": rec["id"], "reason": "curated record not verified against "
                                                                                 "its label"})
            continue
        restates = rec.get("restates")
        key = (sym, *restates.split(":", 1)) if restates else (sym, "record", rec["id"])
        clabel = comps[sym].get("label") or {}
        u = unit_for(key, {"candidate": sym, "direction": "curated_label", "record": rec["id"],
                           "label": {"set_id": rec["label"]["set_id"],
                                     "brand": clabel.get("brand") if clabel.get("set_id") == rec["label"]["set_id"] else None,
                                     "generic": (comps[sym].get("ingredient") or {}).get("name")}})
        t = rec["trigger"]
        why = {"record": rec["id"], "label": {"source": "FDALabel", **rec["label"],
                                              "verified": rec.get("verified")}, "basis": "curated_label",
               "note": rec.get("note")}
        if "lab" in t:
            lab.append((sym, t["lab"], t["op"], t["threshold"], rec["severity"], u))
            lab_units.setdefault(u, [])
            if t["lab"] not in lab_units[u]:
                lab_units[u].append(t["lab"])
            units[u]["facts"].append({"kind": "lab", "trigger": f"(Lab {t['lab']} {t['op']} {_num(t['threshold'])})",
                                      "severity": rec["severity"], **why})
        elif "age" in t:
            age.append((sym, t["op"], t["threshold"], rec["severity"], u))
            units[u]["facts"].append({"kind": "age", "trigger": f"(Age {t['op']} {_num(t['threshold'])})",
                                      "severity": rec["severity"], **why})
    stats = {"candidates": len(comps), "condition_facts": len(cond), "drug_facts": len(drug), "members": len(member),
             "lab_facts": len(lab), "age_facts": len(age), "units": len(units), "dropped": len(dropped)}
    return {"condition": sorted(set(cond)), "drug": sorted(set(drug)), "member": sorted(member), "lab": sorted(set(lab)),
            "age": sorted(set(age)), "units": units, "dropped": dropped, "lab_units": lab_units, "stats": stats}


def _num(x: float) -> str:
    return f"{float(x):g}" if float(x) != int(float(x)) else f"{int(float(x))}"


def render_facts(built: dict) -> str:
    """atlas_safety_facts.metta: the facts only, one per line, grouped by candidate. Provenance is in
    data/atlas/safety_vocabulary.json (`units`), keyed by the unit each fact names: the engine never matches it."""
    head = [
        ";; atlas_safety_facts.metta",
        ";; GENERATED by scripts/atlas/build_safety.py render from data/atlas/safety.json (NLM MED-RT through RxClass, FDA",
        ";; labels through openFDA, MeSH, RxNorm) and data/atlas/safety_labels.json (curated label records, each quote verified",
        ";; against its label). Do not edit by hand. The rules are core/atlas_safety.py; the severity table and the match rules",
        ";; are atlas_safety.metta. Loaded ONLY for a POST /atlas/rank request with a `patient` block (pln_runner.atlas_safety_files);",
        ";; hyperon never loads it. Provenance of every unit (the MED-RT relation, the label sentence, the record):",
        ";; data/atlas/safety_vocabulary.json `units`.",
        ";;   (SafetyCondition <candidate> MeSH_<descriptor> <severity> <unit>)",
        ";;   (SafetyDrug <candidate> <Rx_<rxcui> | MoA_<id> | Chem_<id>> <severity> <unit>)",
        ";;   (SafetyMember Rx_<rxcui> <class>)",
        ";;   (SafetyLab <candidate> <lab> <Below | AtMost | AtLeast | Above> <threshold> <severity> <unit>)",
        ";;   (SafetyAge <candidate> <Below | AtMost | AtLeast | Above> <years> <severity> <unit>)",
        "",
    ]
    by_cand: dict[str, list[str]] = {}
    for c, d, sev, u in built["condition"]:
        by_cand.setdefault(c, []).append(f"(SafetyCondition {c} {d} {sev} {u})")
    for c, t, sev, u in built["drug"]:
        by_cand.setdefault(c, []).append(f"(SafetyDrug {c} {t} {sev} {u})")
    for c, labn, op, thr, sev, u in built["lab"]:
        by_cand.setdefault(c, []).append(f"(SafetyLab {c} {labn} {op} {_num(thr)} {sev} {u})")
    for c, op, thr, sev, u in built["age"]:
        by_cand.setdefault(c, []).append(f"(SafetyAge {c} {op} {_num(thr)} {sev} {u})")
    body: list[str] = []
    for c in sorted(by_cand):
        body.append(f";; {c}")
        body.extend(by_cand[c])
    body.append("")
    body.append(";; class membership (RxClass has_moa / has_chemical_structure / has_ingredient)")
    body.extend(f"(SafetyMember {rx} {k})" for rx, k in built["member"])
    return "\n".join(head + body) + "\n"


def vocabulary(snapshot: dict, built: dict, names: dict) -> dict:
    """The request-time tables: conditions (MeSH terms -> descriptors, the tree), medications (RxNorm names and the
    pool's ChEMBL names -> ingredients), the provenance of every unit, and the curated NHANES map."""
    mesh = snapshot["mesh"]
    terms: dict[str, set[str]] = {}
    for d, v in mesh.items():
        for t in set(v["terms"]) | {v["heading"]}:
            k = norm(t)
            if len(k) >= 3:
                terms.setdefault(k, set()).add(d)
    meds: dict[str, set[str]] = {}
    drugs: dict[str, str] = {}
    for rx, d in (snapshot.get("drug_names") or {}).items():
        drugs[rx] = d["name"]
        for n in {d["name"]} | set(d.get("in") or ()) | set(d.get("pin") or ()) | set(d.get("bn") or ()):
            k = norm(n)
            if len(k) >= 3:
                meds.setdefault(k, set()).add(rx)
    by_sym = {c["symbol"]: c for c in snapshot["compounds"]}
    for c in names.get("compounds") or ():
        ing = (by_sym.get(c["symbol"]) or {}).get("ingredient")
        if not ing:
            continue
        for n in list(c.get("names") or ()) + list(c.get("salt_form_names") or ()) + [c["symbol"]]:
            k = norm(n)
            if len(k) >= 3 and not any(ch.isdigit() for ch in k):
                meds.setdefault(k, set()).add(ing["rxcui"])
    # a brand of several ingredients maps to all of them; a generic name that two ingredients share is ambiguous and
    # kept so (the reader reports it), never resolved by guess
    classes = {class_symbol(c["class_id"], c["type"]): c["name"] for c in snapshot["classes"]}
    for p in snapshot.get("reverse") or ():
        for rel in p["relations"]:
            classes.setdefault(class_symbol(rel["class_id"], rel["class_type"]), rel["class_name"])
    return {
        "schema": "atlas-safety-vocabulary/1",
        "source": "generated by scripts/atlas/build_safety.py render from data/atlas/safety.json and data/atlas/safety_labels.json",
        "retrieved": snapshot.get("retrieved"),
        "mesh": {d: {"heading": v["heading"], "tree_numbers": v["tree_numbers"]} for d, v in sorted(mesh.items())},
        "condition_terms": {k: sorted(v) for k, v in sorted(terms.items())},
        "medication_names": {k: sorted(v) for k, v in sorted(meds.items())},
        "drugs": dict(sorted(drugs.items())),
        "classes": dict(sorted(classes.items())),
        "nhanes": {k: {"mesh": v[0], "heading": v[1]} for k, v in sorted(NHANES_MESH.items())},
        "units": built["units"],
        "lab_units": built["lab_units"],
        "dropped": built["dropped"],
        "stats": built["stats"],
    }


# ═══════════════════════════════ request side ═════════════════════════════════════════════════════════════════════

_VOCAB_CACHE: dict[str, dict] = {}


def load_vocabulary(path: Optional[Path] = None) -> dict:
    p = Path(path) if path else VOCABULARY_PATH
    key = str(p.resolve())
    if key not in _VOCAB_CACHE:
        _VOCAB_CACHE[key] = json.loads(p.read_text(encoding="utf-8"))
    return _VOCAB_CACHE[key]


#: the labs the layer reads: name -> (KB symbol, canonical unit, {unit: (scale, offset)} into it). Creatinine's
#: conversion is the one the My Patient reader uses (core/patient_text.py, 88.4 µmol/L per mg/dL)
LABS: dict[str, tuple[str, str, dict]] = {
    "egfr": ("EGFR", "mL/min/1.73 m2", {"ml/min/1.73m2": (1.0, 0.0), "ml/min/1.73 m2": (1.0, 0.0), "ml/min": (1.0, 0.0)}),
    "creatinine_clearance": ("CreatinineClearance", "mL/min", {"ml/min": (1.0, 0.0)}),
    "creatinine": ("", "mg/dL", {"mg/dl": (1.0, 0.0), "umol/l": (1 / 88.4, 0.0), "µmol/l": (1 / 88.4, 0.0),
                                 "μmol/l": (1 / 88.4, 0.0)}),
    "alt": ("ALTTimesULN", "U/L", {"u/l": (1.0, 0.0), "iu/l": (1.0, 0.0)}),
    "ast": ("ASTTimesULN", "U/L", {"u/l": (1.0, 0.0), "iu/l": (1.0, 0.0)}),
    "potassium": ("Potassium", "mmol/L", {"mmol/l": (1.0, 0.0), "meq/l": (1.0, 0.0)}),
}
#: plausible ranges (in the canonical unit): a value outside is a unit mistake, refused (never guessed)
_LAB_RANGE = {"egfr": (1, 200), "creatinine_clearance": (1, 250), "creatinine": (0.1, 25), "alt": (1, 10000),
              "ast": (1, 10000), "potassium": (1.5, 10)}
MAX_ITEMS = 40


def egfr_ckd_epi_2021(creatinine_mg_dl: float, age: float, female: bool) -> float:
    """eGFR (mL/min/1.73 m2) by the race-free CKD-EPI 2021 creatinine equation (Inker et al., N Engl J Med
    2021;385:1737-49, PMID 34554658): 142 x min(Scr/k, 1)^a x max(Scr/k, 1)^-1.200 x 0.9938^age (x 1.012 female),
    k = 0.7 / 0.9 and a = -0.241 / -0.302 (female / male)."""
    k, a = (0.7, -0.241) if female else (0.9, -0.302)
    r = creatinine_mg_dl / k
    return 142.0 * min(r, 1.0) ** a * max(r, 1.0) ** -1.200 * 0.9938 ** age * (1.012 if female else 1.0)


def crcl_cockcroft_gault(creatinine_mg_dl: float, age: float, weight_kg: float, female: bool) -> float:
    """Creatinine clearance (mL/min) by Cockcroft and Gault (Nephron 1976;16:31-41, PMID 1244564), the estimate the
    labels' renal dosing tables use: (140 - age) x weight / (72 x Scr) (x 0.85 female), actual body weight."""
    return (140.0 - age) * weight_kg / (72.0 * creatinine_mg_dl) * (0.85 if female else 1.0)


@dataclass
class PatientFacts:
    """What the engine is asked about (symbols and numbers), and what was read, derived and not checked (for the
    response's `patient_safety`)."""
    conditions: list[dict] = field(default_factory=list)      # {input, mesh_id, heading, match, ancestors: [...]}
    medications: list[dict] = field(default_factory=list)     # {input, ingredients: [{rxcui, name}]}
    labs: list[dict] = field(default_factory=list)            # {lab, symbol, value, unit, input, derived_from}
    age: Optional[float] = None
    sex: Optional[str] = None
    pregnant: Optional[bool] = None
    breastfeeding: Optional[bool] = None
    not_checked: list[dict] = field(default_factory=list)     # {input, kind, reason}
    notes: list[str] = field(default_factory=list)

    def condition_calls(self) -> list[tuple[str, dict]]:
        """(MeSH symbol, the patient fact) for every descriptor to ask about: each condition and its ancestors,
        pregnancy and breastfeeding."""
        out: list[tuple[str, dict]] = []
        seen: set[str] = set()
        for c in self.conditions:
            for d in [c["mesh_id"]] + list(c.get("ancestors") or ()):
                if d not in seen:
                    seen.add(d)
                    out.append((mesh_symbol(d), c))
        return out

    def medication_calls(self) -> list[tuple[str, dict]]:
        out, seen = [], set()
        for m in self.medications:
            for ing in m["ingredients"]:
                if ing["rxcui"] not in seen:
                    seen.add(ing["rxcui"])
                    out.append((rx_symbol(ing["rxcui"]), {**m, "ingredient": ing}))
        return out

    def summary(self) -> dict:
        return {"conditions": self.conditions, "medications": self.medications, "labs": self.labs, "age": self.age,
                "sex": self.sex, "pregnant": self.pregnant, "breastfeeding": self.breastfeeding}


def _ancestors(d: str, mesh: dict) -> list[str]:
    """The descriptors of the vocabulary above `d` in the MeSH tree (a tree number of theirs is a prefix of one of d's)."""
    mine = (mesh.get(d) or {}).get("tree_numbers") or ()
    out = []
    for other, v in mesh.items():
        if other == d:
            continue
        if any(t != m and m.startswith(t + ".") for t in v["tree_numbers"] for m in mine):
            out.append(other)
    return sorted(out)


def _resolve_condition(text: str, vocab: dict) -> tuple[list[tuple[str, str]], Optional[str]]:
    """[(descriptor, match)] or the reason it is not checked."""
    raw = " ".join(str(text).split())
    mesh = vocab["mesh"]
    if re.fullmatch(r"D[0-9]{6,9}", raw):
        if raw in mesh:
            return [(raw, "mesh_id")], None
        return [], ("a MeSH descriptor no recorded contraindication of any candidate names (nor one above it), so it "
                    "triggers nothing")
    nh = vocab.get("nhanes") or {}
    if raw.upper() in nh:
        d = nh[raw.upper()]["mesh"]
        return ([(d, "nhanes_item")], None) if d in mesh else ([], f"NHANES item {raw.upper()} is MeSH {d} "
                                                                    f"({nh[raw.upper()]['heading']}): no recorded "
                                                                    f"contraindication of any candidate names it")
    k = norm(raw)
    if k in PREVALENT_CHD_MESH:
        d = PREVALENT_CHD_MESH[k]
        if d in mesh:
            return [(d, "prevalent_chd")], None
    hits = (vocab.get("condition_terms") or {}).get(k) or []
    if hits:
        return [(d, "mesh_term") for d in hits], None
    return [], ("not a MeSH heading or entry term of the safety vocabulary (the descriptors under every recorded "
                "contraindication); it was not checked. Send the MeSH heading or its id (e.g. D006333)")


def _resolve_medication(text: str, vocab: dict) -> tuple[list[dict], Optional[str]]:
    raw = " ".join(str(text).split())
    names, drugs = vocab.get("medication_names") or {}, vocab.get("drugs") or {}
    k = norm(raw)
    rx = names.get(k)
    if not rx:
        # a combination written out ("sacubitril/valsartan", "amlodipine + atorvastatin")
        parts = [norm(p) for p in re.split(r"\s*(?:/|\+|,| and | with )\s*", raw) if p.strip()]
        if len(parts) > 1 and all(names.get(p) for p in parts):
            rx = sorted({r for p in parts for r in names[p]})
    if not rx:
        # a strength or form after the name ("metformin 500 mg tablet")
        stem = norm(re.split(r"\s+\d", raw, maxsplit=1)[0])
        rx = names.get(stem) if stem and stem != k else None
    if not rx:
        return [], ("not an RxNorm ingredient, salt form or brand name of the safety vocabulary (every drug a recorded "
                    "contraindication can name); it was not checked and was not looked up")
    return [{"rxcui": r, "name": drugs.get(r, r)} for r in rx], None


def _number(x: Any, what: str) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x)):
        raise SafetyError(f"{what} must be a finite number; got {x!r}")
    return float(x)


def read_patient(data: Optional[dict], request_sex: str, vocab: dict) -> Optional[PatientFacts]:
    """The patient block of an atlas request -> PatientFacts, or None for no block. Raises SafetyError (422).

    Reads `age`, `sex`, `medications`, `conditions`, `prevalent_chd`, `labs`, `weight_kg`, `pregnant`, `breastfeeding`.
    Every other key of the shared patient schema (id, smoking, markers, linage2) is accepted and not read. A condition or
    medication the tables do not know is reported in `not_checked`, never looked up."""
    if data is None:
        return None
    if not isinstance(data, dict):
        raise SafetyError("patient must be an object")
    pf = PatientFacts()
    sex = data.get("sex")
    if sex is not None:
        mapped = {"male": "M", "m": "M", "female": "F", "f": "F"}.get(str(sex).strip().lower())
        if mapped is None:
            raise SafetyError(f"patient.sex must be Male or Female; got {sex!r}")
        if mapped != request_sex:
            raise SafetyError(f"patient.sex ({sex}) is not the request's sex ({request_sex})")
    pf.sex = request_sex
    if data.get("age") is not None:
        pf.age = _number(data["age"], "patient.age")
        if not 0 <= pf.age <= 130:
            raise SafetyError("patient.age must be between 0 and 130")
    for key in ("pregnant", "breastfeeding"):
        v = data.get(key)
        if v is not None and not isinstance(v, bool):
            raise SafetyError(f"patient.{key} must be true, false or null")
        setattr(pf, key, v)
    if pf.sex == "M" and (pf.pregnant or pf.breastfeeding):
        raise SafetyError("patient.pregnant / breastfeeding is true for a male request")
    mesh = vocab["mesh"]
    cond_inputs = [("condition", c) for c in (data.get("conditions") or ())] + [
        ("prevalent_chd", c) for c in (data.get("prevalent_chd") or ())]
    if len(cond_inputs) > MAX_ITEMS or len(data.get("medications") or ()) > MAX_ITEMS:
        raise SafetyError(f"at most {MAX_ITEMS} conditions and {MAX_ITEMS} medications")
    for kind, c in cond_inputs:
        if not isinstance(c, str) or not c.strip() or len(c) > 200 or not c.isprintable():
            raise SafetyError(f"patient condition {c!r} is not a printable string of at most 200 characters")
        found, why = _resolve_condition(c, vocab)
        if why:
            pf.not_checked.append({"input": c, "kind": kind, "reason": why})
            continue
        for d, match in found:
            pf.conditions.append({"input": c, "mesh_id": d, "heading": mesh[d]["heading"], "match": match,
                                  "ancestors": _ancestors(d, mesh)})
    for key, d in (("pregnant", PREGNANCY), ("breastfeeding", LACTATION)):
        if getattr(pf, key):
            if d in mesh:
                pf.conditions.append({"input": f"{key}: true", "mesh_id": d, "heading": mesh[d]["heading"],
                                      "match": key, "ancestors": []})
            else:
                pf.not_checked.append({"input": f"{key}: true", "kind": key, "reason": "no recorded contraindication "
                                                                                     "of any candidate names it"})
    for m in data.get("medications") or ():
        if not isinstance(m, str) or not m.strip() or len(m) > 200 or not m.isprintable():
            raise SafetyError(f"patient medication {m!r} is not a printable string of at most 200 characters")
        ings, why = _resolve_medication(m, vocab)
        if why:
            pf.not_checked.append({"input": m, "kind": "medication", "reason": why})
        else:
            pf.medications.append({"input": m, "ingredients": ings})
    _read_labs(pf, data, vocab)
    return pf


def _read_labs(pf: PatientFacts, data: dict, vocab: dict) -> None:
    labs = data.get("labs") or {}
    if not isinstance(labs, dict):
        raise SafetyError("patient.labs must be an object: {lab: {value, unit[, uln]}}")
    weight = data.get("weight_kg")
    if weight is not None:
        weight = _number(weight, "patient.weight_kg")
        if not 2 <= weight <= 400:
            raise SafetyError("patient.weight_kg must be between 2 and 400")
    read: dict[str, dict] = {}
    for name, spec in labs.items():
        key = str(name).strip().lower()
        if key not in LABS:
            raise SafetyError(f"patient.labs: {name!r} is not a lab this layer reads ({', '.join(sorted(LABS))})")
        if not isinstance(spec, dict):
            spec = {"value": spec}
        value = _number(spec.get("value"), f"patient.labs.{key}.value")
        symbol, unit, units = LABS[key]
        given = str(spec.get("unit") or unit).strip()
        conv = units.get(given.lower().replace(" ", "")) or units.get(given.lower())
        if conv is None:
            raise SafetyError(f"patient.labs.{key}: unit {given!r} is not one of {', '.join(sorted({unit, *units}))}")
        v = value * conv[0] + conv[1]
        lo, hi = _LAB_RANGE[key]
        if not lo <= v <= hi:
            raise SafetyError(f"patient.labs.{key} = {value:g} {given} is outside {lo:g}-{hi:g} {unit}: a unit mistake? "
                              f"It was not guessed")
        entry = {"lab": key, "value": round(v, 4), "unit": unit, "input": f"{value:g} {given}"}
        if key in ("alt", "ast"):
            uln = spec.get("uln")
            if uln is None:
                pf.not_checked.append({"input": f"{key} {value:g} {given}", "kind": "lab",
                                       "reason": "no upper limit of normal (`uln`) given with it; the labels' limits are "
                                                 "multiples of the laboratory's own ULN, so it was not checked"})
                continue
            uln = _number(uln, f"patient.labs.{key}.uln")
            if not 5 <= uln <= 200:
                raise SafetyError(f"patient.labs.{key}.uln must be between 5 and 200 U/L")
            entry.update(symbol=symbol, value=round(v / uln, 4), unit="x ULN", uln=uln, measured=round(v, 4))
        elif symbol:
            entry["symbol"] = symbol
        read[key] = entry
    crea = read.pop("creatinine", None)
    if crea is not None:
        female = pf.sex == "F"
        if "egfr" not in read:
            if pf.age is None:
                pf.not_checked.append({"input": f"creatinine {crea['input']}", "kind": "lab",
                                       "reason": "eGFR needs the age (CKD-EPI 2021); not derived"})
            else:
                e = egfr_ckd_epi_2021(crea["value"], pf.age, female)
                read["egfr"] = {"lab": "egfr", "symbol": "EGFR", "value": round(e, 1), "unit": "mL/min/1.73 m2",
                                "derived_from": f"creatinine {crea['value']:.2f} mg/dL, age {pf.age:g}, "
                                                f"{'female' if female else 'male'}: CKD-EPI 2021 (PMID 34554658)"}
        if "creatinine_clearance" not in read:
            if pf.age is None or weight is None:
                pf.notes.append("creatinine clearance (Cockcroft-Gault) needs age and weight_kg; not derived, so a "
                                "label limit stated in creatinine clearance was not checked")
            else:
                cc = crcl_cockcroft_gault(crea["value"], pf.age, weight, female)
                read["creatinine_clearance"] = {"lab": "creatinine_clearance", "symbol": "CreatinineClearance",
                                                "value": round(cc, 1), "unit": "mL/min",
                                                "derived_from": f"creatinine {crea['value']:.2f} mg/dL, age {pf.age:g}, "
                                                                f"weight {weight:g} kg, {'female' if female else 'male'}: "
                                                                f"Cockcroft-Gault (PMID 1244564)"}
    pf.labs = [read[k] for k in sorted(read)]
    if pf.labs:
        pf.notes.append("a lab value is not read as a diagnosis: the labels' contraindications in hyperkalemia, renal "
                        "insufficiency or liver disease are checked against the conditions listed, and the lab values only "
                        "against the limits a label states in numbers (data/atlas/safety_labels.json)")


# ── the engine half (run in the PeTTa child by core/atlas_ranker.AtlasStep) ──────────────────────────────────────

_FACT_RE = re.compile(r"^\((SafetyCondition|SafetyDrug|SafetyLab|SafetyAge)\s+([A-Za-z][A-Za-z0-9_]*)\s")
_MEMBER_RE = re.compile(r"^\(SafetyMember\s+(Rx_[0-9]+)\s")


def prune_facts(text: str, candidates: Optional[Iterable[str]], medications: Iterable[str]) -> str:
    """The facts file as one request loads it: the lines of the request's candidates and the class memberships of the
    patient's medications; every other line left empty, so line numbers (and every reported file:line) are those of the
    file. The pre-filter of the request's graph (atlas_ranker.prune_links) does the same for links: the engine still
    matches every fact it holds against every patient fact."""
    keep_c, keep_m = (None if candidates is None else set(candidates)), set(medications)
    out = []
    for line in text.split("\n"):
        m = _FACT_RE.match(line)
        if m:
            out.append(line if keep_c is None or m.group(2) in keep_c else "")
            continue
        m = _MEMBER_RE.match(line)
        if m:
            out.append(line if m.group(1) in keep_m else "")
            continue
        out.append("" if line.startswith(";;") else line)
    return "\n".join(out)


def fact_lines(text: str) -> dict[str, int]:
    """{fact atom: line} of the facts file."""
    return {line.strip(): i for i, line in enumerate(text.split("\n"), start=1) if _FACT_RE.match(line)}


def rule_line(text: str, head: str) -> int:
    return next((i for i, line in enumerate(text.split("\n"), start=1) if line.startswith(f"(= ({head} ")), 0)


def _parse(raw: str, parse_sexpr: Callable) -> Optional[tuple]:
    tree = parse_sexpr(raw)
    if isinstance(tree, tuple) and len(tree) == 5 and tree[0] == "AtlasSafety":
        return tree
    return None


def engine_findings(ev: Callable[[str], list[str]], pf: PatientFacts, pool: Iterable[str], *, parse_sexpr: Callable,
                    serialize: Callable, truth: Callable, lab_units: dict, facts_text: str, rules_text: str,
                    symbol_re: re.Pattern) -> tuple[dict[str, list[dict]], dict]:
    """{candidate: [finding]} for the candidates of `pool` the patient's facts trigger, and the severity table as the
    engine gave it. Each finding: the engine's answer (candidate, trigger, severity, unit), its truth value
    (atlas-safety-truth) and whether it blocks (atlas-safety-blocks), the patient fact, the relation's provenance, the
    file:line of the matched fact and of the rule."""
    pool = set(pool)
    hits: list[tuple[tuple, dict, str]] = []           # (answer, patient fact, rule head)

    def ask(expr: str, fact: dict, head: str) -> None:
        for raw in ev(expr):
            t = _parse(raw, parse_sexpr)
            if t is not None and str(t[1]) in pool:
                hits.append((t, fact, head))

    for sym, fact in pf.condition_calls():
        if symbol_re.match(sym):
            ask(f"(atlas-safety-condition &self {sym})", {"kind": "condition", **fact, "asked": sym}, "atlas-safety-condition")
    for sym, fact in pf.medication_calls():
        if symbol_re.match(sym):
            ask(f"(atlas-safety-medication &self {sym})", {"kind": "medication", **fact, "asked": sym},
                "atlas-safety-medication")
    for lab in pf.labs:
        sym = lab.get("symbol")
        if sym and symbol_re.match(sym):
            ask(f"(atlas-safety-lab &self {sym} {lab['value']!r})", {"kind": "lab", **lab}, "atlas-safety-lab")
    if pf.age is not None:
        ask(f"(atlas-safety-age &self {pf.age!r})", {"kind": "age", "input": f"age {pf.age:g}", "value": pf.age},
            "atlas-safety-age")

    table: dict[str, dict] = {}
    for sev in sorted({str(t[3]) for t, _, _ in hits}):
        if not symbol_re.match(sev):
            continue
        got = ev(f"(atlas-safety-truth {sev})")
        s, c = truth(parse_sexpr(got[0])) if len(got) == 1 else (None, None)
        blocks = ev(f"(atlas-safety-blocks {sev})")
        table[sev] = {"strength": s, "confidence": c, "blocks": [b.strip().lower() for b in blocks] == ["true"]}
    lines = fact_lines(facts_text)
    given_labs = {lab["symbol"] for lab in pf.labs if lab.get("symbol")}
    out: dict[str, list[dict]] = {}
    seen: set[tuple] = set()
    for t, fact, head in hits:
        cand, trigger, sev, unit = str(t[1]), serialize(t[2]), str(t[3]), str(t[4])
        tv = table.get(sev) or {}
        if tv.get("strength") is None or tv.get("confidence") is None or not 0.0 < tv["confidence"] < 1.0:
            continue                                     # a severity the table does not hold, or c = 1 (rule 5)
        key = (cand, trigger, sev, unit)
        if key in seen:
            continue
        seen.add(key)
        atom = _fact_atom(cand, trigger, sev, unit, fact)
        finding = {"severity": sev, "blocks": tv["blocks"], "strength": tv["strength"], "confidence": tv["confidence"],
                   "unit": unit, "trigger": trigger, "patient_fact": _patient_fact(fact), "atom": atom,
                   "file": f"{FACTS_FILE}:{lines[atom]}" if atom in lines else FACTS_FILE,
                   "rule": f"{RULES_FILE}:{rule_line(rules_text, head)} ({head})",
                   "truth_rule": f"{RULES_FILE}:{rule_line(rules_text, 'atlas-safety-tier')} (atlas-safety-tier {sev})"}
        if fact["kind"] == "condition" and unit in lab_units and set(lab_units[unit]) & given_labs:
            labs = sorted(set(lab_units[unit]) & given_labs)
            finding["superseded"] = (f"the label states this relation as a limit on {', '.join(labs)}, and the patient's "
                                     f"value was given: the value decides it")
        out.setdefault(cand, []).append(finding)
    # one finding per relation (unit): the strongest, then the most specific trigger (the patient's own descriptor before an
    # ancestor's); a relation the patient's lab value supersedes is kept, once, to say why it does not count
    for cand in list(out):
        best: dict[tuple, dict] = {}
        for f in sorted(out[cand], key=lambda f: (_RANK.get(f["severity"], 9), "via_ancestor" in f["patient_fact"],
                                                   f["trigger"])):
            best.setdefault((f["unit"], bool(f.get("superseded"))), f)
        out[cand] = sorted(best.values(), key=lambda f: (bool(f.get("superseded")), _RANK.get(f["severity"], 9), f["unit"],
                                                         f["trigger"]))
    return out, table


def _fact_atom(cand: str, trigger: str, sev: str, unit: str, fact: dict) -> str:
    if fact["kind"] == "condition":
        return f"(SafetyCondition {cand} {trigger} {sev} {unit})"
    if fact["kind"] == "medication":
        return f"(SafetyDrug {cand} {trigger} {sev} {unit})"
    m = re.fullmatch(r"\((Lab|Age) (.*)\)", trigger)
    if m and m.group(1) == "Lab":
        return f"(SafetyLab {cand} {m.group(2)} {sev} {unit})"
    if m:
        return f"(SafetyAge {cand} {m.group(2)} {sev} {unit})"
    return trigger


def _fact_detail(prov: dict, trigger: str, sev: str) -> dict:
    """The provenance entry of the unit for this trigger and severity (the label sentence, the record), if any."""
    for f in prov.get("facts") or ():
        t = f.get("trigger")
        if t == trigger and f.get("severity") == sev:
            return {k: v for k, v in f.items() if k not in ("kind", "trigger")}
    return {}


def decorate(result: dict, vocab: dict) -> dict:
    """In the parent, after the engine: every finding of the response (items, blocked, not_scored) gets its relation's
    provenance (the MED-RT relation, the label sentence or the curated record), the words of the finding, the trigger's
    name and its trace. Nothing is decided here: the findings, their truth values and the side values are the engine's."""
    units = vocab.get("units") or {}
    names = {**(vocab.get("classes") or {}), **{rx_symbol(k): v for k, v in (vocab.get("drugs") or {}).items()},
             **{mesh_symbol(k): v["heading"] for k, v in (vocab.get("mesh") or {}).items()}}
    for entry in list(result.get("items") or ()) + list(result.get("blocked") or ()) + list(result.get("not_scored") or ()):
        for f in entry.get("safety") or ():
            prov = units.get(f["unit"]) or {}
            f["relation"] = _relation(prov)
            f["detail"] = _fact_detail(prov, f["trigger"], f["severity"])
            f["trigger_name"] = names.get(f["trigger"], f["trigger"])
            f["finding"] = finding_text(f, vocab)
            f["trace"] = {
                "conclusion": f"(stv {f['strength']:g} {f['confidence']:g}) on the harmful side of {entry['name']}",
                "rule": f["rule"], "truth": f["truth_rule"],
                "premises": [{"fact": f["atom"], "file": f["file"]}, {"patient": f["patient_fact"]}],
                "sources": [x for x in (f["relation"].get("medrt") and {"source": "NLM MED-RT (RxClass)", **f["relation"]["medrt"]},
                                        (f["detail"] or {}).get("label") or f["relation"].get("label")) if x],
                "into": ("superseded: " + f["superseded"]) if f.get("superseded") else (
                    "revised into the harmful side with lib_pln's Truth_Revision (atlas-combine), read out by "
                    "atlas-side-value" if f.get("combined") else
                    "not revised in: it shares its evidence unit with a stronger finding of the same relation" if "combined" in f
                    else "not scored: the candidate has no counted route, so there is no side to revise it into"),
            }
    return result


def patient_summary(pf: PatientFacts, result: dict, vocab: dict, plan: Any = None) -> dict:
    """The response's `patient_safety`: what was read and checked, what was not and why, the findings per candidate, the
    snapshot the facts come from, and the split with ALIS's list-level checks. The patient's own inputs are echoed to the
    caller only (this is the response); nothing here is logged."""
    per: dict[str, dict] = {}
    for section, entries in (("items", result.get("items") or ()), ("blocked", result.get("blocked") or ()),
                             ("not_scored", result.get("not_scored") or ())):
        for e in entries:
            if e.get("safety"):
                per[e["name"]] = {"section": section, "blocked": bool(e.get("blocked")),
                                  "findings": [{"severity": f["severity"], "finding": f.get("finding"),
                                                "superseded": f.get("superseded")} for f in e["safety"]]}
    unchecked = [dict(x) for x in pf.not_checked]
    if plan is not None:
        fly = sorted({v["symbol"] for v in getattr(plan, "verdicts", ()) if v.get("origin") == "on_the_fly" and v.get("symbol")})
        for sym in fly:
            unchecked.append({"input": sym, "kind": "candidate", "reason": "built at request time (audit mode): no safety "
                              "facts are built for a compound the knowledge base does not record, so it was not checked"})
    return {
        "checked": {**pf.summary(), "conditions": [{k: c[k] for k in ("input", "mesh_id", "heading", "match")}
                                                   for c in pf.conditions]},
        "not_checked": unchecked,
        "notes": list(pf.notes),
        "findings": sum(len(v["findings"]) for v in per.values()),
        "blocked": [e["name"] for e in result.get("blocked") or ()],
        "by_candidate": per,
        "facts": {"snapshot": "data/atlas/safety.json", "retrieved": vocab.get("retrieved"),
                  "records": "data/atlas/safety_labels.json", "stats": vocab.get("stats")},
        "scope": ("patient-specific checks only: the patient's conditions, medications, labs, age, pregnancy and "
                  "breastfeeding. List-level checks (a drug contraindicated with the risk area's own disease, boxed-warning "
                  "titles, withdrawn or unmarketed drugs) are ALIS's (chatbot-ALIS atlas_v2.py); see docs/atlas_pln/CONTRACT.md"),
    }


def _relation(prov: dict) -> dict:
    out = {"direction": prov.get("direction")}
    if prov.get("medrt"):
        out["medrt"] = prov["medrt"]
    if prov.get("label"):
        out["label"] = prov["label"]
    if prov.get("record"):
        out["record"] = prov["record"]
    return out


def _patient_fact(fact: dict) -> dict:
    kind = fact["kind"]
    if kind == "condition":
        out = {"kind": "condition", "input": fact["input"], "mesh_id": fact["mesh_id"], "heading": fact["heading"]}
        asked = fact.get("asked", "")
        if asked and asked != mesh_symbol(fact["mesh_id"]):
            out["via_ancestor"] = asked[len("MeSH_"):]
        return out
    if kind == "medication":
        return {"kind": "medication", "input": fact["input"], "ingredient": fact["ingredient"]}
    if kind == "lab":
        return {k: fact[k] for k in ("kind", "lab", "value", "unit", "input", "derived_from", "uln", "measured") if k in fact}
    return {"kind": "age", "input": fact.get("input"), "value": fact.get("value")}


def finding_text(f: dict, vocab: dict) -> str:
    """One finding in words, from its own fields (the explanation and `finding`)."""
    sev = {"Contraindicated": "contraindicated", "BoxedWarning": "a boxed warning", "Warning": "a warning",
           "DoseLimit": "a dose limit"}.get(f["severity"], f["severity"])
    pfct = f["patient_fact"]
    if pfct["kind"] == "condition":
        what = f"the patient's {pfct['heading'].lower()}" + (f" ('{pfct['input']}')" if norm(pfct['input']) != norm(pfct['heading']) else "")
        if pfct.get("via_ancestor"):
            what += f", a kind of {vocab['mesh'].get(pfct['via_ancestor'], {}).get('heading', pfct['via_ancestor']).lower()}"
    elif pfct["kind"] == "medication":
        ing = pfct["ingredient"]["name"]
        cls = (f.get("detail") or {}).get("class")
        what = f"{ing}, which the patient takes" + (f" (a member of {cls})" if cls and f["trigger"].startswith(("MoA_", "Chem_")) else "")
    elif pfct["kind"] == "lab":
        what = f"the patient's {pfct['lab'].replace('_', ' ')} of {pfct['value']:g} {pfct['unit']}"
        if pfct.get("derived_from"):
            what += f" (from {pfct['derived_from']})"
    else:
        what = f"the patient's age ({pfct.get('value'):g})"
    lab = (f.get("detail") or {}).get("label") or (f.get("relation") or {}).get("label")
    where = ""
    if lab and lab.get("section"):
        sec = {"contraindications": "Contraindications", "boxed_warning": "Boxed Warning",
               "warnings_and_cautions": "Warnings and Precautions", "dosage_and_administration": "Dosage and Administration",
               "use_in_specific_populations": "Use in Specific Populations"}.get(lab["section"], lab["section"])
        rel = (f.get("relation") or {}).get("label") or {}
        product = lab.get("product") or rel.get("brand") or lab.get("generic") or rel.get("generic") or "the drug"
        where = f"FDA label of {product} ({sec})"
    medrt = (f.get("relation") or {}).get("medrt")
    srcs = [s for s in (where, f"NLM MED-RT ({medrt['rela']} {medrt['class_name']})" if medrt else "") if s]
    basis = (f.get("detail") or {}).get("basis")
    if basis == "medrt_only":
        srcs.append("the current label's contraindications and boxed warning do not name it")
    elif basis == "label_qualified":
        srcs.append("the label limits it to a qualified group of the class that the membership table cannot grade")
    elif basis == "label_qualified_condition":
        q = (f.get("detail") or {}).get("qualifier")
        srcs.append(f"the label contraindicates only a {q} form of it (quoted), which the patient's diagnosis does not "
                    f"say" if q else "the label qualifies the condition (quoted)")
    elif basis == "label_names_other_members":
        srcs.append("the label names particular members of the class (quoted), not this drug")
    elif basis == "label_conditional":
        srcs.append("the label contraindicates it only together with another patient state (quoted), which is not combined here")
    return f"{sev} with {what}: {'; '.join(srcs)}" if srcs else f"{sev} with {what}"
