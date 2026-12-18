#!/usr/bin/env python3
"""Generate atlas_compounds_cvd.metta from the committed snapshot data/atlas/compounds_cvd.json.

Workstream B of the atlas build (docs/atlas_pln/CONTRACT.md): the cardiovascular-disease candidate pool and the
compound-side evidence, as MeTTa facts and signed `Effect` links, every `Effect` line followed by its `EffectSource`.

Offline and deterministic: the script reads only the snapshot and `epistemic_calibration.metta` (the confidence
authority), sorts everything it emits, and writes no timestamp of its own. Every external fact it uses is in the
snapshot with the query that produced it and the retrieval date; nothing here fetches.

What the script DECIDES (so a reader can audit it in one place), and nothing else:

* Compound -> Gene sign: ChEMBL mechanism `action_type` through `ACTION_SIGN` (the contract's table, verbatim); any
  other action type gives no link and is listed. A mechanism whose target has no human gene symbol (a bacterial or
  non-protein target) gives no link and is listed.
* Approved: a compound is `(Approved <C> CardiovascularDisease)` when ChEMBL lists at least one indication with
  `max_phase_for_ind = 4` whose MeSH descriptor has a tree number under C14 (Cardiovascular Diseases), the MeSH tree
  numbers being in the snapshot; or, where ChEMBL 37 lags the FDA, when the snapshot's `fda_labels` hold an openFDA
  label (use "approval") with a cardiovascular indication (`fda_approvals`; ApprovedSource FDALabel and the set_id).
* Gene -> Pathway membership: a candidate's target gene is in an ALIS-mapped pathway when one of the gene's Reactome
  pathways (Open Targets) IS the mapped Reactome id or has it as a Reactome ancestor (ancestors in the snapshot), or,
  for a mapped pathway with no Reactome id, when the gene carries the mapped GO biological-process id (Open Targets).
* Gene -> Pathway sign: only the curated `gene_pathway_roles` entries of the snapshot, each with its source and quote.
* Compound -> Disease: the approved indication (Neg) and the snapshot's human studies; a reported null gives a
  `HumanNull` fact and no link, a reported harm gives Pos. An approved compound's landmark cardiovascular outcome trial
  (`outcome_effects`, use "indication") grades that same indication link, never a second one: its strength is the
  saturating ratio rule (`hr->strength-saturating`, below); its tier stays the approval tier, MultipleHumanTrials (approval rests on the whole
  development programme), so trial evidence never puts an approved compound below one with no trial. The trial's own
  design is recorded in the snapshot and in the EffectSource reference (`indication_outcome`).
* Display names: `(DisplayName <Symbol> "<INN>")` for every candidate whose KB symbol is not its INN (`display_names`).
* Ratio -> strength: evidence_calibration.metta `(hr->strength-saturating $hr $k)`, s = x / (x + k), x = |ln ratio|,
  for every compound -> disease link whose ratio is a primary endpoint (approved indications and the human studies);
  k = the median x over the approved compounds' grading outcome ratios (`saturation_k`), so a median-effect drug gets
  0.5, the floor a link with no usable ratio keeps. `hr_strength_saturating` mirrors the MeTTa function (a test
  evaluates both on PeTTa).
* Truth values: strength by the rules in `STRENGTH` (one rule per link kind, the same for every link of the kind),
  confidence = `(evidence-confidence <Category>)` read from epistemic_calibration.metta. No c = 1.0 is ever emitted.

    python scripts/atlas/build_compounds.py            # (re)write atlas_compounds_cvd.metta
    python scripts/atlas/build_compounds.py --check    # exit 1 if the file on disk differs from a fresh build

Standard library only. `build()`, `load_confidences()`, `pathway_symbol()` and `assemble()` are imported by
tests/test_atlas_compounds.py.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "pln_chat"))
from core.atlas_evidence import outcome_interval, outcome_note  # noqa: E402

SNAPSHOT = ROOT / "data" / "atlas" / "compounds_cvd.json"
CALIBRATION = ROOT / "kb/rules/epistemic_calibration.metta"
TARGET = ROOT / "atlas_compounds_cvd.metta"
DISEASE = "CardiovascularDisease"

#: The contract's Compound -> Gene table, verbatim. Every other ChEMBL action type: no link (listed in the output).
ACTION_SIGN = {
    "INHIBITOR": "Neg", "ANTAGONIST": "Neg", "BLOCKER": "Neg", "NEGATIVE MODULATOR": "Neg",
    "AGONIST": "Pos", "ACTIVATOR": "Pos", "POSITIVE MODULATOR": "Pos", "OPENER": "Pos",
}

#: ChEMBL target types whose components are each a target of the mechanism: a single protein, or a family whose
#: members the drug acts on alike (aspirin on PTGS1 and PTGS2). A complex, a complex group or a chimeric protein is
#: linked only through the snapshot's curated principal subunits (`complex_principal_subunits`, each with its
#: UniProt quote), because one link per subunit would count one mechanism once per subunit.
LINKABLE_TARGET_TYPES = frozenset({"SINGLE PROTEIN", "PROTEIN FAMILY"})

#: One strength rule per link kind (the magnitude of a link that has no reported effect size is not curated per link).
#: The numbers are the ones the KB already uses: 0.9 is the contract's own example for a ChEMBL mechanism link;
#: 0.80 sits inside the curated-prior range of mechanistic_bridges.metta (0.70-0.85) for a stated core role;
#: the human-outcome rule is `hr_strength_saturating` (evidence_calibration.metta `hr->strength-saturating`), with
#: FLOOR when a link has no usable primary-endpoint ratio.
STRENGTH = {
    "compound_gene_direct": 0.9,
    "compound_gene_indirect": 0.7,
    "gene_pathway": 0.8,
}


#: The strength of a compound -> disease link with no usable primary-endpoint ratio (no trial, a null or secondary
#: endpoint, a combination's ratio, an endpoint outside CardiovascularDisease). With k the median effect, it reads
#: "assume a typical proven effect".
FLOOR = 0.5


def hr_strength_saturating(hr: float, k: float) -> float:
    """evidence_calibration.metta `(hr->strength-saturating $hr $k)`, verbatim: x = |ln hr|, s = x / (x + k).

    A protective ratio r and a harmful 1/r give the same s; the direction is the link's sign (Neg / Pos). The MeTTa
    function computes ln as (log-math e hr); tests/test_atlas_compounds.py evaluates it on PeTTa and compares."""
    if not (hr > 0 and k > 0):
        raise ValueError(f"the saturating rule needs a ratio > 0 and k > 0, not {hr}, {k}")
    x = abs(math.log(hr))
    return x / (x + k)


def mechanism_category(max_phase: float | None) -> str:
    """A ChEMBL mechanism of a marketed drug (phase 4) is MultipleHumanTrials, as in the contract's example; of a
    clinical candidate (phase 1-3) SingleHumanTrial; of anything else (no clinical phase) InVitro."""
    if max_phase is not None and max_phase >= 4:
        return "MultipleHumanTrials"
    if max_phase is not None and max_phase >= 1:
        return "SingleHumanTrial"
    return "InVitro"


#: Mapped terms whose Reactome id measures something opposite to or unrelated to the term (workstream A's finding,
#: 2026-11-29): Pathway_OxidativeStress -> R-HSA-3299685 Detoxification of ROS (the opposite activity),
#: Pathway_AirwayInflammation -> R-HSA-9818026 NFE2L2 regulating inflammation genes, Pathway_ArterialStiffness ->
#: R-HSA-5683057 MAPK family cascades. Reactome membership there is kept as membership only, never signed.
NO_SIGN_PATHWAYS = frozenset({"Pathway_OxidativeStress", "Pathway_AirwayInflammation", "Pathway_ArterialStiffness"})

#: `outcome_effects` record uses: "indication" grades the approved indication link; "indication_floor" is recorded but
#: leaves the floor (a null primary endpoint, or an endpoint outside CardiovascularDisease); "human_evidence" belongs to a
#: compound that is not Approved, whose human_evidence record of the same PMID is already its link.
OUTCOME_USES = frozenset({"indication", "indication_floor", "human_evidence"})

GENE_PATHWAY_CATEGORY = "AnimalStudies_Replicated"   # mechanistic consensus, as mechanistic_bridges.metta maps it
INDICATION_CATEGORY = "MultipleHumanTrials"          # a phase-4 indication rests on more than one adequate trial
DESIGN_CATEGORY = {                                   # human study design -> tier (legacy RCT_Human is unused)
    "RandomizedControlledTrial": "SingleHumanTrial",
    "MetaAnalysisOfRCTs": "MultipleHumanTrials",
    "ObservationalCohort": "Epidemiological",
}
#: designs whose primary-endpoint ratio the saturating rule reads; any other design's ratio gives direction only
RANDOMIZED_DESIGNS = frozenset({"RandomizedControlledTrial", "MetaAnalysisOfRCTs"})
DESIGN_LABEL = {"RandomizedControlledTrial": "RCT", "MetaAnalysisOfRCTs": "meta-analysis of RCTs",
                "ObservationalCohort": "cohort"}
DIRECTION_SIGN = {"benefit": "Neg", "harm": "Pos"}   # "null" -> no link, a HumanNull fact


# ── helpers ──────────────────────────────────────────────────────────────────────────────────────────────────────

def load_confidences(path: Path = CALIBRATION) -> dict[str, float]:
    """Every `(= (evidence-confidence <Cat>) <n>)` of the confidence authority."""
    text = path.read_text(encoding="utf-8")
    pairs = re.findall(r"^\(=\s*\(evidence-confidence\s+(\S+)\)\s+([0-9.]+)\)", text, flags=re.M)
    return {cat: float(n) for cat, n in pairs}


def pathway_symbol(term: str) -> str:
    """Workstream A's rule, verbatim: `Pathway_` + the term split on non-alphanumerics, each token's first character
    upper-cased and the rest kept ("mTOR signaling" -> Pathway_MTORSignaling)."""
    return "Pathway_" + "".join(t[:1].upper() + t[1:] for t in re.split(r"[^A-Za-z0-9]+", term) if t)


def gene_symbol(hgnc: str) -> str:
    """`Gene_<HGNC symbol>`, sanitised as cellage_etl.atom does."""
    s = re.sub(r"_+", "_", re.sub(r"[^A-Za-z0-9_]+", "_", hgnc.strip())).strip("_")
    return "Gene_" + s


_ASCII = {"\u2013": "-", "\u2014": "-", "\u2212": "-", "\u00b7": ".", "\u2265": ">=", "\u2264": "<=", "\u00b1": "+/-",
          "\u03b1": "alpha", "\u03b2": "beta", "\u03ba": "kappa", "\u00b5": "u", "\u03bc": "u", "\u2018": "'", "\u2019": "'",
          "\u201c": "'", "\u201d": "'", "\u00d7": "x", "\u2010": "-", "\u2011": "-", "\u00a0": " "}


def mstr(text: str) -> str:
    """A MeTTa string literal: ASCII, no double quote, no backslash, one line."""
    t = text.replace("\\", "/").replace('"', "'")
    for k, v in _ASCII.items():
        t = t.replace(k, v)
    t = unicodedata.normalize("NFKD", t)
    t = "".join(ch for ch in t if not unicodedata.combining(ch))
    t = re.sub(r"\s+", " ", t).strip()
    t = t.encode("ascii", "replace").decode("ascii")
    return f'"{t}"'


def num(x: float) -> str:
    return repr(round(float(x), 6))


def stv(s: float, c: float) -> str:
    assert 0.0 <= s <= 1.0 and 0.0 < c < 1.0, (s, c)
    return f"(stv {num(s)} {num(c)})"


# ── assembly: snapshot -> records ──────────────────────────────────────────────────────────────────────────────

#: MeSH Cerebrovascular Disorders. Stroke is under C14 too, but workstream A files Stroke outside CardiovascularDisease,
#: so a cerebrovascular descriptor does not make a compound Approved for CardiovascularDisease.
CEREBROVASCULAR = "C10.228.140.300"


def _cv_indications(snap: dict, rec: dict) -> list[dict]:
    """Phase-4 ChEMBL indications whose MeSH descriptor lies under C14 (Cardiovascular Diseases), cerebrovascular
    descriptors excluded."""
    out = []
    for ind in rec.get("indications", []):
        if float(ind.get("max_phase_for_ind") or 0) < 4 or not ind.get("mesh_id"):
            continue
        trees = snap["mesh"].get(ind["mesh_id"], {}).get("tree_numbers", [])
        if any(t.startswith("C14") for t in trees) and not any(t.startswith(CEREBROVASCULAR) for t in trees):
            out.append(ind)
    return sorted(out, key=lambda i: i["mesh_id"])


def human_strength(h: dict, k: float) -> float:
    """A human study's link strength: the saturating ratio rule on its ratio when the ratio is the study's PRIMARY
    endpoint (or a meta-analysis's primary pooled outcome); a secondary or modified-ITT endpoint supports the direction
    only and gets the floor, as does a study that states no ratio, and so does an observational cohort (its ratio is
    confounded, so it gives the direction, not a drug's effect size; the ratio stays in the snapshot as data). Every
    record with a ratio says which endpoint it is (`endpoint_role`)."""
    if h.get("hr") is None:
        return FLOOR
    role = h.get("endpoint_role")
    if role not in ("primary", "secondary"):
        raise ValueError(f"{h['compound']} PMID {h['pmid']}: a ratio without its endpoint_role")
    if h["design"] not in RANDOMIZED_DESIGNS:
        return FLOOR      # an observational ratio is confounded: direction only, as the MR links (coordinator, 2026-11-29)
    return hr_strength_saturating(h["hr"], k) if role == "primary" else FLOOR


def indication_outcome(snap: dict, compound: str) -> dict | None:
    """The `outcome_effects` record that grades `compound`'s approved-indication link, or None (the link keeps the
    floor). Refuses a record that could not grade a protective link: more than one per compound, a ratio not below 1,
    a CI that reaches 1 (a null) or does not hold the ratio, or a design outside the RCT / meta-analysis tiers."""
    recs = [r for r in snap.get("outcome_effects", {}).get("records", []) if r["compound"] == compound]
    for r in recs:
        if r["use"] not in OUTCOME_USES:
            raise ValueError(f"unknown outcome_effects use {r['use']!r} for {compound}")
    used = [r for r in recs if r["use"] == "indication"]
    if not used:
        return None
    if len(used) > 1:
        raise ValueError(f"{compound}: more than one outcome record grades the indication link (it would be counted twice)")
    r = used[0]
    lo, hi = outcome_interval(r)
    if not (r["hr"] < 1.0 and lo <= r["hr"] <= hi < 1.0):
        raise ValueError(f"{compound}: ratio {r['hr']} ({lo}-{hi}) is not a significant protective effect")
    if r.get("endpoint_role") != "primary":
        raise ValueError(f"{compound}: an effect size comes only from a primary endpoint, not {r.get('endpoint_role')!r}")
    if r["design"] not in ("RandomizedControlledTrial", "MetaAnalysisOfRCTs"):
        raise ValueError(f"{compound}: design {r['design']} cannot grade the indication link")
    return r


def fda_approvals(snap: dict) -> dict[str, list[dict]]:
    """{compound: its snapshotted openFDA labels with use 'approval'}: a cardiovascular indication on the FDA label that
    ChEMBL 37 does not list yet. Such a compound is Approved (the approval source names FDALabel and the set_id)."""
    out: dict[str, list[dict]] = {}
    for l in snap.get("fda_labels", {}).get("labels", []):
        if l["use"] == "approval":
            out.setdefault(l["compound"], []).append(l)
    return {k: sorted(v, key=lambda l: l["set_id"]) for k, v in out.items()}


def approved_compounds(snap: dict) -> list[str]:
    """The candidates ChEMBL files as Approved (a phase-4 C14 indication), sorted. k of the saturating rule is computed
    over these only, so an approval taken from an FDA label (`fda_approvals`) does not move it."""
    return sorted(c["name"] for c in snap["candidates"]
                  if c["name"] in snap["chembl"] and _cv_indications(snap, snap["chembl"][c["name"]]))


def saturation_k(snap: dict) -> dict:
    """k of the saturating rule: the MEDIAN x = |ln ratio| over the approved compounds' grading outcome ratios (the
    `outcome_effects` records that grade an indication link: primary endpoint, CI below 1). Returned with its
    derivation, which the generated file states: {"k" (the median to 6 decimals), "median", "n", "rows": [(compound,
    ratio, x), ...] sorted by x}."""
    rows = []
    for name in approved_compounds(snap):         # ChEMBL-approved only (see approved_compounds)
        oe = indication_outcome(snap, name)
        if oe is not None:
            rows.append((name, oe["hr"], abs(math.log(oe["hr"]))))
    if not rows:
        raise ValueError("no approved compound has a grading outcome ratio: k is undefined")
    rows.sort(key=lambda r: (r[2], r[0]))
    med = statistics.median(r[2] for r in rows)
    # k is used as written in the generated file (6 decimals), so (hr->strength-saturating ratio k) on the atom's k
    # reproduces every emitted strength
    return {"k": round(med, 6), "median": med, "n": len(rows), "rows": rows}


def _mapped_pathways(snap: dict) -> list[dict]:
    """The ALIS-mapped pathways, one per distinct term, with their symbol."""
    seen: dict[str, dict] = {}
    for row in snap["alis_pathway_mapping"]["rows"]:
        sym = pathway_symbol(row["pathway"])
        seen.setdefault(sym, {**row, "symbol": sym})
    return [seen[k] for k in sorted(seen)]


def assemble(snap: dict, conf: dict[str, float]) -> dict:
    """Every fact and link the file will hold, as plain records (the tests read these too)."""
    cands = sorted(snap["candidates"], key=lambda c: c["name"])
    names = {c["name"] for c in cands}
    effects: list[dict] = []          # {from,to,sign,s,c,kind,ref,cat}
    approved: list[dict] = []
    not_linked_mech: list[dict] = []
    nulls: list[dict] = []
    memberships: list[dict] = []
    k = saturation_k(snap)["k"]

    # 1. Compound -> Gene, and the approved indication
    target_genes: dict[str, set[str]] = {}
    seen_pairs: set[tuple[str, str]] = set()
    for c in cands:
        rec = snap["chembl"].get(c["name"])
        if rec is None:
            continue
        for m in sorted(rec.get("mechanisms", []), key=lambda m: m["mec_id"]):
            t = snap["targets"].get(m["target_chembl_id"] or "", {})
            act = (m.get("action_type") or "").upper()
            ref_base = f"{rec['molecule_chembl_id']}:{act}:{m.get('target_chembl_id')}"
            human = t.get("organism") == "Homo sapiens"
            genes = sorted({comp["hgnc_symbol"] for comp in t.get("components", []) if comp.get("hgnc_symbol")}) if human else []
            principal = snap["complex_principal_subunits"].get(m.get("target_chembl_id") or "")
            if act not in ACTION_SIGN:
                not_linked_mech.append({"compound": c["name"], "ref": ref_base, "why": f"action type {act or 'none'} is not in the contract's sign table"})
                continue
            if not genes:
                not_linked_mech.append({"compound": c["name"], "ref": ref_base, "why": f"target {t.get('pref_name')} ({t.get('organism')}, {t.get('target_type')}) has no human protein gene symbol"})
                continue
            if t.get("target_type") not in LINKABLE_TARGET_TYPES:
                if principal is None:
                    not_linked_mech.append({"compound": c["name"], "ref": ref_base, "why": f"target {t.get('pref_name')} is a {t.get('target_type')} of {len(genes)} subunits with no curated principal subunit; one link per subunit would count one mechanism {len(genes)} times"})
                    continue
                genes = sorted(principal["genes"])
            cat = mechanism_category(rec.get("max_phase"))
            s = STRENGTH["compound_gene_direct" if m.get("direct_interaction") else "compound_gene_indirect"]
            for g in genes:
                if (c["name"], gene_symbol(g)) in seen_pairs:
                    continue                      # one mechanism filed under several salt forms, or twice
                seen_pairs.add((c["name"], gene_symbol(g)))
                effects.append({"from": c["name"], "to": gene_symbol(g), "sign": ACTION_SIGN[act], "s": s, "c": conf[cat],
                                "kind": "ChEMBLMechanism", "ref": f"{ref_base}:{g}", "cat": cat, "layer": "compound_gene"})
                target_genes.setdefault(g, set()).add(c["name"])
        cv = _cv_indications(snap, rec)
        fda = fda_approvals(snap).get(c["name"], [])
        if cv or fda:
            if cv:
                ref = f"{rec['molecule_chembl_id']}:phase4:" + ",".join(sorted({i["mesh_id"] for i in cv}))
                approved.append({"compound": c["name"], "ref": ref, "headings": sorted({i["mesh_heading"] for i in cv}),
                                 "kind": "ChEMBLIndication"})
                link_kind = "ChEMBLIndication"
            else:
                # ChEMBL lags the FDA: the openFDA label is the approval (the set_ids name it)
                ref = "; ".join(f"FDA set_id:{l['set_id']} {l['brand']} effective {l['effective_time']}" for l in fda)
                approved.append({"compound": c["name"], "ref": ref, "headings": [l["indication_quote"] for l in fda],
                                 "kind": "FDALabel"})
                link_kind = "FDALabelIndication"
            # One link per approved compound. Its landmark outcome trial, when one grades it, sets the strength (the
            # saturating rule on its primary-endpoint ratio, the sign staying Neg); otherwise the floor. The tier stays
            # the approval tier either way (coordinator's decision, 2026-11-29).
            oe = indication_outcome(snap, c["name"])
            if oe is None:
                s, cat = FLOOR, INDICATION_CATEGORY
            else:
                s, cat = hr_strength_saturating(oe["hr"], k), INDICATION_CATEGORY
                ref += (f"; PMID:{oe['pmid']}; {oe['trial']}; {DESIGN_LABEL[oe['design']]}; {outcome_note(oe)}")
            effects.append({"from": c["name"], "to": DISEASE, "sign": "Neg", "s": s, "c": conf[cat],
                            "kind": link_kind, "ref": ref, "cat": cat, "layer": "compound_disease",
                            "outcome_pmid": oe["pmid"] if oe else None})

    # 2. Gene -> Pathway: membership by Reactome id / ancestor (or GO id where the mapping has no Reactome id)
    mapped = _mapped_pathways(snap)
    for g in sorted(target_genes):
        info = snap["genes"].get(g)
        if not info:
            continue
        for p in mapped:
            hit = None
            if p.get("reactome_id"):
                for pw in sorted(info.get("pathways", []), key=lambda x: x["pathwayId"]):
                    anc = snap["reactome_ancestors"].get(pw["pathwayId"], {}).get("ancestors", [])
                    if pw["pathwayId"] == p["reactome_id"]:
                        hit = ("Reactome", f"{pw['pathwayId']}")
                        break
                    if p["reactome_id"] in anc:
                        hit = ("Reactome", f"{pw['pathwayId']}<{p['reactome_id']}")
                        break
            else:
                gos = set(info.get("go_ids", []))
                for go in p.get("go_ids", []):
                    if go in gos:
                        hit = ("GeneOntology", go)
                        break
            if hit:
                memberships.append({"gene": gene_symbol(g), "pathway": p["symbol"], "kind": hit[0], "ref": hit[1]})
    member_set = {(m["gene"], m["pathway"]) for m in memberships}
    for r in sorted(snap["gene_pathway_roles"], key=lambda r: (r["gene"], r["pathway"])):
        key = (gene_symbol(r["gene"]), r["pathway"])
        if key not in member_set:
            raise ValueError(f"a signed role for a pair with no membership: {key}")
        if r.get("sign") not in ("Pos", "Neg"):
            continue
        if key[1] in NO_SIGN_PATHWAYS:
            raise ValueError(f"{key[1]} is membership-only (its Reactome id does not measure the term): {key}")
        effects.append({"from": key[0], "to": key[1], "sign": r["sign"], "s": STRENGTH["gene_pathway"],
                        "c": conf[GENE_PATHWAY_CATEGORY], "kind": r["source"], "ref": r["reference"],
                        "cat": GENE_PATHWAY_CATEGORY, "layer": "gene_pathway"})

    # 3. Compound -> Disease: human studies
    for h in sorted(snap["human_evidence"], key=lambda h: (h["compound"], h["pmid"])):
        if h["compound"] not in names or h.get("use") != "link":
            continue
        cat = DESIGN_CATEGORY[h["design"]]
        ref = f"PMID:{h['pmid']}"
        if h["direction"] == "null":
            nulls.append({"compound": h["compound"], "kind": "PubMed" + h["design"], "ref": ref, "pmid": h["pmid"], "cat": cat})
            continue
        effects.append({"from": h["compound"], "to": DISEASE, "sign": DIRECTION_SIGN[h["direction"]], "s": human_strength(h, k),
                        "c": conf[cat], "kind": "PubMed" + h["design"], "ref": ref, "cat": cat, "layer": "compound_disease"})

    linked = {e["from"] for e in effects}
    unlinked = []
    for c in cands:
        if c["name"] not in linked:
            unlinked.append({"compound": c["name"], "why": c.get("unlinked_reason") or _unlinked_reason(snap, c, not_linked_mech)})
    display = sorted(snap.get("display_names", {}).get("rows", []), key=lambda d: d["symbol"])
    for d in display:
        if d["symbol"] not in names or d["display"] == d["symbol"]:
            raise ValueError(f"display name for a non-candidate or identical to its symbol: {d}")
    return {"candidates": cands, "approved": approved, "effects": effects, "not_linked_mech": not_linked_mech,
            "memberships": memberships, "nulls": nulls, "unlinked": unlinked, "display": display}


def _unlinked_reason(snap: dict, c: dict, not_linked: list[dict]) -> str:
    rec = snap["chembl"].get(c["name"])
    bits = []
    if rec is None or not rec.get("mechanisms"):
        bits.append("no ChEMBL mechanism of action")
    else:
        bits.append("ChEMBL mechanism(s) give no link: " + "; ".join(n["why"] for n in not_linked if n["compound"] == c["name"]))
    bits.append("no phase-4 cardiovascular indication and no human cardiovascular-outcome study in the snapshot")
    return "; ".join(bits)


# ── rendering ────────────────────────────────────────────────────────────────────────────────────────────────

def _header(snap: dict, conf: dict[str, float]) -> list[str]:
    cats = sorted({DESIGN_CATEGORY[k] for k in DESIGN_CATEGORY} | {INDICATION_CATEGORY, GENE_PATHWAY_CATEGORY,
                                                                   "MultipleHumanTrials", "SingleHumanTrial", "InVitro"})
    lines = [
        ";; atlas_compounds_cvd.metta",
        ";; GENERATED by scripts/atlas/build_compounds.py from data/atlas/compounds_cvd.json -- do not edit by hand.",
        ";; Regenerate:  python scripts/atlas/build_compounds.py      Check:  python scripts/atlas/build_compounds.py --check",
        ";;",
        ";; Workstream B of docs/atlas_pln/CONTRACT.md: the cardiovascular-disease candidate pool and the compound-side",
        ";; evidence. Sources (each fact's query and retrieval date are in the snapshot):",
    ]
    for key in sorted(snap["sources"]):
        lines.append(f";;   {key}: {snap['sources'][key]}")
    sk = saturation_k(snap)
    lines += [
        f";; Snapshot retrieved: {snap['retrieved']}.",
        ";;",
        ";; Own stack only: this file is in no existing stack (not _INFERENCE_STACK, not any pln_runner stack).",
        ";; Non-chaining facts: CandidateFor, CandidateReason, DisplayName, Approved, ApprovedSource, GeneInPathway,",
        ";;   GeneInPathwaySource, MechanismNotLinked, HumanNull, CandidateUnlinked.",
        ";; (DisplayName <Symbol> \"<INN>\"): the human name of a candidate whose KB symbol is not its INN (Colchine is",
        ";;   DrugAge's own spelling, kept so the DrugAge rows attach); the symbols are unchanged.",
        ";; Chaining links: (Effect <from> <to> <Pos|Neg> (stv s c)), each followed on the next line by",
        ";;   (EffectSource <from> <to> <SourceKind> \"<reference>\" <EvidenceCategory>).",
        ";;",
        ";; Truth values. Confidence = (evidence-confidence <EvidenceCategory>) of epistemic_calibration.metta, read by",
        ";; the builder (" + ", ".join(f"{c} {conf[c]}" for c in cats) + ").",
        ";;   Compound -> Gene: ChEMBL action type -> sign (contract table); s 0.9 (direct interaction) / 0.7 (indirect);",
        ";;     category by the molecule's ChEMBL max phase: 4 MultipleHumanTrials, 1-3 SingleHumanTrial, else InVitro.",
        ";;   Gene -> Pathway: sign only where the gene's role is stated (UniProt function / Reactome, quoted in the",
        ";;     snapshot); s 0.8; AnimalStudies_Replicated (mechanistic consensus, as mechanistic_bridges.metta maps it).",
        ";;   Compound -> Disease: phase-4 indication under MeSH C14 (cerebrovascular C10.228.140.300 excluded) -> Neg;",
        ";;     or, where ChEMBL lags the FDA, a cardiovascular indication on the openFDA label (ApprovedSource FDALabel",
        ";;     with the set_id; the link's source kind FDALabelIndication). k below is computed from the ChEMBL-approved",
        ";;     compounds only, so the label approvals do not move it.",
        ";;     Graded by the compound's landmark cardiovascular outcome trial when one has a significant protective ratio",
        ";;     (snapshot outcome_effects, use 'indication'; PMID and ratio in the EffectSource reference): s =",
        ";;     (hr->strength-saturating ratio k) of evidence_calibration.metta, x = |ln ratio|, s = x / (x + k); the",
        ";;     sign stays Neg. The tier stays MultipleHumanTrials, the approval tier (approval",
        ";;     rests on the whole development programme), whatever the trial's design, which the reference records.",
        ";;     No such trial (none, a null primary endpoint, or an endpoint outside",
        ";;     CardiovascularDisease): the floor, s 0.5, MultipleHumanTrials; the snapshot says why per compound.",
        ";;     human studies: RCT SingleHumanTrial, meta-analysis of RCTs MultipleHumanTrials, cohort Epidemiological;",
        ";;     s = (hr->strength-saturating ratio k) on a randomized trial's (or RCT meta-analysis's) primary-endpoint",
        ";;     ratio; 0.5 when none is stated, and for an observational cohort (a confounded ratio: direction only).",
        ";;     Confidence 1.0 is never used: lib_pln's Truth_Revision has no result at c = 1.",
        ";;   A reported null gives a HumanNull fact and no link; a reported harm gives Pos.",
        ";;   An effect size comes only from a trial's primary endpoint (or a meta-analysis's primary pooled outcome); a",
        ";;     secondary or modified-ITT endpoint supports the direction only, at the strength floor 0.5.",
        ";;   For an approved compound the indication is the one human link: its outcome trial grades that link and is",
        ";;     not added as a second one (it would be counted twice).",
        ";;",
        f";; k of the saturating rule = {num(sk['k'])}: the MEDIAN of x = |ln ratio| over the n = {sk['n']} ChEMBL-approved compounds",
        ";;   whose indication link an outcome ratio grades (primary endpoint, CI below 1), so a median-effect drug gets",
        ";;   s = 0.5, the floor of a link with no usable ratio. The list it came from (compound ratio x, by x):",
    ]
    for i in range(0, len(sk["rows"]), 4):
        lines.append(";;   " + "; ".join(f"{n} {num(r)} {x:.4f}" for n, r, x in sk["rows"][i:i + 4]))
    lines += [
        f"(OutcomeRatioHalfSaturation {num(sk['k'])})",
        "",
    ]
    return lines


def render(snap: dict, conf: dict[str, float]) -> str:
    a = assemble(snap, conf)
    out = _header(snap, conf)

    def effect_lines(e: dict) -> list[str]:
        return [f"(Effect {e['from']} {e['to']} {e['sign']} {stv(e['s'], e['c'])})",
                f"(EffectSource {e['from']} {e['to']} {e['kind']} {mstr(e['ref'])} {e['cat']})"]

    out.append(";; ================================================================")
    out.append(";; 1. Candidate pool")
    out.append(";; ================================================================")
    for c in a["candidates"]:
        out.append(f"(CandidateFor {DISEASE} {c['name']})")
        out.append(f"(CandidateReason {DISEASE} {c['name']} {c['part']} {mstr(c['why'])})")
    out.append("")
    for d in a["display"]:
        out.append(f"(DisplayName {d['symbol']} {mstr(d['display'])})")
    out.append("")
    for ap in sorted(a["approved"], key=lambda x: x["compound"]):
        out.append(f"(Approved {ap['compound']} {DISEASE})")
        out.append(f"(ApprovedSource {ap['compound']} {DISEASE} {ap['kind']} {mstr(ap['ref'] + ' ' + '; '.join(ap['headings']))})")
    out.append("")

    out.append(";; ================================================================")
    out.append(";; 2. Compound -> Gene (ChEMBL mechanism of action)")
    out.append(";; ================================================================")
    for e in sorted((e for e in a["effects"] if e["layer"] == "compound_gene"), key=lambda e: (e["from"], e["to"], e["ref"])):
        out += effect_lines(e)
    out.append(";; Mechanisms that give no link (action type outside the contract table, or no human gene):")
    for n in sorted({(n["compound"], n["ref"]): n for n in a["not_linked_mech"]}.values(), key=lambda n: (n["compound"], n["ref"])):
        out.append(f"(MechanismNotLinked {n['compound']} {mstr(n['ref'])} {mstr(n['why'])})")
    out.append("")

    out.append(";; ================================================================")
    out.append(";; 3. Gene -> Pathway (ALIS-mapped pathways; membership, then signed roles)")
    out.append(";; ================================================================")
    for m in sorted(a["memberships"], key=lambda m: (m["gene"], m["pathway"])):
        out.append(f"(GeneInPathway {m['gene']} {m['pathway']})")
        out.append(f"(GeneInPathwaySource {m['gene']} {m['pathway']} {m['kind']} {mstr(m['ref'])})")
    out.append("")
    for e in sorted((e for e in a["effects"] if e["layer"] == "gene_pathway"), key=lambda e: (e["from"], e["to"])):
        out += effect_lines(e)
    out.append("")

    out.append(";; ================================================================")
    out.append(";; 4. Compound -> Disease (approved indication; human studies)")
    out.append(";; ================================================================")
    for e in sorted((e for e in a["effects"] if e["layer"] == "compound_disease"), key=lambda e: (e["from"], e["kind"], e["ref"])):
        out += effect_lines(e)
    out.append(";; Reported nulls: no link, recorded because a null and an absence are different answers.")
    for n in sorted(a["nulls"], key=lambda n: (n["compound"], n["ref"])):
        out.append(f"(HumanNull {n['compound']} {DISEASE} {mstr(n['pmid'])} {n['cat']})")
    out.append("")

    out.append(";; ================================================================")
    out.append(";; 5. Candidates with no link at all, and why")
    out.append(";; ================================================================")
    for u in sorted(a["unlinked"], key=lambda u: u["compound"]):
        out.append(f"(CandidateUnlinked {DISEASE} {u['compound']} {mstr(u['why'])})")
    out.append("")
    return "\n".join(out)


def build(snapshot: Path = SNAPSHOT, calibration: Path = CALIBRATION) -> str:
    snap = json.loads(snapshot.read_text(encoding="utf-8"))
    return render(snap, load_confidences(calibration))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="exit 1 if the file on disk differs from a fresh build")
    args = ap.parse_args(argv)
    text = build()
    if args.check:
        same = TARGET.exists() and TARGET.read_text(encoding="utf-8") == text
        print("up to date" if same else f"{TARGET.name} differs from a fresh build")
        return 0 if same else 1
    TARGET.write_text(text, encoding="utf-8")
    print(f"wrote {TARGET.relative_to(ROOT)} ({text.count(chr(10))} lines)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
