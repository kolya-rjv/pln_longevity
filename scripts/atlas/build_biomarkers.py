#!/usr/bin/env python3
"""Generate atlas_biomarkers_cvd.metta from the committed snapshot data/atlas/biomarkers_cvd.json.

Workstream F of the atlas build (docs/atlas_pln/CONTRACT.md, "The causal biomarker layer"): biomarker nodes between the
candidates and cardiovascular disease, so that a route can pass a node whose relevance to a request is read off the
LinAge2 PC rows (the mechanism categories are too coarse to carry a cited direction from a drug target).

Offline and deterministic: the script reads only the two snapshots (data/atlas/biomarkers_cvd.json, and
data/atlas/compounds_cvd.json to check which outcome trial each compound's disease link rests on) and
`epistemic_calibration.metta` (the confidence authority); it sorts what it emits and writes no timestamp of its own.

What the script DECIDES, and nothing else:

* Biomarker -> disease: `(Effect <Biomarker> <outcome> Pos ...)`. Strength = the hazard-ratio rule's floor, 0.5: a
  Mendelian randomization estimate gives the DIRECTION of the causal effect, not a drug-scale size (it estimates a lifelong
  genetic exposure, and its "per unit" is each source's own unit); the per-unit estimate stays in the snapshot as data.
  Confidence = `(evidence-confidence <tier>)`, the tier being the design (Mendelian randomization ->
  MendelianRandomization). The sign is Pos: every source states that a higher biomarker
  raises the outcome (equivalently that a lower one lowers it).
* Drug -> biomarker: `(Effect <Compound> <Biomarker> Neg ...)`, the sign stated by the source (the drug lowers the
  biomarker). Strength = the hazard-ratio rule's floor, 0.5 (a biomarker change is not a ratio of risks, and no
  documented calibration maps it to a strength; the change is in the snapshot and the reference). Confidence = the
  design's tier: one RCT -> SingleHumanTrial, a meta-analysis of RCTs or two or more RCTs -> MultipleHumanTrials.
* Evidence ids: every link gets `(EvidenceId <from> <to> "<study id>")`. A drug -> biomarker link from the same study as
  the compound's disease link (the snapshot's `shares_outcome_trial`) also gives that disease link the same id, after the
  builder has checked, in compounds_cvd.json, that the compound's disease link does rest on that study (and, the other
  way, that no drug -> biomarker link quietly cites a study the disease link rests on). A link may carry further ids
  (`also_study_ids`): a study it overlaps whose result is a null on the disease (a `human_nulls` record of the compound in
  compounds_cvd.json), so that the ranker can see that a surrogate route shares a study with a null outcome result.
* Relevance: `(BiomarkerRelevance <Biomarker> <condition>)` with `(BiomarkerRelevanceSource ...)` quoting the MeSH scope
  note that defines the condition by the biomarker.
* No c = 1.0 is ever emitted.

    python scripts/atlas/build_biomarkers.py            # (re)write atlas_biomarkers_cvd.metta
    python scripts/atlas/build_biomarkers.py --check    # exit 1 if the file on disk differs from a fresh build

Standard library only. `build()`, `assemble()` and `load_confidences()` are imported by tests/test_atlas_biomarkers.py.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_compounds import load_confidences  # noqa: E402  (the compound layer's own reading)

ROOT = Path(__file__).resolve().parent.parent.parent
SNAPSHOT = ROOT / "data" / "atlas" / "biomarkers_cvd.json"
COMPOUNDS = ROOT / "data" / "atlas" / "compounds_cvd.json"
CALIBRATION = ROOT / "kb/rules/epistemic_calibration.metta"
TARGET = ROOT / "atlas_biomarkers_cvd.metta"
DISEASE = "CardiovascularDisease"

#: the floor of evidence_calibration.metta's hazard-ratio rule: the strength of a link with no ratio to grade it
FLOOR = 0.50
#: design -> tier of a drug -> biomarker link
DRUG_TIER = {"RandomizedControlledTrial": "SingleHumanTrial", "MetaAnalysisOfRCTs": "MultipleHumanTrials",
             "TwoRandomizedControlledTrials": "MultipleHumanTrials"}
#: design -> tier of a biomarker -> disease link
BIOMARKER_TIER = {"MendelianRandomization": "MendelianRandomization",
                  "MendelianRandomizationMetaAnalysis": "MendelianRandomization"}
#: design -> EffectSource kind
SOURCE_KIND = {"RandomizedControlledTrial": "PubMedRandomizedControlledTrial", "MetaAnalysisOfRCTs": "PubMedMetaAnalysis",
               "TwoRandomizedControlledTrials": "PubMedRandomizedControlledTrial",
               "MendelianRandomization": "PubMedMendelianRandomization",
               "MendelianRandomizationMetaAnalysis": "PubMedMendelianRandomization"}
SYMBOL = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")


def fnum(x: float) -> str:
    return f"{x:.6f}".rstrip("0").rstrip(".") if "." in f"{x:.6f}" else str(x)


def text(s: str) -> str:
    """A MeTTa string literal's content: no double quotes, no backslashes, one line."""
    return " ".join(str(s).replace('"', "'").replace("\\", "/").split())


def outcome_studies(compounds: dict) -> dict[str, set[str]]:
    """{compound: the PMIDs its compound -> CardiovascularDisease link rests on}: the outcome trial that grades an
    approved indication (outcome_effects, use 'indication') and the human studies that are links of their own
    (human_evidence used as a link, with a benefit or a harm; a null is a HumanNull, a subsumed or context record no link)."""
    out: dict[str, set[str]] = {}
    for r in compounds.get("outcome_effects", {}).get("records", []):
        if r.get("use") == "indication":
            out.setdefault(r["compound"], set()).add(f"PMID:{r['pmid']}")
    for h in compounds.get("human_evidence", []):
        if (h.get("outcome") == DISEASE and h.get("use") == "link"
                and h.get("result") in ("ReportedBenefit", "ReportedHarm")):
            out.setdefault(h["compound"], set()).add(f"PMID:{h['pmid']}")
    return out


def null_studies(compounds: dict) -> dict[str, set[str]]:
    """{compound: the PMIDs of its reported nulls on CardiovascularDisease} (compounds_cvd.json human_nulls)."""
    out: dict[str, set[str]] = {}
    for n in compounds.get("human_nulls", []):
        if n.get("outcome") == DISEASE:
            out.setdefault(n["compound"], set()).add(f"PMID:{n['pmid']}")
    return out


def assemble(snap: dict, compounds: dict, conf: dict[str, float]) -> dict:
    """The links and facts, checked: {"biomarker_links", "drug_links", "evidence_ids", "relevance"}. Raises ValueError on
    a record that breaks a rule of this file (a tier or design it does not know, a confidence of 1, a shared id the
    compound snapshot does not support, an id it should have shared)."""
    studies = outcome_studies(compounds)
    nulls = null_studies(compounds)
    pool = {c["name"] for c in compounds.get("candidates", [])}
    biomarkers = {b["symbol"]: b for b in snap["biomarkers"]}
    blinks, dlinks, ids, rel = [], [], [], []
    for b in snap["biomarkers"]:
        sym = b["symbol"]
        if not (SYMBOL.match(sym) and sym.startswith("Biomarker_")):
            raise ValueError(f"{sym}: not a Biomarker_<Name> symbol")
        tier = BIOMARKER_TIER.get(b["design"])
        if tier is None or tier != b["tier"]:
            raise ValueError(f"{sym}: design {b['design']} does not give tier {b['tier']}")
        eff = b["effect"]
        s, c = FLOOR, conf[tier]
        if not (0.0 < c < 1.0):
            raise ValueError(f"{sym}: confidence {c} of {tier} is not in (0, 1)")
        ci = eff.get("ci95") or []
        ref = (f"PMID:{b['pmid']}; {b['design']}; {eff['metric']} {fnum(eff['value'])}"
               + (f" ({fnum(ci[0])}-{fnum(ci[1])})" if len(ci) == 2 else "") + f" per {eff['per']}; {eff['outcome_detail']}")
        blinks.append((sym, b["outcome"], "Pos", s, c, SOURCE_KIND[b["design"]], ref, tier))
        ids.append((sym, b["outcome"], f"PMID:{b['pmid']}"))
    for d in snap["drug_effects"]:
        comp, bio = d["compound"], d["biomarker"]
        if comp not in pool:
            raise ValueError(f"{comp}: not a candidate of the pool (compounds_cvd.json)")
        if bio not in biomarkers:
            raise ValueError(f"{comp} -> {bio}: not a biomarker of this snapshot")
        tier = DRUG_TIER.get(d["design"])
        if tier is None or tier != d["tier"]:
            raise ValueError(f"{comp} -> {bio}: design {d['design']} does not give tier {d['tier']}")
        sid = d["study_id"]
        shared = sid in studies.get(comp, set())
        if d["shares_outcome_trial"] and not shared:
            raise ValueError(f"{comp} -> {bio}: marked as sharing the outcome trial, but {comp}'s disease link does not "
                             f"rest on {sid} (compounds_cvd.json)")
        if shared and not d["shares_outcome_trial"]:
            raise ValueError(f"{comp} -> {bio}: {sid} is the study {comp}'s disease link rests on; mark it shared")
        ref = f"PMID:{d['pmid']}; {d['trial']}; {d['design']}; {d['effect']}"
        if sid != f"PMID:{d['pmid']}":
            ref += f"; study {sid}"
        if d.get("drug_class"):
            ref += f"; class estimate ({d['drug_class']})"
        dlinks.append((comp, bio, "Neg", FLOOR, conf[tier], SOURCE_KIND[d["design"]], ref, tier))
        ids.append((comp, bio, sid))
        if shared:
            ids.append((comp, DISEASE, sid))
        for extra in d.get("also_study_ids", []):
            if extra not in nulls.get(comp, set()):
                raise ValueError(f"{comp} -> {bio}: also_study_ids {extra} is not a reported null of {comp} on {DISEASE} "
                                 f"(compounds_cvd.json human_nulls)")
            ids.append((comp, bio, extra))
            dlinks[-1] = dlinks[-1][:6] + (dlinks[-1][6] + f"; overlaps the null outcome study {extra}",) + dlinks[-1][7:]
    for r in snap["relevance"]:
        if r["biomarker"] not in biomarkers or not SYMBOL.match(r["condition"]):
            raise ValueError(f"relevance {r['biomarker']} -> {r['condition']}: unknown biomarker or bad symbol")
        rel.append((r["biomarker"], r["condition"], r["source"], r["scope_note"]))
    keys = [(a, b) for a, b, *_ in blinks + dlinks]
    if len(keys) != len(set(keys)):
        raise ValueError("two links of this file join the same pair; one link per pair")
    return {"biomarker_links": sorted(blinks), "drug_links": sorted(dlinks), "evidence_ids": sorted(set(ids)),
            "relevance": sorted(rel)}


def render(snap: dict, compounds: dict, conf: dict[str, float]) -> str:
    a = assemble(snap, compounds, conf)
    tiers = sorted({l[7] for l in a["biomarker_links"] + a["drug_links"]})
    out = [
        ";; atlas_biomarkers_cvd.metta",
        ";; GENERATED by scripts/atlas/build_biomarkers.py from data/atlas/biomarkers_cvd.json -- do not edit by hand.",
        ";; Regenerate:  python scripts/atlas/build_biomarkers.py      Check:  python scripts/atlas/build_biomarkers.py --check",
        ";;",
        ";; Workstream F of docs/atlas_pln/CONTRACT.md: the causal biomarker layer. Biomarker nodes sit between the",
        ";; candidates and cardiovascular disease; a route through one counts for a request whose LinAge2 PC rows list the",
        ";; condition the biomarker defines (BiomarkerRelevance; atlas-relevant-biomarker in atlas_ranking.metta).",
        f";; Sources: PubMed through the session's PubMed MCP tools (abstracts), NLM MeSH RDF JSON (scope notes). Snapshot retrieved: {snap['retrieved']}.",
        ";;",
        ";; Own stack only: this file is in core.pln_runner.ATLAS_DATA_FILES and in no other stack; hyperon never loads it.",
        ";; Non-chaining facts: BiomarkerName, BiomarkerRelevance, BiomarkerRelevanceSource, EvidenceId.",
        ";; Chaining links: (Effect <from> <to> <Pos|Neg> (stv s c)), each followed on the next line by",
        ";;   (EffectSource <from> <to> <SourceKind> \"<reference>\" <EvidenceCategory>).",
        ";;",
        ";; Truth values. Confidence = (evidence-confidence <EvidenceCategory>) of epistemic_calibration.metta, read by the builder",
        ";; (" + ", ".join(f"{t} {fnum(conf[t])}" for t in tiers) + ").",
        ";;   Biomarker -> disease: Pos, human genetic causal evidence (Mendelian randomization), independent of every drug",
        ";;     trial; s = the hazard-ratio rule's floor 0.5 (MR gives the direction, not a drug-scale size: it estimates a",
        ";;     lifelong exposure, per each source's own unit; the estimate is in the reference); tier MendelianRandomization.",
        ";;   Drug -> biomarker: Neg, stated by a trial or a meta-analysis of trials; s = the rule's floor 0.5 (a biomarker",
        ";;     change is not a ratio of risks; its size is in the reference); tier by design (RCT SingleHumanTrial,",
        ";;     meta-analysis of RCTs or two RCTs MultipleHumanTrials).",
        ";; (EvidenceId <from> <to> \"<study id>\"): the study a link rests on (the PMID of its primary publication). Links that",
        ";;   share a study id are one piece of evidence: the ranker never revises two routes that share one as independent.",
        ";;   A drug -> biomarker link taken from the drug's own outcome trial gives the compound -> disease link of",
        ";;   atlas_compounds_cvd.metta the same id (the line after it below). A link from a trial that a null outcome",
        ";;   meta-analysis pools also carries the null's study id (HumanNull of atlas_compounds_cvd.metta, same PMID).",
        "",
        ";; ================================================================",
        ";; 1. Biomarker nodes and their causal effect on the disease",
        ";; ================================================================",
    ]
    ids = {}
    for f, t, sid in a["evidence_ids"]:
        ids.setdefault((f, t), []).append(sid)
    names = {b["symbol"]: b["name"] for b in snap["biomarkers"]}

    def link(l: tuple) -> list[str]:
        f, t, sign, s, c, kind, ref, tier = l
        lines = [f"(Effect {f} {t} {sign} (stv {fnum(s)} {fnum(c)}))",
                 f"(EffectSource {f} {t} {kind} \"{text(ref)}\" {tier})"]
        lines += [f"(EvidenceId {f} {t} \"{sid}\")" for sid in sorted(ids.get((f, t), []))]
        return lines

    for l in a["biomarker_links"]:
        out.append(f"(BiomarkerName {l[0]} \"{text(names[l[0]])}\")")
        out += link(l)
    out += ["", ";; ================================================================",
            ";; 2. Drug -> biomarker (the candidate lowers the biomarker)",
            ";; ================================================================"]
    restated: set[tuple[str, str]] = set()
    for l in a["drug_links"]:
        out += link(l)
        for sid in sorted(ids.get((l[0], DISEASE), [])):
            # one line per (compound, study): a compound with two biomarker links from its outcome trial restates it once
            if sid in ids.get((l[0], l[1]), []) and (l[0], sid) not in restated:
                restated.add((l[0], sid))
                out += [f";; the same study as {l[0]}'s outcome-trial link (atlas_compounds_cvd.metta):",
                        f"(EvidenceId {l[0]} {DISEASE} \"{sid}\")"]
    out += ["", ";; ================================================================",
            ";; 3. Relevance: the condition a biomarker defines (a definition: the MeSH scope note)",
            ";; ================================================================"]
    for b, cnd, src, note in a["relevance"]:
        out.append(f"(BiomarkerRelevance {b} {cnd})")
        out.append(f"(BiomarkerRelevanceSource {b} {cnd} \"{src}\" \"{text(note)}\")")
    out.append("")
    return "\n".join(out)


def build(snapshot: Path = SNAPSHOT, compounds: Path = COMPOUNDS, calibration: Path = CALIBRATION) -> str:
    snap = json.loads(snapshot.read_text(encoding="utf-8"))
    comp = json.loads(compounds.read_text(encoding="utf-8"))
    return render(snap, comp, load_confidences(calibration))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="exit 1 if the file on disk differs from a fresh build")
    args = ap.parse_args(argv)
    out = build()
    if args.check:
        same = TARGET.exists() and TARGET.read_text(encoding="utf-8") == out
        print("up to date" if same else f"{TARGET.name} differs from a fresh build")
        return 0 if same else 1
    TARGET.write_text(out, encoding="utf-8")
    print(f"wrote {TARGET.relative_to(ROOT)} ({out.count(chr(10))} lines)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
