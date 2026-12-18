#!/usr/bin/env python3
"""The mechanism-side and causal-biomarker layers of every LinAge2 risk area other than the cardiovascular root.

The cardiovascular build has two layers between a candidate and the disease (docs/atlas_pln/CONTRACT.md): signed
gene -> pathway roles (atlas_compounds_cvd.metta) that let a route pass a LinAge2 mechanism, and the causal biomarker
layer (atlas_biomarkers_cvd.metta). This script writes the same two for the other 35 areas, by the same rules, into ONE
generated file, `atlas_layers_risks.metta`, from ONE snapshot, `data/atlas/layers_risks.json`:

  1. Gene -> Pathway. Membership (`GeneInPathway`) of every target gene of a candidate, in the ALIS-mapped pathways, for
     the pairs the cardiovascular file does not already state; and the signed roles (`Effect Gene_X Pathway_Y`) the
     snapshot curates, each with the UniProt FUNCTION sentence that states the role.
  2. Biomarker -> Disease: Mendelian randomization only, the strength floor (direction only), tier MendelianRandomization.
  3. Drug -> Biomarker: a randomized trial or a meta-analysis of randomized trials; for a pharmacological class, the
     members by a rule the snapshot states and freezes (a target gene of the knowledge base AND approved for the condition
     the biomarker defines).
  4. Relevance of a biomarker node this file introduces (the MeSH scope note that defines the condition by it).

The mechanism -> disease links of the same areas are in data/atlas/pathways.json (scripts/atlas/build_pc_layer.py writes
them into atlas_pathways.metta); `verify` below checks their quotes too.

What the script DECIDES, and nothing else: which pairs are members (the cardiovascular rule: the ALIS Reactome id or a
descendant of it; and, an addition of this file, an ALIS GO id when the Reactome id does not hold the gene), the sign of a
biomarker link (from the record's stated direction), the expansion of a class, and the evidence ids. Truth values are
never typed: confidence = (evidence-confidence <tier>) of epistemic_calibration.metta, strength = the constants of the
cardiovascular builders (gene -> pathway 0.8; the hazard-ratio rule's floor 0.5 for both biomarker links).

Every record with a PMID carries a verbatim abstract quote. `verify` re-reads each PMID from PubMed and stores, per
record, whether the quote is in the record (whitespace collapsed) and whether the numbers of its `effect` are written in
the quote; `render` refuses a record that is not verified.

    python scripts/atlas/build_risk_layers.py render            # (re)write atlas_layers_risks.metta
    python scripts/atlas/build_risk_layers.py render --check    # exit 1 if the file on disk differs from a fresh build
    python scripts/atlas/build_risk_layers.py verify            # online: check every quote against PubMed, store the result
    python scripts/atlas/build_risk_layers.py genes --reactome-relations FILE   # online: refresh the gene sections
    python scripts/atlas/build_risk_layers.py classes           # freeze the class member lists at the rule's result
    python scripts/atlas/build_risk_layers.py coverage          # the per-area table: linked, refused, not searched

Build order: build_compounds.py, build_risk_pools.py render, build_pc_layer.py, then this (it reads the generated compound
files for the compound -> gene links and the pools). Standard library only for `render`.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Iterable, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_compounds import GENE_PATHWAY_CATEGORY, NO_SIGN_PATHWAYS, STRENGTH, load_confidences  # noqa: E402
from build_pc_layer import pathway_symbol  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent.parent
DATA = ROOT / "data" / "atlas"
SNAPSHOT = DATA / "layers_risks.json"
PATHWAYS_JSON = DATA / "pathways.json"
CVD_SNAPSHOT = DATA / "compounds_cvd.json"
RISK_SNAPSHOT = DATA / "compounds_risks.json"
CALIBRATION = ROOT / "kb/rules/epistemic_calibration.metta"
TARGET = ROOT / "atlas_layers_risks.metta"
CVD_COMPOUNDS = ROOT / "atlas_compounds_cvd.metta"
RISK_COMPOUNDS = ROOT / "atlas_compounds_risks.metta"
CVD_BIOMARKERS = ROOT / "atlas_biomarkers_cvd.metta"
PC_LAYER = ROOT / "atlas_linage2_pc.metta"

#: the floor of evidence_calibration.metta's hazard-ratio rule: a link whose source gives a direction, not a ratio of risks
FLOOR = 0.5
MR_TIER = {"MendelianRandomization": "MendelianRandomization", "MendelianRandomizationMetaAnalysis": "MendelianRandomization"}
DRUG_TIER = {"RandomizedControlledTrial": "SingleHumanTrial", "MetaAnalysisOfRCTs": "MultipleHumanTrials",
             "TwoRandomizedControlledTrials": "MultipleHumanTrials"}
SOURCE_KIND = {"RandomizedControlledTrial": "PubMedRandomizedControlledTrial", "MetaAnalysisOfRCTs": "PubMedMetaAnalysis",
               "TwoRandomizedControlledTrials": "PubMedRandomizedControlledTrial",
               "MendelianRandomization": "PubMedMendelianRandomization",
               "MendelianRandomizationMetaAnalysis": "PubMedMendelianRandomization"}
#: a biomarker link's sign, from what the source states
BIOMARKER_SIGN = {"higher_raises": "Pos", "higher_lowers": "Neg"}
DRUG_SIGN = {"lowers": "Neg", "raises": "Pos"}
SYMBOL = re.compile(r"^[A-Za-z][A-Za-z0-9_]*\Z")
ROLE_SOURCES = ("UniProtFunction",)


def fnum(x: float) -> str:
    return f"{x:.6f}".rstrip("0").rstrip(".") if "." in f"{x:.6f}" else str(x)


def text(s: str) -> str:
    """A MeTTa string literal's content: no double quotes, no backslashes, one line."""
    return " ".join(str(s).replace('"', "'").replace("\\", "/").split())


def part(s: str) -> str:
    """One `; `-separated part of an EffectSource reference (core/atlas_explain.py reads the parts by position: the PMID,
    the trial, the design, the effect): the text with its own semicolons turned into commas."""
    return text(s).replace(";", ",")


def _flat(s: str) -> str:
    return " ".join(str(s).split())


# ── what the generated files of the other builders already state ────────────────────────────────────────────────

def kb_facts(cvd: Path = CVD_COMPOUNDS, risks: Path = RISK_COMPOUNDS, biomarkers: Path = CVD_BIOMARKERS,
             pc_layer: Path = PC_LAYER, risk_snapshot: Path = RISK_SNAPSHOT) -> dict:
    """The facts this builder checks its records against, read from the generated files (text; nothing is evaluated), and
    the ATC codes ChEMBL files each compound of the risk-area snapshot under (for a class with no single target gene)."""
    atc = {name: list(rec.get("chembl", {}).get("atc") or [])
           for name, rec in json.loads(risk_snapshot.read_text(encoding="utf-8")).get("compounds", {}).items()}
    compounds = cvd.read_text(encoding="utf-8") + "\n" + risks.read_text(encoding="utf-8")
    bio = biomarkers.read_text(encoding="utf-8")
    gene_links: dict[tuple[str, str], str] = {}
    for m in re.finditer(r"^\(Effect (\S+) Gene_(\S+) (Pos|Neg) ", compounds, re.M):
        gene_links[(m.group(1), m.group(2))] = m.group(3)
    approved: dict[str, set[str]] = {}
    for m in re.finditer(r"^\(Approved (\S+) (\S+)\)", compounds, re.M):
        approved.setdefault(m.group(2), set()).add(m.group(1))
    return {
        "gene_links": gene_links,
        "atc": atc,
        "approved": approved,
        "candidates": {m.group(1) for m in re.finditer(r"^\(CandidateFor \S+ (\S+)\)", compounds, re.M)},
        "memberships": {(m.group(1), m.group(2)) for m in re.finditer(r"^\(GeneInPathway (\S+) (\S+)\)", compounds, re.M)},
        "gene_roles": {(m.group(1), m.group(2)) for m in re.finditer(r"^\(Effect (Gene_\S+) (Pathway_\S+) ", compounds, re.M)},
        "biomarker_pairs": {(m.group(1), m.group(2)) for m in re.finditer(r"^\(Effect (\S+) (\S+) (?:Pos|Neg) ", bio, re.M)},
        "biomarkers": {m.group(1) for m in re.finditer(r"^\(BiomarkerName (\S+) ", bio, re.M)},
        "nulls": {(m.group(1), m.group(3)): m.group(2)
                  for m in re.finditer(r'^\(HumanNull (\S+) (\S+) "([^"]+)" ', compounds, re.M)},
        "diseases": {m.group(1) for m in re.finditer(r"^\(: (\S+) Disease\)", pc_layer.read_text(encoding="utf-8"), re.M)},
    }


def mapped_pathways(pathways: dict) -> list[dict]:
    """The ALIS-mapped pathways (data/atlas/pathways.json `mapping`), one per term, with their symbol."""
    seen: dict[str, dict] = {}
    for rows in pathways["mapping"].values():
        for row in rows:
            seen.setdefault(pathway_symbol(row["pathway"]), {**row, "symbol": pathway_symbol(row["pathway"])})
    return [seen[k] for k in sorted(seen)]


def gene_memberships(snap: dict, pathways: dict) -> list[dict]:
    """{gene, pathway, kind, ref} for every target gene of the snapshot in every ALIS-mapped pathway: the pathway's
    Reactome id or a descendant of it (the cardiovascular rule); else one of its GO ids (this file's addition: the
    cardiovascular builder reads GO only where the mapping has no Reactome id, which leaves out a gene such as P2RY12,
    annotated to GO platelet aggregation and filed by Reactome under platelet activation signalling)."""
    out: list[dict] = []
    for g in sorted(snap["genes"]):
        info = snap["genes"][g]
        for p in mapped_pathways(pathways):
            hit = None
            if p.get("reactome_id"):
                for pw in sorted(x["pathwayId"] for x in info.get("pathways", []) if x.get("pathwayId")):
                    if pw == p["reactome_id"]:
                        hit = ("Reactome", pw)
                        break
                    if p["reactome_id"] in snap["reactome_ancestors"].get(pw, []):
                        hit = ("Reactome", f"{pw}<{p['reactome_id']}")
                        break
            if hit is None:
                gos = set(info.get("go_ids", []))
                for go in p.get("go_ids", []):
                    if go in gos:
                        hit = ("GeneOntology", go)
                        break
            if hit:
                out.append({"gene": f"Gene_{g}", "pathway": p["symbol"], "kind": hit[0], "ref": hit[1]})
    return out


def class_members(cls: dict, kb: dict) -> list[str]:
    """The members of a pharmacological class by the snapshot's rule: every compound the knowledge base links to the
    class's target gene with the class's sign (its ChEMBL mechanism), or, for a class with no single target gene, every
    compound ChEMBL files under the class's ATC subgroup (`atc_prefix`); that the knowledge base holds as Approved for one
    of the class's conditions (the condition the class's trials treat, so the estimate describes the drug as it is used);
    minus the stated exclusions."""
    if cls.get("gene"):
        named = {c for (c, g), sign in kb["gene_links"].items() if g == cls["gene"] and sign == cls["gene_sign"]}
    elif cls.get("atc_prefix"):
        named = {c for c, codes in kb["atc"].items() if any(code.startswith(cls["atc_prefix"]) for code in codes)}
    else:
        raise ValueError(f"class {cls.get('name')}: neither a target gene nor an ATC subgroup")
    treated: set[str] = set()
    for cond in cls["approved_for"]:
        treated |= kb["approved"].get(cond, set())
    return sorted((named & treated) - set(cls.get("exclude", {})))


def _verified(rec: dict, what: str) -> None:
    v = rec.get("verified") or {}
    if not v.get("ok"):
        raise ValueError(f"{what}: PMID {rec.get('pmid')} is not verified against PubMed (run `verify`): "
                         f"{'; '.join(v.get('problems', [])) or 'no verification stored'}")


def assemble(snap: dict, pathways: dict, kb: dict, conf: dict[str, float]) -> dict:
    """Every fact and link of the file, checked. Raises ValueError on a record that breaks a rule."""
    # 1. gene -> pathway
    members = gene_memberships(snap, pathways)
    member_set = {(m["gene"], m["pathway"]) for m in members} | kb["memberships"]
    new_members = [m for m in members if (m["gene"], m["pathway"]) not in kb["memberships"]]
    roles: list[tuple] = []
    for r in snap["gene_pathway_roles"]:
        key = (f"Gene_{r['gene']}", r["pathway"])
        if key not in member_set:
            raise ValueError(f"a role for a pair with no membership: {key}")
        fn = (snap["uniprot"].get(r["gene"]) or {}).get("function", "")
        if r["source"] not in ROLE_SOURCES or _flat(r["quote"]) not in _flat(fn):
            raise ValueError(f"{key}: the quote is not in the snapshot's UniProt FUNCTION text of {r['gene']}")
        if r["reference"] != f"UniProt:{snap['uniprot'][r['gene']]['accession']}":
            raise ValueError(f"{key}: reference {r['reference']} is not the snapshot's accession")
        if r.get("sign") not in ("Pos", "Neg"):
            continue                                      # a recorded decision NOT to sign: membership only
        if key[1] in NO_SIGN_PATHWAYS:
            raise ValueError(f"{key[1]} is membership-only (its mapped id does not measure the term): {key}")
        if key in kb["gene_roles"]:
            raise ValueError(f"{key}: the cardiovascular file already signs this role")
        if not any(g == r["gene"] for (_, g) in kb["gene_links"]):
            raise ValueError(f"{key}: no candidate targets {r['gene']} (roles are curated only for target genes)")
        roles.append((key[0], key[1], r["sign"], STRENGTH["gene_pathway"], conf[GENE_PATHWAY_CATEGORY], r["source"],
                      r["reference"], GENE_PATHWAY_CATEGORY))
    if len({(a, b) for a, b, *_ in roles}) != len(roles):
        raise ValueError("two roles join the same gene and pathway")

    # 2. biomarker -> disease
    new_nodes = {b["symbol"]: b for b in snap.get("new_biomarkers", [])}
    known = kb["biomarkers"] | set(new_nodes)
    blinks: list[tuple] = []
    ids: list[tuple[str, str, str]] = []
    for b in snap["biomarker_links"]:
        sym, out = b["biomarker"], b["outcome"]
        what = f"{sym} -> {out}"
        if sym not in known:
            raise ValueError(f"{what}: not a biomarker of the knowledge base or of this snapshot")
        if out not in kb["diseases"]:
            raise ValueError(f"{what}: {out} is not a disease of the LinAge2 layer")
        if (sym, out) in kb["biomarker_pairs"]:
            raise ValueError(f"{what}: the cardiovascular biomarker file already holds this link")
        tier = MR_TIER.get(b["design"])
        if tier is None:
            raise ValueError(f"{what}: design {b['design']} is not Mendelian randomization; no other design carries a "
                             f"biomarker -> disease link")
        sign = BIOMARKER_SIGN.get(b["direction"])
        if sign is None:
            raise ValueError(f"{what}: direction {b['direction']!r} is not one of {sorted(BIOMARKER_SIGN)}")
        _verified(b, what)
        c = conf[tier]
        if not 0.0 < c < 1.0:
            raise ValueError(f"{what}: confidence {c} is not in (0, 1)")
        eff = b["effect"]
        ci = eff.get("ci95") or []
        size = ""
        if eff.get("value") is not None:
            size = f"{eff['metric']} {fnum(eff['value'])}" + (f" ({fnum(ci[0])}-{fnum(ci[1])})" if len(ci) == 2 else "")
            size += f" per {eff['per']}" if eff.get("per") else ""
        ref = "; ".join(x for x in (f"PMID:{b['pmid']}", b["design"], part(size), part(eff["outcome_detail"])) if x)
        blinks.append((sym, out, sign, FLOOR, c, SOURCE_KIND[b["design"]], ref, tier))
        ids.append((sym, out, f"PMID:{b['pmid']}"))

    # 3. drug -> biomarker
    classes = {c["name"]: c for c in snap.get("drug_classes", [])}
    for name, cls in classes.items():
        now = class_members(cls, kb)
        if now != sorted(cls["members"]):
            raise ValueError(f"class {name}: the frozen member list differs from the rule's result now "
                             f"(snapshot {sorted(cls['members'])}, rule {now}); refresh it with `classes`")
    specific = {(d["compound"], d["biomarker"]) for d in snap["drug_effects"] if d.get("compound")}
    dlinks: dict[tuple[str, str], tuple] = {}
    for d in snap["drug_effects"]:
        bio = d["biomarker"]
        if bio not in known:
            raise ValueError(f"{d.get('compound') or d.get('class')} -> {bio}: not a biomarker")
        tier = DRUG_TIER.get(d["design"])
        sign = DRUG_SIGN.get(d["direction"])
        if tier is None or sign is None:
            raise ValueError(f"{d.get('compound') or d.get('class')} -> {bio}: design {d['design']} or direction "
                             f"{d.get('direction')} is not usable (randomized evidence only)")
        _verified(d, f"{d.get('compound') or d.get('class')} -> {bio}")
        if d.get("compound"):
            targets = [d["compound"]]
        else:
            if d["class"] not in classes:
                raise ValueError(f"{d['class']} -> {bio}: no such class in drug_classes")
            targets = [c for c in classes[d["class"]]["members"]
                       if (c, bio) not in specific and c not in d.get("exclude", {})]
        for comp in targets:
            what = f"{comp} -> {bio}"
            if not SYMBOL.match(comp) or comp not in kb["candidates"]:
                raise ValueError(f"{what}: {comp} is not a compound of the knowledge base")
            if (comp, bio) in kb["biomarker_pairs"]:
                if d.get("compound"):
                    raise ValueError(f"{what}: the cardiovascular biomarker file already holds this link")
                continue                                  # a class member the cardiovascular file links itself
            if (comp, bio) in dlinks:
                raise ValueError(f"{what}: two records give this link; one link per pair")
            # the study the link rests on: its own PMID, or the parent trial's when the record is a secondary report
            sid = d.get("study_id") or f"PMID:{d['pmid']}"
            ref = f"PMID:{d['pmid']}; {part(d['trial'])}; {d['design']}; {part(d['effect'])}"
            if d.get("population"):
                ref += f"; in {part(d['population'])}"
            if sid != f"PMID:{d['pmid']}":
                ref += f"; study {sid}"
            if d.get("class"):
                ref += f"; class estimate ({d['class']})"
            extra = [f"PMID:{p}" for (c, p), _ in sorted(kb["nulls"].items())
                     if c == comp and p in (str(d["pmid"]), sid.removeprefix("PMID:"))]
            extra += [x for x in d.get("also_study_ids", {}).get(comp, []) if x not in extra]
            for x in extra:
                if (comp, x.removeprefix("PMID:")) not in kb["nulls"]:
                    raise ValueError(f"{what}: also_study_ids {x} is not a reported null of {comp}")
                ref += f"; overlaps the null outcome study {x}"
            dlinks[(comp, bio)] = (comp, bio, sign, FLOOR, conf[tier], SOURCE_KIND[d["design"]], ref, tier)
            ids.append((comp, bio, sid))
            ids += [(comp, bio, x) for x in extra]

    # 4. relevance of the new nodes
    rel = []
    for r in snap.get("relevance", []):
        if r["biomarker"] not in new_nodes or r["condition"] not in kb["diseases"]:
            raise ValueError(f"relevance {r['biomarker']} -> {r['condition']}: not a new node of this snapshot, or not a "
                             f"disease of the LinAge2 layer")
        rel.append((r["biomarker"], r["condition"], r["source"], r["scope_note"]))
    used_new = {l[0] for l in blinks} & set(new_nodes)
    for sym in new_nodes:
        if sym not in used_new or not any(r[0] == sym for r in rel):
            raise ValueError(f"{sym}: a new biomarker node needs a disease link and a relevance fact")
    pairs = [(a, b) for a, b, *_ in blinks] + list(dlinks)
    if len(pairs) != len(set(pairs)):
        raise ValueError("two links of this file join the same pair; one link per pair")
    return {"memberships": sorted(new_members, key=lambda m: (m["gene"], m["pathway"])), "roles": sorted(roles),
            "biomarker_links": sorted(blinks), "drug_links": sorted(dlinks.values()), "evidence_ids": sorted(set(ids)),
            "relevance": sorted(rel), "new_nodes": {k: v["name"] for k, v in sorted(new_nodes.items())}}


def render(snap: dict, pathways: dict, kb: dict, conf: dict[str, float]) -> str:
    a = assemble(snap, pathways, kb, conf)
    tiers = sorted({l[7] for l in a["roles"] + a["biomarker_links"] + a["drug_links"]})
    ids: dict[tuple[str, str], list[str]] = {}
    for f, t, sid in a["evidence_ids"]:
        ids.setdefault((f, t), []).append(sid)

    def link(l: tuple, with_ids: bool = True) -> list[str]:
        f, t, sign, s, c, kind, ref, tier = l
        lines = [f"(Effect {f} {t} {sign} (stv {fnum(s)} {fnum(c)}))",
                 f"(EffectSource {f} {t} {kind} \"{text(ref)}\" {tier})"]
        if with_ids:
            lines += [f"(EvidenceId {f} {t} \"{sid}\")" for sid in sorted(ids.get((f, t), []))]
        return lines

    out = [
        ";; atlas_layers_risks.metta",
        ";; GENERATED by scripts/atlas/build_risk_layers.py from data/atlas/layers_risks.json -- do not edit by hand.",
        ";; Regenerate:  python scripts/atlas/build_risk_layers.py render      Check:  ... render --check",
        ";;",
        ";; The mechanism-side and causal-biomarker layers of every LinAge2 risk area other than the cardiovascular root,",
        ";; by the rules of the cardiovascular build (docs/atlas_pln/CONTRACT.md). The mechanism -> disease links of the",
        ";; same areas are in atlas_pathways.metta (data/atlas/pathways.json).",
        f";; Sources: {'; '.join(snap['sources'])}. Snapshot retrieved: {snap['retrieved']}.",
        ";;",
        ";; Own stack only (core.pln_runner.ATLAS_DATA_FILES); hyperon never loads it.",
        ";; Non-chaining facts: GeneInPathway, GeneInPathwaySource, BiomarkerName, BiomarkerRelevance,",
        ";;   BiomarkerRelevanceSource, EvidenceId. Chaining links: (Effect <from> <to> <Pos|Neg> (stv s c)), each followed by",
        ";;   its (EffectSource <from> <to> <SourceKind> \"<reference>\" <EvidenceCategory>).",
        ";;",
        ";; Truth values: confidence = (evidence-confidence <EvidenceCategory>) of epistemic_calibration.metta ("
        + ", ".join(f"{t} {fnum(conf[t])}" for t in tiers) + ").",
        ";;   Gene -> Pathway: sign only where the gene's role is stated (the UniProt FUNCTION sentence is quoted in the",
        ";;     snapshot); s 0.8; AnimalStudies_Replicated, as the cardiovascular file. Membership: the pathway's ALIS",
        ";;     Reactome id or a descendant; else one of its ALIS GO ids.",
        ";;   Biomarker -> disease: Mendelian randomization only, never a pool of drug trials; s = the hazard-ratio rule's",
        ";;     floor 0.5 (direction only; the estimate is in the reference); Pos = a higher biomarker raises the disease,",
        ";;     Neg = it lowers it; tier MendelianRandomization.",
        ";;   Drug -> biomarker: a randomized trial (SingleHumanTrial) or a meta-analysis of randomized trials",
        ";;     (MultipleHumanTrials); s = the floor 0.5; Neg = the drug lowers the biomarker, Pos = it raises it. A class",
        ";;     estimate is given to the class's members: the compounds the knowledge base links to the class's target gene",
        ";;     that it holds as Approved for the condition the biomarker defines (frozen in the snapshot, drug_classes).",
        ";; (EvidenceId <from> <to> \"<study id>\"): the study a link rests on; links that share one are one piece of evidence.",
        "",
        ";; ================================================================",
        ";; 1. Gene -> Pathway: membership the cardiovascular file does not state, then the signed roles",
        ";; ================================================================",
    ]
    for m in a["memberships"]:
        out.append(f"(GeneInPathway {m['gene']} {m['pathway']})")
        out.append(f"(GeneInPathwaySource {m['gene']} {m['pathway']} {m['kind']} \"{text(m['ref'])}\")")
    out.append("")
    for l in a["roles"]:
        out += link(l, with_ids=False)
    out += ["", ";; ================================================================",
            ";; 2. Biomarker -> disease (Mendelian randomization; direction only)",
            ";; ================================================================"]
    for sym, name in a["new_nodes"].items():
        out.append(f"(BiomarkerName {sym} \"{text(name)}\")")
    for l in a["biomarker_links"]:
        out += link(l)
    out += ["", ";; ================================================================",
            ";; 3. Drug -> biomarker (randomized evidence; the candidate changes the biomarker)",
            ";; ================================================================"]
    for l in a["drug_links"]:
        out += link(l)
    out += ["", ";; ================================================================",
            ";; 4. Relevance of the biomarker nodes this file adds (the MeSH scope note that defines the condition)",
            ";; ================================================================"]
    for b, cnd, src, note in a["relevance"]:
        out.append(f"(BiomarkerRelevance {b} {cnd})")
        out.append(f"(BiomarkerRelevanceSource {b} {cnd} \"{src}\" \"{part(note)}\")")
    out.append("")
    return "\n".join(out)


def build(snapshot: Path = SNAPSHOT) -> str:
    snap = json.loads(snapshot.read_text(encoding="utf-8"))
    pathways = json.loads(PATHWAYS_JSON.read_text(encoding="utf-8"))
    return render(snap, pathways, kb_facts(), load_confidences(CALIBRATION))


# ── verify (online): every quote against its PubMed record ──────────────────────────────────────────────────────

_NUM = re.compile(r"(?<![0-9.])[0-9]+(?:\.[0-9]+)?(?![0-9])")


def numbers_in(quote: str) -> set[float]:
    return {float(x) for x in _NUM.findall(quote.replace("·", ".").replace(",", ""))}


def effect_numbers(rec: dict) -> list[float]:
    eff = rec.get("effect") or rec.get("effect_size") or {}
    if not isinstance(eff, dict):
        return []
    out = [eff["value"]] if eff.get("value") is not None else []
    out += [x for x in (eff.get("ci95") or []) if x is not None]
    return [float(x) for x in out]


def check_record(rec: dict, abstract: str) -> dict:
    """{"ok", "problems"}: the quote is in the PubMed record (whitespace collapsed) and every number of the record's
    effect is written in the quote."""
    problems: list[str] = []
    if not rec.get("quote") or _flat(rec["quote"]) not in _flat(abstract):
        problems.append("the quote is not in the PubMed record")
    written = numbers_in(rec.get("quote") or "")
    problems += [f"{fnum(x)} is not written in the quote" for x in effect_numbers(rec) if x not in written]
    return {"ok": not problems, "problems": problems}


def verify(cache_dir: Optional[Path]) -> int:
    sys.path.insert(0, str(ROOT / "pln_chat"))
    from core import atlas_sources as src

    f = src.Fetcher("online", cache_dir=cache_dir, timeout_s=30, retries=4)
    method = ("NCBI efetch (db=pubmed, rettype=abstract, retmode=text): quote found verbatim (whitespace collapsed); "
              "the numbers of the effect found in the quote")
    bad = 0

    def run(recs: Iterable[dict], label) -> None:
        nonlocal bad
        for r in recs:
            if not r.get("pmid"):
                continue
            v = check_record(r, src.pubmed_abstract(f, str(r["pmid"])))
            r["verified"] = {**v, "date": src.today(), "method": method}
            if not v["ok"]:
                bad += 1
                print(f"FAIL {label(r)} PMID {r['pmid']}: {'; '.join(v['problems'])}")

    snap = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    run(snap["biomarker_links"], lambda r: f"{r['biomarker']} -> {r['outcome']}")
    run(snap["drug_effects"], lambda r: f"{r.get('compound') or r.get('class')} -> {r['biomarker']}")
    SNAPSHOT.write_text(json.dumps(snap, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    pw = json.loads(PATHWAYS_JSON.read_text(encoding="utf-8"))
    run([l for l in pw["signed_links"] if l.get("added")], lambda r: f"{r['from']} -> {r['to']}")
    PATHWAYS_JSON.write_text(json.dumps(pw, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    n = len(snap["biomarker_links"]) + len(snap["drug_effects"]) + sum(1 for l in pw["signed_links"] if l.get("added"))
    print(f"{n} record(s), {bad} failed")
    return 1 if bad else 0


# ── genes (online): Open Targets pathways, Reactome ancestors, UniProt FUNCTION ─────────────────────────────────

def refresh_genes(reactome_relations: Path, cache_dir: Optional[Path]) -> int:
    """Refresh `genes` (Open Targets: Reactome pathways and GO biological-process ids of every target gene of the
    generated compound files), `reactome_ancestors` (the human part of Reactome's ReactomePathwaysRelation.txt, given as
    a file; the transitive closure for the pathways the genes are in) and `uniprot` (the FUNCTION text of every gene with
    a curated role)."""
    sys.path.insert(0, str(ROOT / "pln_chat"))
    from core import atlas_sources as src

    snap = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    kb = kb_facts()
    f = src.Fetcher("online", cache_dir=cache_dir, timeout_s=60, retries=3)
    syms = sorted({g for _, g in kb["gene_links"]})
    genes: dict[str, dict] = {}
    for i in range(0, len(syms), 40):
        genes.update(src.opentargets_pathways(f, syms[i:i + 40]))
    parents: dict[str, set[str]] = {}
    for line in reactome_relations.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0].startswith("R-HSA-"):
            parents.setdefault(parts[1], set()).add(parts[0])
    ancestors: dict[str, list[str]] = {}
    for g in genes.values():
        for p in g["pathways"]:
            pid = p["pathwayId"]
            if not pid or pid in ancestors:
                continue
            seen: set[str] = set()
            todo = [pid]
            while todo:
                for x in parents.get(todo.pop(), ()):
                    if x not in seen:
                        seen.add(x)
                        todo.append(x)
            ancestors[pid] = sorted(seen)
    uni: dict[str, dict] = {}
    for g in sorted({r["gene"] for r in snap["gene_pathway_roles"]}):
        got = f.get("https://rest.uniprot.org/uniprotkb/search",
                    {"query": f"gene_exact:{g} AND organism_id:9606 AND reviewed:true",
                     "fields": "accession,gene_primary,cc_function", "format": "json", "size": "3"}) or {}
        hit = next((x for x in got.get("results", [])
                    if any(n.get("geneName", {}).get("value") == g for n in x.get("genes", []))), None)
        if hit is None:
            raise ValueError(f"UniProt has no reviewed human entry for {g}")
        uni[g] = {"accession": hit["primaryAccession"],
                  "function": " ".join(t["value"] for c in hit.get("comments", []) if c.get("commentType") == "FUNCTION"
                                       for t in c.get("texts", []))}
    snap["genes"], snap["reactome_ancestors"], snap["uniprot"] = genes, ancestors, uni
    SNAPSHOT.write_text(json.dumps(snap, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(genes)} gene(s), {len(ancestors)} Reactome pathway(s), {len(uni)} UniProt FUNCTION text(s)")
    return 0


def refresh_classes() -> int:
    """Freeze every class's member list at the rule's result on the generated compound files."""
    snap = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    kb = kb_facts()
    for cls in snap.get("drug_classes", []):
        cls["members"] = class_members(cls, kb)
        print(f"{cls['name']}: {', '.join(cls['members']) or '(none)'}")
    SNAPSHOT.write_text(json.dumps(snap, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


# ── coverage: what each risk area has, and what it does not ─────────────────────────────────────────────────────

def coverage() -> list[dict]:
    """One record per risk area (data/atlas/risk_areas.json order): the mechanism -> disease links signed and the pairs
    refused, the biomarker -> disease links (this file's and the cardiovascular file's), the pairs searched and not linked,
    and the pairs not searched. Read from the two snapshots and the generated files; nothing is decided here."""
    snap = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    pw = json.loads(PATHWAYS_JSON.read_text(encoding="utf-8"))
    kb = kb_facts()
    areas = [a["symbol"] for a in json.loads((DATA / "risk_areas.json").read_text(encoding="utf-8"))["areas"]]
    short = lambda s: s.split("_", 1)[1]
    bio_links = {(b["biomarker"], b["outcome"]) for b in snap["biomarker_links"]} | {p for p in kb["biomarker_pairs"] if p[0] in kb["biomarkers"]}
    out = []
    for a in areas:
        signed = sorted(short(l["from"]) for l in pw["signed_links"] if l["to"] == a)
        refused = [r for r in pw["refused_links"] if r["to"] == a]
        nl = [r for r in snap["not_linked"] if r["outcome"] == a]
        sought = [r for r in nl if not r["reason"].startswith(("not sought", "definitional", "the cardiovascular build"))]
        out.append({"area": a, "mechanisms_signed": signed, "mechanisms_refused": len(refused),
                    "biomarkers_linked": sorted(short(b) for b, o in bio_links if o == a),
                    "biomarkers_definitional": sorted(short(r["biomarker"]) for r in nl if r["reason"].startswith("definitional")),
                    "biomarkers_searched_not_linked": sorted(short(r["biomarker"]) for r in sought),
                    "biomarkers_not_sought": sorted(short(r["biomarker"]) for r in nl if r["reason"].startswith("not sought"))})
    return out


def coverage_markdown() -> str:
    L = ["| Risk area | Mechanism -> area: signed | refused | Biomarker -> area: linked | defines the area | searched, not linked | not searched |",
         "|---|---|---|---|---|---|---|"]
    j = lambda xs: ", ".join(xs) or "-"
    for r in coverage():
        L.append(f"| {r['area']} | {j(r['mechanisms_signed'])} | {r['mechanisms_refused']} | {j(r['biomarkers_linked'])} | "
                 f"{j(r['biomarkers_definitional'])} | {j(r['biomarkers_searched_not_linked'])} | {j(r['biomarkers_not_sought'])} |")
    return "\n".join(L) + "\n"


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("render", help="write atlas_layers_risks.metta from the snapshot")
    r.add_argument("--check", action="store_true", help="exit 1 if the file on disk differs from a fresh build")
    v = sub.add_parser("verify", help="online: check every quote against its PubMed record and store the result")
    v.add_argument("--cache-dir", type=Path)
    g = sub.add_parser("genes", help="online: refresh the Open Targets, Reactome and UniProt sections")
    g.add_argument("--reactome-relations", type=Path, required=True,
                   help="a copy of https://reactome.org/download/current/ReactomePathwaysRelation.txt")
    g.add_argument("--cache-dir", type=Path)
    sub.add_parser("classes", help="freeze every drug class's member list at the rule's current result")
    sub.add_parser("coverage", help="print the per-area table of what is linked, refused and not searched")
    args = ap.parse_args(argv)
    if args.cmd == "coverage":
        print(coverage_markdown(), end="")
        return 0
    if args.cmd == "verify":
        return verify(args.cache_dir)
    if args.cmd == "genes":
        return refresh_genes(args.reactome_relations, args.cache_dir)
    if args.cmd == "classes":
        return refresh_classes()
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
