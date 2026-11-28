"""A STAND-IN for POST /atlas/rank, so the harness runs end to end before workstream C delivers.

It is not the PLN ranker and is never used to rank anything for a clinician. It reads
fixture_kb.metta and emits the contract's output schema (CONTRACT.md, Output). Route truth values
are a crude product of link strengths and tier confidences, and the best route per sign stands in
for Truth_Revision; the read-out rule (score = s_Neg*c_Neg - s_Pos*c_Pos) is the contract's. It
accepts `tier_overrides` ({EvidenceCategory: confidence}) so the stability checks can be exercised.

Its output has the real ranker's shape (pln_chat/api.py AtlasRankResponse and the coming changes):
`disease_targets`; disease routes in item["routes"] and the Compound -> Lifespan -> Mortality routes
only under item["animal_lifespan"]["routes"] with `in_score`; sign-aware evidence_kinds; `section` /
`section_rank`; engine.drugage_source (the DrugAge file it read) and engine.drugage_rows; each side
gives its best single route beside the conclusion.
"""
from __future__ import annotations

import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path

from ..cases import SNAPSHOT
from ..common import FIXTURES
from ..kb import DRUGAGE_ZIP, KBIndex, load_drugage_rows, name_key

FIXTURE_KB = FIXTURES / "fixture_kb.metta"
DISEASE = "CardiovascularDisease"
SIGN = {"Pos": 1, "Neg": -1}


def mech_symbol(text: str) -> str:
    """'Vascular aging (smoking-related)' -> 'Mech_VascularAgingSmokingRelated' (fixture naming)."""
    return "Mech_" + "".join(w[:1].upper() + w[1:] for w in re.findall(r"[A-Za-z0-9]+", text))


@lru_cache(maxsize=1)
def _kb() -> KBIndex:
    return KBIndex.load([FIXTURE_KB], genes=False, scan_json=False)


@lru_cache(maxsize=1)
def _drugage() -> dict:
    out: dict = {}
    for r in load_drugage_rows(DRUGAGE_ZIP):
        out.setdefault(name_key(r["compound_name"]), []).append(r)
    return out


@lru_cache(maxsize=1)
def _rows() -> list[dict]:
    return json.loads(Path(SNAPSHOT).read_text(encoding="utf-8"))["rows"]


def _context(request: dict) -> tuple[list[str], bool, list[str]]:
    pcs = request.get("pc_groups") or []
    window = request.get("risk_window")
    rows = [r for r in _rows() if r["pc_group"] in pcs and (window is None or r["risk_window"] == window)]
    mechs, lifestyle = [], []
    for pc in pcs:  # strongest first
        for r in rows:
            if r["pc_group"] != pc:
                continue
            mechs += [mech_symbol(m) for m in r.get("mechanisms", []) if m != "Indeterminate"
                      and mech_symbol(m) not in mechs]
            lifestyle += ["Lifestyle_" + mech_symbol(i)[5:] for i in r.get("interventions", [])
                          if "Lifestyle_" + mech_symbol(i)[5:] not in lifestyle]
    cause = any("Cardiovascular disease" in r.get("causes_of_death", []) for r in rows)
    return mechs, cause, lifestyle


def _is_disease(kb: KBIndex, node: str) -> bool:
    return node in kb.disease_targets(DISEASE)


HUMAN_TRIAL = {"RCT_Human", "MultipleHumanTrials", "SingleHumanTrial"}


def rank(request: dict, tier_overrides: dict | None = None) -> dict:
    kb = _kb()
    conf = dict(kb.tier_confidence, **(tier_overrides or {}))
    mechs, cvd_cause, lifestyle = _context(request)
    out_edges: dict[str, list] = {}
    for e in kb.effects:
        out_edges.setdefault(e.src, []).append(e)

    def link_conf(e) -> tuple[float, list[dict]]:
        srcs = e.sources
        c = max((conf.get(s["tier"], e.confidence) for s in srcs), default=e.confidence)
        return min(c, 0.99), [{"from": e.src, "to": e.dst, "source": s["source"], "reference": s["reference"],
                               "tier": s["tier"], "file": s["file"]} for s in srcs]

    items, not_scored = [], []
    drugage = _drugage()
    pool = kb.candidates.get(DISEASE, [])
    n_rows = sum(len(drugage.get(name_key(c), [])) for c in pool)
    for compound in pool:
        routes = []

        def walk(node, path, edges):
            for e in out_edges.get(node, []):
                if e.dst in path:
                    continue
                new_path, new_edges = path + [e.dst], edges + [e]
                ends = _is_disease(kb, e.dst)
                via = any(n in mechs for n in new_path)
                if ends and (len(new_path) == 2 or via):
                    routes.append((new_path, new_edges))
                elif not ends and e.dst != "Mortality" and len(new_path) < 5:
                    walk(e.dst, new_path, new_edges)
        walk(compound, [compound], [])

        def build(nodes, edges, kind):
            s_, c_, sign, evidence = 1.0, 1.0, 1, []
            for e in edges:
                lc, ev = link_conf(e)
                s_, c_, sign = s_ * e.strength, c_ * lc, sign * SIGN[e.sign]
                evidence += [dict(x, sign=e.sign) for x in ev]
            return {"nodes": nodes, "sign": "Neg" if sign < 0 else "Pos", "strength": round(s_, 4),
                    "confidence": round(c_, 4), "hops": len(nodes) - 1, "kind": kind, "evidence": evidence}

        built = [build(n, e, "direct" if len(n) == 2 else "mechanistic") for n, e in routes]
        rows = drugage.get(name_key(compound), [])
        animal_routes = []
        for e in out_edges.get(compound, []):
            if e.dst == "Mortality" and rows:
                r = build([compound, "Lifespan", "Mortality"], [e], "animal_lifespan")
                r["evidence"] = [{"from": compound, "to": "Lifespan", "sign": "Pos", "source": "DrugAge",
                                  "reference": ", ".join(sorted({x["pubmed_id"] for x in rows if x["pubmed_id"]})),
                                  "tier": r["evidence"][0]["tier"] if r["evidence"] else None, "file": None,
                                  "rows": [x["row_id"] for x in rows]}]
                animal_routes.append(r)
        scored = built + (animal_routes if cvd_cause else [])
        if not scored:
            not_scored.append({"name": compound, "reason": "no route to the disease through a relevant "
                               "mechanism, and no direct link (fixture)"})
            continue
        best = {}
        for r in scored:
            if r["sign"] not in best or r["strength"] * r["confidence"] > best[r["sign"]]["strength"] * best[r["sign"]]["confidence"]:
                best[r["sign"]] = r
        prot, harm = best.get("Neg"), best.get("Pos")

        def side(r):
            if r is None:
                return None
            tv = {"strength": r["strength"], "confidence": r["confidence"]}
            return {**tv, "best_route": dict(tv, nodes=r["nodes"]), "revised": dict(tv, routes=1)}
        score = (prot["strength"] * prot["confidence"] if prot else 0.0) - (harm["strength"] * harm["confidence"] if harm else 0.0)
        approved = kb.is_approved_for(compound, kb.disease_targets(DISEASE))
        kinds = (["approved"] if approved else [])
        for r in built:
            if len(r["nodes"]) == 2 and any(ev["tier"] in HUMAN_TRIAL and ev["source"] != "FDALabel"
                                            for ev in r["evidence"]):
                k = "human_trial" if r["sign"] == "Neg" else "human_harm"
                if k not in kinds:
                    kinds.append(k)
        if rows:
            kinds.append("drugage")
        for r in built:
            if len(r["nodes"]) > 2:
                k = "mechanistic" if r["sign"] == "Neg" else "mechanistic_harm"
                if k not in kinds:
                    kinds.append(k)
        animal = None
        if rows:
            by_sign = {r["sign"]: r for r in animal_routes}
            animal = {"protective": ({"strength": by_sign["Neg"]["strength"], "confidence": by_sign["Neg"]["confidence"]}
                                     if "Neg" in by_sign else None),
                      "harmful": ({"strength": by_sign["Pos"]["strength"], "confidence": by_sign["Pos"]["confidence"]}
                                  if "Pos" in by_sign else None),
                      "in_score": bool(cvd_cause and animal_routes),
                      "note": "fixture stand-in", "papers": sorted({x["pubmed_id"] for x in rows if x["pubmed_id"]}),
                      "rows": len(rows), "routes": animal_routes}
        items.append({"name": compound, "score": round(score, 4), "protective": side(prot), "harmful": side(harm),
                      "routes": sorted(built, key=lambda r: -r["strength"] * r["confidence"]),
                      "approved": approved, "animal_lifespan": animal, "evidence_kinds": kinds,
                      "section": "treatment" if approved else "investigational"})
    items.sort(key=lambda i: (-i["score"], i["name"]))
    per_section: dict = {}
    for n, it in enumerate(items, 1):
        it["rank"] = n
        per_section[it["section"]] = per_section.get(it["section"], 0) + 1
        it["section_rank"] = per_section[it["section"]]
    return {"disease": request.get("disease"), "disease_symbol": DISEASE, "disease_targets": kb.disease_targets(DISEASE),
            "sex": request.get("sex"), "pc_groups": request.get("pc_groups"),
            "relevant_mechanisms": mechs, "items": items, "lifestyle": lifestyle,
            "engine": {"runtime": "fixture", "chainer": "fixture-standin", "complete": True,
                       "kb_version": hashlib.sha256(FIXTURE_KB.read_bytes()).hexdigest(),
                       "drugage_source": str(DRUGAGE_ZIP), "drugage_rows": n_rows},
            "not_scored": not_scored}
