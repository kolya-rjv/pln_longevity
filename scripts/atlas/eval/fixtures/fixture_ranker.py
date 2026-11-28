"""A STAND-IN for POST /atlas/rank, so the harness runs end to end before workstream C delivers.

It is not the PLN ranker and is never used to rank anything for a clinician. It reads
fixture_kb.metta and emits the contract's output schema (CONTRACT.md, Output). Route truth values
are a crude product of link strengths and tier confidences, and the best route per sign stands in
for Truth_Revision; the read-out rule (score = s_Neg*c_Neg - s_Pos*c_Pos) is the contract's. It
accepts `tier_overrides` ({EvidenceCategory: confidence}) so the stability checks can be exercised.
"""
from __future__ import annotations

import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path

from ..cases import SNAPSHOT
from ..common import FIXTURES
from ..kb import KBIndex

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
    return node == DISEASE or DISEASE in kb.inheritance.get(node, set())


def rank(request: dict, tier_overrides: dict | None = None) -> dict:
    kb = _kb()
    conf = dict(kb.tier_confidence, **(tier_overrides or {}))
    mechs, cvd_cause, lifestyle = _context(request)
    out_edges: dict[str, list] = {}
    for e in kb.effects:
        out_edges.setdefault(e.src, []).append(e)

    def link_conf(e) -> tuple[float, list[dict]]:
        srcs = kb.effect_sources.get((e.src, e.dst), [])
        c = max((conf.get(s["tier"], e.confidence) for s in srcs), default=e.confidence)
        return min(c, 0.99), [{"from": e.src, "to": e.dst, "source": s["source"], "reference": s["reference"],
                               "tier": s["tier"], "file": s["file"]} for s in srcs]

    items, not_scored = [], []
    for compound in kb.candidates.get(DISEASE, []):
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
                elif e.dst == "Mortality" and cvd_cause and len(new_path) == 2:
                    routes.append((new_path, new_edges))
                elif not ends and len(new_path) < 5:
                    walk(e.dst, new_path, new_edges)
        walk(compound, [compound], [])

        built = []
        for nodes, edges in routes:
            s, c, sign, evidence = 1.0, 1.0, 1, []
            for e in edges:
                lc, ev = link_conf(e)
                s, c, sign = s * e.strength, c * lc, sign * SIGN[e.sign]
                evidence += ev
            built.append({"nodes": nodes, "sign": "Neg" if sign < 0 else "Pos",
                          "strength": round(s, 4), "confidence": round(c, 4), "evidence": evidence})
        if not built:
            not_scored.append({"name": compound, "reason": "no route to the disease through a relevant "
                               "mechanism, and no direct link (fixture)"})
            continue
        best = {}
        for r in built:
            if r["sign"] not in best or r["strength"] * r["confidence"] > best[r["sign"]]["strength"] * best[r["sign"]]["confidence"]:
                best[r["sign"]] = r
        prot, harm = best.get("Neg"), best.get("Pos")
        score = (prot["strength"] * prot["confidence"] if prot else 0.0) - (harm["strength"] * harm["confidence"] if harm else 0.0)
        approved = kb.is_approved_cvd(compound)
        kinds = (["approved"] if approved else [])
        if any(len(r["nodes"]) == 2 and _is_disease(kb, r["nodes"][1]) and any(
                ev["source"] == "PubMedRCT" for ev in r["evidence"]) for r in built):
            kinds.append("human_trial")
        rows = kb.drugage_rows(compound)
        if rows:
            kinds.append("drugage")
        if any(len(r["nodes"]) > 2 for r in built):
            kinds.append("mechanistic")
        items.append({"name": compound, "score": round(score, 4),
                      "protective": {"strength": prot["strength"], "confidence": prot["confidence"]} if prot else None,
                      "harmful": {"strength": harm["strength"], "confidence": harm["confidence"]} if harm else None,
                      "routes": sorted(built, key=lambda r: -r["strength"] * r["confidence"]),
                      "approved": approved,
                      "animal_lifespan": ({"source": "DrugAge", "rows": len(rows),
                                           "enters_score": any(r["nodes"][-1] == "Mortality" for r in built)}
                                          if rows else None),
                      "evidence_kinds": kinds})
    items.sort(key=lambda i: (-i["score"], i["name"]))
    for n, it in enumerate(items, 1):
        it["rank"] = n
    return {"disease": request.get("disease"), "sex": request.get("sex"), "pc_groups": request.get("pc_groups"),
            "relevant_mechanisms": mechs, "items": items, "lifestyle": lifestyle,
            "engine": {"runtime": "fixture", "chainer": "fixture-standin", "complete": True,
                       "kb_version": hashlib.sha256(FIXTURE_KB.read_bytes()).hexdigest()},
            "not_scored": not_scored}
