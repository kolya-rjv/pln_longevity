#!/usr/bin/env python3
"""How much do a patient's LinAge2 PC groups change the ranking of one risk area?

The atlas ranker personalises by the PC rows a request names: they decide which mechanisms and biomarkers are relevant
and whether the disease is a cause of death (docs/atlas_pln/CONTRACT.md, "Ranking"). This script measures that, per risk
area, on the real knowledge base:

* the requests: every early / late PC row that lists the area (the comparison harness's rule,
  scripts/atlas/eval/cases.py: the rows that associate the disease, else the rows that list it as a cause of death), one
  request per row, that row's PC group alone;
* the comparison: every pair of two DIFFERENT PC groups of one sex in one window. Over the candidates scored in either
  request (a candidate the other request does not score counts 0.0 there: no route, no value on either side):
    - Kendall's tau-b of the two score vectors (1.0 = the same order; undefined when one of them is constant),
    - the share of candidates whose score differs,
    - whether the two answers are identical (the same candidates scored, the same scores);
* per area: the number of rows and pairs, the mean and the lowest tau-b, the share of identical pairs, the mean share of
  candidates whose score moves, and how many candidates have a counted route through a relevant mechanism or biomarker
  in at least one request.

    python scripts/atlas/pc_sensitivity.py run --out docs/atlas_pln/pc_sensitivity/after.json
    python scripts/atlas/pc_sensitivity.py report --before B.json --after A.json --out docs/atlas_pln/pc_sensitivity/REPORT.md

Nothing here decides a ranking: it calls `core.atlas_ranker.rank` and compares its answers.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
from typing import Optional

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "pln_chat"))

EPS = 1e-9


def area_requests() -> list[dict]:
    """One record per risk area: {symbol, label, rows_by, requests: [{pc_group, sex, window, request}]}."""
    from scripts.atlas.eval import cases

    rows, _ = cases.load_pc_rows()
    maps = cases.load_pc_maps()
    out = []
    for area in cases.load_areas():
        if area.is_cvd:
            chosen, by = [(r, r.cvd_listed()) for r in cases.cvd_rows(rows)], "disease"
        else:
            chosen, by = cases.area_rows(rows, area.symbol, maps)
        reqs = [{"pc_group": r.pc_group, "sex": r.sex, "window": r.window,
                 "request": cases.build_request([r.pc_group], r.sex, r.window, area.label)} for r, _ in chosen]
        out.append({"symbol": area.symbol, "label": area.label, "rows_by": by, "requests": reqs})
    return out


def _one(request: dict) -> dict:
    """The part of one answer the comparison reads."""
    from core.atlas_ranker import AtlasError, rank

    try:
        r = rank(dict(request, require_complete=False))
    except AtlasError as exc:
        return {"error": exc.as_dict()}
    kinds: dict[str, list[str]] = {}
    for it in r["items"]:
        ks = sorted({rt["kind"] for rt in it["routes"]} | ({"animal_lifespan"} if (it.get("animal_lifespan") or {}).get("in_score") else set()))
        kinds[it["name"]] = ks
    return {"scores": {it["name"]: it["score"] for it in r["items"]},
            "sections": {it["name"]: it["section"] for it in r["items"]},
            "route_kinds": kinds,
            "not_scored": sorted(x["name"] for x in r["not_scored"]),
            "relevant_mechanisms": r["relevant_mechanisms"], "relevant_biomarkers": r["relevant_biomarkers"],
            "mortality_in_score": r["engine"]["mortality_in_score"], "complete": r["engine"]["complete"],
            "kb_version": r["engine"]["kb_version"]}


def run(out: Path, workers: int, only: Optional[list[str]]) -> dict:
    areas = [a for a in area_requests() if not only or a["symbol"] in only]
    jobs = [(a["symbol"], i, q["request"]) for a in areas for i, q in enumerate(a["requests"])]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        answers = list(pool.map(_one, [j[2] for j in jobs], chunksize=1))
    for (symbol, i, _), ans in zip(jobs, answers):
        next(a for a in areas if a["symbol"] == symbol)["requests"][i]["answer"] = ans
    versions = sorted({q["answer"].get("kb_version") for a in areas for q in a["requests"] if "kb_version" in q["answer"]})
    result = {"schema": "atlas-pc-sensitivity/1", "kb_versions": versions, "areas": areas}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return result


# ── the comparison ──────────────────────────────────────────────────────────────

def kendall_tau_b(x: list[float], y: list[float]) -> Optional[float]:
    """Kendall's tau-b of two equally long vectors; None when it is undefined (a constant vector, or fewer than two items)."""
    n = len(x)
    conc = disc = tx = ty = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx, dy = x[i] - x[j], y[i] - y[j]
            ex, ey = abs(dx) <= EPS, abs(dy) <= EPS
            if ex and ey:
                continue
            if ex:
                tx += 1
            elif ey:
                ty += 1
            elif (dx > 0) == (dy > 0):
                conc += 1
            else:
                disc += 1
    den = ((conc + disc + tx) * (conc + disc + ty)) ** 0.5
    return None if den == 0 else (conc - disc) / den


def compare(a: dict, b: dict, section: Optional[str] = None) -> dict:
    """Two answers of one area (see the module docstring). `section` restricts both to one section's candidates."""
    def scores(ans: dict) -> dict:
        return {k: v for k, v in ans["scores"].items() if section is None or ans["sections"].get(k) == section}
    sa, sb = scores(a), scores(b)
    names = sorted(set(sa) | set(sb))
    xa = [sa.get(n, 0.0) for n in names]
    xb = [sb.get(n, 0.0) for n in names]
    changed = sum(1 for p, q in zip(xa, xb) if abs(p - q) > EPS)
    return {"n": len(names), "tau_b": kendall_tau_b(xa, xb), "changed": changed,
            "identical": changed == 0 and set(sa) == set(sb)}


def summarise(area: dict) -> dict:
    """One area's summary over every pair of two different PC groups of one sex in one window."""
    ok = [q for q in area["requests"] if "scores" in q.get("answer", {})]
    pairs = [(p, q) for p, q in combinations(ok, 2)
             if p["sex"] == q["sex"] and p["window"] == q["window"] and p["pc_group"] != q["pc_group"]]
    out: dict = {"symbol": area["symbol"], "rows_by": area["rows_by"], "rows": len(area["requests"]),
                 "errors": len(area["requests"]) - len(ok), "pairs": len(pairs)}
    for name, section in (("all", None), ("treatment", "treatment"), ("investigational", "investigational")):
        cs = [compare(p["answer"], q["answer"], section) for p, q in pairs]
        taus = [c["tau_b"] for c in cs if c["tau_b"] is not None]
        shares = [c["changed"] / c["n"] for c in cs if c["n"]]
        out[name] = {"mean_tau_b": sum(taus) / len(taus) if taus else None, "min_tau_b": min(taus) if taus else None,
                     "tau_defined": len(taus),
                     "identical_share": (sum(1 for c in cs if c["identical"]) / len(cs)) if cs else None,
                     "mean_changed_share": (sum(shares) / len(shares)) if shares else None}
    scored = sorted({n for q in ok for n in q["answer"]["scores"]})
    out["scored_any"] = len(scored)
    for kind in ("mechanistic", "biomarker", "animal_lifespan"):
        out[f"with_{kind}"] = len({n for q in ok for n, ks in q["answer"]["route_kinds"].items() if kind in ks})
    out["relevant_biomarkers"] = sorted({b for q in ok for b in q["answer"]["relevant_biomarkers"]})
    return out


def _f(x: Optional[float], digits: int = 2) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def report(before: dict, after: dict) -> str:
    bs = {a["symbol"]: summarise(a) for a in before["areas"]}
    as_ = {a["symbol"]: summarise(a) for a in after["areas"]}
    L = ["# How much the PC groups change each risk area's ranking: before and after the per-area layers", "",
         "Generated by `scripts/atlas/pc_sensitivity.py report`; the two runs are `before.json` and `after.json` beside "
         "this file.", "",
         f"* before: knowledge base {', '.join(v[:12] for v in before['kb_versions'])}",
         f"* after: knowledge base {', '.join(v[:12] for v in after['kb_versions'])}", "",
         "One request per early / late PC row that lists the area (that row's PC group alone); a pair is two different PC "
         "groups of one sex in one window. tau-b is Kendall's tau-b of the two score vectors over the candidates either "
         "request scores (1.00 = the PC groups do not change the order; n/a = undefined, one of the two vectors is constant, "
         "or the area has no pair). 'Identical' is the share of pairs whose two answers are the same; 'moved' is the mean "
         "share of candidates whose score differs between the two requests of a pair. 'Mech.' / 'biom.' count the "
         "candidates with a counted route through a relevant mechanism / biomarker in at least one request.", "",
         "| Risk area | Rows | Pairs | Mean tau-b before | after | Lowest tau-b before | after | Identical before | after | "
         "Moved before | after | Mech. before | after | Biom. before | after |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for sym in [a["symbol"] for a in after["areas"]]:
        b, a = bs.get(sym), as_[sym]
        if b is None:
            continue
        L.append(f"| {sym} | {a['rows']} | {a['pairs']} | {_f(b['all']['mean_tau_b'])} | {_f(a['all']['mean_tau_b'])} | "
                 f"{_f(b['all']['min_tau_b'])} | {_f(a['all']['min_tau_b'])} | {_f(b['all']['identical_share'])} | "
                 f"{_f(a['all']['identical_share'])} | {_f(b['all']['mean_changed_share'])} | "
                 f"{_f(a['all']['mean_changed_share'])} | {b['with_mechanistic']} | {a['with_mechanistic']} | "
                 f"{b['with_biomarker']} | {a['with_biomarker']} |")
    L += ["", "## By section (after)", "",
          "The same pairs, restricted to one section of the answer: `treatment` (approved for the area) and "
          "`investigational`.", "",
          "| Risk area | Treatment: mean tau-b | identical | moved | Investigational: mean tau-b | identical | moved |",
          "|---|---|---|---|---|---|---|"]
    for sym in [a["symbol"] for a in after["areas"]]:
        a = as_[sym]
        t, i = a["treatment"], a["investigational"]
        L.append(f"| {sym} | {_f(t['mean_tau_b'])} | {_f(t['identical_share'])} | {_f(t['mean_changed_share'])} | "
                 f"{_f(i['mean_tau_b'])} | {_f(i['identical_share'])} | {_f(i['mean_changed_share'])} |")
    L.append("")
    return "\n".join(L)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="rank every single-row request of every area and store the answers")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--areas", default="", help="comma-separated disease symbols (default: every area)")
    p = sub.add_parser("report", help="the before/after table from two stored runs")
    p.add_argument("--before", type=Path, required=True)
    p.add_argument("--after", type=Path, required=True)
    p.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    if args.cmd == "run":
        res = run(args.out, args.workers, [s for s in args.areas.split(",") if s] or None)
        n = sum(len(a["requests"]) for a in res["areas"])
        bad = sum(1 for a in res["areas"] for q in a["requests"] if "error" in q["answer"])
        print(f"wrote {args.out} ({len(res['areas'])} areas, {n} requests, {bad} errors)")
        return 0
    text = report(json.loads(args.before.read_text(encoding="utf-8")), json.loads(args.after.read_text(encoding="utf-8")))
    if args.out:
        args.out.write_text(text, encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
