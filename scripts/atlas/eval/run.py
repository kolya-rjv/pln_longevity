"""Run every case end to end: ranker -> arms -> metrics -> known-answer checks -> stability ->
blind packet -> REPORT.md.

    ../pln_longevity/.venv/bin/python -m scripts.atlas.eval.run --mode fixture          # dry run
    ../pln_longevity/.venv/bin/python -m scripts.atlas.eval.run --mode python --label real
    ../pln_longevity/.venv/bin/python -m scripts.atlas.eval.run --mode http --url http://127.0.0.1:8000/atlas/rank

Outputs go to docs/atlas_pln/eval/runs/<label>/ (results.json, packet/, key/) and the report to
docs/atlas_pln/eval/REPORT.md (or --report). runs/ is git-ignored: the key must not travel with
the repository copy a reviewer might get.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    __package__ = "scripts.atlas.eval"

from .arms import ArmDisabled, AtlasV2Arm, LLMArm, PLNArm, RandomArm  # noqa: E402
from .cases import Case, build_cases, load_pc_rows  # noqa: E402
from .checks import load_known_answers, run_checks  # noqa: E402
from .common import DEFAULT_SEED, EVAL_DOCS, FIXTURES, RUNS_DIR, dump_json  # noqa: E402
from .features import Candidate, build_candidates  # noqa: E402
from .kb import KBIndex  # noqa: E402
from .metrics import kendall_tau, rank_changes, topk_overlap  # noqa: E402
from .packet import build_packet  # noqa: E402
from .ranker_client import TierOverrideUnsupported, get_ranking, validate_output  # noqa: E402

PAIRS = (("pln", "atlas_v2"), ("pln", "random"), ("atlas_v2", "random"))
PERTURB_DELTA = 0.05


def candidate_summary(c: Candidate) -> dict:
    f = c.features
    return {"approved": f.approved, "human_papers": f.human_papers, "human_nulls": c.human_nulls,
            "drugage_best": f.drugage[0] if f.drugage else None, "drugage_species": len(f.drugage),
            "drugage_papers": len(c.drugage_pmids), "trial": f.trial, "pathway_hits": f.pathway_hits,
            "aging_targets": f.aging_targets, "evidence_level": f.evidence(), "kinds_count": f.kinds(),
            "packet_kinds": c.kinds(), "null_only": c.null_only, "animal_only": c.animal_only,
            "not_scored_reason": c.not_scored_reason, "provenance": f.provenance}


def evaluate(case: Case, out: dict, kb: KBIndex, arms: list, ka: dict) -> tuple[dict, dict[str, Candidate]]:
    cands = build_candidates(out, kb, case.request)
    results, skipped = {}, {}
    for arm in arms:
        try:
            results[arm.id] = arm.rank(case.case_id, out, cands)
        except ArmDisabled as e:
            skipped[arm.id] = str(e)
    metrics = {}
    for a, b in PAIRS:
        if a in results and b in results:
            ra, rb = results[a], results[b]
            metrics[f"{a}~{b}"] = {"tau": kendall_tau(ra.order, rb.order),
                                   "top5": topk_overlap(ra.top, rb.top, 5), "top10": topk_overlap(ra.top, rb.top, 10)}
    atlas = results.get("atlas_v2")
    record = {
        "case": case.to_dict(), "title": case.title(), "schema_problems": validate_output(out),
        "engine": out.get("engine"), "relevant_mechanisms": out.get("relevant_mechanisms"),
        "arms": {k: v.to_dict() for k, v in results.items()}, "skipped_arms": skipped,
        "metrics": metrics, "checks": {k: run_checks(v, cands, ka) for k, v in results.items()},
        "coverage": {"pool": len(cands), "scored": len(out.get("items", [])),
                     "not_scored": len(out.get("not_scored", []) or []),
                     "not_scored_items": out.get("not_scored", []) or [],
                     "atlas_admitted": len(atlas.order) if atlas else None,
                     "atlas_dropped": atlas.dropped if atlas else None,
                     "atlas_capped": atlas.extra.get("capped") if atlas else None},
        "candidates": {n: candidate_summary(c) for n, c in cands.items()},
    }
    return record, cands


def _orders(out: dict, kb: KBIndex, request: dict) -> dict[str, list[str]]:
    cands = build_candidates(out, kb, request)
    return {"pln": PLNArm().rank("", out, cands).order, "atlas_v2": AtlasV2Arm().rank("", out, cands).order}


def stability(case: Case, base_out: dict, kb: KBIndex, fetch, max_tiers: int | None) -> dict:
    base = _orders(base_out, kb, case.request)
    variants: dict[str, dict] = {}

    def variant(name: str, request: dict, overrides: dict | None = None):
        try:
            out = fetch(request, overrides)
        except TierOverrideUnsupported as e:
            variants[name] = {"unsupported": str(e)}
            return
        new = _orders(out, kb, request)
        variants[name] = {arm: rank_changes(base[arm], new[arm]) for arm in base}

    pcs = case.pc_groups
    if len(pcs) >= 2:
        variant("swap_pc_order", {**case.request, "pc_groups": list(reversed(pcs))})
        variant("drop_weakest_pc", {**case.request, "pc_groups": pcs[:-1]})
    else:
        variants["swap_pc_order"] = {"n/a": "one PC group"}
        variants["drop_weakest_pc"] = {"n/a": "one PC group; dropping it leaves no PC group"}
    tiers = sorted({ev.get("tier") for it in base_out.get("items", []) for r in it.get("routes", []) or []
                    for ev in r.get("evidence", []) or [] if ev.get("tier") in kb.tier_confidence})
    for tier in tiers[:max_tiers] if max_tiers else tiers:
        for sign in (+1, -1):
            c = round(min(0.99, max(0.01, kb.tier_confidence[tier] + sign * PERTURB_DELTA)), 4)
            variant(f"tier {tier} {'+' if sign > 0 else '-'}{PERTURB_DELTA} (c={c})", case.request, {tier: c})
    return variants


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(EVAL_DOCS.resolve()))
    except ValueError:
        return str(path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("fixture", "python", "http"), default="fixture")
    ap.add_argument("--url", default=None)
    ap.add_argument("--label", default=None, help="run directory name (default: the mode)")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--kb", nargs="*", default=None, help=".metta files for the baseline's KB index "
                    "(default: fixture KB in fixture mode, else the atlas files + human_evidence.metta)")
    ap.add_argument("--pc-rows", default=None, help="PC rows JSON (default: data/atlas/pc_groups.json or the snapshot)")
    ap.add_argument("--cases", default=None, help="only cases whose id contains this text")
    ap.add_argument("--no-stability", action="store_true")
    ap.add_argument("--max-tiers", type=int, default=None, help="perturb at most this many tiers per case")
    ap.add_argument("--report", default=str(EVAL_DOCS / "REPORT.md"))
    ap.add_argument("--runs-dir", default=str(RUNS_DIR), help="where runs/<label>/ goes")
    args = ap.parse_args(argv)

    label = args.label or args.mode
    run_dir = Path(args.runs_dir) / label
    kb_files = [Path(p) for p in args.kb] if args.kb is not None else (
        [FIXTURES / "fixture_kb.metta"] if args.mode == "fixture" else None)
    kb = KBIndex.load(kb_files)
    rows, rows_source = load_pc_rows(Path(args.pc_rows) if args.pc_rows else None)
    cases = [c for c in build_cases(rows) if not args.cases or args.cases in c.case_id]
    ka = load_known_answers()
    arms = [PLNArm(), AtlasV2Arm(), RandomArm(args.seed), LLMArm()]

    def fetch(request, overrides=None):
        return get_ranking(request, mode=args.mode, url=args.url, tier_overrides=overrides)

    records, packet_cases = [], []
    started = time.time()
    for case in cases:
        t0 = time.time()
        out = fetch(case.request)
        rec, cands = evaluate(case, out, kb, arms, ka)
        rec["seconds"] = round(time.time() - t0, 2)
        if not args.no_stability:
            rec["stability"] = stability(case, out, kb, fetch, args.max_tiers)
        records.append(rec)
        packet_cases.append({"case": case.to_dict(), "title": case.title(), "candidates": cands,
                             "lists": {a: rec["arms"][a]["top"] for a in ("pln", "atlas_v2")}})
        print(f"{case.case_id}: pool {rec['coverage']['pool']}, tau(pln,atlas)="
              f"{rec['metrics'].get('pln~atlas_v2', {}).get('tau', {}).get('tau')}", flush=True)

    key = build_packet(packet_cases, run_dir / "packet", run_dir / "key", args.seed)
    results = {"label": label, "mode": args.mode, "url": args.url, "seed": args.seed,
               "rows_source": rows_source, "kb_files": kb.files, "n_cases": len(records),
               "arms": [a.id for a in arms], "llm_arm_config": arms[-1].config,
               "seconds": round(time.time() - started, 1), "cases": records,
               "packet_dir": _rel(run_dir / "packet"),
               "key_file": _rel(run_dir / "key" / "blind_key.json"),
               "packet_files": sorted(key["packet_sha256"])}
    dump_json(run_dir / "results.json", results)
    from .report import write_report
    write_report(results, Path(args.report))
    print(f"wrote {run_dir / 'results.json'} and {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
