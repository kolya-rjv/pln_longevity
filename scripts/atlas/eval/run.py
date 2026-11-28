"""Run every case end to end: ranker -> arms -> metrics -> known-answer checks -> stability ->
blind packet -> REPORT.md.

    ../pln_longevity/.venv/bin/python -m scripts.atlas.eval.run --mode fixture          # dry run
    ../pln_longevity/.venv/bin/python -m scripts.atlas.eval.run --mode python --label real
    ../pln_longevity/.venv/bin/python -m scripts.atlas.eval.run --mode http --url http://127.0.0.1:8000/atlas/rank

Outputs go to docs/atlas_pln/eval/runs/<label>/ (results.json, packet/, key/) and the report to
docs/atlas_pln/eval/REPORT.md (or --report). runs/ is git-ignored: the key must not travel with
the repository copy a reviewer might get.

The baseline reads DrugAge from the file each ranker response names (engine.drugage_source). When
that file cannot be read here, or the ranker cites rows it does not hold, the run stops with exit
code 3 and says why (--drugage-source gives a local copy of the same file). A case the ranker
answers with a failure (e.g. 503 atlas_kb_missing) is recorded with its reason; when every case
fails, the run stops with exit code 2 and writes no packet.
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
from .features import Candidate, build_candidates, pool, side_truth  # noqa: E402
from .kb import DrugAgeSourceError, KBIndex  # noqa: E402
from .metrics import kendall_tau, rank_changes, topk_overlap  # noqa: E402
from .packet import build_packet  # noqa: E402
from .ranker_client import RankerError, TierOverrideUnsupported, get_ranking, validate_output  # noqa: E402

PAIRS = (("pln", "atlas_v2"), ("pln", "random"), ("atlas_v2", "random"))
# What the packet says the lists hold, per comparison section (None = the whole pool).
SCOPE = {"investigational": "Both lists hold investigational candidates only: drugs that are not FDA-approved for "
                            "cardiovascular disease.",
         None: "Both lists draw on the same candidate pool, approved and investigational drugs alike."}
PERTURB_DELTA = 0.05


def candidate_summary(c: Candidate) -> dict:
    f = c.features
    item = c.item or {}
    return {"approved": f.approved, "human_papers": f.human_papers, "human_nulls": c.human_nulls,
            "human_harms": c.human_harms, "human_cohorts": c.human_cohorts, "mechanistic_harm": c.mechanistic_harm,
            "ranker_section": item.get("section"), "ranker_evidence_kinds": item.get("evidence_kinds"),
            "ranker_protective": side_truth(item.get("protective")), "ranker_harmful": side_truth(item.get("harmful")),
            "drugage_best": f.drugage[0] if f.drugage else None, "drugage_species": len(f.drugage),
            "drugage_papers": len(c.drugage_pmids), "trial": f.trial, "pathway_hits": f.pathway_hits,
            "aging_targets": f.aging_targets, "evidence_level": f.evidence(), "kinds_count": f.kinds(),
            "packet_kinds": c.kinds(), "null_only": c.null_only, "animal_only": c.animal_only,
            "not_scored_reason": c.not_scored_reason, "provenance": f.provenance}


def align_drugage(out: dict, kb: KBIndex, override: Path | None) -> dict:
    """Point the baseline at the DrugAge file this response's ranker read (raises DrugAgeSourceError)."""
    return kb.use_ranker_drugage(out, [n for n, _, _ in pool(out)], override)


def evaluate(case: Case, out: dict, kb: KBIndex, arms: list, ka: dict,
             drugage_override: Path | None = None) -> tuple[dict, dict[str, Candidate]]:
    drugage = align_drugage(out, kb, drugage_override)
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
        "disease_targets": out.get("disease_targets"), "drugage": drugage,
        "section": (results.get("pln").extra.get("section") if results.get("pln") else None),
        "treatment_section": (results.get("pln").extra.get("treatment_section") if results.get("pln") else None),
        "pln_nonpositive_left_out": (results.get("pln").extra.get("nonpositive_left_out") if results.get("pln") else None),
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


def _orders(out: dict, kb: KBIndex, request: dict, override: Path | None = None) -> dict[str, list[str]]:
    align_drugage(out, kb, override)
    cands = build_candidates(out, kb, request)
    return {"pln": PLNArm().rank("", out, cands).order, "atlas_v2": AtlasV2Arm().rank("", out, cands).order}


def _evidence_tiers(out: dict) -> set:
    """Tiers on the evidence of every route that can carry a score: disease routes and animal routes."""
    tiers = set()
    for it in out.get("items", []) or []:
        animal = it.get("animal_lifespan") if isinstance(it.get("animal_lifespan"), dict) else {}
        for r in list(it.get("routes") or []) + list(animal.get("routes") or []):
            tiers.update(ev.get("tier") for ev in r.get("evidence") or [] if isinstance(ev, dict))
    return tiers


def stability(case: Case, base_out: dict, kb: KBIndex, fetch, max_tiers: int | None,
              override: Path | None = None) -> dict:
    base = _orders(base_out, kb, case.request, override)
    variants: dict[str, dict] = {}

    def variant(name: str, request: dict, overrides: dict | None = None):
        try:
            out = fetch(request, overrides)
        except TierOverrideUnsupported as e:
            variants[name] = {"unsupported": str(e)}
            return
        except RankerError as e:
            variants[name] = {"error": e.as_dict()}
            return
        new = _orders(out, kb, request, override)
        variants[name] = {arm: rank_changes(base[arm], new[arm]) for arm in base}

    pcs = case.pc_groups
    if len(pcs) >= 2:
        variant("swap_pc_order", {**case.request, "pc_groups": list(reversed(pcs))})
        variant("drop_weakest_pc", {**case.request, "pc_groups": pcs[:-1]})
    else:
        variants["swap_pc_order"] = {"n/a": "one PC group"}
        variants["drop_weakest_pc"] = {"n/a": "one PC group; dropping it leaves no PC group"}
    tiers = sorted(t for t in _evidence_tiers(base_out) if t in kb.tier_confidence)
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


def build_parser() -> argparse.ArgumentParser:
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
    ap.add_argument("--drugage-source", default=None, help="a local copy of the DrugAge file the ranker read, used only "
                    "when the path in engine.drugage_source is not readable here; its file name must match")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    override = Path(args.drugage_source) if args.drugage_source else None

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

    records, packet_cases, errors = [], [], []
    started = time.time()
    for case in cases:
        t0 = time.time()
        try:
            out = fetch(case.request)
        except RankerError as e:
            errors.append({"case_id": case.case_id, **e.as_dict()})
            print(f"{case.case_id}: ranker failed: {e}", flush=True)
            continue
        try:
            rec, cands = evaluate(case, out, kb, arms, ka, override)
            if not args.no_stability:
                rec["stability"] = stability(case, out, kb, fetch, args.max_tiers, override)
        except DrugAgeSourceError as e:
            print(f"refusing to run: {e}", file=sys.stderr)
            return 3
        rec["seconds"] = round(time.time() - t0, 2)
        records.append(rec)
        packet_cases.append({"case": case.to_dict(), "title": case.title(), "candidates": cands,
                             "lists": {a: rec["arms"][a]["top"] for a in ("pln", "atlas_v2")},
                             "scope": SCOPE.get(rec["section"])})
        print(f"{case.case_id}: pool {rec['coverage']['pool']}, tau(pln,atlas)="
              f"{rec['metrics'].get('pln~atlas_v2', {}).get('tau', {}).get('tau')}", flush=True)

    if not records:
        first = errors[0] if errors else {"message": "no case matched"}
        print(f"no case ran: {first.get('status')} {first.get('code')}: {first.get('message')} "
              f"({len(errors)} of {len(cases)} cases failed this way or similar)", file=sys.stderr)
        return 2
    key = build_packet(packet_cases, run_dir / "packet", run_dir / "key", args.seed)
    results = {"label": label, "mode": args.mode, "url": args.url, "seed": args.seed,
               "rows_source": rows_source, "kb_files": kb.files, "n_cases": len(records), "errors": errors,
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
