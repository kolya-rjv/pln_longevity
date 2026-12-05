"""Run every case end to end: ranker -> arms -> metrics -> known-answer checks -> stability ->
blind packet -> REPORT.md.

    ../pln_longevity/.venv/bin/python -m scripts.atlas.eval.run --mode fixture          # dry run
    ../pln_longevity/.venv/bin/python -m scripts.atlas.eval.run --mode python --label real
    ../pln_longevity/.venv/bin/python -m scripts.atlas.eval.run --mode http --url http://127.0.0.1:8000/atlas/rank
    ../pln_longevity/.venv/bin/python -m scripts.atlas.eval.run --mode python --areas all --per-area 4 --no-stability

Outputs go to docs/atlas_pln/eval/runs/<label>/ (results.json, packet/, key/) and the report to
docs/atlas_pln/eval/REPORT.md (or --report). runs/ is git-ignored: the key must not travel with
the repository copy a reviewer might get.

Risk areas: without --areas the run is cardiovascular disease alone, as it always was. --areas all,
or a list of KB disease symbols, runs the risk areas of data/atlas/risk_areas.json (cases.py), at
most --per-area cases each, and writes the per-area report REPORT_RISK_AREAS.md instead of
REPORT.md, which stays the cardiovascular run's report. An area in which the ranker scores no
investigational candidate has nothing to compare; it is reported as such, not as a failure.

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
from .cases import Case, build_all_cases, load_pc_maps, load_pc_rows, select_areas  # noqa: E402
from .checks import load_known_answers, run_checks, whole_list_ka1  # noqa: E402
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
AREA_REPORT_NAME = "REPORT_RISK_AREAS.md"


def scope_text(section: str | None, area: str | None = None) -> str | None:
    """SCOPE for the case's risk area (`area` in plain words; None = cardiovascular disease)."""
    text = SCOPE.get(section)
    if text and area:
        text = text.replace("cardiovascular disease", area)
    return text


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
    area = case.area_phrase                     # None for cardiovascular disease: the first wording, unchanged
    cands = build_candidates(out, kb, case.request, area)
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
        "case": case.to_dict(), "title": case.title(), "area": case.area, "schema_problems": validate_output(out),
        "engine": out.get("engine"), "relevant_mechanisms": out.get("relevant_mechanisms"),
        "disease_targets": out.get("disease_targets"), "drugage": drugage,
        "section": (results.get("pln").extra.get("section") if results.get("pln") else None),
        "treatment_section": (results.get("pln").extra.get("treatment_section") if results.get("pln") else None),
        "pln_nonpositive_left_out": (results.get("pln").extra.get("nonpositive_left_out") if results.get("pln") else None),
        "arms": {k: v.to_dict() for k, v in results.items()}, "skipped_arms": skipped,
        "metrics": metrics, "checks": {k: run_checks(v, cands, ka, area) for k, v in results.items()},
        "ka1_whole_list": whole_list_ka1(out, cands, ka["KA1_approved_in_top5"], area),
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
    ap.add_argument("--areas", default=None, help="risk areas to run: 'all', or KB disease symbols separated by "
                    "commas (data/atlas/risk_areas.json; a case-id slug or the request label works too). Default: "
                    "cardiovascular disease alone, the run as it always was")
    ap.add_argument("--per-area", type=int, default=None, help="keep at most this many cases per risk area, the "
                    "first N in table order (default: no cap)")
    ap.add_argument("--cases", default=None, help="only cases whose id contains this text")
    ap.add_argument("--no-stability", action="store_true")
    ap.add_argument("--max-tiers", type=int, default=None, help="perturb at most this many tiers per case")
    ap.add_argument("--report", default=str(EVAL_DOCS / "REPORT.md"), help="the cardiovascular run's report")
    ap.add_argument("--areas-report", default=None, help=f"the per-area report, written instead of --report when "
                    f"--areas names anything but cardiovascular disease alone (default: {AREA_REPORT_NAME} beside "
                    "REPORT.md when more than one area is run; in the run directory for a single area, so a "
                    "one-area try-out does not replace the all-areas report)")
    ap.add_argument("--runs-dir", default=str(RUNS_DIR), help="where runs/<label>/ goes")
    ap.add_argument("--drugage-source", default=None, help="a local copy of the DrugAge file the ranker read, used only "
                    "when the path in engine.drugage_source is not readable here; its file name must match")
    return ap


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    override = Path(args.drugage_source) if args.drugage_source else None
    try:
        areas = select_areas(args.areas)
    except ValueError as e:
        parser.error(str(e))
    if args.per_area is not None and args.per_area < 1:
        parser.error("--per-area must be at least 1")
    # The cardiovascular run alone keeps its own report (REPORT.md); any other selection gets the per-area one.
    by_area = not (len(areas) == 1 and areas[0].is_cvd)

    label = args.label or args.mode
    run_dir = Path(args.runs_dir) / label
    kb_files = [Path(p) for p in args.kb] if args.kb is not None else (
        [FIXTURES / "fixture_kb.metta"] if args.mode == "fixture" else None)
    kb = KBIndex.load(kb_files)
    rows, rows_source = load_pc_rows(Path(args.pc_rows) if args.pc_rows else None)
    built, area_infos = build_all_cases(areas, rows, load_pc_maps(Path(args.pc_rows) if args.pc_rows else None),
                                        per_area=args.per_area)
    cases = [c for c in built if not args.cases or args.cases in c.case_id]
    for info in area_infos:
        if by_area and info["reason"]:
            print(f"{info['symbol']}: no case: {info['reason']}", flush=True)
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
            errors.append({"case_id": case.case_id, **e.as_dict(), **({"area": case.area} if by_area else {})})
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
        lists = {a: rec["arms"][a]["top"] for a in ("pln", "atlas_v2")}
        # A clinician cannot choose between a list and an empty one: a run over several risk areas sends only
        # the cases in which both lists hold something. The cardiovascular run sends every case, as before.
        rec["in_packet"] = (not by_area) or all(lists.values())
        if rec["in_packet"]:
            packet_cases.append({"case": case.to_dict(), "title": case.title(), "candidates": cands,
                                 "lists": lists, "scope": scope_text(rec["section"], case.area_phrase)})
        print(f"{case.case_id}: pool {rec['coverage']['pool']}, tau(pln,atlas)="
              f"{rec['metrics'].get('pln~atlas_v2', {}).get('tau', {}).get('tau')}", flush=True)

    if not records:
        first = errors[0] if errors else {"message": "no case matched"}
        print(f"no case ran: {first.get('status')} {first.get('code')}: {first.get('message')} "
              f"({len(errors)} of {len(cases)} cases failed this way or similar)", file=sys.stderr)
        return 2
    key = build_packet(packet_cases, run_dir / "packet", run_dir / "key", args.seed) if packet_cases else None
    results = {"label": label, "mode": args.mode, "url": args.url, "seed": args.seed,
               "rows_source": rows_source, "kb_files": kb.files, "n_cases": len(records), "errors": errors,
               "arms": [a.id for a in arms], "llm_arm_config": arms[-1].config,
               "seconds": round(time.time() - started, 1), "cases": records,
               "packet_dir": _rel(run_dir / "packet") if key else None,
               "key_file": _rel(run_dir / "key" / "blind_key.json") if key else None,
               "packet_files": sorted(key["packet_sha256"]) if key else []}
    from .report import write_area_report, write_report
    if by_area:
        # per risk area: what was asked for, what was built and what ran (the report reads these)
        ran = [r["area"] for r in records]
        failed = [e.get("area") for e in errors]
        selected = [c.area for c in cases]
        results.update(by_area=True, areas_spec=args.areas, per_area=args.per_area, cases_filter=args.cases,
                       stability=not args.no_stability,
                       areas=[{**info, "selected": selected.count(info["symbol"]), "run": ran.count(info["symbol"]),
                               "failed": failed.count(info["symbol"])} for info in area_infos])
        report = Path(args.areas_report) if args.areas_report else (
            (EVAL_DOCS if len(areas) > 1 else run_dir) / AREA_REPORT_NAME)
        dump_json(run_dir / "results.json", results)
        write_area_report(results, report)
    else:
        report = Path(args.report)
        dump_json(run_dir / "results.json", results)
        write_report(results, report)
    print(f"wrote {run_dir / 'results.json'} and {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
