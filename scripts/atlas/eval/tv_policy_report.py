"""Rank movement under each truth-value policy: the 35 cardiovascular cases of data/atlas/pc_groups.json.

    ../pln_longevity/.venv/bin/python -m scripts.atlas.eval.tv_policy_report                 # run the ranker, write the report
    ../pln_longevity/.venv/bin/python -m scripts.atlas.eval.tv_policy_report --reuse         # re-value the stored responses
    ../pln_longevity/.venv/bin/python -m scripts.atlas.eval.tv_policy_report --mode http --url http://127.0.0.1:8000

(There is no fixture mode: the stand-in ranker of fixtures/fixture_ranker.py does not record the truth value of each
link, so there is nothing for a policy to value.)

What it does (package C3 of call_transcripts/action_points_2026-12-11.md)
-----------------------------------------------------------------------
Each case is ranked ONCE by the ranker, with the default policy (`legacy`); the response is stored under
docs/atlas_pln/eval/runs/<label>/responses/ (git-ignored). Every other policy then values the same recorded routes again
in Python (pln_chat/core/atlas_tv.py, the same function `POST /atlas/rank` calls for `tv_policy`), so the policies are
compared on identical routes, evidence units and nulls. Per case and overall, against the `legacy` order:

* Kendall tau and the rank changes (`metrics.kendall_tau`, `metrics.rank_changes`), and what entered and left the top 10
  (`metrics.topk_overlap`);
* whether the order rests on the direct compound -> disease links: of the item pairs that the one-link routes alone
  order (both have a direct link, and their direct-only scores differ), the share the policy orders the other way; the
  largest part of any item's score that comes from multi-link routes (its score minus its score from its one-link
  routes alone); and how many of the top 10 have no direct link at all;
* the confidence each policy gives the multi-link routes;
* items whose score changes sign;
* for `uptake_v1`, whose strengths are ranges while the otherwise-rate is unknown: the share of item pairs whose score
  ranges overlap, so their order is not decided by the policy.

The first row of every table is a check, not a policy under test: the Python read-out run with `legacy` must reproduce the
engine's own numbers (`atlas_tv.legacy_parity`); the run fails when it does not.

Outputs: docs/atlas_pln/eval/TV_POLICY_REPORT.md and docs/atlas_pln/eval/tv_policy_report.json (both generated; the
numbers in the Markdown are those of the JSON). Nothing here tunes a policy: a policy that collapses the order is
reported as it is.
"""
from __future__ import annotations

import argparse
import copy
import json
import statistics
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    __package__ = "scripts.atlas.eval"

from .cases import build_cases, load_pc_rows  # noqa: E402
from .common import EVAL_DOCS, REPO, RUNS_DIR, dump_json  # noqa: E402
from .metrics import kendall_tau, rank_changes, topk_overlap  # noqa: E402
from .ranker_client import RankerError, get_ranking  # noqa: E402

for _p in (str(REPO / "pln_chat"),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core import atlas_tv  # noqa: E402
from core import tv_policy as tvp  # noqa: E402

REPORT = EVAL_DOCS / "TV_POLICY_REPORT.md"
RESULTS = EVAL_DOCS / "tv_policy_report.json"
PARITY_TOL = 1e-9
DEFAULT_SAMPLES = 20_000
TOP = 10


def policy_specs(samples: int = DEFAULT_SAMPLES) -> list[dict]:
    """The policies of the report, in the order of its tables. `id` is the column name; `uptake_v1 (upper end)` is the same
    policy read at the other end of its range (q0 = 1), the bracket of what the unknown otherwise-rate can do."""
    return [
        {"id": "libpln", "policy": tvp.get_policy("libpln")},
        {"id": "uptake_v1", "policy": tvp.get_policy("uptake_v1"), "note": "scored at the lower end of each range (q0 = 0)"},
        {"id": "uptake_v1 (upper end)", "policy": tvp.get_policy("uptake_v1", range_point="upper"),
         "note": "the same policy scored at the upper end (q0 = 1): a sensitivity row, not a separate policy"},
        {"id": "beta_variance k=800", "policy": tvp.get_policy("beta_variance", k=800.0)},
        {"id": "beta_variance k=1", "policy": tvp.get_policy("beta_variance", k=1.0)},
        {"id": "sampled k=800", "policy": tvp.get_policy("sampled", k=800.0, samples=samples),
         "note": f"Monte Carlo, {samples:,} draws per route: the check on beta_variance k=800, not a rule set"},
    ]


# ── one case ────────────────────────────────────────────────────────────────────

def _direct_only(response: dict) -> dict:
    """The response with every multi-link route taken out (the one-link routes, nulls and safety findings stay)."""
    out = copy.deepcopy(response)
    for item in out.get("items") or ():
        item["routes"] = [r for r in item.get("routes") or () if int(r.get("hops", 0)) == 1]
        if item.get("animal_lifespan"):
            item["animal_lifespan"]["routes"] = []
            item["animal_lifespan"]["in_score"] = False
    return out


def _has_direct(item: dict) -> bool:
    return any(int(r.get("hops", 0)) == 1 for r in item.get("routes") or ())


def _direct_pairs(names: list[str], full: dict, direct: dict, eps: float = 1e-12) -> dict:
    """Of the pairs of `names`: how many the one-link routes alone order (their direct-only scores differ), how many of
    those the full score orders the other way, and how many they leave tied."""
    ordered = reversed_ = tied = 0
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            d = direct[names[i]]["score"] - direct[names[j]]["score"]
            if abs(d) <= eps:
                tied += 1
                continue
            ordered += 1
            if d * (full[names[i]]["score"] - full[names[j]]["score"]) < 0:
                reversed_ += 1
    return {"ordered": ordered, "reversed": reversed_, "tied": tied}


def _overlap_share(blocks: dict, order: list[str]) -> float | None:
    """Of the item pairs, the share whose score ranges overlap (a point score is a range of one number)."""
    spans = [blocks[n].get("score_range") or [blocks[n]["score"]] * 2 for n in order]
    pairs = overlapping = 0
    for i in range(len(spans)):
        for j in range(i + 1, len(spans)):
            pairs += 1
            if spans[i][0] <= spans[j][1] and spans[j][0] <= spans[i][1]:
                overlapping += 1
    return overlapping / pairs if pairs else None


def evaluate_policy(response: dict, policy: tvp.Policy, legacy_order: list[str]) -> dict:
    """One policy on one stored response, against the engine's (legacy) order."""
    result = atlas_tv.revalue_response(response, policy)
    blocks, order = result["items"], result["order"]
    direct_result = atlas_tv.revalue_response(_direct_only(response), policy)
    direct = direct_result["items"]
    items = {it["name"]: it for it in response.get("items") or ()}
    with_direct = {n for n in order if _has_direct(items[n])}
    without_direct = [n for n in order if n not in with_direct]
    changes = rank_changes(legacy_order, order)
    overlap = topk_overlap(legacy_order, order, TOP)
    multi = [r for b in blocks.values() if "error" not in b
             for r in b["routes"] + (b.get("animal_lifespan") or {}).get("routes", []) if r["hops"] > 1]
    contribution = [abs(blocks[n]["score"] - direct[n]["score"]) for n in order]
    flips = [n for n in order if items[n]["score"] * blocks[n]["score"] < 0]
    out = {
        "order": order,
        "top10": order[:TOP],
        "tau": kendall_tau(legacy_order, order)["tau"],
        # among the items that have a direct link: the pairs the one-link routes alone order, and how many the policy reverses
        "direct_pairs": _direct_pairs([n for n in order if n in with_direct], blocks, direct),
        "items_with_direct": len(with_direct), "items_without_direct": len(without_direct),
        "without_direct_max_abs_score": max((abs(blocks[n]["score"]) for n in without_direct), default=0.0),
        "n": len(order), "n_moved": changes["n_moved"], "max_abs_delta": changes["max_abs_delta"],
        "top10_changed": changes["top10_changed"],
        "top10_entered": overlap["only_b"], "top10_left": overlap["only_a"],
        "top10_without_direct": sum(1 for n in order[:TOP] if not _has_direct(items[n])),
        "multi_link_contribution_max": max(contribution, default=0.0),
        "multi_link_contribution_median": statistics.median(contribution) if contribution else 0.0,
        "multi_link_routes": len(multi),
        "multi_link_confidences": [r["confidence"] for r in multi],
        "sign_flips": flips,
        "sign_flip_max_abs_score": max((abs(blocks[n]["score"]) for n in flips), default=0.0),
        "errors": result["errors"],
        "sections": {},
    }
    for section in ("treatment", "investigational"):
        base = [n for n in legacy_order if items[n].get("section") == section]
        new = [n for n in order if items[n].get("section") == section]
        out["sections"][section] = {"n": len(base), "tau": kendall_tau(base, new)["tau"],
                                    "top10_changed": base[:TOP] != new[:TOP],
                                    "top10_entered": [n for n in new[:TOP] if n not in base[:TOP]]}
    if any("score_range" in b for b in blocks.values()):
        out["score_range_overlap_share"] = _overlap_share(blocks, order)
    return out


def fetch(case, mode: str, url: str | None, store: Path, reuse: bool) -> tuple[dict | None, dict | None]:
    """(response, failure) of one case: the stored response when `reuse` and it exists, else the ranker's, stored."""
    path = store / f"{case.case_id}.json"
    if reuse and path.is_file():
        return json.loads(path.read_text(encoding="utf-8")), None
    try:
        out = get_ranking(case.request, mode=mode, url=url)
    except RankerError as exc:
        return None, exc.as_dict()
    dump_json(path, out)
    return out, None


# ── the whole run ───────────────────────────────────────────────────────────────

def _summary(values: list[float]) -> dict:
    values = [v for v in values if v is not None]
    if not values:
        return {"n": 0, "mean": None, "median": None, "min": None, "max": None}
    return {"n": len(values), "mean": statistics.fmean(values), "median": statistics.median(values),
            "min": min(values), "max": max(values)}


def overall(records: list[dict], specs: list[dict]) -> dict:
    out: dict = {}
    ids = ["legacy"] + [s["id"] for s in specs]
    for pid in ids:
        rows = [r["policies"][pid] for r in records]
        confidences = [c for row in rows for c in row["multi_link_confidences"]]
        entry = {
            "tau": _summary([row["tau"] for row in rows]),
            "cases": len(rows),
            "cases_order_changed": sum(1 for row in rows if row["n_moved"]),
            "cases_top10_changed": sum(1 for row in rows if row["top10_changed"]),
            "cases_top10_membership_changed": sum(1 for row in rows if row["top10_entered"]),
            "top10_entered_total": sum(len(row["top10_entered"]) for row in rows),
            "top10_slots": sum(min(TOP, row["n"]) for row in rows),
            "top10_without_direct_total": sum(row["top10_without_direct"] for row in rows),
            "direct_pairs": {key: sum(row["direct_pairs"][key] for row in rows) for key in ("ordered", "reversed", "tied")},
            "items_without_direct": _summary([row["items_without_direct"] for row in rows]),
            "without_direct_max_abs_score": max((row["without_direct_max_abs_score"] for row in rows), default=0.0),
            "multi_link_contribution_max": max((row["multi_link_contribution_max"] for row in rows), default=0.0),
            "multi_link_contribution_median": _summary([row["multi_link_contribution_median"] for row in rows])["median"],
            "multi_link_confidence": _summary(confidences),
            "sign_flips_total": sum(len(row["sign_flips"]) for row in rows),
            "sign_flip_names": sorted({n for row in rows for n in row["sign_flips"]}),
            "sign_flip_max_abs_score": max((row["sign_flip_max_abs_score"] for row in rows), default=0.0),
            "max_abs_delta": max((row["max_abs_delta"] for row in rows), default=0),
            "errors": sum(len(row["errors"]) for row in rows),
            "sections": {sec: {"tau": _summary([row["sections"][sec]["tau"] for row in rows]),
                               "cases_top10_changed": sum(1 for row in rows if row["sections"][sec]["top10_changed"]),
                               "top10_entered_total": sum(len(row["sections"][sec]["top10_entered"]) for row in rows),
                               "top10_slots": sum(min(TOP, row["sections"][sec]["n"]) for row in rows)}
                         for sec in ("treatment", "investigational")},
        }
        shares = [row["score_range_overlap_share"] for row in rows if "score_range_overlap_share" in row]
        if shares:
            entry["score_range_overlap_share"] = _summary(shares)
        out[pid] = entry
    return out


def run(mode: str = "python", url: str | None = None, label: str = "tv_policy", reuse: bool = False,
        samples: int = DEFAULT_SAMPLES, runs_dir: Path = RUNS_DIR, limit: int | None = None) -> dict:
    rows, source = load_pc_rows()
    cases = build_cases(rows)
    if limit:
        cases = cases[:limit]
    store = Path(runs_dir) / label / "responses"
    store.mkdir(parents=True, exist_ok=True)
    specs = policy_specs(samples)
    legacy = tvp.get_policy("legacy")
    records: list[dict] = []
    failures: list[dict] = []
    engines: dict[str, int] = {}
    started = time.perf_counter()
    for case in cases:
        response, failure = fetch(case, mode, url, store, reuse)
        if response is None:
            failures.append({"case_id": case.case_id, **(failure or {})})
            continue
        legacy_order = [it["name"] for it in sorted(response.get("items") or (), key=lambda it: it["rank"])]
        parity = atlas_tv.legacy_parity(response)
        if legacy_order and len(parity["errors"]) == len(legacy_order):
            # nothing in this response can be valued (a ranker that does not record its links' truth values)
            failures.append({"case_id": case.case_id, "code": "routes_not_recorded",
                             "message": parity["errors"][0]["error"]})
            continue
        engine = response.get("engine") or {}
        engines[str(engine.get("kb_version"))] = engines.get(str(engine.get("kb_version")), 0) + 1
        record = {"case_id": case.case_id, "request": case.request, "kind": case.kind,
                  "items": len(legacy_order), "not_scored": len(response.get("not_scored") or ()),
                  "kb_version": engine.get("kb_version"), "engine_complete": engine.get("complete"),
                  "legacy_order": legacy_order, "parity": parity, "policies": {}}
        # the check row: the Python read-out with the legacy policy, against the engine's own order
        hop = parity["hop_discount"]
        record["policies"]["legacy"] = evaluate_policy(response, tvp.get_policy("legacy", hop_discount=hop), legacy_order)
        for spec in specs:
            record["policies"][spec["id"]] = evaluate_policy(response, spec["policy"], legacy_order)
        records.append(record)
        print(f"{case.case_id}: {len(legacy_order)} items; " + ", ".join(
            f"{s['id']} tau {record['policies'][s['id']]['tau']:.3f}" for s in specs
            if record["policies"][s["id"]]["tau"] is not None), flush=True)
    summary = overall(records, specs) if records else {}
    distinct = len({tuple(r["legacy_order"]) for r in records})
    for record in records:                       # the file keeps the summary of each case; --reuse gives the rest again
        for row in record["policies"].values():
            row.pop("order")
            row["multi_link_confidence"] = _summary(row.pop("multi_link_confidences"))
    worst = max((max(r["parity"]["max_abs_difference"].values()) for r in records), default=0.0)
    parity_ok = bool(records) and worst <= PARITY_TOL and all(r["parity"]["same_order"] and not r["parity"]["errors"] for r in records)
    return {
        "generated_by": "scripts/atlas/eval/tv_policy_report.py",
        "source": source, "mode": mode, "label": label, "reused_stored_responses": reuse,
        "cases": len(cases), "cases_ranked": len(records), "distinct_legacy_orders": distinct, "failures": failures,
        "kb_versions": engines, "seconds": round(time.perf_counter() - started, 1),
        "baseline": {"policy": legacy.describe(), "note": "the engine's own default numbers; every tau is against its order"},
        "policies": [{"id": s["id"], "note": s.get("note"), **s["policy"].describe()} for s in specs],
        "parity": {"ok": parity_ok, "max_abs_difference": worst, "tolerance": PARITY_TOL},
        "overall": summary, "records": records,
    }


# ── the Markdown ────────────────────────────────────────────────────────────────

def _f(x, digits: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def _pairs(counts: dict) -> str:
    if not counts["ordered"]:
        return "n/a"
    return f"{counts['reversed']:,} of {counts['ordered']:,} ({100 * counts['reversed'] / counts['ordered']:.2f}%)"


def render(results: dict) -> str:
    ov = results["overall"]
    ids = [p["id"] for p in results["policies"]]
    records = results["records"]
    lines: list[str] = []
    add = lines.append
    add("# Rank movement under each truth-value policy")
    add("")
    add(f"Generated by `scripts/atlas/eval/tv_policy_report.py` (run `{results['label']}`, ranker mode `{results['mode']}`). "
        "The numbers below are those of `tv_policy_report.json` beside this file; do not edit either by hand.")
    add("")
    add("## What was run")
    add("")
    add(f"- Cases: {results['cases_ranked']} of {results['cases']} cardiovascular cases built from `{results['source']}` "
        "(`scripts/atlas/eval/cases.py`: every PC row that lists the risk area, alone, and the first two two-group "
        "combinations per sex and window).")
    add("- Each case was ranked once by the ranker with the default policy (`legacy`). Every other policy then valued the "
        "same recorded routes again in Python (`pln_chat/core/atlas_tv.py`), so all policies see identical routes, "
        "evidence units and nulls. Only the truth values, and what the read-out rule makes of them, differ.")
    kb = ", ".join(f"`{k[:12]}` ({n} cases)" for k, n in results["kb_versions"].items())
    add(f"- Knowledge base: kb_version {kb}.")
    add("- Every comparison is against the `legacy` order of the same case. Kendall tau is over all scored items of the "
        "case (1 = the same order, 0 = unrelated, -1 = reversed).")
    add(f"- The {results['cases_ranked']} cases are not {results['cases_ranked']} independent samples: the candidate pool is "
        f"the risk area's, and the PC groups change only which mechanism routes count. They give "
        f"{results['distinct_legacy_orders']} distinct `legacy` orders. Read \"27 of 35 cases\" as \"the cases whose PC "
        f"groups bring the mechanism and animal-lifespan routes in\", not as a rate.")
    if results["failures"]:
        add(f"- {len(results['failures'])} case(s) the ranker answered with a failure are left out: "
            + ", ".join(f"`{f['case_id']}` ({f.get('code')})" for f in results["failures"]) + ".")
    add("")
    add("| Policy | Version | k | \"Without\" side | Note |")
    add("|---|---|---|---|---|")
    base = results["baseline"]["policy"]
    add(f"| `legacy` (baseline) | `{base['version']}` | {base['k']:g} (fixed) | not used | the service's numbers today |")
    for p in results["policies"]:
        without = "not used" if p["without"] is None else (
            "unknown (0.5, confidence 0)" if not p["without"]["known"] else f"({p['without']['strength']:g}, {p['without']['confidence']:g})")
        k = f"{p['k']:g}" + (" (fixed)" if p["k_is_fixed"] else "")
        add(f"| `{p['id']}` | `{p['version']}` | {k} | {without} | {p.get('note') or ''} |")
    add("")
    par = results["parity"]
    add("## Check: the Python read-out is the engine's")
    add("")
    add(f"Run with the `legacy` policy, the Python read-out reproduces the engine's routes, side values and scores in all "
        f"{results['cases_ranked']} cases: largest absolute difference {par['max_abs_difference']:.1e} (tolerance "
        f"{par['tolerance']:.0e}), the same order in every case: **{'yes' if par['ok'] else 'NO'}**. So a difference below "
        "is the policy's, not the port's.")
    add("")
    add("## Overall")
    add("")
    add("| Policy | Mean tau | Median tau | Lowest tau | Cases whose top 10 changed | Top-10 names replaced | Top-10 "
        "items with no direct link | Score sign flips |")
    add("|---|---|---|---|---|---|---|---|")
    for pid in ["legacy"] + ids:
        e = ov[pid]
        name = "`legacy` (check)" if pid == "legacy" else f"`{pid}`"
        add(f"| {name} | {_f(e['tau']['mean'])} | {_f(e['tau']['median'])} | {_f(e['tau']['min'])} | "
            f"{e['cases_top10_changed']} of {e['cases']} | {e['top10_entered_total']} of {e['top10_slots']} | "
            f"{e['top10_without_direct_total']} of {e['top10_slots']} | {e['sign_flips_total']} |")
    add("")
    add("\"Top 10 changed\" counts a case when the first ten names or their order differ; \"names replaced\" counts the "
        "names that entered the top 10, summed over the cases. A sign flip is an item whose score is positive under one "
        "policy and negative under the other.")
    add("")
    add("### By section")
    add("")
    add("ALIS shows two lists per risk: approved treatments and investigational candidates.")
    add("")
    add("| Policy | Treatment: mean tau | cases whose top 10 changed | top-10 names replaced | Investigational: mean tau | "
        "cases whose top 10 changed | top-10 names replaced |")
    add("|---|---|---|---|---|---|---|")
    for pid in ids:
        t, i = ov[pid]["sections"]["treatment"], ov[pid]["sections"]["investigational"]
        add(f"| `{pid}` | {_f(t['tau']['mean'])} | {t['cases_top10_changed']} of {ov[pid]['cases']} | "
            f"{t['top10_entered_total']} of {t['top10_slots']} | "
            f"{_f(i['tau']['mean'])} | {i['cases_top10_changed']} of {ov[pid]['cases']} | "
            f"{i['top10_entered_total']} of {i['top10_slots']} |")
    add("")
    add("## What the multi-link routes are worth under each policy")
    add("")
    add("A route of one link from a certain premise has the same truth value under every policy. The policies differ on "
        "routes of two or more links (through a biomarker, a mechanism, or animal lifespan).")
    add("")
    add("| Policy | Multi-link route confidence: median | lowest | highest | Largest part of any score that comes from "
        "multi-link routes | Largest score of an item with no direct link | Pairs ordered by the direct links that the "
        "policy reverses |")
    add("|---|---|---|---|---|---|---|")
    for pid in ["legacy"] + ids:
        e = ov[pid]
        c = e["multi_link_confidence"]
        name = "`legacy`" if pid == "legacy" else f"`{pid}`"
        add(f"| {name} | {_f(c['median'], 4)} | {_f(c['min'], 4)} | {_f(c['max'], 4)} | "
            f"{_f(e['multi_link_contribution_max'], 4)} | {_f(e['without_direct_max_abs_score'], 4)} | "
            f"{_pairs(e['direct_pairs'])} |")
    add("")
    nd = ov["legacy"]["items_without_direct"]
    tied = ov["legacy"]["direct_pairs"]
    add("\"Largest part of any score\" is, over every item of every case, the largest difference between the item's score "
        "and the score it would have from its one-link routes alone, under the same policy. An item with no direct link "
        f"has only multi-link routes ({nd['min']:.0f} to {nd['max']:.0f} items per case); its score is in the next column "
        "(largest absolute value). The last column takes, among the items that do have a direct link, every pair whose "
        "scores from the one-link routes alone differ under the policy, and counts the pairs the policy's full score "
        "orders the other way: 0 means the multi-link routes never overrule a direct link. "
        f"{100 * tied['tied'] / max(1, tied['tied'] + tied['ordered']):.0f}% of the pairs are left tied by the direct "
        "links (the same evidence category and strength); there the multi-link routes, however small, decide the order.")
    add("")
    add("## Findings")
    add("")
    for text in findings(results):
        add(f"- {text}")
    add("")
    add("## Per case")
    add("")
    add("Kendall tau against `legacy`, then in brackets how many names entered the top 10.")
    add("")
    add("| Case | Items | " + " | ".join(f"`{pid}`" for pid in ids) + " |")
    add("|---|---|" + "---|" * len(ids))
    for r in records:
        cells = [f"{_f(r['policies'][pid]['tau'])} [{len(r['policies'][pid]['top10_entered'])}]" for pid in ids]
        add(f"| `{r['case_id']}` | {r['items']} | " + " | ".join(cells) + " |")
    add("")
    add("## Limits")
    add("")
    add("- One risk area (cardiovascular disease). The other 35 risk areas have pools too and were not run here.")
    add("- The policies value the routes the default chainer recorded. A policy does not change which routes are found, "
        "counted or dropped, which evidence units they share, or the read-out rule.")
    add("- `beta_variance` is a Python port of the formulas as read in PeTTaChainer at `33cca34`; PeTTaChainer itself was "
        "not run. The \"without\" side of every rule is unknown, because our links state none. That assumption drives its "
        "rows; with two-sided rules (action point B6) they will change.")
    add("- `uptake_v1` needs one number per route to be ranked; its range is read at the lower end (the upper end is the "
        "sensitivity row). The range itself is in the per-item output.")
    add("- No policy here is calibrated against outcomes. This report says how far the orders are apart, not which is "
        "right; that is the backtest's question (package D).")
    add("")
    return "\n".join(lines)


def findings(results: dict) -> list[str]:
    """The findings, each a sentence built from the numbers of this run."""
    ov, n = results["overall"], results["cases_ranked"]
    out: list[str] = []
    if "beta_variance k=800" in ov:
        b, leg = ov["beta_variance k=800"], ov["legacy"]
        c = b["multi_link_confidence"]
        out.append(
            f"**`beta_variance` at k = 800 leaves the multi-link routes with almost no weight.** Their confidence falls "
            f"from a median of {_f(leg['multi_link_confidence']['median'], 3)} under `legacy` to {_f(c['median'], 4)} "
            f"(highest {_f(c['max'], 4)}), and the largest part of any item's score that comes from multi-link routes "
            f"falls from {_f(leg['multi_link_contribution_max'], 3)} to {_f(b['multi_link_contribution_max'], 4)}. The "
            f"order is then the order of the direct links: of the item pairs that the direct links order, the policy "
            f"reverses {_pairs(b['direct_pairs'])}, against {_pairs(leg['direct_pairs'])} under `legacy`; a multi-link "
            f"route now only breaks a tie between two direct links; and every item with no direct link scores within "
            f"{_f(b['without_direct_max_abs_score'], 4)} of zero (`legacy`: up to "
            f"{_f(leg['without_direct_max_abs_score'], 3)}). Against `legacy`, mean tau is {_f(b['tau']['mean'])} (lowest "
            f"{_f(b['tau']['min'])}); the order inside the top 10 changed in {b['cases_top10_changed']} of {n} cases, "
            f"with {b['top10_entered_total']} of {b['top10_slots']} names replaced, because the top of the `legacy` list "
            f"already rests on direct links. {b['sign_flips_total']} score sign flips, all within "
            f"{_f(b['sign_flip_max_abs_score'], 4)} of zero"
            + (f" ({', '.join(b['sign_flip_names'][:4])})" if b["sign_flip_names"] else "")
            + ". The cause is the unknown \"without\" side: its uniform prior (variance 1/12) enters every step after the "
            "first weighted by (1 - a)^2, and a variance of that size is worth about "
            f"{c['median'] * 800.0 / (1.0 - c['median']):.0f} observations, against the 800 that k = 800 asks for a "
            "confidence of 0.5. This is reported as found; nothing was tuned.")
    if "sampled k=800" in ov and "beta_variance k=800" in ov:
        s, b = ov["sampled k=800"], ov["beta_variance k=800"]
        out.append(
            f"**The collapse is the model's, not an artefact of the closed form.** Monte-Carlo sampling of the same Betas "
            f"gives a mean tau of {_f(s['tau']['mean'])} against `legacy` (`beta_variance` k = 800: {_f(b['tau']['mean'])}) "
            f"and a median multi-link confidence of {_f(s['multi_link_confidence']['median'], 4)} "
            f"({_f(b['multi_link_confidence']['median'], 4)}).")
    if "beta_variance k=1" in ov:
        b = ov["beta_variance k=1"]
        c = b["multi_link_confidence"]
        out.append(
            f"**At k = 1 the same formulas do the opposite.** Multi-link confidence is high (median {_f(c['median'], 3)}), "
            f"while every multi-link strength is pulled toward 0.5 by the unknown \"without\" side, so long routes "
            f"outweigh direct trial links: mean tau {_f(b['tau']['mean'])} (lowest {_f(b['tau']['min'])}), the top 10 "
            f"changed in {b['cases_top10_changed']} of {n} cases, {b['top10_entered_total']} of {b['top10_slots']} top-10 "
            f"names replaced, and {b['sign_flips_total']} score sign flips"
            + (f" (among them {', '.join(b['sign_flip_names'][:6])})" if b["sign_flip_names"] else "")
            + f". {b['top10_without_direct_total']} of {b['top10_slots']} top-10 slots go to an item with no direct link "
            f"(`legacy`: {ov['legacy']['top10_without_direct_total']}). So k is a decision that changes the ranking, not a "
            f"scale factor.")
    if "libpln" in ov:
        e = ov["libpln"]
        out.append(
            f"**`libpln` stays close to `legacy`.** Mean tau {_f(e['tau']['mean'])} (lowest {_f(e['tau']['min'])}); the "
            f"overall top 10 changed in {e['cases_top10_changed']} of {n} cases. The investigational list moves more: its "
            f"top 10 changed in {e['sections']['investigational']['cases_top10_changed']} of {n} cases, with "
            f"{e['sections']['investigational']['top10_entered_total']} of "
            f"{e['sections']['investigational']['top10_slots']} names replaced (mean tau "
            f"{_f(e['sections']['investigational']['tau']['mean'])}), because that list is where the multi-link routes "
            f"decide. The two policies differ by lib_pln's 0.02 leak in the strength and by `legacy`'s 0.9 per extra hop "
            f"in the confidence.")
    if "uptake_v1" in ov:
        e, u = ov["uptake_v1"], ov.get("uptake_v1 (upper end)")
        text = (f"**`uptake_v1` at the lower end of its ranges is `legacy` without the per-hop discount.** Mean tau "
                f"{_f(e['tau']['mean'])} (lowest {_f(e['tau']['min'])}); the overall top 10 changed in "
                f"{e['cases_top10_changed']} of {n} cases, the investigational top 10 in "
                f"{e['sections']['investigational']['cases_top10_changed']} "
                f"({e['sections']['investigational']['top10_entered_total']} of "
                f"{e['sections']['investigational']['top10_slots']} names replaced).")
        if u:
            text += (f" Read at the upper end (otherwise-rate 1) the order moves much further: mean tau "
                     f"{_f(u['tau']['mean'])}, the top 10 changed in {u['cases_top10_changed']} of {n} cases.")
        share = e.get("score_range_overlap_share")
        if share:
            text += (f" With the otherwise-rate unknown, {100 * share['mean']:.0f}% of item pairs (mean over the cases) have "
                     f"overlapping score ranges, so the policy does not decide their order without an assumption about "
                     f"the otherwise-rate.")
        out.append(text)
    return out


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("python", "http"), default="python")
    ap.add_argument("--url", default=None)
    ap.add_argument("--label", default="tv_policy", help="run directory under docs/atlas_pln/eval/runs/")
    ap.add_argument("--reuse", action="store_true", help="re-value the responses stored by an earlier run of this label")
    ap.add_argument("--samples", type=int, default=DEFAULT_SAMPLES, help="draws per route of the `sampled` check")
    ap.add_argument("--limit", type=int, default=None, help="only the first N cases (a dry run)")
    ap.add_argument("--report", default=str(REPORT))
    ap.add_argument("--json", default=str(RESULTS))
    ap.add_argument("--runs-dir", default=str(RUNS_DIR))
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    results = run(mode=args.mode, url=args.url, label=args.label, reuse=args.reuse, samples=args.samples,
                  runs_dir=Path(args.runs_dir), limit=args.limit)
    if not results["cases_ranked"]:
        print("no case was ranked: " + json.dumps(results["failures"])[:500], file=sys.stderr)
        return 2
    dump_json(Path(args.json), results)
    Path(args.report).write_text(render(results), encoding="utf-8")
    print(f"wrote {args.report} and {args.json} ({results['cases_ranked']} cases, {results['seconds']} s)")
    if not results["parity"]["ok"]:
        print(f"PARITY FAILED: the Python read-out with the legacy policy is {results['parity']['max_abs_difference']:.3g} "
              f"from the engine", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
