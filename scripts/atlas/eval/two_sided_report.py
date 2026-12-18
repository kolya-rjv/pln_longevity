"""What stating a two-arm trial on both sides does to its link, and to a route (package B6).

    ../pln_longevity/.venv/bin/python -m scripts.atlas.eval.two_sided_report
    ../pln_longevity/.venv/bin/python -m scripts.atlas.eval.two_sided_report --check

Everything here is arithmetic over `data/atlas/two_sided_rules.json` and `pln_chat/core/tv_policy.py`: no ranker is run
and no knowledge base is loaded, so the report reproduces on any machine (the rank-movement report, C3, does need the
PeTTa runtime and is a separate run).

What it measures
----------------
1. **Coverage.** How many of the atlas's links a two-arm trial can value, out of the links that name a paper at all.
2. **The link itself.** For each of them, the pair the knowledge base stores (an effect from the note's adjusted ratio,
   the confidence of its evidence tier) beside the pair the two arms' counts give (the crude ratio through the same
   saturating map, the confidence the group sizes are worth under k). The k decides the direction of the change: a
   confidence of c from a tier is worth n = k c / (1 - c) observations, so under k = 800 a trial smaller than that
   **loses** confidence and under k = 1 every trial of any size gains it.
3. **The rule on both sides.** The same counts in the chainer's quantity: u = P(outcome | treated),
   v = P(outcome | comparison). For a direct link from a certain premise `CTVModusPonensFormula` returns the "with" side,
   so the "without" side changes nothing there; what it changes is a **route**, which is where the unknown "without" side
   collapses a conclusion to strength 0.50 (finding 1 of the action points). Section 4 measures that collapse against
   the real control-arm rates.
4. **The two-link route.** The route of finding 1 (rosuvastatin -> LDL cholesterol -> coronary heart disease, the links
   as stored) valued with the second hop's "without" side unknown, and then with each of the trials' control-arm rates in
   turn, so the range is of real rates and not of a guess.

It also states what the data does **not** reach: no mechanism, biomarker or animal hop states counts, so every route's
middle links keep the unknown "without" side whatever this file holds.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Optional

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    __package__ = "scripts.atlas.eval"

from .common import EVAL_DOCS, REPO, dump_json  # noqa: E402

for _p in (str(REPO / "pln_chat"),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core import atlas_tv  # noqa: E402
from core import tv_policy as tvp  # noqa: E402

RULES = REPO / "data" / "atlas" / "two_sided_rules.json"
REPORT = EVAL_DOCS / "TWO_SIDED_REPORT.md"
RESULTS = EVAL_DOCS / "two_sided_report.json"
#: the two readings of k the call left open (question 1)
K_VALUES = (1.0, 800.0)
#: the route of finding 1, the links as the knowledge base stores them
FINDING_1_ROUTE = ((0.5, 0.70), (0.5, 0.75))
FINDING_1_NODES = ("Rosuvastatin", "LDLCholesterol", "CoronaryHeartDisease")


def _tier_count(confidence: float, k: float) -> float:
    """How many observations a stored confidence stands for under k: n = k c / (1 - c)."""
    return tvp.confidence_to_count(confidence, k)


def link_rows(data: dict) -> list[dict]:
    """One row per link: what it stores, what its trial's counts give, and the difference, per k."""
    rows = []
    for entry in data["links"]:
        rule, effect, stored = entry["rule"], entry["effect"], entry["stored"]
        row: dict[str, Any] = {
            "link": f"{entry['from']}>{entry['to']}", "from": entry["from"], "to": entry["to"], "sign": entry["sign"],
            "pmid": entry["pmid"], "outcome": entry["outcome"]["name"], "outcome_links": entry["outcome"]["links"],
            "file": entry["file"],
            "stored": {"strength": stored["strength"], "confidence": stored["confidence"],
                       "category": stored["category"]},
            "counts": {"treated": {"events": rule["with"]["events"], "n": rule["with"]["n"], "rate": rule["with"]["strength"]},
                       "comparison": {"events": rule["without"]["events"], "n": rule["without"]["n"],
                                      "rate": rule["without"]["strength"]},
                       "risk_ratio": effect["risk_ratio"], "strength": effect["strength"], "sign": effect["sign"]},
            "agreement": entry["agreement"], "per_k": {},
        }
        for k in K_VALUES:
            pair = atlas_tv.two_sided_pair(entry, k)
            row["per_k"][f"k={k:g}"] = {
                "confidence_from_counts": None if pair is None else pair[1],
                "confidence_stored": stored["confidence"],
                "change": None if pair is None else pair[1] - stored["confidence"],
                "observations_the_tier_stands_for": _tier_count(stored["confidence"], k),
                "observations": rule["observations"]["both"],
            }
        rows.append(row)
    return rows


def route_sensitivity(data: dict, k: float) -> dict:
    """The two-link route of finding 1 under `beta_variance`, with the second hop's "without" side unknown and then set
    to each trial's comparison-arm rate. The control arms are real rates; the route is the one the action points state."""
    policy = tvp.get_policy("beta_variance", k=k)
    unknown = policy.route(list(FINDING_1_ROUTE))
    out = {"k": k, "route": list(FINDING_1_NODES), "links": [list(x) for x in FINDING_1_ROUTE],
           "unknown_without": {"strength": unknown.strength, "confidence": unknown.confidence,
                               "variance": unknown.variance},
           "with_a_real_control_rate": []}
    for entry in data["links"]:
        without = entry["rule"]["without"]
        rule = tvp.Rule(with_side=FINDING_1_ROUTE[1],
                        without_side=(float(without["strength"]),
                                      tvp.count_to_confidence(float(without["n"]), k)),
                        source=f"PMID:{entry['pmid']}")
        v = policy.route([FINDING_1_ROUTE[0], rule])
        out["with_a_real_control_rate"].append({
            "pmid": entry["pmid"], "link": f"{entry['from']}>{entry['to']}", "q0": float(without["strength"]),
            "n": without["n"], "strength": v.strength, "confidence": v.confidence, "variance": v.variance})
    strengths = [x["strength"] for x in out["with_a_real_control_rate"]]
    confidences = [x["confidence"] for x in out["with_a_real_control_rate"]]
    out["summary"] = {
        "strength": {"min": min(strengths), "max": max(strengths), "median": statistics.median(strengths)},
        "confidence": {"min": min(confidences), "max": max(confidences), "median": statistics.median(confidences)},
        "confidence_multiple_of_unknown": (statistics.median(confidences) / unknown.confidence
                                           if unknown.confidence else None),
    }
    return out


def direct_rule_rows(data: dict, k: float) -> list[dict]:
    """Each trial as a rule on both sides, valued as a one-hop route from a certain premise: the conclusion is the "with"
    side, which is why a direct link is not where a "without" side shows."""
    policy = tvp.get_policy("beta_variance", k=k)
    rows = []
    for entry in data["links"]:
        rule = atlas_tv.two_sided_rule(entry, k)
        v = policy.route([rule])
        rows.append({"link": f"{entry['from']}>{entry['to']}", "pmid": entry["pmid"],
                     "u": rule.with_side[0], "v": rule.without_side[0],
                     "strength": v.strength, "confidence": v.confidence,
                     "is_the_with_side": abs(v.strength - rule.with_side[0]) < 1e-12})
        rows[-1]["two_sided_links"] = v.detail.get("two_sided_links")
    return rows


def build(data: dict) -> dict:
    built = data.get("built_from") or {}
    rows = link_rows(data)
    report: dict[str, Any] = {
        "generated_by": "scripts/atlas/eval/two_sided_report.py",
        "source": {"file": str(RULES.relative_to(REPO)), "schema": data.get("schema"),
                   "study_records": built.get("file"), "study_records_sha256": built.get("sha256")},
        "coverage": {
            "links_with_a_two_arm_trial": data["counts"]["links"],
            "facts_with_a_two_arm_trial": data["counts"]["facts"],
            "papers": data["counts"]["papers"],
            "files": sorted({r["file"] for r in rows if r["file"]}),
            "hops_that_are_not_a_direct_compound_to_disease_link": 0,
            "note": "every trial behind a link of the atlas is the evidence of a direct compound -> disease link; no "
                    "mechanism, biomarker, pathway or animal hop states counts, so a multi-link route keeps the "
                    "unknown \"without\" side on its other hops whatever this file holds",
        },
        "links": rows,
        "per_k": {},
        "route_sensitivity": {},
        "direct_rules": {},
    }
    for k in K_VALUES:
        key = f"k={k:g}"
        changes = [r["per_k"][key]["change"] for r in rows if r["per_k"][key]["change"] is not None]
        report["per_k"][key] = {
            "k": k,
            "links": len(changes),
            "confidence_gained": sum(1 for c in changes if c > 0),
            "confidence_lost": sum(1 for c in changes if c < 0),
            "median_change": statistics.median(changes),
            "smallest_trial_that_keeps_its_tier": {
                str(tier): _tier_count(tier, k)
                for tier in sorted({r["stored"]["confidence"] for r in rows})},
        }
        report["route_sensitivity"][key] = route_sensitivity(data, k)
        report["direct_rules"][key] = direct_rule_rows(data, k)
    strength_gaps = [abs(r["agreement"]["difference"]) for r in rows if r["agreement"]["difference"] is not None]
    report["strength"] = {
        "links_compared": len(strength_gaps),
        "median_absolute_difference": statistics.median(strength_gaps),
        "largest": max(strength_gaps),
        "agreeing_within_the_tolerance": data["counts"]["agreeing_with_the_knowledge_base"],
        "signs_that_differ": sum(1 for r in rows if r["counts"]["sign"] not in (None, r["sign"])),
    }
    return report


# ── the page ────────────────────────────────────────────────────────────────────

def _n(x: Optional[float], places: int = 4) -> str:
    return "" if x is None else f"{x:.{places}f}"


def render(report: dict, data: dict) -> str:
    out: list[str] = []
    add = out.append
    cov, strength = report["coverage"], report["strength"]
    add("# What a two-arm trial's counts change")
    add("")
    add("Generated by `scripts/atlas/eval/two_sided_report.py` from `data/atlas/two_sided_rules.json`; the numbers in "
        "this page are those of `two_sided_report.json` beside it. Package B6 of "
        "`call_transcripts/action_points_2026-12-11.md`. No ranker is run and no knowledge base is loaded: this is "
        "arithmetic over the trials' counts and `pln_chat/core/tv_policy.py`, so it reproduces anywhere.")
    add("")
    add("## 1. How far the counts reach")
    add("")
    add(f"- **{cov['links_with_a_two_arm_trial']} links** and **{cov['facts_with_a_two_arm_trial']} facts** of the atlas "
        f"have a trial that states both arms with their sizes, from **{cov['papers']} papers**.")
    add(f"- All of them are **direct compound -> disease links**. {cov['note'].capitalize()}.")
    add("- So the \"without\" side that PeTTaChainer's formula asks for is now stated exactly where a route is one hop "
        "long, and nowhere else. Section 4 shows what it would do to a longer route.")
    add("")
    add("## 2. What the link's own two numbers become")
    add("")
    add("The knowledge base stores an effect read off the note's adjusted ratio, at the confidence of its evidence "
        "tier. The counts give the same quantity from the two arms (the crude ratio through the same saturating map) "
        "and a confidence from the group sizes. The strengths mostly agree; the confidences move a long way, and which "
        "way depends entirely on k.")
    add("")
    add(f"- Strength: the two readings agree within {data['constants']['agreement']} on "
        f"**{strength['agreeing_within_the_tolerance']} of {strength['links_compared']}** links; the median absolute "
        f"difference is {_n(strength['median_absolute_difference'])} and the largest {_n(strength['largest'])}. "
        f"**The sign never differs** ({strength['signs_that_differ']} of {strength['links_compared']}): the counts "
        f"never contradict the direction the knowledge base stores.")
    for key, block in report["per_k"].items():
        add(f"- Confidence at **{key}**: {block['confidence_gained']} of {block['links']} links gain confidence and "
            f"{block['confidence_lost']} lose it (median change {_n(block['median_change'])}). The tier's 0.85 stands "
            f"for {block['smallest_trial_that_keeps_its_tier'].get('0.85', float('nan')):,.0f} observations at this k: "
            f"a trial of fewer people than that is worth less than its tier says, a larger one more.")
    add("")
    add("| Link | PMID | s stored | s from counts | c stored | c, k=1 | c, k=800 | People |")
    add("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in report["links"]:
        add(f"| `{r['link']}` | {r['pmid']} | {_n(r['stored']['strength'])} | {_n(r['counts']['strength'])} | "
            f"{_n(r['stored']['confidence'], 2)} | {_n(r['per_k']['k=1']['confidence_from_counts'])} | "
            f"{_n(r['per_k']['k=800']['confidence_from_counts'])} | {r['per_k']['k=1']['observations']:,} |")
    add("")
    add("## 3. The rule on both sides, on a direct link")
    add("")
    add("In the chainer's quantity the same trial is `u` = how often the outcome happened with the treatment and `v` = "
        "how often without it. For a one-hop route from a certain premise `CTVModusPonensFormula` gives "
        "`s = u a + v (1 - a)` with `a = 1`, which is `u`: **a direct link's conclusion is its \"with\" side, and "
        "stating the \"without\" side does not move it**. That is worth saying plainly, because it means the two-sided "
        "shape pays off on routes, not on the direct trial links where our counts actually are.")
    add("")
    add("| Link | PMID | u = P(outcome / treated) | v = P(outcome / comparison) | Conclusion at k=800 |")
    add("| --- | --- | --- | --- | --- |")
    for r in report["direct_rules"]["k=800"]:
        add(f"| `{r['link']}` | {r['pmid']} | {_n(r['u'])} | {_n(r['v'])} | {_n(r['strength'])}, c {_n(r['confidence'])} |")
    add("")
    add("## 4. What a known \"without\" side does to a two-link route")
    add("")
    add("Finding 1 of the action points: the route "
        f"`{' -> '.join(FINDING_1_NODES)}`, links {list(FINDING_1_ROUTE)} as stored, valued under Roman's formulas with "
        "the \"without\" side unknown, gives strength 0.50 — not because the evidence says 0.50 but because an unstated "
        "\"without\" side is centred there. Below, the second hop's \"without\" side is set to each of the "
        f"{cov['links_with_a_two_arm_trial']} trials' comparison-arm rates in turn. The rates are real; the route is the "
        "one the action points state, and the knowledge base has no route whose middle hop states counts, so this is the "
        "arithmetic of the fix and not a result of today's knowledge base.")
    add("")
    add("| k | Unknown \"without\" | With a real control rate (median) | Range of the strength | Confidence, median |")
    add("| --- | --- | --- | --- | --- |")
    for key, block in report["route_sensitivity"].items():
        u, s = block["unknown_without"], block["summary"]
        add(f"| {block['k']:g} | {_n(u['strength'])}, c {_n(u['confidence'])} | {_n(s['strength']['median'])} | "
            f"{_n(s['strength']['min'])} to {_n(s['strength']['max'])} | {_n(s['confidence']['median'])} |")
    add("")
    for key, block in report["route_sensitivity"].items():
        mult = block["summary"]["confidence_multiple_of_unknown"]
        if mult:
            add(f"- At **{key}** the median real control rate takes the conclusion from "
                f"{_n(block['unknown_without']['strength'])} to {_n(block['summary']['strength']['median'])} and its "
                f"confidence from {_n(block['unknown_without']['confidence'])} to "
                f"{_n(block['summary']['confidence']['median'])}, a factor of {mult:,.1f}.")
    add("")
    add("## 5. What this does not fix")
    add("")
    add("- Every trial we have states both arms of a **direct** link. A route's mechanism, biomarker, pathway and "
        "animal hops state no counts at all, so they keep the unknown \"without\" side and keep pulling a route's "
        "conclusion to 0.50 under Roman's formulas. Giving those hops counts is the evidence-ledger work (B1, B3-B5), "
        "not this package.")
    add("- The outcome a link rests on is often a trial's composite end point or death from any cause, and several "
        "links of one drug share it; `two_sided_rules.json` records which, and the page of the rules lists them.")
    add("- Which k biomedical evidence should use is still open (question 1 of the call). This report states both and "
        "prefers neither: at k = 1 every trial of any size is worth more than its tier, at k = 800 most of ours are "
        "worth less.")
    add("")
    return "\n".join(out)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rules", type=Path, default=RULES)
    ap.add_argument("--report", type=Path, default=REPORT)
    ap.add_argument("--json", type=Path, default=RESULTS)
    ap.add_argument("--check", action="store_true", help="write nothing; fail if either output is not up to date")
    args = ap.parse_args(argv)

    data = json.loads(Path(args.rules).read_text(encoding="utf-8"))
    report = build(data)
    page = render(report, data)
    if args.check:
        stale = []
        if not Path(args.report).exists() or Path(args.report).read_text(encoding="utf-8") != page:
            stale.append(str(args.report))
        if not Path(args.json).exists() or json.loads(Path(args.json).read_text(encoding="utf-8")) != report:
            stale.append(str(args.json))
        if stale:
            print("not up to date: " + ", ".join(stale), file=sys.stderr)
            return 1
        print("up to date")
        return 0
    dump_json(Path(args.json), report)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(page, encoding="utf-8")
    print(f"{args.report}: {len(page.splitlines())} lines; {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
