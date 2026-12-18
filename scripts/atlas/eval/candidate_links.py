"""Candidate links: compound-disease pairs the Atlas ranking supports through routes and no direct human trial link (item E1).

    ../pln_longevity/.venv/bin/python -m scripts.atlas.eval.candidate_links                 # from the stored responses
    ../pln_longevity/.venv/bin/python -m scripts.atlas.eval.candidate_links --fresh         # rank the 35 cases again (PeTTa)
    ../pln_longevity/.venv/bin/python -m scripts.atlas.eval.candidate_links --check         # write nothing; needs no engine
    ../pln_longevity/.venv/bin/python -m scripts.atlas.eval.candidate_links --check --stored # ... and from the stored responses
    ../pln_longevity/.venv/bin/python -m scripts.atlas.eval.candidate_links --check --engine # ... and from a fresh ranking

Run it from `pln_chat/` with `PLN_WORKER_POOL_SIZE=0` when the ranker is called.

The question (item E1 of docs/atlas_pln/ACTION_POINTS.md)
---------------------------------------------------------
Which pairs does the Atlas ranking support through routes alone, with no direct human trial link stored? They are the
system's candidate hypotheses for the group's "Hypothesis Generation" calls. This module lists them with their routes,
their score and rank under each rule set, how far one decisive direct human trial link would move the score, which of
them a registry-drawn trial already found null or harmful, and which depend most on the rule set. It claims no hit rate:
the backtest (BACKTEST_REPORT.md) could not separate the rule sets, so the page says so first.

What it reads
-------------
* The 35 cardiovascular responses that `trace_comparison` ranked (docs/atlas_pln/eval/runs/trace_comparison/responses/,
  git-ignored; a missing one is ranked again). Nothing is ranked here that the trace comparison did not rank: the five
  rule-set settings are the same, and `check_against_trace` holds this module's score and rank for every pair, case and
  rule set to the numbers in trace_comparison.json.
* data/atlas/trial_outcomes.json and data/atlas/harm_side_decisions.json, for the pairs a registry-drawn trial found null
  or harmful, with the decision (kind and reason) the harm-side inventory recorded for that result.
* docs/atlas_pln/eval/backtest_report.json, for the figures the first paragraph quotes.

A pair is (compound, the cardiovascular risk area). The 35 cases are contexts of that one area (sex, window, PC groups);
they change which mechanism, biomarker and animal-lifespan routes count, not the direct links, so a compound has a direct
trial link in every case or in none. Cases whose candidate rows are identical are one *case group* (`g1`, `g2`, ...).

What "one decisive direct human trial link" means here
------------------------------------------------------
One route is added to the item, as a stored single-trial link would be: compound -> the disease, sign Neg (protective),
one link, on its own evidence unit (so no stored route shares a study with it), valued by the rule set like any one-link
route (a one-link route has the same truth value under every rule set). Its confidence is the STORED confidence of a single
human trial, the `SingleHumanTrial` tier (read from the stored single-trial links of the 35 responses and held to the
backtest's tier table). Its strength is an assumption, in two readings:

* decisive: strength 1.0, the largest a protective link can have (an upper bound of the move, not an expectation);
* typical: the median strength of the stored single-trial links, the strength a trial of ordinary effect size has here.

A null is the engine's own `HumanNull`: strength 0.0 at the same stored confidence, revised into each protective
conclusion it shares no evidence unit with (`atlas-revise-nulls`), as `core.atlas_tv` does it. The rest of the item is
unchanged. The score, and the rank among the other items' scores under the same rule set, are those of `core.atlas_tv`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    __package__ = "scripts.atlas.eval"

from . import trace_comparison as tc  # noqa: E402
from .cases import build_cases, load_pc_rows  # noqa: E402
from .common import EVAL_DOCS, REPO, RUNS_DIR  # noqa: E402

from core import atlas_tv  # noqa: E402
from core.study_ids import pubmed_id  # noqa: E402

REPORT = EVAL_DOCS / "CANDIDATE_LINKS.md"
RESULTS = EVAL_DOCS / "candidate_links.json"
GENERATED_BY = "scripts/atlas/eval/candidate_links.py"
TRACE_JSON = EVAL_DOCS / "trace_comparison.json"
STORE = RUNS_DIR / tc.LABEL / "responses"
BACKTEST_JSON = EVAL_DOCS / "backtest_report.json"
TRIAL_OUTCOMES = REPO / "data" / "atlas" / "trial_outcomes.json"
HARM_DECISIONS = REPO / "data" / "atlas" / "harm_side_decisions.json"

RULE_SET_IDS = tc.RULE_SET_IDS
DEFAULT_RULE_SET = tc.BASE
#: the case the 18 December call looked at; a pair is read in it when it is ranked there
REFERENCE_CASE = tc.DEMO_CASE
#: a direct link at one of these tiers is a human trial link (core/evidence tiers; `RCT_Human` is retired but may remain)
TRIAL_TIERS = ("SingleHumanTrial", "MultipleHumanTrials", "RCT_Human")
SINGLE_TRIAL_TIER = "SingleHumanTrial"
#: the evidence unit of the hypothetical trial: no stored route has it
HYPOTHETICAL_UNIT = 10 ** 9
HYPOTHETICAL_PMID = "hypothetical"
DECISIVE_STRENGTH = 1.0

GROUPS = ("no_direct_link", "cohort_link_only")
GROUP_WORDS = {"no_direct_link": "no direct link", "cohort_link_only": "direct link from cohort studies only"}

COLUMNS = {
    "rows": ["rank", "rank within the investigational list", "score",
             "score with a decisive trial link (strength 1.0)", "rank with it", "rank within the investigational list with it",
             "score with a typical trial link (median stored strength)",
             "score with a null trial", "rank with it", "rank within the investigational list with it"],
}
(C_RANK, C_SEC, C_SCORE, C_POS, C_POS_RANK, C_POS_SEC, C_TYP, C_NULL, C_NULL_RANK, C_NULL_SEC) = range(10)
SAME = 1e-9


class CandidateError(RuntimeError):
    """The run cannot say what the page would claim."""


# ── the JSON's layout (one line per row, as the trace comparison's) ─────────────────

_r = tc._r
dumps = tc.dumps


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ── what one response gives ─────────────────────────────────────────────────────────

def _direct_evidence(item: dict) -> list[dict]:
    return [e for r in item.get("routes") or () if r.get("kind") == "direct" for e in r.get("evidence") or ()]


def group_of(item: dict) -> Optional[str]:
    """Which candidate group the item is in: no direct link at all, direct links that are no trial, or None (a human
    trial link is stored, so the pair is not a candidate)."""
    evidence = _direct_evidence(item)
    if any(e.get("tier") in TRIAL_TIERS for e in evidence):
        return None
    return "cohort_link_only" if evidence else "no_direct_link"


def stored_single_trial_links(responses: Sequence[dict]) -> dict:
    """The stored single-trial direct links (tier `SingleHumanTrial`) of the responses, each link once, and what they say
    about a single trial's confidence and typical strength."""
    seen: dict[Any, dict] = {}
    for response in responses:
        for item in response.get("items") or ():
            for e in _direct_evidence(item):
                if e.get("tier") == SINGLE_TRIAL_TIER:
                    seen[(e["from"], e["to"], e["sign"], e["evidence_id"])] = e
    links = list(seen.values())
    confidences = sorted({_r(e["confidence"]) for e in links})
    if len(confidences) != 1:
        raise CandidateError(f"the stored single-trial links do not have one confidence: {confidences}")
    strengths = [float(e["strength"]) for e in links if e["sign"] == "Neg"]
    return {"links": len(links), "protective_links": len(strengths), "confidence": confidences[0],
            "strength_median": _r(statistics.median(strengths)), "strength_min": _r(min(strengths)),
            "strength_max": _r(max(strengths))}


def with_trial(item: dict, disease: str, strength: float, confidence: float) -> dict:
    """The item with one direct protective link added on its own evidence unit."""
    link = {"from": item["name"], "to": disease, "sign": "Neg", "strength": strength, "confidence": confidence,
            "evidence_id": HYPOTHETICAL_UNIT, "kind": "hypothetical", "source": None, "reference": HYPOTHETICAL_PMID,
            "tier": SINGLE_TRIAL_TIER}
    route = {"nodes": [item["name"], disease], "sign": "Neg", "strength": strength, "confidence": confidence, "hops": 1,
             "kind": "direct", "through": [], "stamp": [HYPOTHETICAL_UNIT], "units": [HYPOTHETICAL_UNIT],
             "combined": False, "evidence": [link]}
    return {**item, "routes": list(item.get("routes") or ()) + [route]}


def with_null(item: dict, confidence: float) -> dict:
    """The item with one human null (strength 0, the stored single-trial confidence) on its own evidence unit."""
    null = {"pmid": HYPOTHETICAL_PMID, "strength": 0.0, "confidence": confidence, "units": [HYPOTHETICAL_UNIT]}
    return {**item, "human_nulls": list(item.get("human_nulls") or ()) + [null]}


def _ranks(scores: dict[str, float], sections: dict[str, str], name: str, score: float) -> tuple[int, int]:
    """(rank, rank within its section) of `name` holding `score` among the other items' scores (ties by name)."""
    ahead = [n for n, s in scores.items() if n != name and (s > score or (s == score and n < name))]
    return 1 + len(ahead), 1 + sum(1 for n in ahead if sections[n] == sections[name])


def case_candidates(response: dict, assumptions: dict) -> dict[str, dict]:
    """The candidates of one ranked case: {compound: {"group", "rows": {rule set: row}, "routes": [...], "nulls": [...]}}.
    Raises `CandidateError` when a record cannot be valued."""
    parity = atlas_tv.legacy_parity(response)
    worst = max(parity["max_abs_difference"].values())
    if parity["errors"] or not parity["same_order"] or worst > tc.PARITY_TOL:
        raise CandidateError("the Python read-out with the legacy policy is not the engine's")
    disease = response["disease_symbol"]
    confidence, typical = assumptions["single_trial"]["confidence"], assumptions["single_trial"]["strength_median"]
    items = {it["name"]: it for it in response["items"]}
    sections = {n: it["section"] for n, it in items.items()}
    picked = {n: group_of(it) for n, it in items.items()}
    out: dict[str, dict] = {n: {"group": g, "rows": {}} for n, g in picked.items() if g}
    for pid, policy in tc.policies(response, parity["hop_discount"]).items():
        base = atlas_tv.revalue_response(response, policy)
        if base["errors"]:
            raise CandidateError(f"{pid}: {base['errors'][0]}")
        scores = {n: b["score"] for n, b in base["items"].items()}
        for name, entry in out.items():
            item = items[name]
            block = base["items"][name]
            decisive = atlas_tv.revalue_item(with_trial(item, disease, DECISIVE_STRENGTH, confidence), policy)
            typical_block = atlas_tv.revalue_item(with_trial(item, disease, typical, confidence), policy)
            null = atlas_tv.revalue_item(with_null(item, confidence), policy)
            added = [r for r in decisive["routes"] if r["stamp"] == [HYPOTHETICAL_UNIT]]
            if len(added) != 1 or abs(added[0]["strength"] - DECISIVE_STRENGTH) > SAME or abs(added[0]["confidence"] - confidence) > SAME:
                raise CandidateError(f"{pid}: a one-link route is not valued as stored under this rule set")
            pos_rank = _ranks(scores, sections, name, decisive["score"])
            null_rank = _ranks(scores, sections, name, null["score"])
            entry["rows"][pid] = [block["rank"], block["section_rank"], _r(block["score"]), _r(decisive["score"]),
                                  *pos_rank, _r(typical_block["score"]), _r(null["score"]), *null_rank]
    return out


def _link_record(e: dict) -> dict:
    study = e.get("study") or e.get("papers") or [str(e.get("reference") or "").split(";")[0].strip()]
    note = str(e.get("reference") or "")
    if note == ", ".join(str(x) for x in study):
        note = ""
    return {"from": e["from"], "to": e["to"], "sign": e["sign"], "strength": _r(e["strength"]), "confidence": _r(e["confidence"]),
            "source": e.get("source"), "tier": e.get("tier"), "study": [str(s) for s in study if s],
            "note": note if len(note) <= 220 else note[:217].rstrip() + "..."}


def case_routes(response: dict, name: str, policy_values: dict[str, dict]) -> list[dict]:
    """The counted routes of one item with their truth value under every rule set."""
    item = next(it for it in response["items"] if it["name"] == name)
    out = []
    for route in tc._scored_routes(item):
        key = (route["sign"], tuple(route["nodes"]), tuple(route["stamp"]))
        out.append({"path": " > ".join(route["nodes"]), "sign": route["sign"], "kind": route["kind"],
                    "links": int(route["hops"]), "stamp": list(route["stamp"]),
                    "values": {pid: [_r(v[key][0]), _r(v[key][1])] for pid, v in policy_values.items()},
                    "evidence": [_link_record(e) for e in route["evidence"]]})
    return out


def nulls_of(item: dict) -> list[dict]:
    return [{"pmid": str(n["pmid"]), "disease": n.get("disease"), "tier": n.get("tier"), "strength": _r(n["strength"]),
             "confidence": _r(n["confidence"]), "applied": bool(n.get("applied"))} for n in item.get("human_nulls") or ()]


# ── the registry-drawn trials and the harm-side decisions ───────────────────────────

def load_trials(targets: Sequence[str]) -> dict[str, list[dict]]:
    """Every registry-drawn result of data/atlas/trial_outcomes.json by compound, in the file's order, with the decision of
    data/atlas/harm_side_decisions.json where it has one. `here` says the result is on the disease or a subtype the ranking
    reads (`targets`), not on another cardiovascular area (stroke, hypertension)."""
    outcomes = json.loads(TRIAL_OUTCOMES.read_text(encoding="utf-8"))
    decisions = {d["unit"]: d for d in json.loads(HARM_DECISIONS.read_text(encoding="utf-8"))["decisions"]}
    out: dict[str, list[dict]] = {}
    for r in outcomes["records"]:
        unit = f"{r['compound']}|{r['disease']}|{r['nct']}"
        d = decisions.get(unit)
        record = {"nct": r["nct"], "disease": r["disease"], "here": r["disease"] in set(targets), "label": r["label"],
                  "pmids": [str(x) for x in r.get("pmids") or ()],
                  "comparison": r["comparison"], "primary_outcome": r["primary_outcome"], "quote": r["quote"],
                  "decision": None if d is None else {"kind": d["kind"], "also": list(d.get("also") or ()), "reason": d["reason"],
                                                      "caveat": d.get("caveat")}}
        out.setdefault(r["compound"], []).append(record)
    return out


def trial_marks(compound: str, trials: dict[str, list[dict]], nulls: Sequence[dict]) -> list[dict]:
    """The compound's registry-drawn results, each with the stored human nulls whose paper is one of the trial's own."""
    return [{**{k: v for k, v in t.items() if k != "pmids"},
             "stored_null": [n["pmid"] for n in nulls if n["pmid"] in t["pmids"]]} for t in trials.get(compound, [])]


def registry_counts() -> dict:
    return {"results": len(json.loads(TRIAL_OUTCOMES.read_text(encoding="utf-8"))["records"]),
            "decisions": len(json.loads(HARM_DECISIONS.read_text(encoding="utf-8"))["decisions"])}


def backtest_block() -> dict:
    """What the first paragraph quotes from backtest_report.json: the registry-drawn units that keep a route."""
    data = json.loads(BACKTEST_JSON.read_text(encoding="utf-8"))
    registry = data["trial_outcomes"]["sets"]["registry"]
    cov = registry["coverage"]["route_left"]
    aucs = {name: {"auc": _r(p["comparisons"]["route_left"]["auc"]),
                   "low": _r(p["comparisons"]["route_left"]["interval"]["low"]),
                   "high": _r(p["comparisons"]["route_left"]["interval"]["high"])}
            for name, p in registry["by_policy"].items()}
    differences = registry["differences"]
    patterns = {p["pattern"]: {"units": p["units"], "benefit": p["by_label"]["benefit"]} for p in registry["patterns"]}
    return {"file": "backtest_report.json", "sha256": _sha(BACKTEST_JSON),
            "units_with_a_route": cov["units"], "benefit": cov["benefit"], "null": cov["null"], "harm": cov["harm"],
            "auc": aucs, "pairs_of_rule_sets": len(differences),
            "pairs_told_apart": sum(1 for d in differences if d["told_apart"]), "patterns": patterns}


# ── the run ─────────────────────────────────────────────────────────────────────────

def _fetch_all(cases: Sequence[Any], mode: str, url: Optional[str], reuse: bool, store: Path) -> list[dict]:
    return [tc.fetch(case.request, Path(store) / f"{case.case_id}.json", mode, url, reuse) for case in cases]


def run(mode: str = "python", url: Optional[str] = None, reuse: bool = True, store: Path = STORE, quiet: bool = False) -> dict:
    rows, source = load_pc_rows()
    cases = build_cases(rows)
    responses: list[dict] = []
    for case in cases:
        path = Path(store) / f"{case.case_id}.json"
        responses.append(tc.fetch(case.request, path, mode, url, reuse))
        if not quiet:
            print(f"{case.case_id}", flush=True)
    return from_responses(cases, responses, source)


def from_responses(cases: Sequence[Any], responses: Sequence[dict], source: str) -> dict:
    kb_versions: dict[str, int] = {}
    for case, response in zip(cases, responses):
        engine = response.get("engine") or {}
        if not engine.get("complete"):
            raise CandidateError(f"{case.case_id}: the derivation did not complete")
        kb_versions[str(engine.get("kb_version"))] = kb_versions.get(str(engine.get("kb_version")), 0) + 1
    single = stored_single_trial_links(responses)
    backtest = backtest_block()
    tier_table = json.loads(BACKTEST_JSON.read_text(encoding="utf-8"))["hand_set"]["tier_confidence"]
    if abs(tier_table[SINGLE_TRIAL_TIER] - single["confidence"]) > SAME:
        raise CandidateError("the stored single-trial links and the backtest's tier table disagree on the confidence")
    assumptions = {
        "single_trial": {"tier": SINGLE_TRIAL_TIER, **single, "tier_table": _r(tier_table[SINGLE_TRIAL_TIER])},
        "decisive": {"strength": DECISIVE_STRENGTH, "confidence": single["confidence"]},
        "typical": {"strength": single["strength_median"], "confidence": single["confidence"]},
        "null": {"strength": 0.0, "confidence": single["confidence"]},
    }
    targets = list(responses[0].get("disease_targets") or ())
    trials = load_trials(targets)
    engine = responses[0].get("engine") or {}
    pairs: dict[str, dict] = {}
    group_keys: dict[str, str] = {}
    groups: dict[str, dict] = {}
    per_case: list[tuple[Any, dict]] = []
    excluded: dict[str, dict] = {}
    for case, response in zip(cases, responses):
        found = case_candidates(response, assumptions)
        parity = atlas_tv.legacy_parity(response)
        policies = tc.policies(response, parity["hop_discount"])
        values = {pid: {} for pid in policies}
        for pid, policy in policies.items():
            result = atlas_tv.revalue_response(response, policy)
            for name in found:
                block = result["items"][name]
                for r in tc._scored_routes(block):
                    values[pid][(r["sign"], tuple(r["nodes"]), tuple(r["stamp"]))] = (r["strength"], r["confidence"])
        items = {it["name"]: it for it in response["items"]}
        for name, entry in found.items():
            entry["routes"] = case_routes(response, name, {pid: v for pid, v in values.items()})
            entry["nulls"] = nulls_of(items[name])
            entry["section"] = items[name]["section"]
        per_case.append((case, found))
    # a pair is a candidate when it is ranked with a positive score under at least one rule set in at least one case
    positive = {n for _, found in per_case for n, e in found.items()
                if any(row[C_SCORE] > 0 for row in e["rows"].values())}
    for (case, found), response in zip(per_case, responses):
        mine = {n: e for n, e in found.items() if n in positive}
        for n, e in found.items():
            if n not in positive:
                top = max(row[C_SCORE] for row in e["rows"].values())
                top = max(top, excluded.get(n, {}).get("best_score", top))
                excluded[n] = {"compound": n, "group": e["group"], "best_score": top,
                               "trials": [t["nct"] for t in trials.get(n, []) if t["label"] != "benefit"]}
        key = json.dumps({n: [e["group"], e["rows"], e["routes"], e["nulls"]] for n, e in sorted(mine.items())}, sort_keys=True)
        if key not in group_keys:
            group_keys[key] = f"g{len(group_keys) + 1}"
            groups[group_keys[key]] = {"cases": [], "items": len(response["items"])}
        gid = group_keys[key]
        groups[gid]["cases"].append(case.case_id)
        for name, e in mine.items():
            pair = pairs.setdefault(name, {"compound": name, "group": e["group"], "section": e["section"], "routes": [],
                                           "nulls": [], "by_group": {}})
            if pair["group"] != e["group"]:
                raise CandidateError(f"{name}: a direct trial link in one case and none in another")
            if gid in pair["by_group"]:
                continue
            ids = []
            for route in e["routes"]:
                known = [i for i, r in enumerate(pair["routes"])
                         if (r["sign"], r["path"], r["stamp"]) == (route["sign"], route["path"], route["stamp"])]
                if known:
                    ids.append(known[0])
                else:
                    pair["routes"].append(route)
                    ids.append(len(pair["routes"]) - 1)
            pair["by_group"][gid] = {"routes": sorted(ids), "rows": e["rows"]}
            for n in e["nulls"]:
                if n["pmid"] not in {x["pmid"] for x in pair["nulls"]}:
                    pair["nulls"].append(n)
    for name, pair in pairs.items():
        pair["trials"] = trial_marks(name, trials, pair["nulls"])
    results: dict = {
        "generated_by": GENERATED_BY, "source": source, "label": "candidate_links", "reference_case": REFERENCE_CASE,
        "kb_versions": kb_versions, "engine": {key: engine.get(key) for key in ("runtime", "chainer", "ranker", "ruleset",
                                                                              "chain_confidence", "leak", "discount")},
        "disease": responses[0]["disease_symbol"], "disease_targets": targets,
        "sources": {"trial_outcomes.json": _sha(TRIAL_OUTCOMES), "harm_side_decisions.json": _sha(HARM_DECISIONS),
                    "trace_comparison.json": _sha(TRACE_JSON)},
        "rule_sets": [{"id": rs["id"], "name": rs["name"], "k": rs["k"]} for rs in tc.RULE_SETS],
        "registry": registry_counts(), "assumptions": assumptions, "backtest": backtest, "columns": COLUMNS,
        "case_groups": groups, "pairs": sorted(pairs.values(), key=lambda p: p["compound"]),
        "not_positive": sorted(excluded.values(), key=lambda e: e["compound"]),
    }
    results["summary"] = summarise(results)
    return json.loads(dumps(results))


# ── the summary: computed from the records alone ────────────────────────────────────

def reference_group(results: dict, pair: dict) -> str:
    """The case group the pair is read in: the one that holds the reference case, else the first that has the pair."""
    for gid in pair["by_group"]:
        if REFERENCE_CASE in results["case_groups"][gid]["cases"]:
            return gid
    return min(pair["by_group"], key=lambda g: int(g[1:]))


def pair_view(results: dict, pair: dict) -> dict:
    """What the page says of one pair, read in its reference group."""
    gid = reference_group(results, pair)
    rows = pair["by_group"][gid]["rows"]
    cases = sum(len(results["case_groups"][g]["cases"]) for g in pair["by_group"])
    gain = {pid: _r(rows[pid][C_POS] - rows[pid][C_SCORE]) for pid in RULE_SET_IDS}
    typical = {pid: _r(rows[pid][C_TYP] - rows[pid][C_SCORE]) for pid in RULE_SET_IDS}
    drop = {pid: _r(rows[pid][C_NULL] - rows[pid][C_SCORE]) for pid in RULE_SET_IDS}
    sec = [rows[pid][C_SEC] for pid in RULE_SET_IDS]
    glob = [rows[pid][C_RANK] for pid in RULE_SET_IDS]
    # the widest disagreement over the case groups the pair is in, by the investigational rank
    widest, widest_gid = -1, gid
    for g, rec in pair["by_group"].items():
        s = [rec["rows"][pid][C_SEC] for pid in RULE_SET_IDS]
        if max(s) - min(s) > widest:
            widest, widest_gid = max(s) - min(s), g
    wide = [pair["by_group"][widest_gid]["rows"][pid][C_SEC] for pid in RULE_SET_IDS]
    return {"compound": pair["compound"], "group": pair["group"], "reference_group": gid, "cases": cases,
            "in_reference_case": REFERENCE_CASE in results["case_groups"][gid]["cases"],
            "gain": gain, "typical": typical, "drop": drop,
            "positive_under": [pid for pid in RULE_SET_IDS if rows[pid][C_SCORE] > 0],
            "section_rank_spread": max(sec) - min(sec), "rank_spread": max(glob) - min(glob),
            "widest_spread": widest, "widest_group": widest_gid, "widest_ranks": wide,
            "kinds": sorted({pair["routes"][i]["kind"] for i in pair["by_group"][gid]["routes"]}),
            "tested_here": [t["nct"] for t in pair["trials"] if t["here"] and t["label"] in ("null", "harm")],
            "tested_elsewhere": [t["nct"] for t in pair["trials"] if not t["here"] and t["label"] in ("null", "harm")],
            "stored_nulls": [n["pmid"] for n in pair["nulls"]]}


def summarise(results: dict) -> dict:
    views = [pair_view(results, p) for p in results["pairs"]]
    by_movement = sorted(views, key=lambda v: (-v["gain"][DEFAULT_RULE_SET], v["compound"]))
    by_spread = sorted(views, key=lambda v: (-v["widest_spread"], -v["rank_spread"], v["compound"]))
    n_cases = sum(len(g["cases"]) for g in results["case_groups"].values())
    pairs = {p["compound"]: p for p in results["pairs"]}
    link_value = results["assumptions"]["decisive"]["strength"] * results["assumptions"]["decisive"]["confidence"]
    link_alone = {pid: sum(1 for v in views if abs(pairs[v["compound"]]["by_group"][v["reference_group"]]["rows"][pid][C_POS] - link_value) < SAME)
                  for pid in RULE_SET_IDS}
    return {
        "pairs": len(views),
        "by_group": {g: sum(1 for v in views if v["group"] == g) for g in GROUPS},
        "cases": n_cases, "case_groups": len(results["case_groups"]),
        "by_movement": [v["compound"] for v in by_movement],
        "by_spread": [v["compound"] for v in by_spread],
        "tested_here": [v["compound"] for v in by_movement if v["tested_here"]],
        "tested_elsewhere_only": [v["compound"] for v in by_movement if v["tested_elsewhere"] and not v["tested_here"]],
        "stored_nulls": [v["compound"] for v in by_movement if v["stored_nulls"]],
        "tested_any": [v["compound"] for v in by_movement if v["stored_nulls"] or v["tested_here"]],
        "link_alone_is_score": link_alone, "link_value": _r(link_value),
        "gain_ordered_the_same_under": [pid for pid in RULE_SET_IDS
                                        if [v["compound"] for v in sorted(views, key=lambda v: (-v["gain"][pid], v["compound"]))]
                                        == [v["compound"] for v in by_movement]],
        "views": {v["compound"]: v for v in views},
    }


# ── the checks against the files a number came from ─────────────────────────────────

def check_against_trace(results: dict) -> list[str]:
    """Every pair's score and rank, per case group and rule set, against trace_comparison.json. [] when they agree."""
    trace = json.loads(TRACE_JSON.read_text(encoding="utf-8"))
    profile_of = {c["case_id"]: c["profile"] for c in trace["cases"]}
    problems: list[str] = []
    if set(results["kb_versions"]) != set(trace["kb_versions"]):
        problems.append("knowledge-base version differs from the trace comparison's")
    for pair in results["pairs"]:
        for gid, rec in pair["by_group"].items():
            for case_id in results["case_groups"][gid]["cases"]:
                profile = trace["profiles"][profile_of[case_id]]
                names = [it[0] for it in profile["items"]]
                if pair["compound"] not in names:
                    problems.append(f"{pair['compound']} is not an item of {case_id} in the trace comparison")
                    continue
                at = names.index(pair["compound"])
                for pid in RULE_SET_IDS:
                    t = profile["rule_sets"][pid][at]
                    mine = rec["rows"][pid]
                    if t[tc.C_RANK] != mine[C_RANK] or abs(t[tc.C_SCORE] - mine[C_SCORE]) > SAME:
                        problems.append(f"{pair['compound']} in {case_id} under {pid}: rank {mine[C_RANK]} score "
                                        f"{mine[C_SCORE]} here, {t[tc.C_RANK]} and {t[tc.C_SCORE]} in the trace comparison")
    return problems


def check_marks(results: dict) -> list[str]:
    """The trial marks and the hashes of the data files against the files on disk."""
    problems = []
    for name, path in (("trial_outcomes.json", TRIAL_OUTCOMES), ("harm_side_decisions.json", HARM_DECISIONS),
                       ("trace_comparison.json", TRACE_JSON)):
        if results["sources"][name] != _sha(path):
            problems.append(f"{name} is not the file these numbers were made from")
    trials = load_trials(results["disease_targets"])
    for pair in results["pairs"]:
        if pair["trials"] != trial_marks(pair["compound"], trials, pair["nulls"]):
            problems.append(f"{pair['compound']}: the registry-drawn trials are not what data/atlas holds")
    if results["registry"] != registry_counts():
        problems.append("the counts of registry-drawn results and decisions are not those of data/atlas")
    if results["backtest"] != backtest_block():
        problems.append("backtest_report.json is not the file the first paragraph quotes")
    return problems


# ── the Markdown ────────────────────────────────────────────────────────────────────

def _f(x: Optional[float], digits: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def _sg(x: float, digits: int = 3) -> str:
    return f"{x:+.{digits}f}"


def _cell(text: str) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def _rs_label(pid: str) -> str:
    return f"`{pid}`"


def _names(results: dict, compounds: Sequence[str]) -> str:
    return ", ".join(compounds)


def _short_path(path: str) -> str:
    return path.replace("CardiovascularDisease", "CVD").replace("CoronaryHeartDisease", "CHD") \
        .replace("AcuteMyocardialInfarction", "AMI").replace("CongestiveHeartFailure", "CHF") \
        .replace("PeripheralArterialDisease", "PAD").replace("Biomarker_", "")


def first_paragraph(results: dict) -> str:
    s, b = results["summary"], results["backtest"]
    aucs = [v["auc"] for v in b["auc"].values()]
    contain = all(v["low"] <= 0.5 <= v["high"] for v in b["auc"].values())
    return (f"**No hit rate stands behind this ranking, and these are candidates for review, not predictions.** The backtest "
            f"(`BACKTEST_REPORT.md`) could not separate the rule sets: on the {b['units_with_a_route']} registry-drawn trial results "
            f"that keep a route once their own link is hidden ({b['benefit']} benefit, {b['null'] + b['harm']} null or harm), no "
            f"rule set's route-only score separates benefit from null and harm (AUC {min(aucs):.2f} to {max(aucs):.2f}, "
            f"{'every 95% interval contains' if contain else 'not every 95% interval contains'} 0.5), and "
            f"{b['pairs_told_apart']} of {b['pairs_of_rule_sets']} pairs of rule sets are told apart. So the "
            f"{s['pairs']} pairs below are the compounds that the Atlas ranking scores above zero through routes, with no human "
            f"trial link stored for the cardiovascular area; how far each is worth testing is for the owners to judge. Nothing "
            f"here says how often such a pair turns out true.")


def _table(header: Sequence[str], rows: Sequence[Sequence[str]], align: Optional[Sequence[str]] = None) -> list[str]:
    align = align or ["---"] * len(header)
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(align) + "|"]
    out += ["| " + " | ".join(_cell(c) for c in row) + " |" for row in rows]
    return out


def _tested_text(pair: dict) -> str:
    """One cell: what a registry-drawn trial found for this compound."""
    here = [t for t in pair["trials"] if t["here"]]
    other = [t for t in pair["trials"] if not t["here"]]
    parts = []
    for t in here:
        kind = f" ({t['decision']['kind'].replace('_', ' ')})" if t["decision"] else ""
        parts.append(f"{t['label']} {t['nct']}{kind}")
    for t in other:
        parts.append(f"{t['label']} {t['nct']} on {t['disease']}")
    return "; ".join(parts) if parts else ""


def answer_lines(results: dict) -> list[str]:
    s = results["summary"]
    views = s["views"]
    top = s["by_movement"][:5]
    wide = s["by_spread"][:3]
    a = results["assumptions"]
    lines = [
        f"- **{s['pairs']} pairs** ({s['by_group']['no_direct_link']} with no direct link, {s['by_group']['cohort_link_only']} with direct "
        f"links from cohort studies only) are ranked with a score above zero under at least one rule set and have no human trial link "
        f"stored, over {s['cases']} cases in {s['case_groups']} groups of identical rows.",
        f"- **Largest move from one decisive trial link** (under `{DEFAULT_RULE_SET}`): "
        + ", ".join(f"{n} ({_sg(views[n]['gain'][DEFAULT_RULE_SET])})" for n in top) + ".",
        f"- **Rank depends most on the rule set** (investigational rank, widest over the case groups): "
        + ", ".join(f"{n} (ranks {min(views[n]['widest_ranks'])} to {max(views[n]['widest_ranks'])})" for n in wide) + ".",
        f"- **Already tested and not confirmed:** {len(s['tested_any'])} of the {s['pairs']} pairs ({', '.join(s['tested_any']) or 'none'}). "
        f"{len(s['tested_here'])} have a registry-drawn null or harm result on the disease or a subtype ({', '.join(s['tested_here']) or 'none'}), "
        f"{len(s['tested_elsewhere_only'])} more only on another cardiovascular area, and {len(s['stored_nulls'])} have a human null stored in the "
        f"knowledge base ({', '.join(s['stored_nulls']) or 'none'}). A stored null is already in the score, so these pairs are the "
        "ones where the ranking supports a link that a trial did not confirm.",
    ]
    return lines


def render(results: dict) -> str:
    s = results["summary"]
    views = s["views"]
    a = results["assumptions"]
    st = a["single_trial"]
    pairs = {p["compound"]: p for p in results["pairs"]}
    b = results["backtest"]
    lines: list[str] = ["# Candidate links: pairs the ranking supports through routes, with no direct human trial link", ""]
    lines += [first_paragraph(results), ""]
    lines += [f"Item E1 of `docs/atlas_pln/ACTION_POINTS.md`. Generated by `{GENERATED_BY}`; every number is in `candidate_links.json` beside "
              "this page, whose `summary` is computed from its own records. Do not edit either by hand.", ""]
    lines += ["## In numbers", ""] + answer_lines(results) + [""]
    lines += ["## What counts as a candidate", "",
              f"- A **pair** is a compound and the cardiovascular risk area (`{results['disease']}`; the ranking reads the disease and its "
              f"subtypes {', '.join('`' + t + '`' for t in results['disease_targets'][1:])}). The {s['cases']} cases are contexts of that one area "
              "(sex, window, PC groups); they decide which mechanism, biomarker and animal-lifespan routes count, not which direct links exist. "
              f"Cases whose rows for these pairs are identical are one group (`g1`...); a pair is read in the group that holds the 18 December "
              f"case `{results['reference_case']}`, else in the first group that has it (the `Cases` column says in how many of the 35 cases it is ranked).",
              f"- **Candidate:** ranked with a score above zero under at least one of the five rule-set settings in at least one case, and "
              f"no direct link at a human-trial tier stored (`{'`, `'.join(TRIAL_TIERS)}`). *No direct link*: none at all. *Cohort link only*: "
              "the only direct links are observational cohorts (tier `Epidemiological`), which are not trials; they are kept apart because "
              "the pair is ranked on them.",
              "- Pairs with a direct human trial link are decided by that link (`TRACE_COMPARISON.md`) and are not listed here.",
              "- Rule-set settings are those of `TRACE_COMPARISON.md`: `legacy` (the default), `libpln`, `beta_variance` at k = 800 and at "
              "k = 1, `uptake_v1`. The scores and ranks here are held, pair by pair, case by case, to that comparison's numbers.", ""]
    lines += ["## How far one decisive trial link would move a score", "",
              "The movement is computed with the service's own policy code (`core/tv_policy.py`, `core/atlas_tv.py`), on the recorded routes of "
              "each case, one pair at a time; nothing else in the list changes except where the pair then ranks.", "",
              f"- **Added link.** One direct compound to disease link, protective, one hop, on a study no stored route cites, so it is merged "
              f"with every route the pair has (a link that shares a study with a route would be left out of the merge). Its confidence is "
              f"**{st['confidence']}**, the stored confidence of a single human trial: the `{st['tier']}` tier of the tier table "
              f"({st['tier_table']}), and the confidence of all {st['links']} stored single-trial links of the {s['cases']} cases. A one-link "
              "route is valued the same by every rule set, and the run checks that it is.",
              f"- **Positive, decisive:** strength **{a['decisive']['strength']}**. This is an assumption: it is the largest a protective link "
              "can have, so the move is an upper bound of what one trial can add, not an expectation. The stored single-trial links have "
              f"strengths {st['strength_min']} to {st['strength_max']} (median {st['strength_median']}), the strength a trial gets from its "
              "effect size.",
              f"- **Positive, typical:** strength **{a['typical']['strength']}**, the median of those stored single-trial strengths, shown "
              "for scale.",
              f"- **Null:** the engine's `HumanNull` at strength **0.0** and confidence **{a['null']['confidence']}**, on its own study, "
              "revised into every protective conclusion it shares no study with. A null a trial already stored for the pair stays.",
              f"- **Movement** is the score with the link minus the score without it, under the same rule set. The tables rank by the "
              f"decisive positive movement under `{DEFAULT_RULE_SET}`. It is a model of what one more trial link would do to a number, "
              "not of what a trial would find.", ""]
    lines += ["### Candidates by movement", "",
              "Score, and investigational rank in brackets (the list is of investigational candidates; the approved drugs sit above them), "
              f"under `{DEFAULT_RULE_SET}`; then the movement under each rule set when one decisive trial link is added, and the move "
              f"under `{DEFAULT_RULE_SET}` of a typical-strength link and of a null. *Already tested* is a registry-drawn null or harm result, or a null the knowledge base stores "
              "(the section below).", ""]
    header = ["#", "Compound", "Group", "Routes", "Cases", "Score (investigational rank)", "+ decisive: legacy", "libpln", "k=800", "k=1", "uptake_v1",
              "+ typical: legacy", "null: legacy", "Rank with decisive link: legacy (whole list; investigational)", "Already tested"]
    rows = []
    for n, name in enumerate(s["by_movement"], start=1):
        v, p = views[name], pairs[name]
        rec = p["by_group"][v["reference_group"]]["rows"][DEFAULT_RULE_SET]
        case = results["case_groups"][v["reference_group"]]["cases"]
        marks = []
        for t in p["trials"]:
            if t["label"] != "benefit":
                marks.append(f"{t['label']} in the registry set ({t['nct']}" + ("" if t["here"] else f", on {t['disease']}") + ")")
        for x in p["nulls"]:
            marks.append(f"null stored in the knowledge base (PMID {x['pmid']})")
        mark = "; ".join(marks)
        rows.append([str(n), name, GROUP_WORDS[v["group"]].replace("direct link from cohort studies only", "cohort only"),
                     ", ".join(v["kinds"]) or "direct", f"{v['cases']}" + ("" if v["in_reference_case"] else " (not the 18 Dec case)"),
                     f"{_f(rec[C_SCORE])} ({rec[C_SEC]})", _sg(v["gain"]["legacy"]), _sg(v["gain"]["libpln"]),
                     _sg(v["gain"]["beta_variance k=800"]), _sg(v["gain"]["beta_variance k=1"]), _sg(v["gain"]["uptake_v1"]),
                     _sg(v["typical"]["legacy"]), _sg(v["drop"]["legacy"]), f"{rec[C_POS_RANK]}; {rec[C_POS_SEC]}", mark])
    lines += _table(header, rows, ["---:", "---", "---", "---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---"])
    lv = s["link_value"]
    lines += ["", f"**Read the movement with this in mind.** One decisive link is worth {lv} on its own (strength 1.0 × confidence "
              f"{a['decisive']['confidence']}). It is the whole score of the pair, because it beats every route the pair has, for "
              + ", ".join(f"{s['link_alone_is_score'][pid]} of {s['pairs']} pairs under {_rs_label(pid)}" for pid in RULE_SET_IDS)
              + f". Where that holds the movement is {lv} minus the present score: the table then ranks the pairs by how low they score now, "
              "not by what a trial would teach. A movement of about zero means the pair already scores above one trial link's value (under "
              "`beta_variance k=1`, pooled animal papers). Where a pair has a harmful route the score is the protective value minus the harmful "
              "one, and the move is smaller. The ordering by movement is the same as `legacy`'s under "
              f"{len(s['gain_ordered_the_same_under'])} of the five settings ({', '.join(_rs_label(p) for p in s['gain_ordered_the_same_under'])}).", ""]
    lines += ["### Where the rule set decides the rank", "",
              "Each cell is the investigational rank of the pair under that rule set, in the case group where the five ranks are furthest apart "
              "(a rank of 1 is the best investigational candidate). The spread is the largest rank minus the smallest.", ""]
    header = ["Compound", "Group"] + [_rs_label(p) for p in RULE_SET_IDS] + ["Spread", "Case group", "Score range over the five"]
    rows = []
    for name in s["by_spread"]:
        v, p = views[name], pairs[name]
        wrows = p["by_group"][v["widest_group"]]["rows"]
        scores = [wrows[pid][C_SCORE] for pid in RULE_SET_IDS]
        rows.append([name, GROUP_WORDS[v["group"]].replace("direct link from cohort studies only", "cohort only"),
                     *[str(r) for r in v["widest_ranks"]], str(v["widest_spread"]), v["widest_group"],
                     f"{min(scores):.3f} to {max(scores):.3f}"])
    lines += _table(header, rows, ["---", "---"] + ["---:"] * len(RULE_SET_IDS) + ["---:", "---", "---"])
    lines += [""]
    lines += ["## Already tested and not confirmed", "",
              f"A pair is marked when `data/atlas/trial_outcomes.json` ({results['registry']['results']} results drawn from ClinicalTrials.gov by a rule that looks at no route, "
              "`TRIAL_OUTCOMES.md`) holds a null or harm result for the compound. A result on the disease or a subtype the "
              "ranking reads is *here*; a result on stroke or hypertension is on another cardiovascular area and is shown as such. The decision is the "
              f"harm-side inventory's (`data/atlas/harm_side_decisions.json`, `HARM_SIDE_INVENTORY.md`, {results['registry']['decisions']} results), made for the results that keep a "
              "protective route once their own link is hidden; it says why a route may still stand beside a null (a different population, "
              "endpoint or dose) and is not a verdict that the null is wrong.", ""]
    tested = [n for n in s["by_movement"] if pairs[n]["trials"]]
    if tested:
        header = ["Compound", "Trial", "Disease", "Result", "Comparison", "Decision of the inventory"]
        rows = []
        for name in tested:
            for t in pairs[name]["trials"]:
                if t["label"] == "benefit":
                    continue
                d = t["decision"]
                same = f" Same trial as the stored null PMID {', '.join(t['stored_null'])}." if t["stored_null"] else ""
                rows.append([name, t["nct"], t["disease"] + ("" if t["here"] else " (another area)"), t["label"],
                             t["comparison"], (f"{d['kind'].replace('_', ' ')}: {d['reason']}" if d else
                                               "none: the result is not among those that keep a route") + same])
        lines += _table(header, rows)
        lines += [""]
        benefit = [(n, t) for n in tested for t in pairs[n]["trials"] if t["label"] == "benefit"]
        if benefit:
            lines += ["Registry-drawn results that found benefit for the same compounds: "
                      + "; ".join(f"{n} {t['nct']} on {t['disease']}" for n, t in benefit) + ".", ""]
    else:
        lines += ["No candidate has a null or harm result in the registry-drawn set.", ""]
    stored = [(n, x) for n in s["by_movement"] for x in pairs[n]["nulls"]]
    if stored:
        lines += ["Human nulls the knowledge base already stores for a candidate (they are in the scores above, not in the movement of a *further* null): "
                  + "; ".join(f"{n} PMID {x['pmid']} ({x['tier']}, confidence {x['confidence']})" for n, x in stored) + ".", ""]
    untested = [n for n in s["by_movement"] if n not in s["tested_any"]]
    lines += [f"Not marked ({len(untested)}): {', '.join(untested)}. A pair that is not marked has no null or harm result in that file and no stored null; the file "
              "holds phase 3 randomized trials with posted results or a linked paper, so a smaller or older trial is not in it.", ""]
    if results["not_positive"]:
        lines += ["Compounds with no direct link that are ranked but never score above zero, so are not candidates: "
                  + "; ".join(f"{e['compound']} (best score {e['best_score']:.3f}" + (f", registry null or harm {', '.join(e['trials'])}" if e["trials"] else "") + ")"
                              for e in results["not_positive"]) + ".", ""]
    lines += ["## Scores and ranks under each rule set", "",
              "Score and, in brackets, the rank in the whole list and the rank among the investigational candidates, in the pair's reading case group. "
              "Then the same with a decisive trial link added, and with a null.", ""]
    for pid in RULE_SET_IDS:
        pass
    header = ["Compound"] + [_rs_label(p) for p in RULE_SET_IDS]
    rows = []
    for name in s["by_movement"]:
        v, p = views[name], pairs[name]
        wrows = p["by_group"][v["reference_group"]]["rows"]
        rows.append([name] + [f"{_f(wrows[pid][C_SCORE])} ({wrows[pid][C_RANK]}; {wrows[pid][C_SEC]})" for pid in RULE_SET_IDS])
    lines += _table(header, rows, ["---"] + ["---:"] * len(RULE_SET_IDS))
    lines += ["", "Score with a decisive trial link (rank in the whole list; among the investigational candidates):", ""]
    rows = []
    for name in s["by_movement"]:
        v, p = views[name], pairs[name]
        wrows = p["by_group"][v["reference_group"]]["rows"]
        rows.append([name] + [f"{_f(wrows[pid][C_POS])} ({wrows[pid][C_POS_RANK]}; {wrows[pid][C_POS_SEC]})" for pid in RULE_SET_IDS])
    lines += _table(header, rows, ["---"] + ["---:"] * len(RULE_SET_IDS))
    lines += ["", "Score with a null trial (same layout):", ""]
    rows = []
    for name in s["by_movement"]:
        v, p = views[name], pairs[name]
        wrows = p["by_group"][v["reference_group"]]["rows"]
        rows.append([name] + [f"{_f(wrows[pid][C_NULL])} ({wrows[pid][C_NULL_RANK]}; {wrows[pid][C_NULL_SEC]})" for pid in RULE_SET_IDS])
    lines += _table(header, rows, ["---"] + ["---:"] * len(RULE_SET_IDS))
    lines += [""]
    lines += ["## What the registry-drawn backtest says about these route patterns", "",
              f"Of the {b['units_with_a_route']} registry-drawn results that keep a route, the shares that were benefit by the pattern of the route "
              "are below. They are shares of units collected for the backtest, not a hit rate for the candidates; the backtest's own caution (the "
              "negative set was not chosen blind, and no pattern beats calling every unit protective) stands.", ""]
    rows = [[k, str(v["units"]), str(v["benefit"])] for k, v in b["patterns"].items()]
    lines += _table(["Route pattern", "Registry-drawn units", "of them benefit"], rows, ["---", "---:", "---:"])
    lines += [""]
    lines += ["## Pair by pair: routes and the studies behind them", "",
              "Each pair's counted routes in its reading case group: kind, number of links, and the value (strength × confidence) under "
              + ", ".join(_rs_label(p) for p in RULE_SET_IDS) + " in that order. Then the distinct links with their tier and cited studies. A route "
              "the ranker does not merge (it shares a study with a better route) is still listed. A route's sign is its effect on the disease (`Neg` protective, "
              "`Pos` harmful); a link's sign is the stored direction of its own effect (an increase of lifespan is `Pos`), and the route's sign follows from them.", ""]
    for name in s["by_movement"]:
        v, p = views[name], pairs[name]
        gid = v["reference_group"]
        ids = p["by_group"][gid]["routes"]
        lines += [f"### {name}", "",
                  f"{GROUP_WORDS[v['group']].capitalize()}. Ranked in {v['cases']} of {s['cases']} cases; read in group `{gid}` "
                  f"({len(results['case_groups'][gid]['cases'])} cases" + (f", including `{results['reference_case']}`" if v["in_reference_case"] else "")
                  + f"). Positive under {len(v['positive_under'])} of 5 rule-set settings.", ""]
        if len(p["by_group"]) > 1:
            others = [g for g in p["by_group"] if g != gid]
            lines += [f"Other case groups for this pair: {', '.join('`' + g + '`' for g in others)} "
                      "(they differ in which routes count or in the list around it)."] + [""]
        rows = []
        for i in ids:
            r = p["routes"][i]
            vals = " · ".join(f"{r['values'][pid][0] * r['values'][pid][1]:.3f}" for pid in RULE_SET_IDS)
            rows.append([_short_path(r["path"]), r["kind"], str(r["links"]), r["sign"], vals])
        lines += _table(["Route", "Kind", "Links", "Sign", "Value under the five settings"], rows, ["---", "---", "---:", "---", "---"])
        lines += [""]
        links: dict[tuple, dict] = {}
        for i in ids:
            for e in p["routes"][i]["evidence"]:
                links.setdefault((e["from"], e["to"], e["sign"], tuple(e["study"])), e)
        rows = [[f"{_short_path(e['from'])} → {_short_path(e['to'])}", e["sign"], f"{_f(e['strength'], 3)}, {_f(e['confidence'], 3)}",
                 e["tier"] or e["source"] or "", ", ".join(e["study"]), e["note"]] for e in links.values()]
        lines += _table(["Link", "Sign", "Strength, confidence", "Tier", "Studies", "Note"], rows, ["---", "---", "---", "---", "---", "---"])
        lines += [""]
        by_paper: dict[str, dict] = {}
        for e in links.values():
            for cited in e["study"]:
                number = pubmed_id(cited)
                if number:
                    entry = by_paper.setdefault(number, {"links": set(), "spellings": set()})
                    entry["links"].add(f"{_short_path(e['from'])} → {_short_path(e['to'])}")
                    entry["spellings"].add(cited)
        for number, entry in sorted(by_paper.items()):
            if len(entry["links"]) > 1:
                lines += [f"PMID {number} is cited by {len(entry['links'])} different links ({'; '.join(sorted(entry['links']))}), written "
                          + " and ".join(f"`{x}`" for x in sorted(entry["spellings"]))
                          + (": the ranker counts these as two studies unless `one_paper_one_unit` is on (item G13), so the routes are merged as independent."
                             if len(entry["spellings"]) > 1 else "."), ""]
        mine = [t for t in p["trials"] if t["label"] != "benefit"]
        if mine:
            lines += [f"Registry-drawn null or harm results: {_tested_text(p)}.", ""]
        if p["nulls"]:
            lines += ["Stored human nulls: " + "; ".join(f"PMID {x['pmid']} ({x['tier']})" for x in p["nulls"]) + ".", ""]
    lines += ["## Limits", "",
              "- **No hit rate.** See the first paragraph. The movement is arithmetic on stored truth values, not a probability that a trial will succeed.",
              "- **The upper bound is a bound.** Strength 1.0 is the largest a protective link can have; no stored single-trial link has one "
              f"(the largest is {st['strength_max']}). The typical column is the reading to use for scale.",
              "- **The movement is mostly the present score.** See the note under the first table: one decisive link outweighs every route, so the "
              "ranking by movement is the ranking by lowest present score, and says little about which trial would be the most informative.",
              "- **One more link is not the same as one more study.** The added link is independent of every stored route, so it is merged with all of them. "
              "A real trial that is also cited by an animal or biomarker route of the pair would be merged less, or the route dropped, and the move would differ.",
              "- **Animal-lifespan candidates are in the score for some cases only.** The animal routes count when the disease is a cause of death in a requested "
              "PC row; in the other cases these compounds are not ranked, which is why the case counts differ.",
              "- **Registry marks are not exhaustive.** A pair with no mark has no null or harm result among the registry-drawn results; it may still have a trial "
              "outside that rule's reach, and a marked pair's trial may differ in population, dose or endpoint from the route (the decision column says so where it was judged).",
              "- **Compounds only.** Lifestyle and screening items, and compounds with no route, are not candidates here.", ""]
    lines += [f"Generated by `{GENERATED_BY}` from the 35 responses of `TRACE_COMPARISON.md`, `trial_outcomes.json`, `harm_side_decisions.json` and "
              "`backtest_report.json`. `--check` holds the summary, the page, the trial marks and the numbers of the trace comparison to the JSON "
              "without an engine.", ""]
    return "\n".join(lines)


# ── files and the command line ──────────────────────────────────────────────────────

def stale(results: dict, report: Path = REPORT, results_path: Path = RESULTS) -> list[str]:
    out = []
    if not Path(results_path).is_file() or Path(results_path).read_text(encoding="utf-8") != dumps(results):
        out.append(str(results_path))
    if not Path(report).is_file() or Path(report).read_text(encoding="utf-8") != render(results):
        out.append(str(report))
    return out


def recorded(results_path: Path = RESULTS) -> dict:
    """The committed JSON with its summary computed again from its own records."""
    held = json.loads(Path(results_path).read_text(encoding="utf-8"))
    return json.loads(dumps({**held, "summary": summarise(held)}))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("python", "http"), default="python")
    ap.add_argument("--url", default=None)
    ap.add_argument("--fresh", action="store_true", help="rank the 35 cases again instead of reading the stored responses")
    ap.add_argument("--responses", default=str(STORE), help="where the trace comparison stored its responses")
    ap.add_argument("--report", default=str(REPORT))
    ap.add_argument("--json", default=str(RESULTS))
    ap.add_argument("--check", action="store_true",
                    help="write nothing; exit 1 if a file on disk differs. Alone: the summary, the page, the trial marks and the "
                         "trace comparison's numbers from the JSON's own records (no engine). With --stored: also from the stored "
                         "responses. With --engine: also from a fresh ranking")
    ap.add_argument("--stored", action="store_true", help="with --check: recompute from the stored responses")
    ap.add_argument("--engine", action="store_true", help="with --check: rank the cases again")
    return ap


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    report, results_path = Path(args.report), Path(args.json)
    try:
        if args.check and not (args.stored or args.engine):
            if not results_path.is_file():
                print(f"not there: {results_path}", file=sys.stderr)
                return 1
            results = recorded(results_path)
            problems = check_against_trace(results) + check_marks(results)
        else:
            results = run(mode=args.mode, url=args.url, reuse=not (args.fresh or args.engine), store=Path(args.responses), quiet=args.check)
            problems = check_against_trace(results) + check_marks(results)
    except (CandidateError, tc.ComparisonError) as exc:
        print(f"candidate links failed: {exc}", file=sys.stderr)
        return 2
    if problems:
        print("\n".join(problems[:20]), file=sys.stderr)
        return 1
    if args.check:
        differs = stale(results, report, results_path)
        if differs:
            print("not up to date: " + ", ".join(differs), file=sys.stderr)
            return 1
        print("up to date")
        return 0
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(dumps(results), encoding="utf-8")
    report.write_text(render(results), encoding="utf-8")
    print(f"wrote {report} and {results_path} ({results['summary']['pairs']} pairs, {results['summary']['cases']} cases)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
