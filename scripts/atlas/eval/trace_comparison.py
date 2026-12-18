"""Which route decides each item's score under each truth-value rule set: the 35 cardiovascular cases.

    ../pln_longevity/.venv/bin/python -m scripts.atlas.eval.trace_comparison                  # run the ranker, write both files
    ../pln_longevity/.venv/bin/python -m scripts.atlas.eval.trace_comparison --reuse          # from the stored responses
    ../pln_longevity/.venv/bin/python -m scripts.atlas.eval.trace_comparison --check          # write nothing; needs no engine
    ../pln_longevity/.venv/bin/python -m scripts.atlas.eval.trace_comparison --check --engine # write nothing; rank again

Run it from `pln_chat/` with `PLN_WORKER_POOL_SIZE=0` when the ranker is called (`python ../scripts/atlas/eval/trace_comparison.py`).

The question (item G2 of docs/atlas_pln/ACTION_POINTS.md)
---------------------------------------------------------
On the 18 December 2026 call the rule set was switched in the Atlas tab and the top of the cardiovascular list barely
moved. Is that robustness, or do the routes of two or more links simply not decide any score near the top?

What it does
------------
Each case of `cases.build_cases` is ranked ONCE by the ranker (the default rule set, `legacy`); the response is stored
under docs/atlas_pln/eval/runs/<label>/responses/ (git-ignored). Each rule set a request may name is then applied to the
same recorded routes in Python by `core.atlas_tv`, the function `POST /atlas/rank` calls for `tv_policy`, with the
policy `atlas_tv.request_policy` builds for that request. For every case, rule set and ranked item it records

* the route the protective side is read from: its path, its number of links and its kind (`direct`, `biomarker`,
  `mechanistic`, `animal_lifespan`), and whether the side is that single best route or a revision of several routes
  (then which ones); the same for the harmful side;
* the item's score, and the score it would have from its one-link routes alone under the same rule set, so "a
  multi-link route entered the revision" can be told from "a multi-link route changed the number".

Two worked items of the demo case (`DEMO_CASE`) are picked by rule, not by hand (`pick_worked`), and each is ranked
again alone with `trace_level` 2 and the rule set it is compared under, so its trace is the engine's own.

Outputs: docs/atlas_pln/eval/TRACE_COMPARISON.md and docs/atlas_pln/eval/trace_comparison.json, both generated. The JSON
has two layers: the records (routes, the per-item rows of every distinct case, the two traces) and `summary`, which is
computed from the records alone (`summarise`). The page is rendered from the JSON alone (`render`). So

* `--check` proves, without an engine, that the summary is what the records give and the page is what the JSON renders;
* `--check --engine` ranks the cases again and proves the records are what the ranker gives today.

Nothing here reads a clock or a random number, and no rule set is tuned.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    __package__ = "scripts.atlas.eval"

from .cases import build_cases, load_pc_rows  # noqa: E402
from .common import EVAL_DOCS, REPO, RUNS_DIR  # noqa: E402
from .ranker_client import RankerError, get_ranking  # noqa: E402
from .tv_policy_report import _direct_only  # noqa: E402

for _p in (str(REPO / "pln_chat"),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core import atlas_tv  # noqa: E402
from core import pln_trace  # noqa: E402
from core import tv_policy as tvp  # noqa: E402

REPORT = EVAL_DOCS / "TRACE_COMPARISON.md"
RESULTS = EVAL_DOCS / "trace_comparison.json"
GENERATED_BY = "scripts/atlas/eval/trace_comparison.py"
LABEL = "trace_comparison"
TOP = 10
PARITY_TOL = 1e-9
#: a score and its one-link-only counterpart closer than this are "the same number"
SAME = 1e-9
#: the case shown at the 18 December call
DEMO_CASE = "cvd-M-early-PC1M"
TRACE_LEVEL = 2

#: the rule sets a request may name (`tv_policy.REQUEST_POLICIES`), `beta_variance` at the two k of the call
RULE_SETS: tuple[dict, ...] = (
    {"id": "legacy", "name": "legacy", "k": None},
    {"id": "libpln", "name": "libpln", "k": None},
    {"id": "beta_variance k=800", "name": "beta_variance", "k": 800.0},
    {"id": "beta_variance k=1", "name": "beta_variance", "k": 1.0},
    {"id": "uptake_v1", "name": "uptake_v1", "k": None},
)
RULE_SET_IDS = tuple(rs["id"] for rs in RULE_SETS)
BASE = "legacy"

KINDS = ("direct", "biomarker", "mechanistic", "animal_lifespan")
KIND_WORDS = {"direct": "direct (compound → disease)", "biomarker": "through a biomarker",
              "mechanistic": "through a mechanism", "animal_lifespan": "animal lifespan"}
SECTIONS = ("treatment", "investigational")
SECTION_WORDS = {"treatment": "approved treatments", "investigational": "investigational candidates"}
#: how a side is read (`side_class`)
CLASSES = ("one_link", "revision_one_link", "revision_mixed", "revision_multi_link", "multi_link", "none")
CLASS_WORDS = {
    "one_link": "one one-link route",
    "revision_one_link": "revision of one-link routes only",
    "revision_mixed": "revision of one-link and multi-link routes",
    "revision_multi_link": "revision of multi-link routes only",
    "multi_link": "one multi-link route",
    "none": "no protective route",
}

COLUMNS = {
    "routes": ["path", "sign", "kind", "links"] + [f"[strength, confidence] under {pid}" for pid in RULE_SET_IDS],
    "items": ["name", "section", "counted routes (ids into `routes`, either sign; an id twice is two parallel routes "
              "with the same path and truth values, on different studies)"],
    "rows": ["rank", "score", "score from the one-link routes alone",
             "protective value", "protective read-out", "protective route (the best route; id into `routes`)",
             "protective routes merged (ids; empty unless the read-out is a revision)", "human nulls revised in",
             "harmful value", "harmful read-out", "harmful route", "harmful routes merged"],
}
(C_RANK, C_SCORE, C_ONE_LINK_SCORE, C_P_VALUE, C_P_READ, C_P_ROUTE, C_P_MERGED, C_P_NULLS,
 C_H_VALUE, C_H_READ, C_H_ROUTE, C_H_MERGED) = range(12)
R_PATH, R_SIGN, R_KIND, R_LINKS, R_VALUES = 0, 1, 2, 3, 4


class ComparisonError(RuntimeError):
    """The run cannot say what the report would claim (a case the ranker failed, a record that cannot be valued)."""


# ── the JSON's layout ───────────────────────────────────────────────────────────

def _r(x: Optional[float]) -> Optional[float]:
    """A number as the file keeps it: ten decimals, so the last bits of a float cannot change a byte."""
    return None if x is None else round(float(x), 10) + 0.0


def dumps(value: Any) -> str:
    """JSON with one line per row: an object is spread over lines, a list of objects too, a list of lists has one
    element per line, and a list of plain values is one line. The same value always gives the same bytes."""
    def compact(v: Any) -> str:
        return json.dumps(v, ensure_ascii=False, separators=(", ", ": "))

    def walk(v: Any, depth: int) -> str:
        pad, inner = " " * depth, " " * (depth + 1)
        if isinstance(v, dict):
            if not v:
                return "{}"
            body = ",\n".join(f"{inner}{json.dumps(str(k), ensure_ascii=False)}: {walk(x, depth + 1)}" for k, x in v.items())
            return "{\n" + body + "\n" + pad + "}"
        if isinstance(v, (list, tuple)):
            if any(isinstance(x, dict) for x in v):
                return "[\n" + ",\n".join(inner + walk(x, depth + 1) for x in v) + "\n" + pad + "]"
            if any(isinstance(x, (list, tuple)) for x in v):
                return "[\n" + ",\n".join(inner + compact(x) for x in v) + "\n" + pad + "]"
        return compact(v)

    return walk(value, 0) + "\n"


# ── the records: one case ───────────────────────────────────────────────────────

class RouteTable:
    """Every counted route of every case, once. A route is the same route when its sign, path, kind and the truth values
    of its links are the same; its value under a rule set depends on nothing else."""

    def __init__(self) -> None:
        self.rows: list[list] = []
        self._index: dict[tuple, int] = {}

    def add(self, route: dict) -> int:
        links = tuple((_r(e["strength"]), _r(e["confidence"])) for e in route["evidence"])
        key = (route["sign"], tuple(route["nodes"]), route["kind"], links)
        if key not in self._index:
            self._index[key] = len(self.rows)
            self.rows.append([" > ".join(route["nodes"]), route["sign"], route["kind"], int(route["hops"])]
                             + [None] * len(RULE_SET_IDS))
        return self._index[key]

    def value(self, route_id: int, pid: str, strength: float, confidence: float) -> None:
        pair, slot = [_r(strength), _r(confidence)], R_VALUES + RULE_SET_IDS.index(pid)
        if self.rows[route_id][slot] not in (None, pair):
            raise ComparisonError(f"the route {self.rows[route_id][R_PATH]} has two values under {pid}")
        self.rows[route_id][slot] = pair


def policies(response: dict, hop_discount: float) -> dict[str, tvp.Policy]:
    """The policy a request for each rule set gets (`atlas_tv.request_policy` with the engine's own constants)."""
    engine = response.get("engine") or {}
    return {rs["id"]: atlas_tv.request_policy(rs["name"], rs["k"], leak=engine.get("leak"), hop_discount=hop_discount)
            for rs in RULE_SETS}


def _order_key(route: dict) -> tuple:
    """`atlas_tv`'s "best first": s * c, then confidence, then the shorter route."""
    return (-route["strength"] * route["confidence"], -route["confidence"], route["hops"], tuple(route["stamp"]))


def _scored_routes(entry: dict) -> list[dict]:
    """The routes that count toward an item's score: its disease routes, and its animal-lifespan routes when the engine
    put them in the score (the disease is a cause of death in a requested PC row)."""
    animal = entry.get("animal_lifespan") or {}
    return list(entry.get("routes") or ()) + (list(animal.get("routes") or ()) if animal.get("in_score") else [])


def _side_cells(side: Optional[dict], routes: Sequence[tuple[int, dict]], name: str) -> tuple:
    """(value, read-out, the best route's id, the merged routes' ids, nulls revised in) of one side under a rule set."""
    if side is None:
        return (0.0, None, None, [], 0)
    ordered = sorted(routes, key=lambda pair: _order_key(pair[1]))
    best_id, best = ordered[0]
    if list(best["nodes"]) != list(side["best_route"]["nodes"]):
        raise ComparisonError(f"{name}: the best route here is not the read-out's")
    revision = side["read_out"] == "revision"
    merged = [i for i, r in ordered if r["combined"]] if revision else []
    if revision and len(merged) < 2:
        raise ComparisonError(f"{name}: a revision of fewer than two routes")
    nulls = len((side.get("null_revision") or {}).get(side["read_out"], {}).get("nulls") or ())
    return (_r(side["value"]), side["read_out"], best_id, merged, nulls)


def case_record(response: dict, table: RouteTable) -> dict:
    """One ranked case under every rule set: {"items": rows, "rule_sets": {id: rows}, "parity", "one_link_difference"}.
    The item rows are in the engine's (legacy) order; a rule set's rows are in the same order."""
    items = sorted(response.get("items") or (), key=lambda it: it["rank"])
    if response.get("blocked"):
        raise ComparisonError("a case with a patient: the comparison is of rankings without one")
    parity = atlas_tv.legacy_parity(response)
    worst = max(parity["max_abs_difference"].values())
    if parity["errors"] or not parity["same_order"] or worst > PARITY_TOL:
        raise ComparisonError(f"the Python read-out with the legacy policy is not the engine's (difference {worst:.3g}, "
                              f"{len(parity['errors'])} item(s) not valued)")
    ids: dict[str, dict[tuple, int]] = {}
    item_rows = []
    for item in items:
        mine = {(r["sign"], tuple(r["nodes"]), tuple(r["stamp"])): table.add(r) for r in _scored_routes(item)}
        ids[item["name"]] = mine
        item_rows.append([item["name"], item.get("section"), sorted(mine.values())])
    one_link_only = _direct_only(response)
    out: dict = {"items": item_rows, "rule_sets": {}, "parity": worst}
    for pid, policy in policies(response, parity["hop_discount"]).items():
        full = atlas_tv.revalue_response(response, policy)
        alone = atlas_tv.revalue_response(one_link_only, policy)
        if full["errors"] or alone["errors"]:
            raise ComparisonError(f"{pid}: {(full['errors'] or alone['errors'])[0]}")
        rows = []
        for item in items:
            name = item["name"]
            block = full["items"][name]
            routes = [(ids[name][(r["sign"], tuple(r["nodes"]), tuple(r["stamp"]))], r) for r in _scored_routes(block)]
            for route_id, r in routes:
                table.value(route_id, pid, r["strength"], r["confidence"])
            protective = _side_cells(block["protective"], [p for p in routes if p[1]["sign"] == "Neg"], name)
            harmful = _side_cells(block["harmful"], [p for p in routes if p[1]["sign"] == "Pos"], name)
            if pid == BASE:
                engine_side = item.get("protective") or {}
                if (engine_side.get("read_out"), (engine_side.get("best_route") or {}).get("nodes")) != (
                        (block["protective"] or {}).get("read_out"), ((block["protective"] or {}).get("best_route") or {}).get("nodes")):
                    raise ComparisonError(f"{name}: the legacy read-out here is not the engine's")
            rows.append([block["rank"], _r(block["score"]), _r(alone["items"][name]["score"]),
                         *protective, *harmful[:4]])
        out["rule_sets"][pid] = rows
    return out


# ── the summary: computed from the records alone ────────────────────────────────

def _links(results: dict, route_id: int) -> int:
    return results["routes"][route_id][R_LINKS]


def side_class(results: dict, read_out: Optional[str], route: Optional[int], merged: Sequence[int]) -> str:
    """How a side is read: from one one-link route, from one multi-link route, or from a revision (of what)."""
    if read_out is None:
        return "none"
    if read_out == "best_route":
        return "one_link" if _links(results, route) == 1 else "multi_link"
    lengths = [_links(results, i) for i in merged]
    if all(n == 1 for n in lengths):
        return "revision_one_link"
    return "revision_multi_link" if all(n > 1 for n in lengths) else "revision_mixed"


def entries(results: dict, case: dict, pid: str) -> list[dict]:
    """The items of one case under one rule set, in that rule set's order."""
    profile = results["profiles"][case["profile"]]
    out = []
    for (name, section, routes), row in zip(profile["items"], profile["rule_sets"][pid]):
        protective = side_class(results, row[C_P_READ], row[C_P_ROUTE], row[C_P_MERGED])
        harmful = side_class(results, row[C_H_READ], row[C_H_ROUTE], row[C_H_MERGED])
        out.append({"name": name, "section": section, "routes": routes, "rank": row[C_RANK], "score": row[C_SCORE],
                    "one_link_score": row[C_ONE_LINK_SCORE], "class": protective, "harmful_class": harmful,
                    "read": (row[C_P_READ], row[C_P_ROUTE], tuple(row[C_P_MERGED])),
                    "route": row[C_P_ROUTE], "merged": row[C_P_MERGED]})
    return sorted(out, key=lambda e: e["rank"])


def _group(results: dict, picked: Iterable[dict]) -> dict:
    """One set of item slots (an item of a case): how the protective side is read, and what the multi-link routes add."""
    picked = list(picked)
    classes = {c: 0 for c in CLASSES}
    kinds = {k: 0 for k in KINDS if k != "direct"}
    whole = 0
    for e in picked:
        classes[e["class"]] += 1
        if e["class"] == "multi_link":
            kinds[results["routes"][e["route"]][R_KIND]] += 1
        whole += int(e["class"] == "one_link" and e["harmful_class"] in ("none", "one_link"))
    part = [abs(e["score"] - e["one_link_score"]) for e in picked]
    n = len(picked)
    return {"slots": n, "classes": classes,
            "sections": {sec: sum(1 for e in picked if e["section"] == sec) for sec in SECTIONS},
            "one_link": classes["one_link"], "one_link_share": classes["one_link"] / n if n else None,
            "one_link_routes_only": classes["one_link"] + classes["revision_one_link"],
            "one_link_routes_only_share": (classes["one_link"] + classes["revision_one_link"]) / n if n else None,
            "whole_score_one_link": whole, "whole_score_one_link_share": whole / n if n else None,
            "single_multi_link_route_kinds": kinds,
            "multi_link_part": {"zero": sum(1 for x in part if x <= SAME), "median": statistics.median(part) if part else None,
                                "max": max(part, default=None)}}


def _top_by(items: Sequence[dict], key: str) -> list[str]:
    return [e["name"] for e in sorted(items, key=lambda e: (-e[key], e["name"]))[:TOP]]


def _scope(results: dict, cases: Sequence[dict]) -> dict:
    """The summary of a set of cases (all of them, or one sex)."""
    routes = results["routes"]
    out: dict = {"cases": len(cases), "distinct_cases": len({c["profile"] for c in cases}),
                 "items": {"min": min(c["items"] for c in cases), "max": max(c["items"] for c in cases),
                           "total": sum(c["items"] for c in cases)},
                 "cases_with_animal_lifespan_in_score": sum(1 for c in cases if c["animal_lifespan_in_score"]),
                 "rule_sets": {}}
    # what there is to read, whatever the rule set
    by_kind = {k: 0 for k in KINDS}
    with_one = multi_only = without = both = 0
    for case in cases:
        for _name, _section, ids in results["profiles"][case["profile"]]["items"]:
            protective = [i for i in ids if routes[i][R_SIGN] == "Neg"]
            for i in protective:
                by_kind[routes[i][R_KIND]] += 1
            one = any(routes[i][R_LINKS] == 1 for i in protective)
            multi = any(routes[i][R_LINKS] > 1 for i in protective)
            with_one += int(one)
            multi_only += int(multi and not one)
            both += int(multi and one)
            without += int(not protective)
    out["inventory"] = {"protective_routes_by_kind": by_kind, "items_with_a_one_link_route": with_one,
                        "items_with_both": both, "items_with_multi_link_routes_only": multi_only,
                        "items_without_a_protective_route": without}
    base = {case["case_id"]: {e["name"]: e for e in entries(results, case, BASE)} for case in cases}
    for pid in RULE_SET_IDS:
        slot = R_VALUES + RULE_SET_IDS.index(pid)
        per_case = {case["case_id"]: entries(results, case, pid) for case in cases}
        top = {cid: es[:TOP] for cid, es in per_case.items()}
        kept = same_order = changed_top = changed_all = entered = 0
        overtaken = have_both = 0
        names: set[str] = set()
        lists: set[tuple] = set()
        section_moves = {sec: {"entered": 0, "cases_changed": 0} for sec in SECTIONS}
        same_score = {key: {"places": 0, "same": 0, "max_abs_change": 0.0} for key in ("legacy_one_link", "legacy_other")}
        for case in cases:
            es = per_case[case["case_id"]]
            first = [e["name"] for e in top[case["case_id"]]]
            alone = _top_by(es, "one_link_score")
            kept += len(set(first) & set(alone))
            same_order += int(first == alone)
            names.update(first)
            lists.add(tuple(first))
            for sec in SECTIONS:
                mine = [e["name"] for e in es if e["section"] == sec][:TOP]
                theirs = [e["name"] for e in sorted(base[case["case_id"]].values(), key=lambda e: e["rank"])
                          if e["section"] == sec][:TOP]
                section_moves[sec]["entered"] += len(set(mine) - set(theirs))
                section_moves[sec]["cases_changed"] += int(mine != theirs)
            base_first = {e["name"] for e in sorted(base[case["case_id"]].values(), key=lambda e: e["rank"])[:TOP]}
            entered += len(set(first) - base_first)
            for e in es:
                theirs = base[case["case_id"]][e["name"]]
                whole = theirs["class"] == "one_link" and theirs["harmful_class"] in ("none", "one_link")
                bucket = same_score["legacy_one_link" if whole else "legacy_other"]
                change = abs(e["score"] - theirs["score"])
                bucket["places"] += 1
                bucket["same"] += int(change <= SAME)
                bucket["max_abs_change"] = max(bucket["max_abs_change"], change)
                differs = e["read"] != theirs["read"]
                changed_all += int(differs)
                changed_top += int(differs and e["rank"] <= TOP)
                protective = [i for i in e["routes"] if routes[i][R_SIGN] == "Neg"]
                one = [routes[i][slot][0] * routes[i][slot][1] for i in protective if routes[i][R_LINKS] == 1]
                multi = [routes[i][slot][0] * routes[i][slot][1] for i in protective if routes[i][R_LINKS] > 1]
                if one and multi:
                    have_both += 1
                    overtaken += int(max(multi) > max(one))
        block = {"top10": _group(results, (e for es in top.values() for e in es)),
                 "all": _group(results, (e for es in per_case.values() for e in es)),
                 "sections": {}, "top10_slots": sum(len(es) for es in top.values()),
                 "top10_kept_on_one_link_routes_alone": kept, "cases_same_top10_on_one_link_routes_alone": same_order,
                 "top10_entered_against_legacy": entered, "top10_distinct_names": len(names),
                 "top10_distinct_lists": len(lists), "score_against_legacy": same_score,
                 "read_out_differs_from_legacy": {"top10": changed_top, "all": changed_all},
                 "items_with_both": have_both, "best_multi_link_route_above_best_one_link_route": overtaken}
        for section in SECTIONS:
            block["sections"][section] = {
                **_group(results, (e for es in per_case.values() for e in [x for x in es if x["section"] == section][:TOP])),
                "top10_entered_against_legacy": section_moves[section]["entered"],
                "cases_top10_differs_from_legacy": section_moves[section]["cases_changed"]}
        out["rule_sets"][pid] = block
    return out


def summarise(results: dict) -> dict:
    """Everything the page states, from the records of `results` (routes, profiles, cases)."""
    cases, routes = results["cases"], results["routes"]
    scopes = {"all": _scope(results, cases)}
    for sex in ("M", "F"):
        mine = [c for c in cases if c["sex"] == sex]
        if mine:
            scopes[sex] = _scope(results, mine)
    # a one-link route from a certain premise: the same truth value under every rule set?
    base_slot = R_VALUES + RULE_SET_IDS.index(BASE)
    invariance = {}
    for pid in RULE_SET_IDS:
        slot = R_VALUES + RULE_SET_IDS.index(pid)
        diffs = [max(abs(r[slot][0] - r[base_slot][0]), abs(r[slot][1] - r[base_slot][1]))
                 for r in routes if r[R_LINKS] == 1 and r[slot] is not None and r[base_slot] is not None]
        invariance[pid] = {"routes": len(diffs), "max_abs_difference": max(diffs, default=0.0)}
    # what a route of each kind is worth under each rule set: over every counted protective route of every case
    worth: dict = {kind: {pid: [] for pid in RULE_SET_IDS} for kind in KINDS}
    for case in cases:
        for _name, _section, ids in results["profiles"][case["profile"]]["items"]:
            for i in ids:
                if routes[i][R_SIGN] != "Neg":
                    continue
                for pid in RULE_SET_IDS:
                    worth[routes[i][R_KIND]][pid].append(routes[i][R_VALUES + RULE_SET_IDS.index(pid)])
    route_worth = {}
    for kind in KINDS:
        n = len(worth[kind][BASE])
        if not n:
            continue
        route_worth[kind] = {"routes": n, "links": sorted({r[R_LINKS] for r in routes if r[R_KIND] == kind}),
                             "rule_sets": {pid: {"median_value": statistics.median(s * c for s, c in pairs),
                                                 "median_strength": statistics.median(s for s, _ in pairs),
                                                 "median_confidence": statistics.median(c for _, c in pairs)}
                                           for pid, pairs in worth[kind].items()}}
    per_case = []
    for case in cases:
        row = {"case_id": case["case_id"], "sex": case["sex"], "items": case["items"], "profile": case["profile"],
               "top10_one_link": {}, "top10_multi_link_decides": {}}
        for pid in RULE_SET_IDS:
            first = entries(results, case, pid)[:TOP]
            row["top10_one_link"][pid] = sum(1 for e in first if e["class"] == "one_link")
            row["top10_multi_link_decides"][pid] = sum(1 for e in first if e["class"] in ("multi_link", "revision_multi_link"))
        per_case.append(row)
    # the two sexes side by side: the names that reach a top 10
    sexes = {}
    for pid in RULE_SET_IDS:
        names = {sex: {e["name"] for c in cases if c["sex"] == sex for e in entries(results, c, pid)[:TOP]}
                 for sex in ("M", "F")}
        sexes[pid] = {"M": len(names["M"]), "F": len(names["F"]), "both": len(names["M"] & names["F"]),
                      "only_M": sorted(names["M"] - names["F"]), "only_F": sorted(names["F"] - names["M"])}
    return {"scopes": scopes, "one_link_invariance": invariance, "route_worth": route_worth, "per_case": per_case,
            "top10_names_by_sex": sexes}


# ── the worked items ────────────────────────────────────────────────────────────

WORKED_RULES = (
    {"rule_set": "beta_variance k=1",
     "picked_as": ("the item ranked first under `beta_variance` at k = 1 in the demo case, among the items whose "
                   "protective side is read from another route than under `legacy`")},
    {"rule_set": "beta_variance k=800",
     "picked_as": ("the highest-ranked item under `beta_variance` at k = 800 in the demo case whose protective side is "
                   "read differently than under `legacy` and whose rank differs from its `legacy` rank")},
)


def pick_worked(results: dict) -> list[dict]:
    """The two worked items, by rule (`WORKED_RULES`): (rule set, item name) in the demo case."""
    case = next((c for c in results["cases"] if c["case_id"] == DEMO_CASE), None)
    if case is None:
        raise ComparisonError(f"the demo case {DEMO_CASE} is not among the cases")
    base = {e["name"]: e for e in entries(results, case, BASE)}
    picked = []
    for n, rule in enumerate(WORKED_RULES):
        for e in entries(results, case, rule["rule_set"]):
            differs = e["read"] != base[e["name"]]["read"]
            moved = e["rank"] != base[e["name"]]["rank"]
            if differs and (n == 0 or moved) and e["name"] not in {p["name"] for p in picked}:
                picked.append({"case_id": DEMO_CASE, "name": e["name"], **rule})
                break
        else:
            raise ComparisonError(f"no item of {DEMO_CASE} is {rule['picked_as']}")
    return picked


def worked_request(case_request: dict, pick: dict) -> dict:
    """The request that ranks a worked item alone, traced, under the rule set it is compared with."""
    rs = next(r for r in RULE_SETS if r["id"] == pick["rule_set"])
    request = {**case_request, "candidates": [pick["name"]], "trace_level": TRACE_LEVEL, "tv_policy": rs["name"]}
    if rs["k"] is not None:
        request["tv_k"] = rs["k"]
    return request


def worked_record(results: dict, pick: dict, traced: dict) -> dict:
    """A worked item: its rows under every rule set (from the case's ranking), its routes, and the engine's trace of the
    traced request, checked against the case's ranking."""
    case = next(c for c in results["cases"] if c["case_id"] == pick["case_id"])
    profile = results["profiles"][case["profile"]]
    index = next(i for i, row in enumerate(profile["items"]) if row[0] == pick["name"])
    item = (traced.get("items") or [None])[0]
    if item is None or item["name"] != pick["name"] or "trace" not in item or "tv_policy" not in item:
        raise ComparisonError(f"the traced request did not rank {pick['name']} with a trace and the rule set's block")
    if item["trace"].get("error"):
        raise ComparisonError(f"{pick['name']}: the trace could not be built ({item['trace']['error']})")
    base_row, other_row = profile["rule_sets"][BASE][index], profile["rule_sets"][pick["rule_set"]][index]
    drift = max(abs(item["score"] - base_row[C_SCORE]), abs(item["tv_policy"]["score"] - other_row[C_SCORE]))
    if drift > PARITY_TOL:
        raise ComparisonError(f"{pick['name']}: ranked alone its score is {drift:.3g} from its score in the case")
    routes = []
    for route in _scored_routes(item):
        key = [" > ".join(route["nodes"]), route["sign"], route["kind"], int(route["hops"]),
               [_r(route["strength"]), _r(route["confidence"])]]
        route_id = next((i for i, row in enumerate(results["routes"]) if row[:R_VALUES + 1] == key), None)
        if route_id is None:
            raise ComparisonError(f"{pick['name']}: ranked alone it has a route the case's ranking has not")
        routes.append({"id": route_id, "evidence": [_link_words(link) for link in route["evidence"]]})
    if sorted(r["id"] for r in routes) != profile["items"][index][2]:
        raise ComparisonError(f"{pick['name']}: ranked alone its routes are not its routes in the case")
    return {**pick, "request": worked_request(case["request"], pick), "routes": routes,
            "rows": {pid: profile["rule_sets"][pid][index] for pid in RULE_SET_IDS},
            "neighbours": _neighbours(results, case, pick),
            "score_alone_minus_score_in_case": _r(drift), "trace": item["trace"]}


def _link_words(link: dict) -> str:
    """Where one link of a route comes from, in a few words."""
    if link.get("kind") == "drugage":
        papers = link.get("papers") or ()
        return f"DrugAge, {len(papers)} paper{'' if len(papers) == 1 else 's'} pooled"
    if link.get("kind") == "translation":
        return f"animal to human translation ({link.get('tier')})"
    parts = [x.strip() for x in str(link.get("reference") or "").split(";") if x.strip()]
    if not parts:
        return "a definition"
    head = next((x for x in parts if x.startswith("PMID")), parts[0])
    return head + (f" ({link['tier']})" if link.get("tier") else "")


def _neighbours(results: dict, case: dict, pick: dict) -> dict:
    """The items next to the worked one under `legacy` and under its rule set (rank, name, score), for the page."""
    out = {}
    for pid in (BASE, pick["rule_set"]):
        es = entries(results, case, pid)
        at = next(i for i, e in enumerate(es) if e["name"] == pick["name"])
        out[pid] = [[e["rank"], e["name"], e["score"]] for e in es[max(0, at - 1):at + 2]]
    return out


# ── the whole run ───────────────────────────────────────────────────────────────

def fetch(request: dict, path: Path, mode: str, url: Optional[str], reuse: bool) -> dict:
    """The ranker's response to `request`: the stored one when `reuse` and it is there, else a fresh one, stored."""
    if reuse and path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    try:
        out = get_ranking(request, mode=mode, url=url)
    except RankerError as exc:
        raise ComparisonError(f"the ranker failed on {path.stem}: {exc}") from None
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def run(mode: str = "python", url: Optional[str] = None, label: str = LABEL, reuse: bool = False,
        runs_dir: Path = RUNS_DIR, limit: Optional[int] = None, quiet: bool = False) -> dict:
    rows, source = load_pc_rows()
    cases = build_cases(rows)
    if limit:
        cases = cases[:limit]
    store = Path(runs_dir) / label / "responses"
    table = RouteTable()
    profiles: dict[str, dict] = {}
    by_content: dict[str, str] = {}
    case_rows: list[dict] = []
    engines: dict[str, int] = {}
    constants: dict = {}
    worst_parity = 0.0
    for case in cases:
        response = fetch(case.request, store / f"{case.case_id}.json", mode, url, reuse)
        engine = response.get("engine") or {}
        if not engine.get("complete"):
            raise ComparisonError(f"{case.case_id}: the derivation did not complete")
        record = case_record(response, table)
        worst_parity = max(worst_parity, record.pop("parity"))
        content = json.dumps(record, sort_keys=True)
        if content not in by_content:
            by_content[content] = f"p{len(by_content) + 1}"
            profiles[by_content[content]] = record
        engines[str(engine.get("kb_version"))] = engines.get(str(engine.get("kb_version")), 0) + 1
        constants = {key: engine.get(key) for key in ("runtime", "chainer", "ranker", "ruleset", "chain_confidence",
                                                      "leak", "discount")}
        relevance = response.get("relevance") or {}
        case_rows.append({"case_id": case.case_id, "sex": case.sex, "window": case.window, "pc_groups": case.pc_groups,
                          "kind": case.kind, "request": case.request, "items": len(record["items"]),
                          "not_scored": len(response.get("not_scored") or ()),
                          "relevant_mechanisms": len(relevance.get("mechanisms") or ()),
                          "relevant_biomarkers": len({b.get("biomarker") for b in relevance.get("biomarkers") or ()}),
                          "animal_lifespan_in_score": bool(engine.get("mortality_in_score")),
                          "profile": by_content[content]})
        if not quiet:
            print(f"{case.case_id}: {len(record['items'])} items, profile {by_content[content]}", flush=True)
    if not case_rows:
        raise ComparisonError("no case was ranked")
    probe = {"engine": constants}
    results: dict = {
        "generated_by": GENERATED_BY, "source": source, "label": label, "demo_case": DEMO_CASE, "top": TOP,
        "kb_versions": engines, "engine": constants,
        "rule_sets": [{"id": rs["id"], **policies(probe, constants.get("discount") or tvp.LEGACY_HOP_DISCOUNT)[rs["id"]].describe()}
                      for rs in RULE_SETS],
        "parity": {"max_abs_difference": worst_parity, "tolerance": PARITY_TOL},
        "columns": COLUMNS, "routes": table.rows, "profiles": profiles, "cases": case_rows,
    }
    if any(value is None for row in table.rows for value in row[R_VALUES:]):
        raise ComparisonError("a counted route was not valued under every rule set")
    by_id = {c.case_id: c for c in cases}
    results["worked"] = []
    if DEMO_CASE in by_id:
        for pick in pick_worked(results):
            request = worked_request(by_id[pick["case_id"]].request, pick)
            traced = fetch(request, store / f"worked-{pick['name']}.json", mode, url, reuse)
            results["worked"].append(worked_record(results, pick, traced))
            if not quiet:
                print(f"worked item: {pick['name']} under {pick['rule_set']}", flush=True)
    results["summary"] = summarise(results)
    return json.loads(dumps(results))        # what the file holds, so a number here is a number there


# ── the Markdown ────────────────────────────────────────────────────────────────

def _f(x: Optional[float], digits: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def _g(x: Optional[float]) -> str:
    """A small number with four significant digits, 0 as 0."""
    if x is None:
        return "n/a"
    return "0" if x == 0 else (f"{x:.4f}" if abs(x) >= 0.001 else f"{x:.1e}")


def _share(count: int, total: int) -> str:
    return f"{count:,} of {total:,} ({100 * count / total:.1f}%)" if total else "n/a"


def _pct(count: int, total: int) -> str:
    return f"{100 * count / total:.1f}%" if total else "n/a"


def _tick(pid: str) -> str:
    return f"`{pid}`"


def _route_text(results: dict, route_id: int) -> str:
    return " → ".join(f"`{n}`" for n in results["routes"][route_id][R_PATH].split(" > "))


def _read_text(results: dict, row: list) -> str:
    """One row's protective read-out in words."""
    if row[C_P_READ] is None:
        return "no protective route"
    if row[C_P_READ] == "best_route":
        r = results["routes"][row[C_P_ROUTE]]
        return (f"the single route {_route_text(results, row[C_P_ROUTE])} ({r[R_LINKS]} link{'s' if r[R_LINKS] > 1 else ''}, "
                f"{r[R_KIND]})")
    parts = [f"{_route_text(results, i)} ({results['routes'][i][R_LINKS]})" for i in row[C_P_MERGED]]
    return f"a revision of {len(parts)} routes: " + "; ".join(parts)


def _decided_by_multi_link(group: dict) -> int:
    """The places of a group whose protective side is read from multi-link routes alone."""
    return group["classes"]["multi_link"] + group["classes"]["revision_multi_link"]


def answer(results: dict) -> str:
    """The first paragraph: the answer to the question, built from this run's numbers."""
    s = results["summary"]
    scope = s["scopes"]["all"]
    rule_sets = scope["rule_sets"]
    leg = rule_sets[BASE]
    top = leg["top10"]
    invariance = max(v["max_abs_difference"] for v in s["one_link_invariance"].values())
    direct = [pid for pid in RULE_SET_IDS if pid != BASE and rule_sets[pid]["top10"]["one_link"] == rule_sets[pid]["top10"]["slots"]]
    loud = [pid for pid in RULE_SET_IDS if _decided_by_multi_link(rule_sets[pid]["top10"])]
    if top["one_link"] == top["slots"] and invariance <= SAME:
        text = ("**Answer.** It is not robustness. The top of the list is stable because no multi-link route decides a "
                "score there, so the rule sets have nothing to disagree on. "
                f"Over the {scope['cases']} cardiovascular cases, under `legacy` all {top['slots']:,} top-10 places are "
                "read from a single direct compound → disease link"
                + (" (the same under " + ", ".join(_tick(p) for p in direct) + ")" if direct else "")
                + ", and a one-link route has the same truth value under every rule set (largest difference over the "
                f"{s['one_link_invariance'][BASE]['routes']:,} distinct one-link routes: {_g(invariance)}). "
                "The multi-link routes are not left out: they are counted for every item and lose to the direct link "
                f"(under `legacy` a multi-link route is worth more than the direct link of the same item in "
                f"{leg['best_multi_link_route_above_best_one_link_route']:,} of {leg['items_with_both']:,} places that "
                "have both). ")
    else:
        text = ("**Answer.** Partly robustness. "
                f"Over the {scope['cases']} cardiovascular cases, under `legacy` {_share(top['one_link'], top['slots'])} "
                "top-10 places are read from a single direct compound → disease link; the rest are read from multi-link "
                "routes or merges, which the rule sets value differently (largest difference between rule sets on a "
                f"one-link route: {_g(invariance)}). ")
    inv = leg["sections"]["investigational"]
    moved = [pid for pid in RULE_SET_IDS if pid != BASE and rule_sets[pid]["sections"]["investigational"]["top10_entered_against_legacy"]]
    text += (f"Where a multi-link route does decide, the rule sets part ways. In the investigational list only "
             f"{_share(inv['one_link'], inv['slots'])} top-10 places are a direct link")
    if moved:
        text += (", and its top 10 changes under " + ", ".join(
            f"{_tick(pid)} ({rule_sets[pid]['sections']['investigational']['top10_entered_against_legacy']:,} of "
            f"{rule_sets[pid]['sections']['investigational']['slots']:,} names replaced)" for pid in moved))
    text += ". "
    for pid in loud:
        block = rule_sets[pid]
        text += (f"And under {_tick(pid)}, which makes a chained route worth more than a direct link, a multi-link "
                 f"route decides {_share(_decided_by_multi_link(block['top10']), block['top10']['slots'])} places of the "
                 f"overall top 10. ")
    return text.strip()


def render(results: dict) -> str:
    s = results["summary"]
    scope = s["scopes"]["all"]
    n_cases = scope["cases"]
    lines: list[str] = []
    add = lines.append
    add("# Which route decides a score: the rule sets compared on the routes they read")
    add("")
    add(answer(results))
    add("")
    add("The question is Michael Duncan's at the 18 December 2026 call, after the rule set was switched in the Atlas tab "
        "and the top of the list barely moved (item G2 of `docs/atlas_pln/ACTION_POINTS.md`).")
    add("")
    add("## In numbers")
    add("")
    for text in findings(results):
        add(f"- {text}")
    add("")
    add(f"Generated by `{GENERATED_BY}`. Every number on this page is in `trace_comparison.json` beside it, whose "
        "`summary` is computed from its own records; do not edit either by hand.")
    add("")

    add("## What was run")
    add("")
    kb = ", ".join(f"`{k[:12]}` ({n} cases)" for k, n in results["kb_versions"].items())
    by_sex = {sex: s["scopes"].get(sex, {"cases": 0}) for sex in ("M", "F")}
    add(f"- {n_cases} cardiovascular cases from `{results['source']}` (`scripts/atlas/eval/cases.py`): "
        f"{by_sex['M']['cases']} male and {by_sex['F']['cases']} female, {scope['items']['min']} to "
        f"{scope['items']['max']} ranked items each, {scope['items']['total']:,} item places in all. Knowledge base "
        f"kb_version {kb}.")
    add(f"- The cases are not independent samples: the candidate pool is the risk area's, and a PC group changes only "
        f"which mechanism, biomarker and animal-lifespan routes count. The {n_cases} cases give "
        f"{scope['distinct_cases']} distinct sets of records. Read a count over the cases as a count of places in "
        f"lists, not as a rate.")
    add("- Each case was ranked once by the engine. Each rule set then valued the same recorded routes with "
        "`core/atlas_tv.py`, the function `POST /atlas/rank` calls for `tv_policy`. A rule set does not change which "
        "routes exist or which evidence they share; it changes each route's truth value, how routes are merged, and so "
        "which route a side is read from. Run with `legacy`, the Python read-out is the engine's own to "
        f"{results['parity']['max_abs_difference']:.1e} in every case.")
    add("- Rule sets: " + ", ".join(f"`{r['id']}` (`{r['version']}`)" for r in results["rule_sets"]) + ". "
        "`uptake_v1` is scored at the lower end of each strength range, as a request scores it.")
    add("")
    add("How a side is read. A side's value is the larger of its best single route's strength × confidence and its "
        "merged conclusion's (routes on disjoint evidence, merged best first). So a side is read either from one "
        "route or from a revision of several. \"Decided by a one-link route\" below means the first: the protective "
        "side is one route, and that route is one link. Score = protective value − harmful value.")
    add("")

    add("## The routes there are to read")
    add("")
    inv = scope["inventory"]
    total_routes = sum(inv["protective_routes_by_kind"].values())
    add("| Kind of route | Links | Counted protective routes | Median strength × confidence: "
        + " | ".join(_tick(p) for p in RULE_SET_IDS) + " |")
    add("|---|---|---|" + "---|" * len(RULE_SET_IDS))
    for kind in KINDS:
        if kind not in s["route_worth"]:
            add(f"| {KIND_WORDS[kind]} | | 0 | " + " | ".join("n/a" for _ in RULE_SET_IDS) + " |")
            continue
        w = s["route_worth"][kind]
        add(f"| {KIND_WORDS[kind]} | {', '.join(str(n) for n in w['links'])} | "
            f"{_share(w['routes'], total_routes)} | "
            + " | ".join(_g(w["rule_sets"][p]["median_value"]) for p in RULE_SET_IDS) + " |")
    add("")
    add(f"Of the {scope['items']['total']:,} item places, {_share(inv['items_with_a_one_link_route'], scope['items']['total'])} "
        f"have a direct link ({inv['items_with_both']:,} of them also have a multi-link route), "
        f"{_share(inv['items_with_multi_link_routes_only'], scope['items']['total'])} have multi-link routes only, and "
        f"{inv['items_without_a_protective_route']:,} have no protective route (they are ranked on a harmful one). "
        f"The animal-lifespan routes are in the score in {scope['cases_with_animal_lifespan_in_score']} of {n_cases} cases, "
        "those whose PC rows list the disease as a cause of death.")
    add("")
    add("A one-link route from a certain premise is the same number under every rule set (largest difference from "
        "`legacy` over the " f"{s['one_link_invariance'][BASE]['routes']:,} distinct one-link routes: "
        + ", ".join(f"{_tick(p)} {_g(s['one_link_invariance'][p]['max_abs_difference'])}" for p in RULE_SET_IDS if p != BASE)
        + "). The rule sets part ways on the second link, as the table shows, and on how routes are merged.")
    add("")

    add("## Where the protective side is read from")
    add("")
    for title, key in (("Top 10 of each case", "top10"), ("All ranked items", "all")):
        add(f"### {title}")
        add("")
        add("| Rule set | Places | " + " | ".join(CLASS_WORDS[c].capitalize() for c in CLASSES) + " |")
        add("|---|---|" + "---|" * len(CLASSES))
        for pid in RULE_SET_IDS:
            g = scope["rule_sets"][pid][key]
            add(f"| {_tick(pid)} | {g['slots']:,} | "
                + " | ".join(f"{g['classes'][c]:,} ({_pct(g['classes'][c], g['slots'])})" for c in CLASSES) + " |")
        add("")
    add("The single multi-link routes that decide a place, by kind:")
    add("")
    add("| Rule set | Top 10: biomarker | mechanism | animal lifespan | All items: biomarker | mechanism | animal lifespan |")
    add("|---|---|---|---|---|---|---|")
    for pid in RULE_SET_IDS:
        t, a = (scope["rule_sets"][pid][k]["single_multi_link_route_kinds"] for k in ("top10", "all"))
        add(f"| {_tick(pid)} | {t['biomarker']:,} | {t['mechanistic']:,} | {t['animal_lifespan']:,} | "
            f"{a['biomarker']:,} | {a['mechanistic']:,} | {a['animal_lifespan']:,} |")
    add("")

    add("## Share decided by a one-link route")
    add("")
    add("| Rule set | Top 10 | All items | Top 10, whole score | Top 10 of approved treatments | Top 10 of investigational |")
    add("|---|---|---|---|---|---|")
    for pid in RULE_SET_IDS:
        b = scope["rule_sets"][pid]
        add(f"| {_tick(pid)} | {_share(b['top10']['one_link'], b['top10']['slots'])} | "
            f"{_share(b['all']['one_link'], b['all']['slots'])} | "
            f"{_share(b['top10']['whole_score_one_link'], b['top10']['slots'])} | "
            f"{_share(b['sections']['treatment']['one_link'], b['sections']['treatment']['slots'])} | "
            f"{_share(b['sections']['investigational']['one_link'], b['sections']['investigational']['slots'])} |")
    add("")
    add("\"Whole score\" also asks that the harmful side, where the item has one, is a single one-link route; in these "
        "cases a harmful side is always an animal-lifespan route of three links. The last two columns take the first "
        "ten of each of the two lists ALIS shows.")
    add("")

    add("### The two lists ALIS shows")
    add("")
    add("| Rule set | Approved treatments, top 10: one one-link route | multi-link routes alone | names not in the `legacy` "
        "top 10 | Investigational, top 10: one one-link route | multi-link routes alone | names not in the `legacy` "
        "top 10 | cases whose top 10 differs from `legacy` |")
    add("|---|---|---|---|---|---|---|---|")
    for pid in RULE_SET_IDS:
        t, i = (scope["rule_sets"][pid]["sections"][sec] for sec in SECTIONS)
        add(f"| {_tick(pid)} | {_share(t['one_link'], t['slots'])} | {_share(_decided_by_multi_link(t), t['slots'])} | "
            f"{t['top10_entered_against_legacy']:,} of {t['slots']:,} | {_share(i['one_link'], i['slots'])} | "
            f"{_share(_decided_by_multi_link(i), i['slots'])} | {i['top10_entered_against_legacy']:,} of {i['slots']:,} | "
            f"{i['cases_top10_differs_from_legacy']} of {n_cases} |")
    add("")
    add("The remaining places of a top 10 are revisions of several routes.")
    add("")

    add("## Does a multi-link route change the number, or only enter the merge?")
    add("")
    add("Under `beta_variance` many sides become revisions, because that rule set's merge adds counts and so rarely "
        "lowers a value. Whether the multi-link route in the merge matters is a separate question. The table compares "
        "each score with the score from the item's one-link routes alone, under the same rule set.")
    add("")
    add("| Rule set | Top 10: places whose score is unchanged without the multi-link routes | median change | largest "
        "change | Top-10 names kept without them | Cases with the same top 10 in the same order | All items: "
        "unchanged | Items with both kinds whose best multi-link route beats their best one-link route |")
    add("|---|---|---|---|---|---|---|---|")
    for pid in RULE_SET_IDS:
        b = scope["rule_sets"][pid]
        t, a = b["top10"], b["all"]
        add(f"| {_tick(pid)} | {_share(t['multi_link_part']['zero'], t['slots'])} | {_g(t['multi_link_part']['median'])} | "
            f"{_g(t['multi_link_part']['max'])} | {_share(b['top10_kept_on_one_link_routes_alone'], b['top10_slots'])} | "
            f"{b['cases_same_top10_on_one_link_routes_alone']} of {n_cases} | "
            f"{_share(a['multi_link_part']['zero'], a['slots'])} | "
            f"{_share(b['best_multi_link_route_above_best_one_link_route'], b['items_with_both'])} |")
    add("")
    add(f"\"Unchanged\" is a difference of at most {SAME:.0e}. The last column counts, among the item places that have "
        "both a direct link and a multi-link route, those where the multi-link route is worth more (strength × "
        "confidence) than the direct link.")
    add("")

    add("## How far each rule set is from `legacy` in what it reads")
    add("")
    add("| Rule set | Top-10 places read differently than under `legacy` | All items read differently | Top-10 names "
        "that are not in the `legacy` top 10 | Distinct names in a top 10 |")
    add("|---|---|---|---|---|")
    for pid in RULE_SET_IDS:
        b = scope["rule_sets"][pid]
        d = b["read_out_differs_from_legacy"]
        add(f"| {_tick(pid)} | {_share(d['top10'], b['top10_slots'])} | {_share(d['all'], b['all']['slots'])} | "
            f"{_share(b['top10_entered_against_legacy'], b['top10_slots'])} | {b['top10_distinct_names']} |")
    add("")
    add("\"Read differently\" means another best route, another read-out (one route against a revision), or another "
        "set of merged routes for the same item of the same case.")
    add("")
    add("| Rule set | Places whose whole `legacy` score is one one-link route: same score as under `legacy` | largest "
        "change | Every other place: same score | largest change |")
    add("|---|---|---|---|---|")
    for pid in RULE_SET_IDS:
        one, other = (scope["rule_sets"][pid]["score_against_legacy"][k] for k in ("legacy_one_link", "legacy_other"))
        add(f"| {_tick(pid)} | {_share(one['same'], one['places'])} | {_g(one['max_abs_change'])} | "
            f"{_share(other['same'], other['places'])} | {_g(other['max_abs_change'])} |")
    add("")
    add("\"Whole score\" means the protective side is one one-link route and there is no multi-link harmful side. Such "
        "a place changes its score under another rule set only when that rule set's merge lets a multi-link route of "
        "the same item in, which is what `beta_variance` does.")
    add("")

    if by_sex["M"]["cases"] and by_sex["F"]["cases"]:
        add("## Male and female cases")
        add("")
        add("The request's `sex` selects which PC groups may be named and nothing else: no link in the knowledge base is "
            "sex-specific. A difference between the sexes below is a difference between their PC groups.")
        add("")
        add("| | Male | Female |")
        add("|---|---|---|")
        m, f = s["scopes"]["M"], s["scopes"]["F"]
        add(f"| Cases (distinct sets of records) | {m['cases']} ({m['distinct_cases']}) | {f['cases']} ({f['distinct_cases']}) |")
        add(f"| Ranked items per case | {m['items']['min']} to {m['items']['max']} | {f['items']['min']} to {f['items']['max']} |")
        add(f"| Cases with animal lifespan in the score | {m['cases_with_animal_lifespan_in_score']} | "
            f"{f['cases_with_animal_lifespan_in_score']} |")
        for label, key in (("Item places with a direct link", "items_with_a_one_link_route"),
                           ("Item places with multi-link routes only", "items_with_multi_link_routes_only")):
            add(f"| {label} | {_share(m['inventory'][key], m['items']['total'])} | "
                f"{_share(f['inventory'][key], f['items']['total'])} |")
        for kind in KINDS[1:]:
            add(f"| Counted protective routes: {KIND_WORDS[kind]} | {m['inventory']['protective_routes_by_kind'][kind]:,} | "
                f"{f['inventory']['protective_routes_by_kind'][kind]:,} |")
        add("")
        add("| Rule set | Top 10 decided by a one-link route: male | female | All items: male | female | Top-10 names "
            "kept without multi-link routes: male | female |")
        add("|---|---|---|---|---|---|---|")
        for pid in RULE_SET_IDS:
            bm, bf = m["rule_sets"][pid], f["rule_sets"][pid]
            add(f"| {_tick(pid)} | {_share(bm['top10']['one_link'], bm['top10']['slots'])} | "
                f"{_share(bf['top10']['one_link'], bf['top10']['slots'])} | "
                f"{_share(bm['all']['one_link'], bm['all']['slots'])} | {_share(bf['all']['one_link'], bf['all']['slots'])} | "
                f"{_share(bm['top10_kept_on_one_link_routes_alone'], bm['top10_slots'])} | "
                f"{_share(bf['top10_kept_on_one_link_routes_alone'], bf['top10_slots'])} |")
        add("")
        add("| Rule set | Distinct names in a male top 10 | In a female top 10 | In both | Male only | Female only |")
        add("|---|---|---|---|---|---|")
        for pid in RULE_SET_IDS:
            x = s["top10_names_by_sex"][pid]
            add(f"| {_tick(pid)} | {x['M']} | {x['F']} | {x['both']} | {', '.join(x['only_M']) or 'none'} | "
                f"{', '.join(x['only_F']) or 'none'} |")
        add("")

    for n, w in enumerate(results["worked"], start=1):
        lines.extend(_worked_lines(results, n, w))

    add("## Per case")
    add("")
    add("Top-10 places decided by a one-link route, then in brackets those decided by multi-link routes alone.")
    add("")
    add("| Case | Records | Items | " + " | ".join(_tick(p) for p in RULE_SET_IDS) + " |")
    add("|---|---|---|" + "---|" * len(RULE_SET_IDS))
    for row in s["per_case"]:
        add(f"| `{row['case_id']}` | {row['profile']} | {row['items']} | "
            + " | ".join(f"{row['top10_one_link'][p]} [{row['top10_multi_link_decides'][p]}]" for p in RULE_SET_IDS) + " |")
    add("")
    add("Cases with the same entry under \"Records\" have identical routes, read-outs and scores under every rule set.")
    add("")

    add("## Limits")
    add("")
    add("- One risk area. The other 35 risk areas were not run. A list with fewer direct links rests more on "
        "multi-link routes, where the rule sets differ; this report does not say how much.")
    add("- \"Decided by\" is about the read-out rule (the larger of the best route and the merged conclusion). An item "
        "read from a one-link route may still have multi-link routes; they lost, they were not missing.")
    add("- The rule sets value the routes the default chainer recorded. `beta_variance` and `uptake_v1` are Python "
        "ports applied to those routes, with the \"without\" side of every rule unknown; PeTTaChainer itself was not "
        "run here.")
    add("- The comparison says where the rule sets can and cannot differ, not which is right. No rule set is "
        "calibrated against outcomes (`BACKTEST_REPORT.md`, `TRIAL_OUTCOMES.md`).")
    add("- The two worked items were ranked alone for their traces; each score was checked against the item's score in "
        "the full case.")
    add("")
    return "\n".join(lines)


def findings(results: dict) -> list[str]:
    """The findings, each a sentence built from the numbers of this run."""
    s = results["summary"]
    scope = s["scopes"]["all"]
    rule_sets = scope["rule_sets"]
    n_cases = scope["cases"]
    leg = rule_sets[BASE]
    t, a = leg["top10"], leg["all"]
    inventory = scope["inventory"]
    worth = s["route_worth"]
    out: list[str] = []

    text = (f"**The top 10 is direct evidence.** Under `legacy` {_share(t['one_link'], t['slots'])} top-10 places are "
            f"one direct link")
    if leg["top10_distinct_names"] == TOP:
        text += f", and they are the same {TOP} names in all {n_cases} cases"
    if t["sections"]["investigational"] == 0:
        text += ", all approved treatments"
    text += (f". Further down the share falls: {_share(a['one_link'], a['slots'])} of all ranked places are one direct "
             f"link, and a single multi-link route decides {_share(a['classes']['multi_link'], a['slots'])} "
             f"({a['single_multi_link_route_kinds']['biomarker']:,} through a biomarker, "
             f"{a['single_multi_link_route_kinds']['mechanistic']:,} through a mechanism, "
             f"{a['single_multi_link_route_kinds']['animal_lifespan']:,} animal lifespan)")
    if a["classes"]["multi_link"] == inventory["items_with_multi_link_routes_only"]:
        text += ", exactly the places that have no direct link"
    out.append(text + ".")

    quiet = [pid for pid in RULE_SET_IDS if pid != BASE and rule_sets[pid]["read_out_differs_from_legacy"]["top10"] == 0]
    if quiet:
        names = " and ".join(_tick(p) for p in quiet)
        worst = max(rule_sets[p]["read_out_differs_from_legacy"]["all"] for p in quiet)
        one = [rule_sets[p]["score_against_legacy"]["legacy_one_link"] for p in quiet]
        other = [rule_sets[p]["score_against_legacy"]["legacy_other"] for p in quiet]
        beats = max(rule_sets[p]["best_multi_link_route_above_best_one_link_route"] for p in [BASE] + quiet)
        inv = [rule_sets[p]["sections"]["investigational"] for p in quiet]
        out.append(
            f"**{names} change the number on a multi-link route, not which route wins.** They read every top-10 place, "
            f"and all but at most {worst:,} of the {a['slots']:,} ranked places, from the same route as `legacy`. Of the "
            f"{one[0]['places']:,} places whose whole `legacy` score is one one-link route, "
            + " and ".join(f"{x['same']:,}" for x in one) + f" keep exactly that score; of the other "
            f"{other[0]['places']:,}, " + " and ".join(f"{x['same']:,}" for x in other) + " do. Under these rule sets and "
            f"`legacy`, a multi-link route is worth more than the direct link of the same item in {beats:,} of "
            f"{leg['items_with_both']:,} places that have both. So what they move is the rest of the list, where a "
            f"multi-link route is in the score: the investigational top 10 differs from `legacy` in "
            + " and ".join(f"{x['cases_top10_differs_from_legacy']}" for x in inv) + f" of {n_cases} cases ("
            + " and ".join(f"{x['top10_entered_against_legacy']:,}" for x in inv)
            + f" of {inv[0]['slots']:,} names replaced), the approved top 10 in "
            + " and ".join(f"{rule_sets[p]['sections']['treatment']['cases_top10_differs_from_legacy']}" for p in quiet)
            + ".")

    if "beta_variance k=800" in rule_sets:
        b = rule_sets["beta_variance k=800"]
        bt = b["top10"]
        multi = [k for k in KINDS[1:] if k in worth]
        out.append(
            f"**`beta_variance` at k = 800 lets multi-link routes into the merge and gives them no weight.** "
            f"{_share(bt['classes']['revision_mixed'], bt['slots'])} top-10 places become a revision of a direct link "
            f"with a multi-link route (`legacy`: {t['classes']['revision_mixed']:,}), yet the largest change any top-10 "
            f"score takes from its multi-link routes is {_g(bt['multi_link_part']['max'])}, and "
            f"{_share(b['top10_kept_on_one_link_routes_alone'], b['top10_slots'])} top-10 names are the same without "
            f"them. A multi-link route is worth a median strength × confidence of "
            + ", ".join(f"{_g(worth[k]['rule_sets']['beta_variance k=800']['median_value'])} ({KIND_WORDS[k]})" for k in multi)
            + f" under this rule set, against {_g(worth['direct']['rule_sets']['beta_variance k=800']['median_value'])} "
            f"for a direct link. What it can do is break a near-tie between two direct links: the order inside the top "
            f"10 is the order of the direct links alone in {b['cases_same_top10_on_one_link_routes_alone']} of {n_cases} "
            f"cases, and in the others it can differ only between scores less than "
            f"{_g(2 * bt['multi_link_part']['max'])} apart, twice that largest change (worked item 2).")

    if "beta_variance k=1" in rule_sets and "animal_lifespan" in worth:
        b = rule_sets["beta_variance k=1"]
        bt = b["top10"]
        kinds = bt["single_multi_link_route_kinds"]
        animal = worth["animal_lifespan"]["rule_sets"]
        out.append(
            f"**At k = 1 the multi-link routes decide the top.** A multi-link route alone decides "
            f"{_share(_decided_by_multi_link(bt), bt['slots'])} top-10 places ({kinds['animal_lifespan']:,} animal "
            f"lifespan, {kinds['biomarker']:,} biomarker, {kinds['mechanistic']:,} mechanism), "
            f"{b['top10_entered_against_legacy']:,} of {b['top10_slots']:,} top-10 names are not in the `legacy` top 10, "
            f"and only {_share(b['top10_kept_on_one_link_routes_alone'], b['top10_slots'])} would be there without the "
            f"multi-link routes. In {_share(b['best_multi_link_route_above_best_one_link_route'], b['items_with_both'])} "
            f"places that have both kinds, the multi-link route is worth more than the direct link (`legacy`: "
            f"{leg['best_multi_link_route_above_best_one_link_route']:,}). An animal-lifespan route is worth a median "
            f"{_g(animal['beta_variance k=1']['median_value'])} here, more than a direct link "
            f"({_g(worth['direct']['rule_sets']['beta_variance k=1']['median_value'])}): its median strength is "
            f"{_g(animal['beta_variance k=1']['median_strength'])} against {_g(animal[BASE]['median_strength'])} under "
            f"`legacy`, its median confidence {_g(animal['beta_variance k=1']['median_confidence'])} against "
            f"{_g(animal[BASE]['median_confidence'])}. The strength rises because, with the \"without\" side unknown, "
            f"every step after the first is s = u × a + 0.5 × (1 − a); the confidence because k = 1 counts little "
            f"evidence as much (worked item 1). So the multi-link routes are wired in and can count; whether they "
            f"should count this much is the open question about k and the \"without\" side.")

    if "M" not in s["scopes"] or "F" not in s["scopes"]:
        return out
    m, f = s["scopes"]["M"], s["scopes"]["F"]
    gaps = {pid: abs(m["rule_sets"][pid]["top10"]["one_link_share"] - f["rule_sets"][pid]["top10"]["one_link_share"])
            for pid in RULE_SET_IDS}
    widest = max(gaps, key=lambda p: gaps[p])
    names = s["top10_names_by_sex"]
    same_names = all(not names[p]["only_M"] and not names[p]["only_F"] for p in RULE_SET_IDS)
    mw, fw = m["rule_sets"][widest]["top10"], f["rule_sets"][widest]["top10"]
    out.append(
        f"**Male and female cases give the same picture.** Sex only selects which PC groups a request may name. Under "
        f"`legacy` a one-link route decides {_share(m['rule_sets'][BASE]['top10']['one_link'], m['rule_sets'][BASE]['top10']['slots'])} "
        f"male and {_share(f['rule_sets'][BASE]['top10']['one_link'], f['rule_sets'][BASE]['top10']['slots'])} female "
        f"top-10 places. The widest gap between the sexes in that share is {100 * gaps[widest]:.1f} percentage points, "
        f"under {_tick(widest)} ({_pct(mw['one_link'], mw['slots'])} male, {_pct(fw['one_link'], fw['slots'])} female)"
        + ("; under every rule set the names that reach a male top 10 are the names that reach a female one"
           if same_names else "") + ".")
    return out


def _worked_note(results: dict, w: dict) -> str:
    """What the worked item shows, in its own numbers: how far the score and the rank move between the two rule sets,
    and what each multi-link route the rule set reads is worth under both."""
    routes = results["routes"]
    base_row, row = w["rows"][BASE], w["rows"][w["rule_set"]]
    here, there = R_VALUES + RULE_SET_IDS.index(BASE), R_VALUES + RULE_SET_IDS.index(w["rule_set"])
    read = set(row[C_P_MERGED]) if row[C_P_READ] == "revision" else {row[C_P_ROUTE]}
    text = (f"What it shows: between `legacy` and `{w['rule_set']}` the score moves by "
            f"{row[C_SCORE] - base_row[C_SCORE]:+.6f} and the rank from {base_row[C_RANK]} to {row[C_RANK]}.")
    direct = [routes[r["id"]] for r in w["routes"] if routes[r["id"]][R_LINKS] == 1 and routes[r["id"]][R_SIGN] == "Neg"]
    if direct:
        best = max(x[there][0] * x[there][1] for x in direct)
        text += f" Its best direct link is worth {_g(best)} under both."
    for route_id in sorted(read):
        r = routes[route_id]
        if r[R_LINKS] == 1:
            continue
        (s0, c0), (s1, c1) = r[here], r[there]
        text += (f" The {r[R_LINKS]}-link {KIND_WORDS[r[R_KIND]]} route is worth {_g(s0 * c0)} under `legacy` and "
                 f"{_g(s1 * c1)} under `{w['rule_set']}`: its strength goes from {_g(s0)} to {_g(s1)}, its confidence "
                 f"from {_g(c0)} to {_g(c1)}.")
    return text


def _worked_lines(results: dict, n: int, w: dict) -> list[str]:
    lines: list[str] = []
    add = lines.append
    routes = results["routes"]
    base_row, row = w["rows"][BASE], w["rows"][w["rule_set"]]
    add(f"## Worked item {n}: `{w['name']}` in `{w['case_id']}`, `legacy` against `{w['rule_set']}`")
    add("")
    add(f"Picked by rule: {w['picked_as']}.")
    add("")
    add(f"- Under `legacy`: rank {base_row[C_RANK]}, score {_f(base_row[C_SCORE], 4)}, read from "
        f"{_read_text(results, base_row)}.")
    add(f"- Under `{w['rule_set']}`: rank {row[C_RANK]}, score {_f(row[C_SCORE], 4)}, read from "
        f"{_read_text(results, row)}.")
    add("")
    add("Its counted routes, each as (strength, confidence) and strength × confidence. **Bold** marks what the "
        "protective side is read from under that rule set.")
    add("")
    add("| Route | Evidence, link by link | Sign | Kind | Links | " + " | ".join(_tick(p) for p in RULE_SET_IDS) + " |")
    add("|---|---|---|---|---|" + "---|" * len(RULE_SET_IDS))
    # what each rule set reads: the merged routes of a revision, else the best route (an id twice is two parallel routes)
    reads = {}
    for pid in RULE_SET_IDS:
        x = w["rows"][pid]
        reads[pid] = list(x[C_P_MERGED]) if x[C_P_READ] == "revision" else [x[C_P_ROUTE]]
    for route in w["routes"]:
        r = routes[route["id"]]
        cells = []
        for i, pid in enumerate(RULE_SET_IDS):
            strength, confidence = r[R_VALUES + i]
            text = f"({_g(strength)}, {_g(confidence)}) = {_g(strength * confidence)}"
            used = r[R_SIGN] == "Neg" and route["id"] in reads[pid]
            if used:
                reads[pid].remove(route["id"])
            cells.append(f"**{text}**" if used else text)
        add(f"| {_route_text(results, route['id'])} | {'; '.join(route['evidence'])} | {r[R_SIGN]} | {r[R_KIND]} | "
            f"{r[R_LINKS]} | " + " | ".join(cells) + " |")
    add("")
    add("| Rule set | Rank | Score | Score from the one-link routes alone | Protective side | Read-out |")
    add("|---|---|---|---|---|---|")
    for pid in RULE_SET_IDS:
        x = w["rows"][pid]
        add(f"| {_tick(pid)} | {x[C_RANK]} | {_f(x[C_SCORE], 6)} | {_f(x[C_ONE_LINK_SCORE], 6)} | {_f(x[C_P_VALUE], 6)} | "
            f"{CLASS_WORDS[side_class(results, x[C_P_READ], x[C_P_ROUTE], x[C_P_MERGED])]} |")
    add("")
    add(_worked_note(results, w))
    add("")
    for pid in (BASE, w["rule_set"]):
        add(f"Its neighbours under `{pid}`: "
            + "; ".join(f"{rank}. `{name}` {_f(score, 6)}" for rank, name, score in w["neighbours"][pid]) + ".")
    add("")
    add(f"The engine's trace of this item (`trace_level` {TRACE_LEVEL}, the item ranked alone with `tv_policy` "
        f"`{w['request']['tv_policy']}`" + (f", `tv_k` {w['request']['tv_k']:g}" if "tv_k" in w["request"] else "")
        + "). The rule applications and the read-out are the default chainer's; the line \"under the policy\" is the "
        "same link valued by the rule set.")
    add("")
    for line in pln_trace.render_trace(w["trace"], TRACE_LEVEL).splitlines():
        add(f"> {line}" if line else ">")
    add("")
    return lines


# ── the command line ────────────────────────────────────────────────────────────

def stale(results: dict, report: Path = REPORT, results_path: Path = RESULTS) -> list[str]:
    """The files on disk that are not what `results` gives."""
    out = []
    if not Path(results_path).is_file() or Path(results_path).read_text(encoding="utf-8") != dumps(results):
        out.append(str(results_path))
    if not Path(report).is_file() or Path(report).read_text(encoding="utf-8") != render(results):
        out.append(str(report))
    return out


def recorded(results_path: Path = RESULTS) -> dict:
    """The committed JSON with its summary computed again from its own records."""
    held = json.loads(Path(results_path).read_text(encoding="utf-8"))
    again = {**held, "summary": summarise(held)}
    return json.loads(dumps(again))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("python", "http"), default="python")
    ap.add_argument("--url", default=None)
    ap.add_argument("--label", default=LABEL, help="run directory under docs/atlas_pln/eval/runs/")
    ap.add_argument("--reuse", action="store_true", help="value the responses stored by an earlier run of this label")
    ap.add_argument("--limit", type=int, default=None, help="only the first N cases (a dry run; write elsewhere)")
    ap.add_argument("--report", default=str(REPORT))
    ap.add_argument("--json", default=str(RESULTS))
    ap.add_argument("--runs-dir", default=str(RUNS_DIR))
    ap.add_argument("--check", action="store_true",
                    help="write nothing; exit 1 if a file on disk differs. Alone: the summary and the page from the "
                         "JSON's own records (no engine). With --engine: everything from a fresh ranking")
    ap.add_argument("--engine", action="store_true", help="with --check: rank the cases again")
    return ap


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    report, results_path = Path(args.report), Path(args.json)
    try:
        if args.check and not args.engine:
            if not results_path.is_file():
                print(f"not there: {results_path}", file=sys.stderr)
                return 1
            results = recorded(results_path)
        else:
            results = run(mode=args.mode, url=args.url, label=args.label, reuse=args.reuse,
                          runs_dir=Path(args.runs_dir), limit=args.limit)
    except ComparisonError as exc:
        print(f"trace comparison failed: {exc}", file=sys.stderr)
        return 2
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
    print(f"wrote {report} and {results_path} ({len(results['cases'])} cases, {len(results['profiles'])} distinct)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
