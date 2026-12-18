"""PeTTaChainer itself against our Python port of its formulas, on the same routes (item F4 of the action points).

    .venv/bin/python -m scripts.atlas.eval.pettachainer_in_runtime run       # needs PeTTaChainer and our engine
    .venv/bin/python -m scripts.atlas.eval.pettachainer_in_runtime build     # the report from the stored results
    .venv/bin/python -m scripts.atlas.eval.pettachainer_in_runtime build --check

`run` asks both rule sets for the same things at k = 800 and k = 1 and stores every pair of answers in
docs/pettachainer_spike/in_runtime.json:

* the four cases of the spike (docs/pettachainer_spike/RESULTS.md);
* the routes, the revisions and both sides of the rosuvastatin and rapamycin pages, from their recorded responses
  (docs/pln_examples/recorded/), with the answers the pages already hold from the chainer's command line beside them;
* the pages' whole-item cases (every route of a compound in one knowledge base), which is what the chainer does when
  it is NOT asked route by route;
* probes at the edges of the formulas, and random routes and revisions;
* one whole `/atlas/rank` request, through the ranker, under each rule set, with the time it took;
* for that request, every candidate's counted routes given to the chainer as one knowledge base per side, against the
  read-out the policy applies route by route.

`pettachainer` is PeTTaChainer in a child process (pln_chat/core/pettachainer_runtime.py); `beta_variance` is the port
(pln_chat/core/tv_policy.py). `build` writes docs/pettachainer_spike/IN_RUNTIME.md from the stored results and needs
neither engine; no figure in the report is typed.
"""
from __future__ import annotations

import argparse
import datetime
import json
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Optional

REPO = Path(__file__).resolve().parents[3]
for _p in (str(REPO), str(REPO / "pln_chat")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core import atlas_tv  # noqa: E402
from core import pettachainer_runtime as pcr  # noqa: E402
from core import tv_policy as tvp  # noqa: E402
from scripts.atlas.examples import chainer as page_chainer  # noqa: E402
from scripts.atlas.examples.common import CASES, CHAINER_OUTPUT, RECORDED_DIR, REQUEST, SPIKE_OUTPUT  # noqa: E402

OUT_DIR = REPO / "docs" / "pettachainer_spike"
RESULTS = OUT_DIR / "in_runtime.json"
REPORT = OUT_DIR / "IN_RUNTIME.md"
SCHEMA = "pettachainer-in-runtime/1"
K_VALUES = (800, 1)
#: two answers are "the same" when both numbers agree to this many decimals
DECIMALS = 6
TOLERANCE = 0.5 * 10 ** -DECIMALS
RANDOM_SEED = 20261219
RANDOM_ROUTES = 200
RANDOM_REVISIONS = 200
#: the trial whose two arms the rosuvastatin page writes as one two-sided rule
TWO_ARM_PMID = CASES["rosuvastatin"]["count_illustration"]


def _pair(v: Any) -> list[float]:
    s, c = v.tv if isinstance(v, tvp.Valuation) else (v["strength"], v["confidence"]) if isinstance(v, dict) else v
    return [float(s), float(c)]


def _diff(a: Optional[list], b: Optional[list]) -> Optional[float]:
    if a is None or b is None:
        return None
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


class Table:
    """Rows of one comparison: what was asked, and each rule set's answer."""

    def __init__(self) -> None:
        self.rows: list[dict] = []

    def add(self, what: str, k: int, port: Any, chainer: Any, *, group: str = "", saved: Any = None,
            proof: Optional[str] = None, note: str = "") -> dict:
        port_tv = None if port is None else _pair(port)
        chainer_tv = None if chainer is None else _pair(chainer)
        row = {"group": group, "what": what, "k": k, "port": port_tv, "chainer": chainer_tv,
               "difference": _diff(port_tv, chainer_tv)}
        if saved is not None:
            row["saved"] = _pair(saved)
            row["saved_difference"] = _diff(chainer_tv, row["saved"])
        if proof:
            row["proof"] = proof
        if note:
            row["note"] = note
        self.rows.append(row)
        return row


def _saved(answers: dict, k: int, case: str, label: str) -> Optional[dict]:
    try:
        return page_chainer.one(answers, k, case, label)
    except KeyError:
        return None


# ── the spike's four cases ──────────────────────────────────────────────────────

def spike_cases(policies: dict, k: int) -> list[dict]:
    real, port = policies["pettachainer"], policies["beta_variance"]
    saved = page_chainer.read_answers(SPIKE_OUTPUT / f"k{k}.txt")
    answers = {k: saved}
    t = Table()
    one_sided = [(0.5, 0.70), (0.5, 0.75)]
    t.add("Case 1. Two-link route, one-sided rules (0.5, 0.70), (0.5, 0.75)", k, port.route(one_sided),
          real.route(one_sided), saved=_saved(answers, k, "case1", "ChdRiskLowered"), proof=real.route(one_sided).detail["proof"])
    two_sided = [tvp.Rule((0.5, 0.70), (0.02, 1.0)), tvp.Rule((0.5, 0.75), (0.02, 1.0))]
    t.add("Case 2. The same route, \"without\" side (0.02, 1.0) on both rules", k, port.route(two_sided),
          real.route(two_sided), saved=_saved(answers, k, "case2", "ChdRiskLowered"))
    c = tvp.count_to_confidence(8901.0, float(k))
    trial = [tvp.Rule((142.0 / 8901.0, c), (251.0 / 8901.0, c))]
    t.add("Case 3. A two-arm trial as one rule, 142 and 251 of 8,901; premise certain", k, port.route(trial),
          real.route(trial), saved=_saved(answers, k, "case3", "PrimaryEvent"))
    t.add("Case 3, the control group: the same rule, premise certainly false", k, port.route(trial, (0.0, 1.0)),
          real.route(trial, (0.0, 1.0)), saved=_saved(answers, k, "case3placebo", "PrimaryEvent"))
    a, b = (0.0, 0.90), (0.1304, 0.90)
    t.add("Case 4. Revision of (0.0, 0.90) and (0.1304, 0.90)", k, port.revise(a, b), real.revise(a, b),
          saved=_saved(answers, k, "case4", "ResveratrolExtendsMouseLifespan"), proof=real.revise(a, b).detail["proof"])
    return t.rows


# ── the pages ───────────────────────────────────────────────────────────────────

def _route_name(route: dict) -> str:
    return " → ".join(route["nodes"])


def _side_rows(t: Table, k: int, label: str, mine: Optional[dict], theirs: Optional[dict], group: str) -> None:
    """One side of the read-out under both rule sets: its best route, the merged conclusion, the nulls, the side."""
    if mine is None and theirs is None:
        return
    for key, name in (("best_route", "best single route"), ("revision", "routes on disjoint evidence merged")):
        t.add(f"{label}: {name}", k, theirs[key], mine[key], group=group)
    if (mine.get("null_revision") or theirs.get("null_revision")):
        for key in ("best_route", "revision"):
            t.add(f"{label}: {key.replace('_', ' ')} with the human nulls merged in", k, theirs["null_revision"][key],
                  mine["null_revision"][key], group=group)
    t.add(f"{label}: the side as read out ({mine['read_out'].replace('_', ' ')})", k, theirs, mine, group=group,
          note="" if mine["read_out"] == theirs["read_out"] else f"the port reads out {theirs['read_out']}")


def _item_rows(t: Table, k: int, item: dict, policies: dict, group: str, two_sided: Any = None) -> dict:
    """Every route, both sides and the score of one recorded item, under both rule sets."""
    mine = atlas_tv.revalue_item(item, policies["pettachainer"], two_sided)
    theirs = atlas_tv.revalue_item(item, policies["beta_variance"], two_sided)
    their_routes = {tuple(r["nodes"]): r for r in theirs["routes"] + (theirs.get("animal_lifespan") or {}).get("routes", [])}
    for route in mine["routes"] + (mine.get("animal_lifespan") or {}).get("routes", []):
        t.add(f"route {_route_name(route)}", k, their_routes[tuple(route["nodes"])], route, group=group)
    _side_rows(t, k, "protective side", mine["protective"], theirs["protective"], group)
    _side_rows(t, k, "harmful side", mine["harmful"], theirs["harmful"], group)
    return {"k": k, "score": {"port": theirs["score"], "chainer": mine["score"],
                              "difference": abs(theirs["score"] - mine["score"])},
            "links_from_counts": (mine.get("two_sided") or {}).get("links_valued_from_counts")}


def _hop_rows(t: Table, k: int, links: list, policies: dict, names: list[str], group: str, saved: Optional[list] = None) -> None:
    """A route hop by hop: the truth value after each link."""
    mine, theirs = policies["pettachainer"].route(links), policies["beta_variance"].route(links)
    for i, (a, b) in enumerate(zip(mine.steps, theirs.steps)):
        t.add(f"after link {i + 1}, at {names[i + 1]}", k, b, a, group=group, proof=a["proof"],
              saved=None if not saved or saved[i] is None else saved[i])


def whole_item(runtime: pcr.PettaChainerRuntime, routes: list[dict], end: Optional[str] = None,
               facts: Optional[list[tuple[float, float]]] = None) -> dict:
    """Several routes of one compound in ONE knowledge base, as the pages' whole-item cases write them, and the chainer's
    answer for the statement they end at. A node reached with a given direction is one statement; a link between two
    statements is one rule however many routes use it, and two links between the same statements (two papers) are two
    rules; `end` (a node name) makes every route end at one statement, which
    is how our ranker counts a route that ends at a subtype of the disease. Names are generated here."""
    statements: dict[tuple, str] = {}
    rules: dict[tuple, str] = {}
    atoms = ["(: premise (N0) (STV 1.0 1.0))"]

    def statement(node: str, sign: str) -> str:
        return statements.setdefault((node, sign), f"N{len(statements) + 1}")

    last = None
    for route in routes:
        sign, src = "Pos", "N0"
        for i, e in enumerate(route["evidence"]):
            sign = sign if e["sign"] == "Pos" else ("Neg" if sign == "Pos" else "Pos")
            final = i == len(route["evidence"]) - 1
            dst = statement(end if (end and final) else e["to"], "end" if (end and final) else sign)
            key = (src, dst, e.get("evidence_id", (e["from"], e["to"], e["strength"], e["confidence"])))
            if key not in rules:
                rules[key] = f"r{len(rules) + 1}"
                atoms.append(f"(: r{len(rules)} (Implication ({src}) ({dst})) {pcr.format_stv((e['strength'], e['confidence']))})")
            src = dst
        last = src
    answer = runtime.ask(atoms, [f"(: $prf ({last}) $tv)"], steps=page_chainer.QUERY_STEPS)[0]
    return {**answer, "statements": len(statements) + 1, "rules": len(rules)}


def rosuvastatin(policies: dict, k: int, record: dict, table: Any, saved: dict) -> dict:
    item = record["item"]
    t = Table()
    out: dict = {}
    out["item"] = _item_rows(t, k, item, policies, "As the ranker reads the item out")
    by_nodes = {tuple(r["nodes"]): r for r in item["routes"]}
    compound, disease = record["compound"], record["response"]["disease_symbol"]
    ldl = by_nodes[(compound, "Biomarker_LDLCholesterol", "CoronaryHeartDisease")]
    _hop_rows(t, k, atlas_tv.route_links(ldl), policies, ldl["nodes"], "The route through LDL cholesterol, link by link",
              saved=[_saved(saved, k, "rosuLdl", "LDLCholesterolLowered"), _saved(saved, k, "rosuLdl", "CardiovascularDiseaseLowered")])
    walk = record["mechanism_walk"]["links"]
    _hop_rows(t, k, [(l["strength"], l["confidence"]) for l in walk], policies, [compound] + [l["to"] for l in walk],
              "The two links toward a mechanism (they reach no disease)",
              saved=[_saved(saved, k, "rosuHmgcr", "HMGCRLowered"), _saved(saved, k, "rosuHmgcr", "LipidMetabolismLowered")])
    # the trial link and the approval link revised, which the read-out never does (they are one evidence unit)
    trial, approval = by_nodes[(compound, disease)], by_nodes[(compound, "CoronaryHeartDisease")]
    pair = (atlas_tv.route_links(trial)[0], atlas_tv.route_links(approval)[0])
    t.add("the trial link and the approval link revised (our ranker never does: one evidence unit)", k,
          policies["beta_variance"].revise(*pair), policies["pettachainer"].revise(*pair),
          group="Revisions the page shows", saved=_saved(saved, k, "rosuTrialAndApproval", "CardiovascularDiseaseLowered"))
    out["item_from_counts"] = _item_rows(t, k, item, policies, "With `tv_two_sided`: links valued from their trials' counts", table)
    entry = next(e for e in table.by_link.values() if str(e.get("pmid")) == TWO_ARM_PMID)
    rule = atlas_tv.two_sided_rule(entry, float(k))
    out["two_arm"] = {"pmid": TWO_ARM_PMID, "compound": entry["from"], "with": rule.detail["with"], "without": rule.detail["without"]}
    t.add(f"the two-arm trial of the page (PMID {TWO_ARM_PMID}) as one two-sided rule; premise certain", k,
          policies["beta_variance"].route([rule]), policies["pettachainer"].route([rule]),
          group="A two-arm trial as a rule on both sides", saved=_saved(saved, k, "twoArm", "PrimaryEvent"))
    t.add("the same rule, premise certainly false (the control group)", k,
          policies["beta_variance"].route([rule], (0.0, 1.0)), policies["pettachainer"].route([rule], (0.0, 1.0)),
          group="A two-arm trial as a rule on both sides", saved=_saved(saved, k, "twoArmControl", "PrimaryEvent"))
    out["rows"] = t.rows
    # the chainer given the item whole, in one knowledge base
    runtime = policies["pettachainer"].runtime
    ldl_mi = by_nodes[(compound, "Biomarker_LDLCholesterol", "AcuteMyocardialInfarction")]
    whole = []
    for case, what, routes in (("rosuTrialAndRoute", "the trial link and the LDL route", [trial, ldl]),
                               ("rosuTrialAndApproval", "the trial link and the approval link", [trial, approval]),
                               ("rosuAll", "all four counted routes", [trial, approval, ldl, ldl_mi])):
        answer = whole_item(runtime, routes, end=disease)
        page = _saved(saved, k, case, "CardiovascularDiseaseLowered")
        whole.append({"case": case, "what": what, "k": k, "chainer": _pair(answer), "how": answer["how"],
                      "saved": None if page is None else _pair(page),
                      "saved_difference": None if page is None else _diff(_pair(answer), _pair(page))})
    side = atlas_tv.revalue_item(item, policies["pettachainer"])["protective"]
    out["whole_item"] = {"cases": whole, "read_out": _pair(side), "read_out_rule": side["read_out"],
                         "legacy": [item["protective"]["strength"], item["protective"]["confidence"]]}
    return out


def rapamycin(policies: dict, k: int, record: dict, saved: dict) -> dict:
    item = record["item"]
    t = Table()
    out: dict = {"item": _item_rows(t, k, item, policies, "As the ranker reads the item out")}
    route = item["animal_lifespan"]["routes"][0]
    _hop_rows(t, k, atlas_tv.route_links(route), policies, route["nodes"], "The route, link by link",
              saved=[_saved(saved, k, "rapaRoute", s) for s in ("AnimalLifespanRaised", "LifespanRaised", "MortalityLowered")])
    # the fold's protective side (a longer life: the pooled link is written `Neg`, lower mortality), paper by paper
    members = next(it for it in record["fold"]["items"] if it["sign"] == "Neg")["members"]
    parts = [(m["strength"], m["confidence"]) for m in members]
    out["fold_papers"] = len(parts)
    t.add(f"the fold: {len(parts)} papers revised one after another", k, policies["beta_variance"].combine(parts),
          policies["pettachainer"].combine(parts), group="The fold of the DrugAge papers",
          saved=_saved(saved, k, "rapaFold", "AnimalLifespanRaised"))
    complete = tvp.get_policy("pettachainer", k=float(k), complete=True, runtime=policies["pettachainer"].runtime)
    centred = tvp.get_policy("beta_variance", k=float(k), without=(0.0, 0.0))
    links = atlas_tv.route_links(route)
    mine, theirs = complete.route(links), centred.route(links)
    for i, (a, b) in enumerate(zip(mine.steps, theirs.steps)):
        t.add(f"after link {i + 1}, at {route['nodes'][i + 1]}", k, b, a,
              group="The route with every conclusion declared complete (the port: \"without\" side (0.0, 0.0))",
              saved=_saved(saved, k, "rapaRouteComplete", ("AnimalLifespanRaised", "LifespanRaised", "MortalityLowered")[i]))
    out["rows"] = t.rows
    answer = whole_item(policies["pettachainer"].runtime,
                        [{"evidence": [{**route["evidence"][0], "strength": s, "confidence": c, "evidence_id": f"paper{i}"}]
                          + route["evidence"][1:]} for i, (s, c) in enumerate(parts)])
    page = _saved(saved, k, "rapaEndToEnd", "MortalityLowered")
    side = atlas_tv.revalue_item(item, policies["pettachainer"])["protective"]
    out["whole_item"] = {"cases": [{"case": "rapaEndToEnd", "what": f"{len(parts)} rules, one per paper, then the two steps",
                                    "k": k, "chainer": _pair(answer), "how": answer["how"],
                                    "saved": None if page is None else _pair(page),
                                    "saved_difference": None if page is None else _diff(_pair(answer), _pair(page))}],
                         "read_out": _pair(side), "read_out_rule": side["read_out"],
                         "legacy": [item["protective"]["strength"], item["protective"]["confidence"]]}
    return out


# ── probes and random cases ─────────────────────────────────────────────────────

def probes(policies: dict, k: int) -> list[dict]:
    real, port = policies["pettachainer"], policies["beta_variance"]
    t = Table()

    def both(what: str, f: Callable[[Any], tvp.Valuation], group: str) -> None:
        t.add(what, k, f(port), f(real), group=group, proof=f(real).detail.get("proof"))

    for a, b in (((0.3, 1.0), (0.6, 0.9)), ((0.3, 1.0), (0.6, 1.0)), ((0.3, 0.0), (0.6, 0.9)), ((0.3, 0.0), (0.6, 0.0)),
                 ((0.0, 0.9), (1.0, 0.9)), ((0.5, 0.999999), (0.1, 0.5))):
        both(f"revise {a} with {b}", lambda p, a=a, b=b: p.revise(a, b), "Revision")
    routes = (("one certain link (0.6, 1.0)", [(0.6, 1.0)]), ("two certain links", [(0.6, 1.0), (0.5, 1.0)]),
              ("a link at strength 0", [(0.0, 0.9), (0.5, 0.5)]), ("a link at strength 1, twice", [(1.0, 0.65), (1.0, 1.0)]),
              ("a first link with no evidence", [(0.6, 0.0), (0.5, 0.5)]), ("a second link with no evidence", [(0.6, 0.7), (0.5, 0.0)]),
              ("five links", [(0.9, 0.85), (0.8, 0.65), (0.7, 0.9), (0.6, 0.5), (0.5, 0.75)]))
    for name, links in routes:
        both(f"route: {name}", lambda p, links=links: p.route(links), "Routes from a certain premise")
    for premise in ((1.0, 0.9), (0.9, 0.5), (0.0, 1.0), (0.5, 0.0)):
        both(f"premise {premise}, links (0.5, 0.70), (0.5, 0.75)",
             lambda p, premise=premise: p.route([(0.5, 0.70), (0.5, 0.75)], premise), "Routes from another premise")
    both("both sides certain, premise (0.5, 1.0): rule (0.6, 1.0) with, (0.1, 1.0) without",
         lambda p: p.route([tvp.Rule((0.6, 1.0), (0.1, 1.0))], (0.5, 1.0)), "Rules stated on both sides")
    both("one-sided, then two-sided, then one-sided", lambda p: p.route([(0.5, 0.7), tvp.Rule((0.5, 0.75), (0.1, 0.6)), (0.8, 0.5)]),
         "Rules stated on both sides")
    both("a two-sided rule from premise (0.4, 0.5)", lambda p: p.route([tvp.Rule((0.1, 0.9), (0.3, 0.9))], (0.4, 0.5)),
         "Rules stated on both sides")
    stated = tvp.get_policy("pettachainer", k=float(k), without=tvp.UNKNOWN_WITHOUT, runtime=real.runtime)
    t.add("links (0.5, 0.70), (0.5, 0.75) with the \"without\" side written out as (0.5, 0.0)", k,
          port.route([(0.5, 0.70), (0.5, 0.75)]), stated.route([(0.5, 0.70), (0.5, 0.75)]), group="Rules stated on both sides",
          note="the chainer gives a one-sided rule and this two-sided one the same answer")
    return t.rows


def random_cases(policies: dict, k: int) -> dict:
    real, port = policies["pettachainer"], policies["beta_variance"]
    rng = random.Random(RANDOM_SEED + k)
    worst: dict = {"difference": 0.0}
    over = 0

    def note(kind: str, asked: Any, a: tvp.Valuation, b: tvp.Valuation) -> None:
        nonlocal worst, over
        d = _diff(_pair(a), _pair(b))
        over += int(d > TOLERANCE)
        if d > worst["difference"]:
            worst = {"difference": d, "kind": kind, "asked": asked, "chainer": _pair(a), "port": _pair(b)}

    for _ in range(RANDOM_ROUTES):
        links = [(round(rng.random(), 4), round(rng.random(), 4)) for _ in range(rng.randint(1, 4))]
        note("route", links, real.route(links), port.route(links))
    for _ in range(RANDOM_REVISIONS):
        a, b = ((round(rng.random(), 4), round(rng.random() * 0.999, 4)) for _ in range(2))
        note("revision", [a, b], real.revise(a, b), port.revise(a, b))
    return {"k": k, "routes": RANDOM_ROUTES, "revisions": RANDOM_REVISIONS, "seed": RANDOM_SEED + k,
            "over_tolerance": over, "worst": worst}


# ── a whole request, through the ranker ─────────────────────────────────────────

def _block_numbers(block: dict) -> dict[str, list[float]]:
    """Every (strength, confidence) of one item's policy block, by a name that is the same under both rule sets."""
    out: dict[str, list[float]] = {}
    for route in block.get("routes", []) + (block.get("animal_lifespan") or {}).get("routes", []) + block.get("safety", []):
        out["route " + _route_name(route)] = _pair(route)
    for side in ("protective", "harmful"):
        s = block.get(side)
        if not s:
            continue
        out[side] = _pair(s)
        out[f"{side} best route"] = _pair(s["best_route"])
        out[f"{side} revision"] = _pair(s["revision"])
        if s.get("null_revision"):
            out[f"{side} best route with nulls"] = _pair(s["null_revision"]["best_route"])
            out[f"{side} revision with nulls"] = _pair(s["null_revision"]["revision"])
    return out


def whole_request(k: int) -> dict:
    """The page's request, for the whole candidate pool, asked of the ranker once per rule set."""
    from core import atlas_ranker as ar
    out: dict = {"k": k, "request": dict(REQUEST)}
    responses = {}
    for name in ("beta_variance", "pettachainer"):
        began = time.perf_counter()
        responses[name] = ar.rank({**REQUEST, "require_complete": False, "tv_policy": name, "tv_k": float(k)})
        out[f"seconds_{name}"] = time.perf_counter() - began
    port, real = responses["beta_variance"], responses["pettachainer"]
    out["kb_version"] = real["engine"].get("kb_version")
    out["engine_seconds"] = real["engine"]["timing_s"].get("total")
    out["process"] = real["tv_policy"]["policy"]["parameters"]["process"]
    out["items"] = len(real["items"])
    out["errors"] = {"port": len(port["tv_policy"]["errors"]), "chainer": len(real["tv_policy"]["errors"])}
    theirs = {item["name"]: item["tv_policy"] for item in port["items"]}
    compared = routes = over = 0
    worst: dict = {"difference": 0.0}
    score_worst = 0.0
    hops: dict[int, int] = {}
    for item in real["items"]:
        mine, other = item["tv_policy"], theirs[item["name"]]
        if "error" in mine or "error" in other:
            continue
        score_worst = max(score_worst, abs(mine["score"] - other["score"]))
        a, b = _block_numbers(mine), _block_numbers(other)
        for route in mine["routes"] + (mine.get("animal_lifespan") or {}).get("routes", []):
            hops[route["hops"]] = hops.get(route["hops"], 0) + 1
            routes += 1
        for key, value in a.items():
            d = _diff(value, b.get(key))
            compared += 1
            if d is None or d > TOLERANCE:
                over += 1
            if d is not None and d > worst["difference"]:
                worst = {"difference": d, "item": item["name"], "what": key, "chainer": value, "port": b[key]}
    out["whole_items"] = whole_items(real, k)
    out.update(routes=routes, routes_by_links={str(h): n for h, n in sorted(hops.items())}, numbers_compared=compared,
               over_tolerance=over, worst=worst, score_worst=score_worst,
               same_order=real["tv_policy"]["order"] == port["tv_policy"]["order"],
               kendall_tau_to_default=real["tv_policy"]["comparison"]["kendall_tau"],
               first=real["tv_policy"]["order"][:3])
    return out


def _kendall(a: list[str], b: list[str]) -> Optional[float]:
    return atlas_tv.order_change(a, b)["kendall_tau"]


def whole_items(response: dict, k: int) -> dict:
    """Every item of a response with its counted routes of one side in ONE knowledge base, asked of the chainer once,
    against the side the policy's route-by-route read-out gives. This is NOT what the `pettachainer` policy does; it is
    what PeTTaChainer does when the routes are left to it. A side with one route is the same knowledge base either way
    and is not asked again. Human nulls and evidence units are not given to the chainer: it has no notion of either."""
    runtime = pcr.PettaChainerRuntime(float(k), budget_s=0)
    how: dict[str, int] = {}
    same_as_merged: dict[str, int] = {}
    fewer: dict[str, int] = {}
    rows, failed = [], []
    sides_asked = sides_single = 0
    try:
        for item in response["items"]:
            block = item["tv_policy"]
            if "error" in block:
                continue
            scored = list(item.get("routes") or ()) + (list((item.get("animal_lifespan") or {}).get("routes") or ())
                                                       if (item.get("animal_lifespan") or {}).get("in_score") else [])
            values, row = {}, {"name": item["name"], "nulls": len(item.get("human_nulls") or ())}
            for side, sign in (("protective", "Neg"), ("harmful", "Pos")):
                routes = [r for r in scored if r["sign"] == sign]
                read = block.get(side)
                if not routes or read is None:
                    values[side] = (0.0, 0.0)
                    continue
                if len(routes) == 1:
                    sides_single += 1
                    values[side] = (read["value"], read["value"])
                    continue
                try:
                    answer = whole_item(runtime, routes, end="the conclusion")
                except pcr.PettaChainerError as exc:
                    failed.append({"name": item["name"], "side": side, "routes": len(routes), "kind": exc.kind,
                                   "error": str(exc)[:200]})
                    if runtime.failure is not None:
                        runtime.close()
                        runtime = pcr.PettaChainerRuntime(float(k), budget_s=0)
                    values = None
                    break
                sides_asked += 1
                how[answer["how"]] = how.get(answer["how"], 0) + 1
                whole = answer["strength"] * answer["confidence"]
                values[side] = (read["value"], whole)
                merged = read.get("revision") and [read["revision"]["strength"], read["revision"]["confidence"]]
                row[side] = {"routes": len(routes), "rules": answer["rules"], "read_out": [read["strength"], read["confidence"]],
                             "read_out_rule": read["read_out"], "merged": merged, "whole": _pair(answer), "how": answer["how"],
                             "difference": _diff([read["strength"], read["confidence"]], _pair(answer)),
                             "difference_to_merged": _diff(merged, _pair(answer)) if merged else None}
                if merged and row[side]["difference_to_merged"] <= TOLERANCE:
                    same_as_merged[answer["how"]] = same_as_merged.get(answer["how"], 0) + 1
                if merged:                    # our merge counts routes that share an evidence unit (a study) once
                    row[side]["merged_routes"] = read["revision"]["routes"]
                    if read["revision"]["routes"] < len(routes):
                        fewer[answer["how"]] = fewer.get(answer["how"], 0) + 1
            if values is None:
                continue
            row["score_read_out"] = values["protective"][0] - values["harmful"][0]
            row["score_whole"] = values["protective"][1] - values["harmful"][1]
            rows.append(row)
    finally:
        runtime.close()
    asked = [r for r in rows if "protective" in r or "harmful" in r]
    differing = [r for r in asked if any(r[s]["difference"] > TOLERANCE for s in ("protective", "harmful") if s in r)]
    by_read = [r["name"] for r in sorted(rows, key=lambda r: (-r["score_read_out"], r["name"]))]
    by_whole = [r["name"] for r in sorted(rows, key=lambda r: (-r["score_whole"], r["name"]))]
    largest = sorted(differing, key=lambda r: -abs(r["score_whole"] - r["score_read_out"]))[:8]
    return {"k": k, "items": len(rows), "items_with_a_side_of_several_routes": len(asked), "sides_asked": sides_asked,
            "sides_of_one_route": sides_single, "items_that_differ": len(differing), "how": dict(sorted(how.items())),
            "same_as_our_merged_conclusion": dict(sorted(same_as_merged.items())),
            "our_merge_counts_fewer_routes": dict(sorted(fewer.items())),
            "failed": failed, "items_with_nulls_among_those_asked": sum(1 for r in asked if r["nulls"]),
            "kendall_tau": _kendall(by_read, by_whole), "top10_read_out": by_read[:10], "top10_whole": by_whole[:10],
            "largest": largest}


# ── timings ─────────────────────────────────────────────────────────────────────

def timings() -> dict:
    """What the chainer's process costs: a start with its load cache and without, a route and a revision in a fresh
    process, and the same route after the process holds more."""
    out: dict = {}
    with tempfile.TemporaryDirectory(prefix="pettachainer_cold_") as cold:
        with pcr.PettaChainerRuntime(800.0, load_cache=cold, recycle_after=0, budget_s=0) as rt:
            rt.run(["(: premise (S0) (STV 1.0 1.0))"], [])
            out["start_cold_seconds"] = rt.stats["start_seconds"]
    route = ["(: premise (S0) (STV 1.0 1.0))", "(: l1 (Implication (S0) (S1)) (STV 0.5 0.7))",
             "(: l2 (Implication (S1) (S2)) (STV 0.5 0.75))"]
    asks = ["(: $prf (S1) $tv)", "(: $prf (S2) $tv)"]
    revision = ["(: a (S) (STV 0.0 0.9))", "(: b (S) (STV 0.1304 0.9))"]
    with pcr.PettaChainerRuntime(800.0, recycle_after=0, budget_s=0) as rt:
        rt.run(route, asks)
        out["start_warm_seconds"] = rt.stats["start_seconds"]
        growth = []
        for held in range(1, 401):
            began = time.perf_counter()
            rt.run(route, asks)
            spent = time.perf_counter() - began
            if held in (1, 100, 200, 300, 400):
                began = time.perf_counter()
                rt.run(revision, ["(: $prf (S) $tv)"])
                growth.append({"knowledge_bases_held": held, "route_ms": 1000 * spent,
                               "revision_ms": 1000 * (time.perf_counter() - began)})
        out["growth"] = growth
        out["peak_rss_mb_after_400"] = rt.stats["peak_rss_mb"]
    with pcr.PettaChainerRuntime(800.0, budget_s=0) as rt:
        began = time.perf_counter()
        for i in range(300):
            rt.run(route, asks)
        out["recycled_300_routes"] = {"seconds": time.perf_counter() - began, "processes": rt.stats["processes"],
                                      "recycle_after": rt.recycle_after, "start_seconds": rt.stats["start_seconds"]}
        out["peak_rss_mb_recycled"] = rt.stats["peak_rss_mb"]
    return out


# ── run ─────────────────────────────────────────────────────────────────────────

def run(engine: bool = True) -> dict:
    problem = pcr.install_problem()
    if problem:
        raise SystemExit(problem)
    installed = dict(line.split("=", 1) for line in (pcr.default_home() / "INSTALLED").read_text().splitlines() if "=" in line)
    setup = (REPO / "scripts" / "setup_petta.sh").read_text(encoding="utf-8")
    ours = next(line.split("=", 1)[1].strip() for line in setup.splitlines() if line.startswith("PETTA_SHA="))
    results: dict = {"schema": SCHEMA, "run_on": datetime.date.today().isoformat(), "decimals": DECIMALS,
                     "k_values": list(K_VALUES),
                     "pins": pcr.read_pins(), "installed": installed, "service_petta": ours,
                     "defaults": {"call_timeout_s": pcr.CALL_TIMEOUT_S, "start_timeout_s": pcr.START_TIMEOUT_S,
                                  "budget_s": pcr.BUDGET_S, "recycle_after": pcr.RECYCLE_AFTER, "steps": pcr.DEFAULT_STEPS},
                     "spike": [], "rosuvastatin": {}, "rapamycin": {}, "probes": [], "random": [], "request": []}
    records = {name: json.loads((RECORDED_DIR / f"{name}.json").read_text(encoding="utf-8")) for name in ("rosuvastatin", "rapamycin")}
    table = atlas_tv.load_two_sided()
    saved = page_chainer.all_answers(CHAINER_OUTPUT)
    for k in K_VALUES:
        policies = {"pettachainer": tvp.get_policy("pettachainer", k=float(k)),
                    "beta_variance": tvp.get_policy("beta_variance", k=float(k))}
        try:
            results["spike"] += spike_cases(policies, k)
            results["rosuvastatin"][str(k)] = rosuvastatin(policies, k, records["rosuvastatin"], table, saved)
            results["rapamycin"][str(k)] = rapamycin(policies, k, records["rapamycin"], saved)
            results["probes"] += probes(policies, k)
            results["random"].append(random_cases(policies, k))
        finally:
            policies["pettachainer"].close()
    results["timings"] = timings()
    if engine:
        results["request"] = [whole_request(k) for k in K_VALUES]
    else:
        results["request"] = json.loads(RESULTS.read_text(encoding="utf-8"))["request"] if RESULTS.is_file() else []
    return results


def dump(results: dict) -> str:
    return json.dumps(results, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="ask both rule sets and store the answers (needs PeTTaChainer and our engine)")
    r.add_argument("--no-engine", action="store_true", help="skip the whole-request part and keep the stored one")
    b = sub.add_parser("build", help="write IN_RUNTIME.md from the stored answers")
    b.add_argument("--check", action="store_true", help="fail if the committed report is not what the stored answers give")
    args = ap.parse_args(argv)
    if args.command == "run":
        RESULTS.write_text(dump(run(engine=not args.no_engine)), encoding="utf-8")
        print(f"wrote {RESULTS.relative_to(REPO)}")
        return 0
    from scripts.atlas.eval.pettachainer_in_runtime_report import render
    text = render(json.loads(RESULTS.read_text(encoding="utf-8")))
    if args.check:
        if not REPORT.is_file() or REPORT.read_text(encoding="utf-8") != text:
            print(f"{REPORT.relative_to(REPO)} is not what {RESULTS.relative_to(REPO)} gives: run `build`", file=sys.stderr)
            return 1
        print(f"{REPORT.relative_to(REPO)} is up to date")
        return 0
    REPORT.write_text(text, encoding="utf-8")
    print(f"wrote {REPORT.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
