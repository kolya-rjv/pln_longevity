"""An `/atlas/rank` response re-valued under a truth-value policy (core/tv_policy.py).

What is switched and what is not
--------------------------------
The chainer finds the routes and the ranker records them: every item of a response carries its counted routes, each with
its ordered links and their truth values (`routes[].evidence[]`), its evidence units, its human nulls and, with a patient,
its safety findings. That record is the input here. Under a policy

* each route's truth value is recomputed from its links (`Policy.route`);
* the read-out rule of the contract is applied again, unchanged, to the new truth values: routes of one sign with disjoint
  evidence units are merged best first (s * c), a route that shares a unit with one already taken being left out
  (`atlas-combine`), the merge being the policy's own (`Policy.revise`); a side's value is the larger of its best single
  route's s * c and the merged conclusion's s * c (`atlas-side-value`); each human null is merged into the protective
  conclusions it shares no unit with (`atlas-revise-nulls`); score = protective value - harmful value (`atlas-score`);
* the items are ordered by that score (ties by name), as the default order is.

Which routes exist, which are counted, which were dropped for a null's study, the sections and what is blocked are the
engine's and do not depend on the policy. Because "best first" is by the policy's own s * c, a policy can take a different
route as a side's best and merge a different set.

This is a Python port of the read-out in atlas_ranking.metta, used ONLY for a non-default policy: the default numbers of a
response are the engine's, untouched. `legacy_parity` says how far the port is from the engine on a given response when the
port is run with the `legacy` policy (the tests and the rank-movement report hold it to float precision).

    block = revalue_response(response, get_policy("beta_variance", k=800))     # pure: the response is not changed
    apply(response, policy)                                                     # what the ranker does for `tv_policy`
    apply(response, policy, load_two_sided())                                   # ... and for `tv_two_sided`

A link whose evidence is a two-arm trial can also be valued from that trial's counts instead of from the note's ratio and
its evidence tier (`tv_two_sided`, `TWO_SIDED_SEMANTICS`, package B6 of the action points). That changes where a link's
two numbers come from, not the quantity they are in and not the read-out.

No engine import: a stored response (a file, an HTTP answer) is enough.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional, Sequence

from core import tv_policy as tvp
from core.study_ids import study_id

__all__ = ["RevalueError", "route_links", "request_policy", "revalue_item", "revalue_response", "apply", "order_change",
           "legacy_parity", "SEMANTICS", "TWO_SIDED_FILE", "TWO_SIDED_SEMANTICS", "load_two_sided", "two_sided_pair",
           "two_sided_rule", "route_links_two_sided"]

SEMANTICS = ("with a non-default `tv_policy` the same recorded routes are valued again in Python under that policy "
             "(core/tv_policy.py) and the contract's read-out rule is applied to the result (core/atlas_tv.py): each item's "
             "`tv_policy` holds its routes' truth values, both sides, the score and the rank under the policy; the "
             "response's `tv_policy` the policy (name, version, k, the \"without\" side), the order under it and how it "
             "differs from the default order. Every other field is the default (legacy) one, unchanged")

_SAFETY_NODE = "PatientSafety"


class RevalueError(ValueError):
    """A recorded route that cannot be valued again (its links are not all in the record)."""


def request_policy(name: str, k: Optional[float] = None, *, leak: Optional[float] = None,
                   hop_discount: Optional[float] = None) -> tvp.Policy:
    """The policy of a request: `k` where the policy takes one, and the engine's own constants where the policy has them
    (lib_pln's Modus Ponens leak as probed, the knowledge base's `(chain-discount)`), so a number here is the engine's."""
    params: dict[str, Any] = {"k": k}
    if name == "libpln" and leak:
        params["leak"] = leak
    if name == "legacy" and hop_discount:
        params["hop_discount"] = hop_discount
    return tvp.get_policy(name, **params)


def route_links(route: dict) -> list[tuple[float, float]]:
    """The route's links in order, each (strength, confidence), from its `evidence`."""
    evidence = route.get("evidence")
    if evidence is None or len(evidence) != int(route.get("hops", len(evidence))):
        raise RevalueError(f"the route {' -> '.join(map(str, route.get('nodes', ())))} does not record all of its links")
    try:
        return [(float(e["strength"]), float(e["confidence"])) for e in evidence]
    except (KeyError, TypeError, ValueError):
        raise RevalueError(f"the route {' -> '.join(map(str, route.get('nodes', ())))} does not record the truth value "
                           f"of each of its links") from None


# ── one item ────────────────────────────────────────────────────────────────────

# ── two-arm trials: the counts behind a link ────────────────────────────────────

TWO_SIDED_FILE = Path(__file__).resolve().parents[2] / "data" / "atlas" / "two_sided_rules.json"

TWO_SIDED_SEMANTICS = (
    "with `tv_two_sided` a link whose trial states both arms (data/atlas/two_sided_rules.json, built by "
    "scripts/atlas/two_sided_rules.py from the study records) is valued from those counts instead of from the note's "
    "ratio and its evidence tier: the strength is the knowledge base's own saturating map of the crude risk ratio of the "
    "two arms, and the confidence is what the two group sizes are worth under the policy's k (c = n / (n + k)). The "
    "quantity and the sign are the knowledge base's, so the score keeps its meaning; what changes is where the two "
    "numbers come from. The route arithmetic, the read-out and which routes exist are untouched, and a link with no such "
    "trial keeps its stored pair")


class TwoSidedTable:
    """The two-arm trials behind the links, keyed by (from, to, sign). Built by scripts/atlas/two_sided_rules.py.

    A record is attached to a route's link only when the endpoints and the sign match AND, where the recorded route names
    its papers, the trial's PMID is one of them: the counts of one trial never land on a link the knowledge base rests on
    another paper for."""

    def __init__(self, data: dict) -> None:
        self.schema = data.get("schema")
        self.constants = data.get("constants") or {}
        self.by_link: dict[tuple, dict] = {}
        for entry in data.get("links") or ():
            self.by_link[(str(entry.get("from")), str(entry.get("to")), str(entry.get("sign")))] = entry

    def __len__(self) -> int:
        return len(self.by_link)

    def get(self, link: dict) -> Optional[dict]:
        """The trial behind this route link, or None."""
        entry = self.by_link.get((str(link.get("from")), str(link.get("to")), str(link.get("sign"))))
        if entry is None:
            return None
        # the engine writes a route's study ids with their scheme (`PMID:10376614`, `CHEMBL13:phase4`), a DrugAge link's
        # papers as `PMID_<number>`, and the table holds the bare PubMed id: one reading for all (core/study_ids.py)
        named = {study_id(p) for key in ("papers", "study") for p in (link.get(key) or ())}
        if named and study_id(entry.get("pmid")) not in named:
            return None
        return entry


def load_two_sided(path: Any = TWO_SIDED_FILE) -> TwoSidedTable:
    """The two-sided rules file as a lookup. Raises `RevalueError` when it is missing: a request that asks for it is
    answered with a failure rather than silently with the stored pairs."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise RevalueError(f"{path} is not there; build it with `python -m scripts.atlas.two_sided_rules build`") from None
    except (OSError, ValueError) as exc:
        raise RevalueError(f"{path} cannot be read: {exc}") from None
    return TwoSidedTable(data)


def two_sided_pair(entry: dict, k: float) -> Optional[tuple[float, float]]:
    """The link's truth value from the trial's two arms, in the knowledge base's own quantity: the strength its crude
    risk ratio maps to, and the confidence the two group sizes are worth under `k`. None when the trial states no ratio
    (a comparison arm with no event)."""
    strength = (entry.get("effect") or {}).get("strength")
    observations = (entry.get("rule") or {}).get("observations") or {}
    n = observations.get("both")
    if strength is None or not n:
        return None
    return (float(strength), tvp.count_to_confidence(float(n), float(k)))


def two_sided_rule(entry: dict, k: float) -> tvp.Rule:
    """The trial as a rule on both sides, in the chainer's quantity: how often the outcome happened with the treatment
    (`u`) and how often without it (`v`), each at the confidence its own group size is worth under `k`.

    This is NOT the knowledge base's quantity: `u` is the frequency of the outcome, so for a drug that works `u` is small,
    while a protective link's stored strength is large. It is what `CTVModusPonensFormula` asks a rule for, and what the
    worked examples and the report hand to it; `/atlas/rank` uses `two_sided_pair` instead, which keeps the score's
    meaning."""
    rule = entry.get("rule") or {}
    with_side, without_side = rule.get("with") or {}, rule.get("without") or {}
    return tvp.Rule(
        with_side=(float(with_side["strength"]), tvp.count_to_confidence(float(with_side["n"]), float(k))),
        without_side=(float(without_side["strength"]), tvp.count_to_confidence(float(without_side["n"]), float(k))),
        source=f"PMID:{entry.get('pmid')} {(entry.get('outcome') or {}).get('name')}",
        detail={"with": {"events": with_side.get("events"), "n": with_side.get("n")},
                "without": {"events": without_side.get("events"), "n": without_side.get("n")}})


def route_links_two_sided(route: dict, table: TwoSidedTable, k: float) -> tuple[list[tuple[float, float]], list[dict]]:
    """The route's links with every one that has a two-arm trial valued from its counts, and one record per link that
    was replaced (for the trace)."""
    links, replaced = [], []
    for i, (link, stored) in enumerate(zip(route.get("evidence") or (), route_links(route))):
        entry = table.get(link)
        pair = two_sided_pair(entry, k) if entry is not None else None
        if pair is None:
            links.append(stored)
            continue
        links.append(pair)
        replaced.append({"hop": i + 1, "from": link.get("from"), "to": link.get("to"), "sign": link.get("sign"),
                         "pmid": entry.get("pmid"), "outcome": (entry.get("outcome") or {}).get("name"),
                         "stored": list(stored), "from_counts": list(pair),
                         "observations": (entry.get("rule") or {}).get("observations")})
    return links, replaced


def _order_key(route: dict) -> tuple:
    return (-route["strength"] * route["confidence"], -route["confidence"], route["hops"], tuple(route["stamp"]))


def _valued(route: dict, policy: tvp.Policy, links: Optional[Sequence[tuple[float, float]]] = None) -> dict:
    v = policy.route(route_links(route) if links is None else links)
    out = {"nodes": list(route["nodes"]), "sign": route["sign"], "kind": route.get("kind"), "hops": int(route["hops"]),
           "stamp": list(route["stamp"]), "units": list(route.get("units") or route["stamp"]),
           "strength": v.strength, "confidence": v.confidence, "value": v.value,
           "default": {"strength": route["strength"], "confidence": route["confidence"]}, "combined": False, "_v": v}
    if v.strength_range is not None:
        out["strength_range"] = list(v.strength_range)
    if v.variance is not None:
        out["variance"] = v.variance
    return out


def _merge(policy: tvp.Policy, ordered: Sequence[dict], values: Sequence[Any]) -> tuple[Any, list[int], list[int]]:
    """`atlas-combine`: the first route, then every later one whose units are disjoint from those taken so far, merged
    with the policy's revision. Returns (the conclusion, its units, the indices taken)."""
    acc, units, used = values[0], list(ordered[0]["units"]), [0]
    for i in range(1, len(ordered)):
        if set(units).isdisjoint(ordered[i]["units"]):
            acc = policy.revise(acc, values[i])
            units = sorted(units + list(ordered[i]["units"]))
            used.append(i)
    return acc, units, used


def _with_nulls(policy: tvp.Policy, acc: Any, units: Sequence[int], nulls: Sequence[dict]) -> tuple[Any, list[str]]:
    """`atlas-revise-nulls`: each null merged into a conclusion it shares no unit with. Returns (conclusion, PMIDs taken)."""
    units, taken = list(units), []
    for null in nulls:
        if set(units).isdisjoint(null["units"]):
            acc = policy.revise(acc, (float(null["strength"]), float(null["confidence"])))
            units = sorted(units + list(null["units"]))
            taken.append(null["pmid"])
    return acc, taken


def _pick(best: float, revised: float, routes: int) -> tuple[float, str]:
    """`atlas-side-value` and which of the two it came from (core/atlas_ranker.py `_side_value`)."""
    value = revised if revised > best else best
    from_revision = abs(value - revised) <= abs(value - best) and routes > 1
    return value, "revision" if from_revision else "best_route"


def _side_number(policy: tvp.Policy, routes: Sequence[dict], strengths: Sequence[float], nulls: Sequence[dict]) -> float:
    """The side's value with the routes' strengths replaced (the ends of a range), by the same read-out."""
    trial = [{**r, "strength": s} for r, s in zip(routes, strengths)]
    ordered = sorted(trial, key=_order_key)
    values = [(r["strength"], r["confidence"]) for r in ordered]
    acc, units, used = _merge(policy, ordered, values)
    best = ordered[0]
    if nulls:
        nb, taken_b = _with_nulls(policy, values[0], best["units"], nulls)
        nr, taken_r = _with_nulls(policy, acc, units, nulls)
        if taken_b or taken_r:
            return _pick(_product(nb), _product(nr), len(used))[0]
    return _pick(best["strength"] * best["confidence"], _product(acc), len(used))[0]


def _product(x: Any) -> float:
    s, c = _pair(x)
    return s * c


def _pair(x: Any) -> tuple[float, float]:
    return x.tv if isinstance(x, tvp.Valuation) else (float(x[0]), float(x[1]))


def _truth(x: Any, **extra: Any) -> dict:
    s, c = _pair(x)
    out = {"strength": s, "confidence": c, "value": s * c, **extra}
    if isinstance(x, tvp.Valuation) and x.strength_range is not None:
        out["strength_range"] = list(x.strength_range)
    return out


def _side(policy: tvp.Policy, routes: list[dict], nulls: Sequence[dict] = ()) -> Optional[dict]:
    """One side under the policy, in the shape of the default side (core/atlas_ranker.py `_side`), plus `value_range`
    when a strength is a range."""
    if not routes:
        return None
    ordered = sorted(routes, key=_order_key)
    values = [r["_v"] for r in ordered]
    acc, units, used = _merge(policy, ordered, values)
    for i in used:
        ordered[i]["combined"] = True
    best = ordered[0]
    sb, cb = best["strength"], best["confidence"]
    sr, cr = _pair(acc)
    value, read_out = _pick(sb * cb, sr * cr, len(used))
    side = {"read_out": read_out,
            "best_route": _truth(values[0], nodes=list(best["nodes"])),
            "revision": _truth(acc, routes=len(used)),
            "supportive_value": value, "supportive_read_out": read_out, "null_revision": None}
    s, c = (sr, cr) if read_out == "revision" else (sb, cb)
    if nulls:
        nb, taken_b = _with_nulls(policy, values[0], best["units"], nulls)
        nr, taken_r = _with_nulls(policy, acc, units, nulls)
        if taken_b or taken_r:
            value, read_out = _pick(_product(nb), _product(nr), len(used))
            side["null_revision"] = {"best_route": _truth(nb, nulls=taken_b), "revision": _truth(nr, nulls=taken_r)}
            side["read_out"] = read_out
            s, c = _pair(nr) if read_out == "revision" else _pair(nb)
    out = {"strength": s, "confidence": c, "value": value, **side}
    if any("strength_range" in r for r in routes):
        lows = [r.get("strength_range", [r["strength"]] * 2)[0] for r in routes]
        highs = [r.get("strength_range", [r["strength"]] * 2)[1] for r in routes]
        out["value_range"] = [_side_number(policy, routes, lows, nulls), _side_number(policy, routes, highs, nulls)]
    return out


def revalue_item(item: dict, policy: tvp.Policy, two_sided: Optional[TwoSidedTable] = None) -> dict:
    """One item of a response under `policy`: its routes' truth values, both sides and the score, from the item's own
    record. The default numbers stand beside each (`default`). With `two_sided`, a link whose two-arm trial is in that
    table is valued from its counts (`TWO_SIDED_SEMANTICS`). Raises `RevalueError` / `tvp.TvPolicyError` when the record
    cannot be valued (the caller reports it per item)."""
    replaced: list[dict] = []

    def links_of(route: dict) -> Optional[list[tuple[float, float]]]:
        if two_sided is None:
            return None
        links, swapped = route_links_two_sided(route, two_sided, policy.k)
        for r in swapped:
            replaced.append({"route": list(route.get("nodes") or ()), **r})
        return links

    disease = [_valued(r, policy, links_of(r)) for r in item.get("routes") or ()]
    animal_block = item.get("animal_lifespan") or {}
    animal = [_valued(r, policy, links_of(r)) for r in animal_block.get("routes") or ()]
    scored_animal = animal if animal_block.get("in_score") else []
    findings = [f for f in item.get("safety") or () if not f.get("superseded")]
    safety = [_valued({"nodes": [item["name"], _SAFETY_NODE], "sign": "Pos", "kind": "safety", "hops": 1,
                       "stamp": list(f["units"]), "units": list(f["units"]), "strength": f["strength"],
                       "confidence": f["confidence"]}, policy, [(float(f["strength"]), float(f["confidence"]))])
              for f in findings]
    nulls = list(item.get("human_nulls") or ())
    protective = _side(policy, [r for r in disease + scored_animal if r["sign"] == "Neg"], nulls)
    harmful = _side(policy, [r for r in disease + scored_animal if r["sign"] == "Pos"] + safety)
    vn = protective["value"] if protective else 0.0
    vp = harmful["value"] if harmful else 0.0
    out: dict = {"policy": policy.label, "score": vn - vp, "rank": 0, "section_rank": 0,
                 "default": {"score": item.get("score"), "rank": item.get("rank"), "section_rank": item.get("section_rank")},
                 "protective": protective, "harmful": harmful,
                 "routes": [_public(r) for r in sorted(disease, key=_order_key)]}
    if "value_range" in (protective or {}) or "value_range" in (harmful or {}):
        pn = (protective or {}).get("value_range") or [vn, vn]
        pp = (harmful or {}).get("value_range") or [vp, vp]
        out["score_range"] = [pn[0] - pp[1], pn[1] - pp[0]]
    if animal:
        out["animal_lifespan"] = {"in_score": bool(animal_block.get("in_score")), "routes": [_public(r) for r in animal]}
    if safety:
        out["safety"] = [_public(r) for r in safety]
    if two_sided is not None:
        out["two_sided"] = {"links_valued_from_counts": len(replaced), "links": replaced}
    return out


def _public(route: dict) -> dict:
    return {k: v for k, v in route.items() if not k.startswith("_")}


# ── a whole response ────────────────────────────────────────────────────────────

def order_change(base: Sequence[str], new: Sequence[str], k: int = 10) -> dict:
    """How `new` differs from `base` (the same names): Kendall tau (None under two names), how many names moved, the
    largest move, and what entered and left the top `k`."""
    pos = {name: i for i, name in enumerate(new)}
    common = [name for name in base if name in pos]
    concordant = discordant = 0
    for i in range(len(common)):
        for j in range(i + 1, len(common)):
            if pos[common[i]] < pos[common[j]]:
                concordant += 1
            else:
                discordant += 1
    pairs = concordant + discordant
    moves = [abs(pos[name] - i) for i, name in enumerate(base) if name in pos]
    top_base, top_new = list(base[:k]), list(new[:k])
    return {"kendall_tau": (concordant - discordant) / pairs if pairs else None, "n": len(common),
            "moved": sum(1 for m in moves if m), "max_rank_change": max(moves, default=0),
            f"top{k}_changed": top_base != top_new,
            f"top{k}_entered": [n for n in top_new if n not in top_base],
            f"top{k}_left": [n for n in top_base if n not in top_new]}


def _rank_group(entries: Sequence[dict], blocks: dict[str, dict], blocked: bool = False) -> list[str]:
    """The group's names by the policy's score (ties by name), ranks written into their blocks."""
    scored = [e for e in entries if "score" in blocks.get(e["name"], {})]
    scored.sort(key=lambda e: (-blocks[e["name"]]["score"], e["name"]))
    within: dict[str, int] = {}
    for rank, e in enumerate(scored, start=1):
        block = blocks[e["name"]]
        section = "blocked" if blocked else e.get("section")
        within[section] = within.get(section, 0) + 1
        block["rank"], block["section_rank"] = rank, within[section]
    return [e["name"] for e in scored]


def revalue_response(response: dict, policy: tvp.Policy, two_sided: Optional[TwoSidedTable] = None) -> dict:
    """The response under `policy`, without changing it: {"policy", "items": {name: block}, "order", "default_order",
    "comparison", "blocked_order" (with a patient), "errors"}. An item whose record cannot be valued is in `errors` and
    in neither order. With `two_sided`, the links whose two-arm trial it holds are valued from those counts
    (`TWO_SIDED_SEMANTICS`) and the result says how many were."""
    policy = tvp.get_policy(policy)
    blocks: dict[str, dict] = {}
    errors: list[dict] = []
    for group in ("items", "blocked"):
        for item in response.get(group) or ():
            try:
                blocks[item["name"]] = revalue_item(item, policy, two_sided)
            except (RevalueError, tvp.TvPolicyError, KeyError, TypeError) as exc:
                blocks[item["name"]] = {"policy": policy.label, "error": f"{exc}"[:300]}
                errors.append({"name": item["name"], "error": f"{exc}"[:300]})
    items = list(response.get("items") or ())
    order = _rank_group(items, blocks)
    default_order = [it["name"] for it in sorted(items, key=lambda it: it.get("rank", 0)) if it["name"] in set(order)]
    out = {"policy": policy.describe(), "items": blocks, "order": order, "default_order": default_order,
           "comparison": order_change(default_order, order), "errors": errors}
    if two_sided is not None:
        valued = [b for b in blocks.values() if b.get("two_sided")]
        out["two_sided"] = {
            "file": str(TWO_SIDED_FILE.name), "schema": two_sided.schema, "trials": len(two_sided),
            "items_with_a_link_from_counts": sum(1 for b in valued if b["two_sided"]["links_valued_from_counts"]),
            "links_valued_from_counts": sum(b["two_sided"]["links_valued_from_counts"] for b in valued),
            "semantics": TWO_SIDED_SEMANTICS}
    if response.get("blocked") is not None:
        out["blocked_order"] = _rank_group(response["blocked"], blocks, blocked=True)
    return out


def apply(response: dict, policy: tvp.Policy, two_sided: Optional[TwoSidedTable] = None) -> dict:
    """Write the policy's result into the response, beside the default one: each item's `tv_policy` (its block), the
    response's `tv_policy` (the policy, the order under it and the comparison) and `engine.tv_policy` (name, version, k
    and the other parameters). Nothing that was there is changed."""
    result = revalue_response(response, policy, two_sided)
    for group in ("items", "blocked"):
        for item in response.get(group) or ():
            item["tv_policy"] = result["items"][item["name"]]
    summary = {k: v for k, v in result.items() if k != "items"}
    summary["default"] = {"name": tvp.DEFAULT_POLICY,
                          "note": "every field outside `tv_policy` is the default policy's, as without the switch"}
    response["tv_policy"] = summary
    response.setdefault("engine", {})["tv_policy"] = result["policy"]
    if isinstance(response.get("semantics"), dict):
        response["semantics"]["tv_policy"] = SEMANTICS
    return response


def legacy_parity(response: dict, hop_discount: Optional[float] = None) -> dict:
    """How far this module's read-out, run with the `legacy` policy, is from the engine's numbers in `response`: the
    largest absolute difference of a route's strength and confidence, of a side's value and of a score, and whether the
    order is the same. `hop_discount` defaults to the response's `engine.discount` (1.0 when the server ran without the
    per-hop discount, PLN_CHAIN_CONFIDENCE=native)."""
    engine = response.get("engine") or {}
    if hop_discount is None:
        hop_discount = 1.0 if engine.get("chain_confidence") == "native" else (engine.get("discount") or tvp.LEGACY_HOP_DISCOUNT)
    result = revalue_response(response, tvp.get_policy("legacy", hop_discount=hop_discount))
    worst = {"route": 0.0, "side": 0.0, "score": 0.0}
    items = list(response.get("items") or ()) + list(response.get("blocked") or ())
    for item in items:
        block = result["items"][item["name"]]
        if "error" in block:
            continue
        worst["score"] = max(worst["score"], abs(block["score"] - item["score"]))
        for side in ("protective", "harmful"):
            if item.get(side) and block.get(side):
                worst["side"] = max(worst["side"], abs(block[side]["value"] - item[side]["value"]))
        for mine in block["routes"] + (block.get("animal_lifespan") or {}).get("routes", []):
            worst["route"] = max(worst["route"], abs(mine["strength"] - mine["default"]["strength"]),
                                 abs(mine["confidence"] - mine["default"]["confidence"]))
    return {"max_abs_difference": worst, "same_order": result["order"] == result["default_order"],
            "items": len(items), "errors": result["errors"], "hop_discount": hop_discount}
