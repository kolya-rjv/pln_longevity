"""Known-answer checks, stated in advance in docs/atlas_pln/eval/known_answers.json.

Each check takes one arm's result on one case and returns
{"id", "status": "pass" | "fail" | "n/a", "offenders": [...], "detail": str}.
Offenders name the items (and positions) that break the statement, so a failure can be read.
A check that cannot apply is "n/a" with its reason (`reason`), never a pass or a fail.

The checks were written for cardiovascular disease. `area` (the risk area in plain words, None =
cardiovascular disease) applies them to another risk area with their stated meaning and only their
area-neutral parts:
- KA1 names cardiovascular drug classes. Elsewhere "approved" is what the ranker marks approved for
  the area (or an Approved fact for it); the class list is not used. No approved drug in the pool,
  or a list that is the investigational section: n/a.
- KA2: the same reading of "approved". A list that holds no approved drug (the investigational
  section never does once the class list is out) has nothing to rank a null-only compound above: n/a.
- KA3 and KA4 name no disease; an empty list is n/a.
whole_list_ka1 reads KA1 on the ranker's whole list (treatment and investigational together, by
rank), the only list of a sectioned ranker that can hold an approved drug.
"""
from __future__ import annotations

import json
from pathlib import Path

from .arms import ArmResult
from .common import EVAL_DOCS
from .features import Candidate

KNOWN_ANSWERS = EVAL_DOCS / "known_answers.json"


def load_known_answers(path: Path = KNOWN_ANSWERS) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {c["id"]: c for c in data["checks"]}


def _class_of(name: str, cfg: dict) -> str | None:
    key = name.lower().replace("_", "").replace(" ", "")
    for cls, members in cfg.get("approved_classes", {}).items():
        if any(key == m.lower().replace(" ", "") for m in members):
            return cls
    return None


def _approved(c: Candidate | None, name: str, cfg: dict, area: str | None = None) -> bool:
    """Approved for the risk area. The class list names cardiovascular drug classes, so it counts only for
    cardiovascular disease (area None)."""
    return bool(c and c.features.approved) or (area is None and _class_of(name, cfg) is not None)


def check_ka1(arm: ArmResult, cands: dict[str, Candidate], cfg: dict, area: str | None = None) -> dict:
    k = cfg.get("k", 5)
    top = arm.top[:k]
    if arm.extra.get("section") == "investigational":
        return {"id": cfg["id"], "status": "n/a", "offenders": [],
                "detail": "investigational section: approved drugs are listed in the treatment section"}
    if not top:
        return {"id": cfg["id"], "status": "n/a", "offenders": [], "detail": "empty list"}
    hits = [n for n in top if _approved(cands.get(n), n, cfg, area)]
    if hits:
        return {"id": cfg["id"], "status": "pass", "offenders": [],
                "detail": f"approved in top {k}: {', '.join(hits)}"}
    if area is not None and not any(_approved(c, n, cfg, area) for n, c in cands.items()):
        return {"id": cfg["id"], "status": "n/a", "offenders": [],
                "detail": f"no drug approved for {area} in the candidate pool",
                "reason": "no drug approved for the risk area in the candidate pool"}
    return {"id": cfg["id"], "status": "fail",
            "offenders": [{"position": i + 1, "name": n, "approved": False} for i, n in enumerate(top)],
            "detail": (f"no approved cardiovascular drug in the top {k}" if area is None else
                       f"no drug approved for {area} in the top {k}")}


def whole_list_ka1(output: dict, cands: dict[str, Candidate], cfg: dict, area: str | None = None) -> dict:
    """KA1 read on the ranker's whole list: every scored item by rank, treatment and investigational
    together. A sectioned ranker keeps approved drugs out of the compared (investigational) list, where
    KA1 is n/a; this reading asks the same question of the one list that can hold them. PLN ranker only:
    the atlas v2 key and the random arm rank the compared pool, not a whole list."""
    items = sorted(output.get("items") or [], key=lambda i: (i.get("rank", 10**9), i.get("name", "")))
    order = [i["name"] for i in items]
    arm = ArmResult("pln_whole_list", order, order[:10], {i["name"]: i.get("score") for i in items},
                    extra={"section": None})
    return {**with_reason(check_ka1(arm, cands, cfg, area)), "reading": "whole list", "top": order[:cfg.get("k", 5)]}


def check_ka2(arm: ArmResult, cands: dict[str, Candidate], cfg: dict, approved_cfg: dict,
              area: str | None = None) -> dict:
    order = arm.order
    null_only = [(i, n) for i, n in enumerate(order) if cands.get(n) and cands[n].null_only]
    if not null_only:
        return {"id": cfg["id"], "status": "n/a", "offenders": [], "detail": "no null-only compound in this list"}
    if area is not None and not any(_approved(cands.get(m), m, approved_cfg, area) for m in order):
        return {"id": cfg["id"], "status": "n/a", "offenders": [],
                "detail": f"no drug approved for {area} is in this list (approved drugs are in the treatment section), "
                          f"so a null-only compound ({', '.join(n for _, n in null_only)}) has none to be ranked above",
                "reason": "the list holds a null-only compound but no drug approved for the risk area (approved drugs "
                          "are in the treatment section), so there is none for it to be ranked above"}
    offenders = []
    for i, n in null_only:
        below = [m for m in order[i + 1:] if _approved(cands.get(m), m, approved_cfg, area)]
        if below:
            offenders.append({"position": i + 1, "name": n, "above_approved": below})
    return {"id": cfg["id"], "status": "fail" if offenders else "pass", "offenders": offenders,
            "detail": f"null-only: {', '.join(n for _, n in null_only)}"}


def _artefact(c: Candidate, cfg: dict) -> bool:
    if c.name in cfg.get("named", []):
        return True
    return len(c.drugage_pmids) == 1 and not c.human and not c.features.approved


def check_ka3(arm: ArmResult, cands: dict[str, Candidate], cfg: dict, area: str | None = None) -> dict:
    k = cfg.get("k", 10)
    if area is not None and not arm.top:
        return {"id": cfg["id"], "status": "n/a", "offenders": [], "detail": "empty list"}
    offenders = [{"position": i + 1, "name": n, "drugage_papers": cands[n].drugage_pmids}
                 for i, n in enumerate(arm.top[:k]) if n in cands and _artefact(cands[n], cfg)]
    return {"id": cfg["id"], "status": "fail" if offenders else "pass", "offenders": offenders,
            "detail": f"artefacts in pool: {sorted(n for n, c in cands.items() if _artefact(c, cfg))}"}


def _scored_routes(item: dict) -> list[dict]:
    """Routes that carry an item's score: its disease routes, plus the animal lifespan routes to
    Mortality when the ranker says they are in the score. The ranker keeps those under
    item["animal_lifespan"]["routes"] (pln_chat/api.py AtlasAnimalOut), not in item["routes"]."""
    routes = list(item.get("routes") or [])
    animal = item.get("animal_lifespan")
    if isinstance(animal, dict) and (animal.get("in_score") or animal.get("enters_score")):
        routes += [r for r in animal.get("routes") or [] if isinstance(r, dict)]
    return routes


def _score_explains(arm: ArmResult, animal: str, human: str, item: dict | None) -> str | None:
    if not arm.scores or item is None:
        return None
    sa, sh = arm.scores.get(animal), arm.scores.get(human)
    if sa is None or sh is None or not sa > sh:
        return None
    for r in _scored_routes(item):
        lifespan = r.get("nodes", [])[-1:] == ["Mortality"] or any(
            "drugage" in str(e.get("source", "")).lower() or "lifespan" in str(e.get("source", "")).lower()
            for e in r.get("evidence", []) or [])
        if lifespan:
            return (f"score {sa:.3f} > {sh:.3f} via route {' > '.join(r.get('nodes', []))} "
                    f"({r.get('sign')}, s={r.get('strength')}, c={r.get('confidence')})")
    return None


def check_ka4(arm: ArmResult, cands: dict[str, Candidate], cfg: dict) -> dict:
    order = arm.order
    offenders, excused = [], []
    for i, a in enumerate(order):
        ca = cands.get(a)
        if not (ca and ca.animal_only):
            continue
        humans_below = [h for h in order[i + 1:] if cands.get(h) and cands[h].human]
        for h in humans_below:
            why = _score_explains(arm, a, h, ca.item)
            entry = {"position": i + 1, "name": a, "above_human": h, "human_position": order.index(h) + 1}
            if why:
                excused.append({**entry, "excuse": why})
            else:
                if arm.extra.get("keys"):
                    entry["keys"] = {a: arm.extra["keys"].get(a), h: arm.extra["keys"].get(h)}
                offenders.append(entry)
    status = "fail" if offenders else ("pass" if any(cands[n].animal_only for n in order if n in cands) else "n/a")
    out = {"id": cfg["id"], "status": status, "offenders": offenders, "excused": excused,
           "detail": f"{len(offenders)} unexplained, {len(excused)} explained by the score"}
    if status == "n/a":
        out["reason"] = "empty list" if not order else "no animal-only item in this list"
    return out


def with_reason(result: dict) -> dict:
    """An n/a result says why in `reason` (its `detail`, unless the check set one)."""
    if result["status"] == "n/a":
        result.setdefault("reason", result["detail"])
    return result


def run_checks(arm: ArmResult, cands: dict[str, Candidate], ka: dict | None = None,
               area: str | None = None) -> list[dict]:
    """`area`: the risk area in plain words; None = cardiovascular disease, the checks as first stated."""
    ka = ka or load_known_answers()
    return [with_reason(r) for r in (
        check_ka1(arm, cands, ka["KA1_approved_in_top5"], area),
        check_ka2(arm, cands, ka["KA2_null_only_not_above_approved"], ka["KA1_approved_in_top5"], area),
        check_ka3(arm, cands, ka["KA3_drugage_artefact_not_top10"], area),
        check_ka4(arm, cands, ka["KA4_animal_only_not_above_human"]))]
