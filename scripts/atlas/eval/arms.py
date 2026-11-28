"""The arms compared on each case.

(a) pln       the PLN ranker's own order (items by rank); scores kept for the known-answer checks.
              Its displayed list leaves out items scored <= 0 (net harmful or no net benefit): they
              are not candidates to recommend; how many were left out is in extra.
(b) atlas_v2  the ALIS atlas v2 investigational key over the same pool and evidence (baseline.py)
(c) random    a floor: the pool in a seeded random order (seed = run seed + case id)

Sections: when the ranker splits its items into `section` "treatment" / "investigational", the arms
compare the investigational section only (PLN: that section by section_rank; atlas v2 and random: the
pool of that section). ALIS's treatments ordering needs per-class openFDA label counts and active-trial
counts that are not in the KB, so the treatment section is recorded, not compared. A mixed list is
never compared with a sectioned one: without sections every arm ranks the whole pool.
(d) llm       a slot for an LLM-only arm. NOT RUN: no paid calls in this work. Its interface and a
              cost-capped config placeholder exist so it can be wired later; it is off by default
              and refuses to run unless enabled with a positive budget and an implemented client.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

from .baseline import MAX_ANIMAL_ONLY, order_investigational
from .common import EVAL_DOCS, stable_int
from .features import Candidate, sections

INVESTIGATIONAL = "investigational"
TREATMENTS_NOT_COMPARED = ("not compared: ALIS orders treatment classes by active-trial and openFDA label counts per "
                           "RxClass class (atlas_v2.py:132-207, baseline.order_treatments); none of those inputs is "
                           "in the KB")


def comparison_pool(output: dict, candidates: dict[str, Candidate]) -> tuple[list[str], str | None]:
    """The names every arm ranks, in name order, and the section they come from (None = mixed list)."""
    sec = sections(output, candidates)
    if sec is None:
        return sorted(candidates), None
    return sorted(n for n in candidates if sec.get(n) == INVESTIGATIONAL), INVESTIGATIONAL


def _positive(score) -> bool:
    try:
        return float(score) > 0
    except (TypeError, ValueError):
        return False

LLM_CONFIG = EVAL_DOCS / "llm_arm.config.json"


@dataclass
class ArmResult:
    arm: str
    order: list[str]                     # full order the arm gives (used for Kendall tau)
    top: list[str]                       # the list a clinician would see (at most 10)
    scores: dict | None = None           # name -> score, when the arm has one
    dropped: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"arm": self.arm, "order": self.order, "top": self.top, "scores": self.scores,
                "dropped": self.dropped, "notes": self.notes, "extra": self.extra}


class Arm:
    id = "arm"
    runs = True

    def rank(self, case_id: str, output: dict, candidates: dict[str, Candidate]) -> ArmResult:
        raise NotImplementedError


class PLNArm(Arm):
    id = "pln"

    def rank(self, case_id, output, candidates):
        items = sorted(output.get("items", []), key=lambda i: i.get("rank", 10**9))
        scores = {i["name"]: i.get("score") for i in items}
        extra: dict = {"section": None}
        if any(i.get("section") for i in items):
            def by_section(sec):
                its = [i for i in items if i.get("section") == sec]
                return [i["name"] for i in sorted(its, key=lambda i: (i.get("section_rank", 10**9), i.get("rank", 10**9)))]
            order = by_section(INVESTIGATIONAL)
            extra.update(section=INVESTIGATIONAL, treatment_section=by_section("treatment"),
                         treatment_comparison=TREATMENTS_NOT_COMPARED)
        else:
            order = [i["name"] for i in items]
        positive = [n for n in order if _positive(scores.get(n))]
        nonpositive = [n for n in order if not _positive(scores.get(n))]
        # The same display rule as atlas v2 (baseline.MAX_ANIMAL_ONLY): at most three animal-only items
        # in the displayed list, so both arms are shown on equal terms. The PLN order itself is unchanged.
        shown, capped, animal = [], [], 0
        for n in positive:
            if candidates.get(n) is not None and candidates[n].animal_only:
                animal += 1
                if animal > MAX_ANIMAL_ONLY:
                    capped.append(n)
                    continue
            shown.append(n)
        extra.update(nonpositive_left_out=nonpositive, n_nonpositive_left_out=len(nonpositive),
                     n_nonpositive_in_top10=sum(1 for n in order[:10] if n in nonpositive),
                     animal_only_capped=capped)
        notes = [f"{len(nonpositive)} item(s) scored <= 0 left out of the displayed list: {', '.join(nonpositive)}"] \
            if nonpositive else []
        if capped:
            notes.append(f"animal-only cap ({MAX_ANIMAL_ONLY}) removed from the displayed list: {', '.join(capped)}")
        return ArmResult(self.id, order, shown[:10], scores,
                         dropped=[{"name": n["name"], "reason": n.get("reason")} for n in output.get("not_scored", [])],
                         notes=notes, extra=extra)


class AtlasV2Arm(Arm):
    id = "atlas_v2"

    def rank(self, case_id, output, candidates):
        # Ties in the key keep input order. Feed the pool by name, not by the ranker's rank, so the
        # PLN order cannot leak into the baseline through its tie-breaks.
        names, section = comparison_pool(output, candidates)
        res = order_investigational([candidates[n].features for n in names])
        return ArmResult(self.id, res["sorted"], res["kept"], None, res["dropped"],
                         notes=[f"animal-only cap removed {res['capped']}"] if res["capped"] else [],
                         extra={"keys": res["keys"], "capped": res["capped"], "cut": res["cut"], "section": section,
                                "treatment_comparison": TREATMENTS_NOT_COMPARED if section else None})


class RandomArm(Arm):
    id = "random"

    def __init__(self, seed: int):
        self.seed = seed

    def rank(self, case_id, output, candidates):
        names, section = comparison_pool(output, candidates)
        random.Random(stable_int(self.seed, "random-arm", case_id)).shuffle(names)
        return ArmResult(self.id, names, names[:10], extra={"section": section})


class ArmDisabled(RuntimeError):
    pass


DEFAULT_LLM_CONFIG = {
    "enabled": False,
    "provider": None,
    "model": None,
    "max_usd_total": 0.0,
    "max_usd_per_case": 0.0,
    "max_calls": 0,
    "temperature": 0,
    "prompt": "Rank these candidate interventions for {disease} in a {sex} patient whose risk is driven by "
              "{mechanisms}. Use only the evidence given. Return the names, best first, as a JSON list.",
    "note": "Placeholder. No paid API call is made by this harness (CONTRACT.md rule 4). To run this arm, an "
            "integrator must implement LLMArm.client, set enabled=true and a positive budget, and get the "
            "owner's sign-off for the spend.",
}


class LLMArm(Arm):
    """Interface: same as every arm; the model sees only the pool's names and the arm-neutral evidence
    text (Candidate.evidence_text), never the other arms' orders or scores."""
    id = "llm"

    def __init__(self, config: dict | None = None, config_path: Path = LLM_CONFIG):
        if config is None and config_path.exists():
            config = json.loads(config_path.read_text(encoding="utf-8"))
        self.config = {**DEFAULT_LLM_CONFIG, **(config or {})}
        self.runs = bool(self.config["enabled"])

    def prompt_payload(self, case: dict, candidates: dict[str, Candidate]) -> dict:
        """What would be sent: the case and the pool with neutral evidence text, in name order."""
        return {"case": {k: case[k] for k in ("sex", "window", "pc_groups", "mechanisms") if k in case},
                "candidates": [{"name": n, "evidence": candidates[n].evidence_text()} for n in sorted(candidates)]}

    def client(self, payload: dict) -> list[str]:  # pragma: no cover - deliberately unimplemented
        raise NotImplementedError("no LLM client in this harness (no paid calls)")

    def rank(self, case_id, output, candidates):
        c = self.config
        if not c["enabled"]:
            raise ArmDisabled("LLM arm is off (llm_arm.config.json: enabled=false)")
        if not (c["max_usd_total"] > 0 and c["max_usd_per_case"] > 0 and c["max_calls"] > 0):
            raise ArmDisabled("LLM arm has no budget (max_usd_total / max_usd_per_case / max_calls)")
        names, _section = comparison_pool(output, candidates)
        subset = {n: candidates[n] for n in names}
        order = [n for n in self.client(self.prompt_payload({"case_id": case_id}, subset)) if n in subset]
        return ArmResult(self.id, order, order[:10])
