"""The arms compared on each case.

(a) pln       the PLN ranker's own order (items by rank); scores kept for the known-answer checks
(b) atlas_v2  the ALIS atlas v2 investigational key over the same pool and evidence (baseline.py)
(c) random    a floor: the pool in a seeded random order (seed = run seed + case id)
(d) llm       a slot for an LLM-only arm. NOT RUN: no paid calls in this work. Its interface and a
              cost-capped config placeholder exist so it can be wired later; it is off by default
              and refuses to run unless enabled with a positive budget and an implemented client.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

from .baseline import order_investigational
from .common import EVAL_DOCS, stable_int
from .features import Candidate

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
        order = [i["name"] for i in items]
        return ArmResult(self.id, order, order[:10], {i["name"]: i.get("score") for i in items},
                         dropped=[{"name": n["name"], "reason": n.get("reason")} for n in output.get("not_scored", [])])


class AtlasV2Arm(Arm):
    id = "atlas_v2"

    def rank(self, case_id, output, candidates):
        # Ties in the key keep input order. Feed the pool by name, not by the ranker's rank, so the
        # PLN order cannot leak into the baseline through its tie-breaks.
        res = order_investigational([candidates[n].features for n in sorted(candidates)])
        return ArmResult(self.id, res["sorted"], res["kept"], None, res["dropped"],
                         notes=[f"animal-only cap removed {res['capped']}"] if res["capped"] else [],
                         extra={"keys": res["keys"], "capped": res["capped"], "cut": res["cut"]})


class RandomArm(Arm):
    id = "random"

    def __init__(self, seed: int):
        self.seed = seed

    def rank(self, case_id, output, candidates):
        names = sorted(candidates)
        random.Random(stable_int(self.seed, "random-arm", case_id)).shuffle(names)
        return ArmResult(self.id, names, names[:10])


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
        order = [n for n in self.client(self.prompt_payload({"case_id": case_id}, candidates)) if n in candidates]
        return ArmResult(self.id, order, order[:10])
