"""Truth-value policies: one route, valued by several rule sets.

Why this exists
---------------
A link carries a truth value (strength, confidence). The rule sets in play give the same route very different numbers
(call of 2026-12-11; call_transcripts/action_points_2026-12-11.md, package C). The two-link route (0.5, 0.70), (0.5, 0.75)
from a certain premise:

    legacy                    (0.25, 0.4725)      product of strengths; product of confidences x 0.9 per extra hop
    libpln                    (0.26, 0.525)       lib_pln's Modus Ponens, with its 0.02 leak
    uptake_v1                 [0.25, 0.75], 0.525 Khellar Crawford's deduction policy v1, otherwise-rate unknown
    beta_variance, k = 800    (0.50, 0.0135)      Roman Treutlein's variance propagation, "without" side unknown
    beta_variance, k = 1      (0.50, 0.8104)

So the rules are switchable here and compared on real cases, not picked. This module is the arithmetic only: it finds no
route and reads no knowledge base. The chainer keeps finding routes as it does (core/pln_chainer.py); a recorded route is
handed here as its ordered links, each `(strength, confidence)`, and valued under a named policy. Routes that rest on
disjoint evidence units are then combined by the same policy (`combine`). core/atlas_tv.py applies a policy to a whole
`/atlas/rank` response.

What a policy is
----------------
`get_policy(name, ...)` returns an object with

* `route(links, premise=(1.0, 1.0))` -> `Valuation`: the truth value of the route's conclusion, with one record per link
  (`steps`) so a worked example can show every rule application;
* `revise(a, b)` / `combine(parts)` -> `Valuation`: two (or more) conclusions on the same statement from disjoint
  evidence, merged;
* `describe()` -> dict: the policy's name, version, `k`, the "without" side and its other parameters, echoed into every
  output that used it.

Links are magnitudes: a route's sign is the parity of its Neg links, as in the chainer, and no policy changes it.

The policies
------------
`legacy`         s = product of the link strengths; c = product of the confidences x 0.9^(hops - 1). The service's numbers
                 today (core/pln_chainer.py, PLN_CHAIN_CONFIDENCE=legacy). Combine: lib_pln's Truth_Revision, which is what
                 atlas_ranking.metta calls.
`libpln`         lib_pln's `Truth_ModusPonens` as written in vendor/pln_fork/lib_pln_fork.metta, applied link by link:
                 s = f1 f2 + 0.02 (1 - f1), c = c1 c2. Combine: `Truth_Revision` with `Truth_c2w` / `Truth_w2c` (k = 1),
                 through the port in ontology/drugage_fold.py.
`beta_variance`  Roman Treutlein's formulas: github.com/rTreutlein/PeTTaChainer at commit 33cca34,
                 third_party/pln_formulas/metta/truth_values.metta (`CTVModusPonensFormula`, `ideal-mp-confidence`,
                 `ideal-var`, `ideal-conf-from-var`, `merge-stv-fields`). A Python port of the file as read; PeTTaChainer
                 itself was not installed or run. A confidence is a count n = c k / (1 - c); a truth value is a Beta with
                 variance s (1 - s) / (n + 1) (1/12 at c = 0, 0 at c = 1); Modus Ponens propagates the exact variance of
                 u z + v (1 - z) and converts it back to a confidence; revision adds counts.
`uptake_v1`      The deduction policy, version 1, of Khellar Crawford's "Confidence at Uptake" (working draft, section 9):
                 s = a r + (1 - a) q0, an unknown q0 giving the range [a r, a r + 1 - a]; c = c_A c_rule. Combine: the
                 draft's pooling (section 3.8), W = sum of c / (1 - c), f = weighted mean, c = W / (W + 1), a range pooled
                 endpoint by endpoint.
`sampled`        A Monte-Carlo check, not a rule set: every link is drawn from the Beta its (s, c, k) implies, the route's
                 expression u z + v (1 - z) is evaluated per draw, and the mean and variance are reported. The tests use
                 it as ground truth for `beta_variance`.
`pettachainer`   PeTTaChainer itself, not a port: the route is written as rules in the chainer's language and the chainer,
                 in a child process, returns the truth value (core/pettachainer_runtime.py; item F4 of the action
                 points). It needs the optional install of scripts/setup_pettachainer.sh; without it the name is refused
                 with `TvPolicyUnavailable`. It is in `ENGINE_POLICIES`, not in `POLICY_NAMES`: never a default, not
                 offered by the Atlas tab, and loaded only when asked for.

Two parameters are never implicit
---------------------------------
`k`        the count that gives confidence 0.5. lib_pln and "Confidence at Uptake" fix it at 1; PeTTaChainer's default is
           800. For `legacy`, `libpln` and `uptake_v1` it is 1 and cannot be changed; for `beta_variance` and `sampled` it
           is 800 unless given.
`without`  the rule's "without" side, P(B | not A), as `(strength, confidence)`. Most of our links do not have one. The
           default is unknown, `(0.5, 0.0)`: for `beta_variance` a uniform prior (variance 1/12), which pulls a conclusion
           toward 0.5 and its confidence toward 0 as the antecedent weakens; for `uptake_v1` the otherwise-rate q0,
           unknown, which turns the strength into a range. A link that states its own two sides is passed as a `Rule`
           instead of a pair, and its own "without" side is used in place of this default (package B6 of the action
           points: a two-arm trial states both sides with their counts; `data/atlas/two_sided_rules.json` holds them and
           core/atlas_tv.py attaches them to a recorded route).

Nothing here imports an engine (no hyperon, janus, PeTTa, chainer). `pettachainer` is looked up on request in
core/pettachainer_runtime.py, which starts a separate process and imports no engine either.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence, Union

from ontology.drugage_fold import RevisionUndefined, revision as _truth_revision

__all__ = [
    "POLICY_NAMES", "REQUEST_POLICIES", "ENGINE_POLICIES", "DEFAULT_POLICY", "CERTAIN_PREMISE", "UNKNOWN_WITHOUT",
    "LIBPLN_LEAK", "LEGACY_HOP_DISCOUNT", "BETA_VARIANCE_K", "TvPolicyError", "TvPolicyUnavailable", "Valuation", "Rule", "Policy", "LegacyPolicy", "LibPlnPolicy",
    "BetaVariancePolicy", "UptakeV1Policy", "SampledPolicy", "get_policy", "value_route", "combine", "compare",
    "two_sided_count", "confidence_to_count", "count_to_confidence", "libpln_modus_ponens", "libpln_revision",
    "beta_variance",
    "beta_confidence_from_variance", "beta_modus_ponens", "beta_revision", "uptake_deduction", "uptake_pool",
]

POLICY_NAMES = ("legacy", "libpln", "beta_variance", "uptake_v1", "sampled")
#: what `POST /atlas/rank` accepts as `tv_policy`: the deterministic rule sets (`sampled` is a check for Python callers)
REQUEST_POLICIES = ("legacy", "libpln", "beta_variance", "uptake_v1")
#: rule sets that are another engine run in a child process, each behind an optional install. `POST /atlas/rank` accepts
#: them too; they are refused with `TvPolicyUnavailable` (503 `tv_policy_unavailable`) where the engine is not installed,
#: are never a default, and the Atlas tab does not offer them. `pettachainer`: core/pettachainer_runtime.py
ENGINE_POLICIES = ("pettachainer",)
DEFAULT_POLICY = "legacy"

#: a route starts from the intervention applied: (State A) with stv 1.0 1.0 (core/pln_chainer.py)
CERTAIN_PREMISE = (1.0, 1.0)
#: the "without" side our links do not have: unknown
UNKNOWN_WITHOUT = (0.5, 0.0)
#: the constant in lib_pln's Truth_ModusPonens (vendor/pln_fork/lib_pln_fork.metta:184)
LIBPLN_LEAK = 0.02
#: `(chain-discount)` of pln_deduction.metta, per extra hop
LEGACY_HOP_DISCOUNT = 0.9
#: PeTTaChainer's default `evidence_confidence_k` (truth_values.metta:25)
BETA_VARIANCE_K = 800.0
#: `ideal-clip` (truth_values.metta:13): strengths are kept off 0 and 1 where a Beta variance is taken
_CLIP_LO, _CLIP_HI = 0.000001, 0.999999
#: the floor `ideal-conf-from-var` puts under a confidence it derives from a positive variance (truth_values.metta:94)
_CONFIDENCE_FLOOR = 0.000001
_UNIFORM_VARIANCE = 1.0 / 12.0

TV = tuple[float, float]


class TvPolicyError(ValueError):
    """A policy that does not exist, a parameter it does not take, or a truth value it cannot use."""


class TvPolicyUnavailable(TvPolicyError):
    """A policy of `ENGINE_POLICIES` whose engine is not installed here. The message says what to run."""


@dataclass(frozen=True)
class Valuation:
    """A truth value under one policy, with how it was reached."""
    strength: float
    confidence: float
    #: the policy's label, e.g. `legacy`, `beta_variance(k=800)`
    policy: str
    #: the route's links; 0 for a combination
    hops: int = 0
    #: `uptake_v1` only: [lowest, highest] strength when an otherwise-rate is unknown; `strength` is the declared point of it
    strength_range: Optional[tuple[float, float]] = None
    #: `beta_variance` / `sampled`: the variance of the strength
    variance: Optional[float] = None
    #: a route: one record per link, in order (the rule, its inputs, the truth value after it). A combination: one per part
    steps: tuple = ()
    detail: dict = field(default_factory=dict)

    @property
    def tv(self) -> TV:
        return (self.strength, self.confidence)

    @property
    def value(self) -> float:
        """strength x confidence, the ranker's rank-score convention."""
        return self.strength * self.confidence

    def as_dict(self, steps: bool = True) -> dict:
        out: dict = {"strength": self.strength, "confidence": self.confidence, "value": self.value, "policy": self.policy}
        if self.hops:
            out["hops"] = self.hops
        if self.strength_range is not None:
            out["strength_range"] = list(self.strength_range)
        if self.variance is not None:
            out["variance"] = self.variance
        if steps and self.steps:
            out["steps"] = [dict(s) for s in self.steps]
        if self.detail:
            out["detail"] = dict(self.detail)
        return out


@dataclass(frozen=True)
class Rule:
    """A link stated on both sides: how often the consequent holds with the antecedent, and how often without it.

    `with_side` is the link's own truth value, the one every rule set uses. `without_side` is P(B | not A) with the
    confidence its own evidence is worth; None, or a confidence of 0, means the link does not state it and the policy's
    default stands. A rule set that has no "without" side in its formulas (`legacy`, `libpln`) uses `with_side` and
    reports how many two-sided links it ignored.

    Both sides are frequencies of the same consequent, so they are comparable: in a two-arm trial, how many of the
    treated had the outcome and how many of the comparison group did (scripts/atlas/two_sided_rules.py)."""
    with_side: TV
    without_side: Optional[TV] = None
    #: where the two sides come from, e.g. "PMID:1386652 mortality from all causes"
    source: Optional[str] = None
    detail: dict = field(default_factory=dict)

    @property
    def two_sided(self) -> bool:
        """Whether this rule states a "without" side with evidence behind it."""
        return self.without_side is not None and float(self.without_side[1]) > 0.0

    def as_dict(self) -> dict:
        return {"with": list(self.with_side), "without": None if self.without_side is None else list(self.without_side),
                "two_sided": self.two_sided, "source": self.source, **({"detail": self.detail} if self.detail else {})}


TruthLike = Union[Valuation, Rule, Sequence[float], dict]


def _num(x: Any, what: str) -> float:
    try:
        value = float(x)
    except (TypeError, ValueError):
        raise TvPolicyError(f"{what} is not a number: {x!r}") from None
    if not math.isfinite(value):
        raise TvPolicyError(f"{what} is not finite: {x!r}")
    return value


def _tv(x: TruthLike, what: str = "a truth value") -> TV:
    """(strength, confidence) of a Valuation, a Rule (its "with" side), a pair or a {"strength", "confidence"} dict,
    both in [0, 1]."""
    if isinstance(x, Rule):
        s, c = x.with_side
    elif isinstance(x, Valuation):
        s, c = x.strength, x.confidence
    elif isinstance(x, dict):
        if "strength" not in x or "confidence" not in x:
            raise TvPolicyError(f"{what} has no strength / confidence: {x!r}")
        s, c = x["strength"], x["confidence"]
    else:
        try:
            s, c = x
        except (TypeError, ValueError):
            raise TvPolicyError(f"{what} is not a (strength, confidence) pair: {x!r}") from None
    s, c = _num(s, f"the strength of {what}"), _num(c, f"the confidence of {what}")
    if not 0.0 <= s <= 1.0:
        raise TvPolicyError(f"the strength of {what} is outside [0, 1]: {s!r}")
    if not 0.0 <= c <= 1.0:
        raise TvPolicyError(f"the confidence of {what} is outside [0, 1]: {c!r}")
    return s, c


def _range_of(x: TruthLike) -> Optional[tuple[float, float]]:
    if isinstance(x, Valuation):
        return x.strength_range
    if isinstance(x, dict) and x.get("strength_range") is not None:
        lo, hi = x["strength_range"]
        return (float(lo), float(hi))
    return None


def _links(links: Sequence[TruthLike]) -> list[TV]:
    out = [_tv(link, f"link {i}") for i, link in enumerate(links, start=1)]
    if not out:
        raise TvPolicyError("a route has at least one link")
    return out


def _sides(links: Sequence[TruthLike], default: TV) -> list[tuple[TV, TV, Optional[Rule]]]:
    """Each link as ("with" side, "without" side, the Rule it came from or None). A link that is not a `Rule`, or whose
    "without" side has no evidence, takes the policy's `default`."""
    out = []
    for i, link in enumerate(links, start=1):
        with_side = _tv(link, f"link {i}")
        if isinstance(link, Rule) and link.two_sided:
            out.append((with_side, _tv(link.without_side, f"the \"without\" side of link {i}"), link))
        else:
            out.append((with_side, default, link if isinstance(link, Rule) else None))
    if not out:
        raise TvPolicyError("a route has at least one link")
    return out


def two_sided_count(links: Sequence[TruthLike]) -> int:
    """How many of the links state a "without" side of their own."""
    return sum(1 for link in links if isinstance(link, Rule) and link.two_sided)


def _ignored_two_sided(links: Sequence[TruthLike]) -> dict:
    """What a rule set with no "without" side in its formulas leaves unused, so an output says so rather than looking
    as though the two sides were read."""
    n = two_sided_count(links)
    return {"two_sided_links_ignored": n} if n else {}


# ── counts and confidences ──────────────────────────────────────────────────────

def confidence_to_count(c: float, k: float) -> float:
    """n = c k / (1 - c): the evidence count a confidence below 1 stands for (`confidence-to-count`; lib_pln's
    `Truth_c2w` is this at k = 1). A confidence of 1 is a point, not a count."""
    if not c < 1.0:
        raise TvPolicyError("a confidence of 1.0 is a point, not a count")
    return (c * k) / (1.0 - c)


def count_to_confidence(n: float, k: float) -> float:
    """c = n / (n + k): `count-confidence`; lib_pln's `Truth_w2c` at k = 1."""
    return n / (n + k)


# ── lib_pln, as written in vendor/pln_fork/lib_pln_fork.metta ───────────────────

def libpln_modus_ponens(premise: TV, rule: TV, leak: float = LIBPLN_LEAK) -> TV:
    """`Truth_ModusPonens (stv f1 c1) (stv f2 c2)` = (stv (f1 f2 + 0.02 (1 - f1)) (c1 c2)), in the library's expression
    order. The first argument is the premise, the second the implication."""
    f1, c1 = premise
    f2, c2 = rule
    return ((f1 * f2) + (leak * (1 - f1)), c1 * c2)


def libpln_revision(t1: TV, t2: TV) -> TV:
    """`Truth_Revision` with `Truth_c2w` / `Truth_w2c` (k = 1): the port in ontology/drugage_fold.py. Raises
    `TvPolicyError` where the library gives no result (a confidence of 1.0, or no evidence at all)."""
    try:
        return _truth_revision(t1, t2)
    except RevisionUndefined as exc:
        raise TvPolicyError(f"lib_pln's Truth_Revision has no result here: {exc}") from None


# ── Roman Treutlein's formulas (PeTTaChainer 33cca34, truth_values.metta) ────────

def _clip(s: float) -> float:
    return max(_CLIP_LO, min(_CLIP_HI, s))


def beta_variance(s: float, c: float, k: float) -> float:
    """`ideal-var`: the Beta variance of a strength over its evidence count, s (1 - s) / (n + 1) with n = c k / (1 - c).
    No evidence (c <= 0) is the uniform prior, variance 1/12 whatever the strength; a certain value (c >= 1) is a point."""
    if c <= 0.0:
        return _UNIFORM_VARIANCE
    if c >= 1.0:
        return 0.0
    cs = _clip(s)
    return (cs * (1.0 - cs)) / (confidence_to_count(c, k) + 1.0)


def beta_confidence_from_variance(s: float, variance: float, k: float) -> float:
    """`ideal-conf-from-var`: nB = s (1 - s) / min(Var, s (1 - s)) - 1, c = nB / (nB + k), never below 0.000001; a
    variance of zero is a point, confidence 1."""
    if variance <= 0.0:
        return 1.0
    cs = _clip(s)
    maxvar = cs * (1.0 - cs)
    v = min(variance, maxvar)
    n_b = (maxvar / v) - 1.0
    return max(_CONFIDENCE_FLOOR, count_to_confidence(n_b, k))


def beta_modus_ponens(antecedent: TV, with_side: TV, without_side: TV, k: float) -> tuple[float, float, float]:
    """`CTVModusPonensFormula (STV as ac) (CTV (STV bs_a bc_a) (STV bs_na bc_na))` -> (strength, confidence, variance).

    s = u a + v (1 - a);  Var = a^2 Va + (1 - a)^2 Vna + (u - v)^2 Vz + Vz (Va + Vna)  (`ideal-mp-confidence`), the exact
    variance of u z + v (1 - z) for independent u, v, z with those means and variances. Selecting a branch that has no
    evidence gives that branch at confidence 0 (the formula's own guard: an antecedent at strength 1 with an unknown
    "with" side, or at strength 0 with an unknown "without" side)."""
    a, ac = antecedent
    u, cu = with_side
    v, cv = without_side
    if a <= 0.0 and cv <= 0.0:
        return (v, 0.0, _UNIFORM_VARIANCE)
    if a >= 1.0 and cu <= 0.0:
        return (u, 0.0, _UNIFORM_VARIANCE)
    va = beta_variance(u, cu, k)
    vna = beta_variance(v, cv, k)
    vz = beta_variance(a, ac, k)
    s = (u * a) + (v * (1.0 - a))
    variance = ((a * a) * va) + (((1.0 - a) * (1.0 - a)) * vna) + (((u - v) * (u - v)) * vz) + (vz * (va + vna))
    return (s, beta_confidence_from_variance(s, variance, k), variance)


def beta_revision(t1: TV, t2: TV, k: float) -> TV:
    """`merge-stv-fields`: revision adds counts. A certain value stands for unlimited evidence and is left unchanged by
    finite evidence (two certain values average); two values with no evidence average at confidence 0."""
    m1, c1 = t1
    m2, c2 = t2
    if c1 >= 1.0:
        return ((m1 + m2) / 2, 1.0) if c2 >= 1.0 else (m1, c1)
    if c2 >= 1.0:
        return (m2, c2)
    n1 = confidence_to_count(c1, k)
    n2 = confidence_to_count(c2, k)
    n = n1 + n2
    if n <= 0.0:
        return ((m1 + m2) / 2, 0.0)
    return (((m1 * n1) + (m2 * n2)) / n, count_to_confidence(n, k))


# ── "Confidence at Uptake", deduction policy v1 and pooling ─────────────────────

def uptake_deduction(a: Union[float, tuple[float, float]], rule: TV, c_a: float, q0: Optional[float] = None,
                     fidelity: float = 1.0) -> tuple[tuple[float, float], float]:
    """((lowest, highest) s_C, c_C) of one step. s_C = a r + (1 - a) q0; with q0 unknown (None) the conditional-rate range
    [a r, a r + 1 - a]. A range-valued premise read `a` uses the expression's corners. c_C = F_reasoner c_A c_rule, the
    draft's product (F = 1 for a deterministic module)."""
    r, c_rule = rule
    a_lo, a_hi = (a, a) if not isinstance(a, tuple) else a
    q_lo, q_hi = (0.0, 1.0) if q0 is None else (q0, q0)
    corners = [(x * r) + ((1.0 - x) * q) for x in (a_lo, a_hi) for q in (q_lo, q_hi)]
    return (min(corners), max(corners)), (fidelity * c_a) * c_rule


def uptake_pool(parts: Sequence[tuple[tuple[float, float], float]]) -> tuple[tuple[float, float], float]:
    """((f_L, f_U), c) of contributions ((lowest, highest) reading, confidence) on disjoint evidence: w = c / (1 - c),
    W = sum w, f = sum w r / W endpoint by endpoint, c = W / (W + 1) (section 3.8; k = 1). A confidence of 1 has no finite
    weight, and no admitted mass has no strength: both are refused."""
    weights = []
    for (_, _), c in parts:
        if not c < 1.0:
            raise TvPolicyError("Confidence at Uptake pools finite evidence: a confidence of 1.0 has no weight")
        weights.append(c / (1.0 - c))
    total = sum(weights)
    if not total > 0.0:
        raise TvPolicyError("no admitted evidence mass to pool (every confidence is 0)")
    lo = sum(w * r[0] for w, (r, _) in zip(weights, parts)) / total
    hi = sum(w * r[1] for w, (r, _) in zip(weights, parts)) / total
    return (lo, hi), total / (total + 1.0)


# ── the policies ────────────────────────────────────────────────────────────────

class Policy:
    """A named rule set for valuing a route and combining routes on disjoint evidence. Use `get_policy`."""
    name = ""
    version = ""
    source = ""
    #: the k this rule set is defined with when it cannot be changed (None: `k` is a parameter)
    fixed_k: Optional[float] = 1.0
    default_k = 1.0
    #: whether the rule set reads the "without" side of a rule
    uses_without = False
    route_formula = ""
    combine_formula = ""

    def __init__(self, *, k: Optional[float] = None, without: Optional[TruthLike] = None) -> None:
        if k is None:
            self.k = float(self.default_k)
        else:
            self.k = _num(k, "k")
            if not self.k > 0.0:
                raise TvPolicyError(f"k must be positive; got {k!r}")
            if self.fixed_k is not None and self.k != self.fixed_k:
                raise TvPolicyError(f"the {self.name} policy is defined with k = {self.fixed_k:g}; k is a parameter of "
                                    f"beta_variance and sampled only")
        if without is not None and not self.uses_without:
            raise TvPolicyError(f"the {self.name} policy has no \"without\" side to set")
        self.without: TV = _tv(without, "the \"without\" side") if without is not None else UNKNOWN_WITHOUT

    # -- what a caller uses
    @property
    def label(self) -> str:
        """The name, with `k` when it is a parameter: `legacy`, `beta_variance(k=800)`."""
        return self.name if self.fixed_k is not None else f"{self.name}(k={self.k:g})"

    def route(self, links: Sequence[TruthLike], premise: TruthLike = CERTAIN_PREMISE) -> Valuation:
        raise NotImplementedError

    def revise(self, a: TruthLike, b: TruthLike) -> Valuation:
        raise NotImplementedError

    def combine(self, parts: Sequence[TruthLike]) -> Valuation:
        """The parts, which rest on disjoint evidence, merged in the order given (a left fold of `revise`)."""
        if not parts:
            raise TvPolicyError("nothing to combine")
        steps = tuple({"part": i, "strength": _tv(p, f"part {i}")[0], "confidence": _tv(p, f"part {i}")[1]}
                      for i, p in enumerate(parts, start=1))
        acc: TruthLike = parts[0]
        for part in parts[1:]:
            acc = self.revise(acc, part)
        s, c = _tv(acc)
        return Valuation(s, c, self.label, strength_range=_range_of(acc),
                         variance=acc.variance if isinstance(acc, Valuation) else None, steps=steps)

    def describe(self) -> dict:
        """What is echoed into an output that used this policy."""
        out = {"name": self.name, "version": self.version, "label": self.label, "k": self.k,
               "k_is_fixed": self.fixed_k is not None, "source": self.source,
               "formulas": {"route": self.route_formula, "combine": self.combine_formula},
               "without": None, "parameters": self._parameters()}
        if self.uses_without:
            s, c = self.without
            out["without"] = {"strength": s, "confidence": c, "known": c > 0.0,
                              "meaning": "P(conclusion | the premise does not hold): the default, used for every link "
                                         "that does not state its own (a link given as a `Rule` with both sides uses "
                                         "its own, and the step says so)"}
        return out

    def _parameters(self) -> dict:
        return {}

    def __repr__(self) -> str:
        return f"<tv policy {self.label} {self.version}>"


class LegacyPolicy(Policy):
    name = "legacy"
    version = "legacy/1"
    source = "core/pln_chainer.py (PLN_CHAIN_CONFIDENCE=legacy) and atlas_ranking.metta (atlas-combine)"
    route_formula = "s = product of the link strengths; c = product of the link confidences x hop_discount^(hops - 1)"
    combine_formula = "lib_pln Truth_Revision (k = 1): w = c / (1 - c), s = weighted mean, c = W / (W + 1)"

    def __init__(self, *, k: Optional[float] = None, without: Optional[TruthLike] = None,
                 hop_discount: float = LEGACY_HOP_DISCOUNT) -> None:
        super().__init__(k=k, without=without)
        self.hop_discount = _num(hop_discount, "hop_discount")
        if not 0.0 < self.hop_discount <= 1.0:
            raise TvPolicyError(f"hop_discount must be in (0, 1]; got {hop_discount!r}")

    def route(self, links: Sequence[TruthLike], premise: TruthLike = CERTAIN_PREMISE) -> Valuation:
        s, c = _tv(premise, "the premise")
        steps = []
        for hop, (ls, lc) in enumerate(_links(links), start=1):
            s, c = s * ls, c * lc
            steps.append({"hop": hop, "rule": "product", "link": [ls, lc], "strength": s,
                          "confidence": c * (self.hop_discount ** (hop - 1)), "confidence_before_discount": c,
                          "discount": self.hop_discount ** (hop - 1)})
        hops = len(steps)
        return Valuation(s, c * (self.hop_discount ** (hops - 1)), self.label, hops=hops, steps=tuple(steps),
                         detail=_ignored_two_sided(links))

    def revise(self, a: TruthLike, b: TruthLike) -> Valuation:
        s, c = libpln_revision(_tv(a), _tv(b))
        return Valuation(s, c, self.label)

    def _parameters(self) -> dict:
        return {"hop_discount": self.hop_discount}


class LibPlnPolicy(Policy):
    name = "libpln"
    version = "libpln/1"
    source = ("vendor/pln_fork/lib_pln_fork.metta: Truth_ModusPonens, Truth_Revision, Truth_c2w, Truth_w2c (the Revision "
              "port is ontology/drugage_fold.py)")
    route_formula = "Truth_ModusPonens per link: s = f1 f2 + leak (1 - f1), c = c1 c2"
    combine_formula = "Truth_Revision (k = 1): w = c / (1 - c), s = weighted mean, c = max(W / (W + 1), c1, c2)"

    def __init__(self, *, k: Optional[float] = None, without: Optional[TruthLike] = None,
                 leak: float = LIBPLN_LEAK) -> None:
        super().__init__(k=k, without=without)
        self.leak = _num(leak, "leak")
        if not 0.0 <= self.leak < 1.0:
            raise TvPolicyError(f"leak must be in [0, 1); got {leak!r}")

    def route(self, links: Sequence[TruthLike], premise: TruthLike = CERTAIN_PREMISE) -> Valuation:
        tv = _tv(premise, "the premise")
        steps = []
        for hop, link in enumerate(_links(links), start=1):
            before = tv
            tv = libpln_modus_ponens(tv, link, self.leak)
            steps.append({"hop": hop, "rule": "Truth_ModusPonens", "premise": list(before), "link": list(link),
                          "strength": tv[0], "confidence": tv[1]})
        return Valuation(tv[0], tv[1], self.label, hops=len(steps), steps=tuple(steps),
                         detail=_ignored_two_sided(links))

    def revise(self, a: TruthLike, b: TruthLike) -> Valuation:
        s, c = libpln_revision(_tv(a), _tv(b))
        return Valuation(s, c, self.label)

    def _parameters(self) -> dict:
        return {"leak": self.leak}


class BetaVariancePolicy(Policy):
    name = "beta_variance"
    version = "beta_variance/1"
    source = ("github.com/rTreutlein/PeTTaChainer at 33cca34, third_party/pln_formulas/metta/truth_values.metta: "
              "CTVModusPonensFormula, ideal-mp-confidence, ideal-var, ideal-conf-from-var, merge-stv-fields (a Python "
              "port of the file as read; PeTTaChainer itself was not run)")
    fixed_k = None
    default_k = BETA_VARIANCE_K
    uses_without = True
    route_formula = ("per link, with antecedent (a, Vz), the link as the \"with\" side (u, Va) and the \"without\" side "
                     "(v, Vna): s = u a + v (1 - a); Var = a^2 Va + (1 - a)^2 Vna + (u - v)^2 Vz + Vz (Va + Vna); "
                     "c = nB / (nB + k), nB = s (1 - s) / min(Var, s (1 - s)) - 1; the variance of (s, c) is "
                     "s (1 - s) / (n + 1), n = c k / (1 - c), 1/12 at c = 0 and 0 at c = 1")
    combine_formula = "counts add: n = c k / (1 - c), s = count-weighted mean, c = n / (n + k)"

    def route(self, links: Sequence[TruthLike], premise: TruthLike = CERTAIN_PREMISE) -> Valuation:
        tv = _tv(premise, "the premise")
        steps = []
        variance = beta_variance(tv[0], tv[1], self.k)
        two_sided = 0
        for hop, (link, without, rule) in enumerate(_sides(links, self.without), start=1):
            before = tv
            s, c, variance = beta_modus_ponens(tv, link, without, self.k)
            tv = (s, c)
            own = rule is not None and rule.two_sided
            two_sided += int(own)
            steps.append({"hop": hop, "rule": "CTVModusPonensFormula", "antecedent": list(before), "link": list(link),
                          "without": list(without), "without_from_the_link": own,
                          "without_source": rule.source if own else None,
                          "strength": s, "confidence": c, "variance": variance,
                          "variances": {"with": beta_variance(link[0], link[1], self.k),
                                        "without": beta_variance(without[0], without[1], self.k),
                                        "antecedent": beta_variance(before[0], before[1], self.k)}})
        return Valuation(tv[0], tv[1], self.label, hops=len(steps), variance=variance, steps=tuple(steps),
                         detail={"two_sided_links": two_sided})

    def revise(self, a: TruthLike, b: TruthLike) -> Valuation:
        s, c = beta_revision(_tv(a), _tv(b), self.k)
        return Valuation(s, c, self.label, variance=beta_variance(s, c, self.k))


class UptakeV1Policy(Policy):
    name = "uptake_v1"
    version = "uptake_v1/1"
    source = ("Khellar Crawford, \"Confidence at Uptake\" (working draft, the copy read on 2026-12-11): section 9, the "
              "selected deduction policy, version 1; section 3.8, pooling and its interval extension")
    uses_without = True
    route_formula = ("per link: s_C = a r + (1 - a) q0, an unknown q0 giving the range [a r, a r + 1 - a] and a "
                     "range-valued a the expression's corners; c_C = F_reasoner c_A c_rule (F = 1)")
    combine_formula = "w = c / (1 - c), W = sum w, f = sum w r / W (a range endpoint by endpoint), c = W / (W + 1)"
    RANGE_POINTS = ("lower", "upper", "mid")

    def __init__(self, *, k: Optional[float] = None, without: Optional[TruthLike] = None, range_point: str = "lower",
                 fidelity: float = 1.0) -> None:
        super().__init__(k=k, without=without)
        if range_point not in self.RANGE_POINTS:
            raise TvPolicyError(f"range_point is one of {', '.join(self.RANGE_POINTS)}; got {range_point!r}")
        self.range_point = range_point
        self.fidelity = _num(fidelity, "fidelity")
        if not 0.0 <= self.fidelity <= 1.0:
            raise TvPolicyError(f"fidelity must be in [0, 1]; got {fidelity!r}")

    @property
    def q0(self) -> Optional[float]:
        """The otherwise-rate, or None when the "without" side is unknown (confidence 0)."""
        return self.without[0] if self.without[1] > 0.0 else None

    def _point(self, rng: tuple[float, float]) -> float:
        lo, hi = rng
        return lo if self.range_point == "lower" else hi if self.range_point == "upper" else (lo + hi) / 2

    def _valuation(self, rng: tuple[float, float], c: float, **kwargs: Any) -> Valuation:
        return Valuation(self._point(rng), c, self.label, strength_range=None if rng[0] == rng[1] else rng, **kwargs)

    def route(self, links: Sequence[TruthLike], premise: TruthLike = CERTAIN_PREMISE) -> Valuation:
        a, c = _tv(premise, "the premise")
        rng = (a, a)
        steps = []
        two_sided = 0
        for hop, (link, without, rule) in enumerate(_sides(links, self.without), start=1):
            before, c_before = rng, c
            own = rule is not None and rule.two_sided
            two_sided += int(own)
            #: a rule that states its "without" side states this step's otherwise-rate; otherwise q0 is unknown
            q0 = without[0] if own else self.q0
            rng, c = uptake_deduction(rng, link, c, q0, self.fidelity)
            steps.append({"hop": hop, "rule": "deduction policy v1", "premise_read": list(before),
                          "premise_confidence": c_before, "link": list(link), "q0": q0,
                          "q0_from_the_link": own, "q0_source": rule.source if own else None,
                          "strength": self._point(rng), "strength_range": list(rng), "confidence": c})
        return self._valuation(rng, c, hops=len(steps), steps=tuple(steps),
                               detail={"two_sided_links": two_sided})

    def revise(self, a: TruthLike, b: TruthLike) -> Valuation:
        parts = []
        for x in (a, b):
            s, c = _tv(x)
            parts.append((_range_of(x) or (s, s), c))
        rng, c = uptake_pool(parts)
        return self._valuation(rng, c)

    def _parameters(self) -> dict:
        return {"q0": self.q0, "range_point": self.range_point, "fidelity": self.fidelity,
                "note": ("with q0 unknown a multi-link strength is a range; the point used wherever one number is needed "
                         f"is its {self.range_point} end" + (" (q0 = 0: the conclusion holds only through the route)"
                                                             if self.range_point == "lower" else ""))}


class SampledPolicy(Policy):
    """Monte Carlo over the Betas the links imply: the ground truth `beta_variance` is checked against. Slow by design
    (pure Python, `samples` draws per link); not a policy of `POST /atlas/rank`."""
    name = "sampled"
    version = "sampled/1"
    source = ("this module: each link drawn from Beta(s n, (1 - s) n), n = c k / (1 - c) (uniform at c = 0, a point at "
              "c = 1), the route's expression u z + v (1 - z) evaluated per draw")
    fixed_k = None
    default_k = BETA_VARIANCE_K
    uses_without = True
    route_formula = ("mean and variance over the draws of z_i = u_i z_(i-1) + v_i (1 - z_(i-1)); the confidence is read "
                     "from the variance as in beta_variance")
    combine_formula = "as beta_variance: counts add (a revision is not a function of the draws)"
    DEFAULT_SAMPLES = 20_000
    DEFAULT_SEED = 20261211

    def __init__(self, *, k: Optional[float] = None, without: Optional[TruthLike] = None,
                 samples: int = DEFAULT_SAMPLES, seed: int = DEFAULT_SEED) -> None:
        super().__init__(k=k, without=without)
        self.samples = int(samples)
        if self.samples < 2:
            raise TvPolicyError("samples must be at least 2")
        self.seed = int(seed)
        #: (premise, links) -> the valuation: a route is drawn once (the seed fixes the draws, so a repeat is the same)
        self._memo: dict[tuple, Valuation] = {}

    def _draw(self, tv: TV, rng: random.Random):
        """A function that draws one strength from the Beta of (s, c, k)."""
        s, c = tv
        if c >= 1.0:
            return lambda: s
        if c <= 0.0:
            return rng.random            # Beta(1, 1): no evidence is the uniform prior, whatever the strength
        cs = _clip(s)
        n = confidence_to_count(c, self.k)
        alpha, beta = cs * n, (1.0 - cs) * n
        return lambda: rng.betavariate(alpha, beta)

    def route(self, links: Sequence[TruthLike], premise: TruthLike = CERTAIN_PREMISE) -> Valuation:
        start, chain = _tv(premise, "the premise"), _sides(links, self.without)
        key = (start, tuple((w, wo) for w, wo, _ in chain))
        if key in self._memo:
            return self._memo[key]
        rng = random.Random(self.seed)       # the same stream for every route: a run is reproducible
        n = self.samples
        draw_premise = self._draw(start, rng)
        z = [draw_premise() for _ in range(n)]
        steps = []
        mean = variance = 0.0
        two_sided = 0
        for hop, (link, without, rule) in enumerate(chain, start=1):
            own = rule is not None and rule.two_sided
            two_sided += int(own)
            draw_u, draw_v = self._draw(link, rng), self._draw(without, rng)
            for i in range(n):
                zi = z[i]
                z[i] = (draw_u() * zi) + (draw_v() * (1.0 - zi))
            mean = math.fsum(z) / n
            variance = math.fsum((x - mean) * (x - mean) for x in z) / (n - 1)
            steps.append({"hop": hop, "rule": "sample", "link": list(link), "without": list(without),
                          "without_from_the_link": own, "strength": mean, "variance": variance,
                          "confidence": beta_confidence_from_variance(mean, variance, self.k)})
        out = Valuation(mean, beta_confidence_from_variance(mean, variance, self.k), self.label, hops=len(steps),
                        variance=variance, steps=tuple(steps),
                        detail={"samples": n, "seed": self.seed, "standard_error": math.sqrt(variance / n),
                                "two_sided_links": two_sided})
        self._memo[key] = out
        return out

    def revise(self, a: TruthLike, b: TruthLike) -> Valuation:
        s, c = beta_revision(_tv(a), _tv(b), self.k)
        return Valuation(s, c, self.label, variance=beta_variance(s, c, self.k))

    def _parameters(self) -> dict:
        return {"samples": self.samples, "seed": self.seed}


_POLICIES: dict[str, type[Policy]] = {p.name: p for p in (LegacyPolicy, LibPlnPolicy, BetaVariancePolicy, UptakeV1Policy,
                                                         SampledPolicy)}


def get_policy(name: Union[str, Policy] = DEFAULT_POLICY, **params: Any) -> Policy:
    """The policy of that name. `k` and `without` are taken by every policy that has them (a `k` other than 1 for a rule
    set defined at k = 1, or a "without" side for one that has none, is refused, never ignored); the rest are per policy:
    `hop_discount` (legacy), `leak` (libpln), `range_point` and `fidelity` (uptake_v1), `samples` and `seed` (sampled),
    `complete`, `steps` and `home` (pettachainer). A `Policy` is returned as it is."""
    if isinstance(name, Policy):
        if params:
            raise TvPolicyError("a policy object already has its parameters")
        return name
    cls = _POLICIES.get(str(name))
    if cls is None and str(name) == "pettachainer":
        # looked up only when asked for: the module starts PeTTaChainer in a child process and refuses, with what to
        # run, where it is not installed (`TvPolicyUnavailable`)
        from core.pettachainer_runtime import PettaChainerPolicy
        cls = PettaChainerPolicy
    if cls is None:
        raise TvPolicyError(f"unknown truth-value policy {name!r}; the policies are {', '.join(POLICY_NAMES)}, and "
                            f"{', '.join(ENGINE_POLICIES)} where its engine is installed")
    try:
        return cls(**{key: value for key, value in params.items() if value is not None})
    except TypeError:
        raise TvPolicyError(f"the {name} policy does not take one of: {', '.join(sorted(params))}") from None


def value_route(links: Sequence[TruthLike], policy: Union[str, Policy] = DEFAULT_POLICY,
                premise: TruthLike = CERTAIN_PREMISE, **params: Any) -> Valuation:
    """The truth value of one route (its ordered links, each (strength, confidence)) under a policy."""
    return get_policy(policy, **params).route(links, premise)


def combine(parts: Sequence[TruthLike], policy: Union[str, Policy] = DEFAULT_POLICY, **params: Any) -> Valuation:
    """Conclusions on one statement that rest on disjoint evidence units, merged under a policy, in the order given."""
    return get_policy(policy, **params).combine(parts)


def compare(links: Sequence[TruthLike], policies: Optional[Sequence[Union[str, Policy]]] = None,
            premise: TruthLike = CERTAIN_PREMISE) -> dict[str, Valuation]:
    """{policy label: the route's valuation} for a side-by-side table. Default: `legacy`, `libpln`, `uptake_v1`, and
    `beta_variance` at k = 800 and at k = 1."""
    if policies is None:
        policies = [get_policy("legacy"), get_policy("libpln"), get_policy("uptake_v1"),
                    get_policy("beta_variance", k=BETA_VARIANCE_K), get_policy("beta_variance", k=1.0)]
    out: dict[str, Valuation] = {}
    for p in policies:
        policy = get_policy(p)
        out[policy.label] = policy.route(links, premise)
    return out
