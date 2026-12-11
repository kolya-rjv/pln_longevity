"""Recompute the spike's figures from PeTTaChainer's published formulas.

Plain Python, no dependencies. The formulas are the ones in PeTTaChainer's
third_party/pln_formulas/metta/truth_values.metta at commit 33cca34 that the
cases reach: count and confidence, the variance of a strength, modus ponens
over a two-sided rule, revision, the reading of a missing "without" side, and
the reading of a specific estimate under a general one.

Run it after run_cases.sh. It prints each figure next to what the chainer
returned (read from output/k800.txt and output/k1.txt) and exits with an
error if any pair differs by more than 1e-9.

    python3 docs/pettachainer_spike/reference_formulas.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOLERANCE = 1e-9
BAYES_PRIOR_COUNT = 0.2  # set-bayes-prior-count default


def count(conf: float, k: float) -> float:
    """confidence-to-count: the observations a confidence below 1 stands for."""
    return conf * k / (1.0 - conf)


def confidence(n: float, k: float) -> float:
    """count-confidence."""
    return n / (n + k)


def clip(s: float) -> float:
    return max(0.000001, min(0.999999, s))


def variance(s: float, c: float, k: float) -> float:
    """ideal-var: no evidence is the uniform prior, certainty is a point."""
    if c <= 0.0:
        return 1.0 / 12.0
    if c >= 1.0:
        return 0.0
    cs = clip(s)
    return cs * (1.0 - cs) / (count(c, k) + 1.0)


def confidence_from_variance(s: float, var: float, k: float) -> float:
    """ideal-conf-from-var."""
    if var <= 0.0:
        return 1.0
    cs = clip(s)
    maxvar = cs * (1.0 - cs)
    return max(0.000001, confidence(maxvar / min(var, maxvar) - 1.0, k))


def modus_ponens(premise, with_side, without_side, k):
    """CTVModusPonensFormula: premise (s, c) through a rule with both sides."""
    a_s, a_c = premise
    p_s, p_c = with_side
    n_s, n_c = without_side
    if a_s <= 0.0 and n_c <= 0.0:
        return (n_s, 0.0)
    if a_s >= 1.0 and p_c <= 0.0:
        return (p_s, 0.0)
    v_p, v_n, v_a = variance(p_s, p_c, k), variance(n_s, n_c, k), variance(a_s, a_c, k)
    s = p_s * a_s + n_s * (1.0 - a_s)
    var = (a_s * a_s * v_p + (1.0 - a_s) ** 2 * v_n
           + (p_s - n_s) ** 2 * v_a + v_a * (v_p + v_n))
    return (s, confidence_from_variance(s, var, k))


def revise(first, second, k):
    """merge-stv-fields for two values below certainty: counts add."""
    n1, n2 = count(first[1], k), count(second[1], k)
    return ((first[0] * n1 + second[0] * n2) / (n1 + n2), confidence(n1 + n2, k))


def without_side_from_rates(rate_a, rate_b, with_side, k):
    """ImplicationLikelihoodsFormula for a one-sided rule whose rates agree.

    P(B|not A) = (P(B) - P(A) P(B|A)) / (1 - P(A)), at a quarter of the least
    confidence, then read under a prior centred on 0.5 (bayes-shrink). The
    reconciliation step (ConsistentTriple) is left out: it changes nothing
    when the three estimates are within the Frechet bounds, which is asserted.
    """
    (sa, ca), (sb, cb), (sab, cab) = rate_a, rate_b, with_side
    assert sa * sab <= sb and sa + sb - 1.0 <= sa * sab, "rates need reconciling"
    conf = 0.0 if sa >= 1.0 else 0.25 * min(ca, cb, cab)
    if conf <= 0.0:
        return (0.5, 0.0)
    raw = max(0.0, min(1.0, (sb - sa * sab) / (1.0 - sa)))
    n = count(conf, k)
    read = (raw * n + BAYES_PRIOR_COUNT * 0.5) / (n + BAYES_PRIOR_COUNT)
    return (read, conf)


def read_under_prior(specific, general, k):
    """docs/metta/prior_definition.md: a general view is only the centre the
    specific estimate is read under; it adds no evidence."""
    (s, c), (g, cg) = specific, general
    n, ng = count(c, k), count(cg, k)
    a = max(0.0, 1.0 / (1.0 / (ng + 1.0) + 1.0 / (BAYES_PRIOR_COUNT + 1.0)) - 1.0)
    return ((n * s + a * g) / (n + a), c)


def expected(k: float) -> dict[tuple[str, str], tuple[float, float]]:
    certain = (1.0, 1.0)
    unknown = (0.5, 0.0)
    out = {}

    ldl = modus_ponens(certain, (0.5, 0.70), unknown, k)
    out["case1", "LdlLowered"] = ldl
    out["case1", "ChdRiskLowered"] = modus_ponens(ldl, (0.5, 0.75), unknown, k)

    ldl = modus_ponens(certain, (0.5, 0.70), (0.02, 1.0), k)
    out["case2", "LdlLowered"] = ldl
    out["case2", "ChdRiskLowered"] = modus_ponens(ldl, (0.5, 0.75), (0.02, 1.0), k)

    arm = confidence(8901.0, k)
    treated, placebo = (142.0 / 8901.0, arm), (251.0 / 8901.0, arm)
    out["case3", "PrimaryEvent"] = modus_ponens(certain, treated, placebo, k)
    out["case3placebo", "PrimaryEvent"] = modus_ponens((0.0, 1.0), treated, placebo, k)

    out["case4", "ResveratrolExtendsMouseLifespan"] = revise((0.0, 0.90), (0.1304, 0.90), k)

    # checkC: a complete conclusion centres the unknown "without" side at 0.
    ldl = modus_ponens(certain, (0.5, 0.70), (0.0, 0.0), k)
    out["checkC", "ChdRiskLowered"] = modus_ponens(ldl, (0.5, 0.75), (0.0, 0.0), k)

    # checkD: four stored people give P(LdlLowered) = P(ChdRiskLowered) = 1/4.
    rate = (0.25, confidence(4.0, k))
    ldl = modus_ponens(certain, (0.5, 0.70), unknown, k)
    without = without_side_from_rates(rate, rate, (0.5, 0.75), k)
    out["checkD", "ChdRiskLowered"] = modus_ponens(ldl, (0.5, 0.75), without, k)

    # checkE: the premise at (1.0, 0.9).
    ldl = modus_ponens((1.0, 0.9), (0.5, 0.70), unknown, k)
    out["checkE", "ChdRiskLowered"] = modus_ponens(ldl, (0.5, 0.75), unknown, k)

    # checkF: two derived values of one statement revise as stored facts do.
    out["checkF", "Outcome"] = revise(
        modus_ponens(certain, (0.5, 0.70), (0.02, 1.0), k),
        modus_ponens(certain, (0.5, 0.75), (0.02, 1.0), k), k)

    # checkH: a direct rule is more specific than a route from the same
    # premise, so the route's value is only its prior.
    ldl = modus_ponens(certain, (0.5, 0.70), (0.02, 1.0), k)
    route = modus_ponens(ldl, (0.5, 0.75), (0.02, 1.0), k)
    direct = modus_ponens(certain, (0.8, 0.85), (0.02, 1.0), k)
    out["checkH", "ChdRiskLowered"] = read_under_prior(direct, route, k)
    return out


ANSWER = re.compile(r"^\(ANS (\S+) (\S+) \(\(: .*\(STV (\S+) (\S+)\)\)\)\)$")


def chainer_answers(k: int) -> dict[tuple[str, str], tuple[float, float]]:
    found = {}
    for line in (HERE / "output" / f"k{k}.txt").read_text().splitlines():
        match = ANSWER.match(line)
        if match:
            case, label, s, c = match.groups()
            found[case, label] = (float(s), float(c))
    return found


def main() -> int:
    worst = 0.0
    for k in (800, 1):
        got = chainer_answers(k)
        print(f"k = {k}")
        for key, (s, c) in expected(float(k)).items():
            gs, gc = got[key]
            diff = max(abs(s - gs), abs(c - gc))
            worst = max(worst, diff)
            print(f"  {key[0]:13s}{key[1]:32s} formulas ({s:.6f}, {c:.6f})"
                  f"  chainer ({gs:.6f}, {gc:.6f})  diff {diff:.1e}")
    print(f"largest difference: {worst:.1e}")
    return 0 if worst <= TOLERANCE else 1


if __name__ == "__main__":
    sys.exit(main())
