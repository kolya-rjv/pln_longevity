"""Truth-value policies (core/tv_policy.py), the read-out under a policy (core/atlas_tv.py) and the `tv_policy` switch of
POST /atlas/rank.

What is pinned:

* every policy against the reference values of the two-link route (0.5, 0.70), (0.5, 0.75) from a certain premise
  (call_transcripts/action_points_2026-12-11.md, finding 1): legacy (0.25, 0.4725); libpln (0.26, 0.525); uptake_v1
  [0.25, 0.75] at 0.525; beta_variance with the unknown "without" side (0.50, 0.0135) at k = 800 and (0.50, 0.8104) at
  k = 1;
* each port against its source: lib_pln's Modus Ponens and Revision against the vendored library on PeTTa; the
  beta_variance formulas against the cases the file states (no evidence = variance 1/12, a point = 0, the branch guards,
  counts adding); the deduction policy v1 and the pooling against the worked numbers of "Confidence at Uptake";
* the sampling check: `sampled` (Monte Carlo over the Betas the links imply) agrees with `beta_variance` in mean and
  variance, with a known and an unknown "without" side, at k = 800 and k = 1;
* `k` and the "without" side are explicit: echoed by `describe`, and refused where a policy does not take them;
* the read-out port: with the `legacy` policy it reproduces the engine's numbers of the recorded responses to float
  precision, so "legacy" is today's numbers; it does not change the response it reads;
* the switch: a request with no `tv_policy` (or `legacy`) has no policy field anywhere; with one, every default field is
  unchanged and the policy's result stands beside it (items, response, engine, trace); refusals are 422s; the new fields
  are in the request log's allowlist;
* the rank-movement report (scripts/atlas/eval/tv_policy_report.py) on recorded responses: its check row (the port with
  `legacy` is the engine's order), every policy's row, and its refusal of responses that record no link truth values.

    pytest tests/test_tv_policy.py -q
"""
from __future__ import annotations

import asyncio
import copy
import json
import math
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

REPO = Path(__file__).resolve().parent.parent
PLN_CHAT = REPO / "pln_chat"
if str(PLN_CHAT) not in sys.path:
    sys.path.insert(0, str(PLN_CHAT))

from core import atlas_ranker as ar  # noqa: E402
from core import atlas_tv  # noqa: E402
from core import pln_chainer as pc  # noqa: E402
from core import pln_trace  # noqa: E402
from core import tv_policy as tp  # noqa: E402
from core.metta_runtime import PettaRuntime  # noqa: E402
from ontology import drugage_fold  # noqa: E402

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "atlas"
ROWS = FIXTURE / "atlas_drugage_rows.metta"
GOLDEN = FIXTURE / "no_patient_responses_4023917.json"
LABEL = "Cardiovascular disease including congestive cardiac failure"
#: the route of finding 1: rosuvastatin -> LDL cholesterol -> coronary heart disease, the links as stored
ROUTE = [(0.5, 0.70), (0.5, 0.75)]
TOL = 1e-12


def _real_petta_available() -> bool:
    try:
        return PettaRuntime().available() and PettaRuntime().run_program("", ["!(+ 1 2)"]) == [["3"]]
    except Exception:
        return False


REAL_PETTA = _real_petta_available()
requires_petta = pytest.mark.skipif(not REAL_PETTA, reason="PeTTa is not installed here (bash scripts/setup_petta.sh)")


def real_petta(fn):
    return pytest.mark.petta(requires_petta(fn))


def _golden() -> list[dict]:
    """The recorded default responses (no policy existed when they were recorded)."""
    return [json.loads(e["body"]) for e in json.loads(GOLDEN.read_text(encoding="utf-8"))["responses"] if e["status"] == 200]


# ══════════════════════════════ the reference values ════════════════════════════

def test_legacy_is_the_product_with_the_hop_discount():
    v = tp.value_route(ROUTE, "legacy")
    assert v.tv == pytest.approx((0.25, 0.4725), abs=TOL) and v.hops == 2 and v.policy == "legacy"
    assert v.value == pytest.approx(0.25 * 0.4725, abs=TOL)
    three = tp.value_route(ROUTE + [(0.8, 0.9)], "legacy")
    assert three.tv == pytest.approx((0.2, 0.70 * 0.75 * 0.9 * 0.9 ** 2), abs=TOL)
    assert tp.value_route(ROUTE, "legacy", hop_discount=1.0).confidence == pytest.approx(0.525, abs=TOL)


def test_libpln_is_modus_ponens_with_the_leak():
    v = tp.value_route(ROUTE, "libpln")
    assert v.tv == pytest.approx((0.26, 0.525), abs=TOL)
    assert [s["rule"] for s in v.steps] == ["Truth_ModusPonens", "Truth_ModusPonens"]
    assert v.steps[0]["strength"] == pytest.approx(0.5, abs=TOL)        # a certain premise leaks nothing: 0.02 (1 - 1)
    # the library's own probe values (core/pln_chainer.py probe_library)
    assert tp.libpln_modus_ponens((0.5, 0.8), (0.5, 0.8)) == pytest.approx((0.26, 0.64), abs=TOL)
    assert tp.libpln_modus_ponens((0.0, 1.0), (0.0, 1.0)) == pytest.approx((0.02, 1.0), abs=TOL)


def test_uptake_v1_gives_a_range_when_the_otherwise_rate_is_unknown():
    v = tp.value_route(ROUTE, "uptake_v1")
    assert v.strength_range == pytest.approx((0.25, 0.75), abs=TOL) and v.confidence == pytest.approx(0.525, abs=TOL)
    assert v.strength == pytest.approx(0.25, abs=TOL)                   # the declared point: the lower end (q0 = 0)
    assert tp.value_route(ROUTE, "uptake_v1", range_point="upper").strength == pytest.approx(0.75, abs=TOL)
    assert tp.value_route(ROUTE, "uptake_v1", range_point="mid").strength == pytest.approx(0.5, abs=TOL)
    one = tp.value_route(ROUTE[:1], "uptake_v1")                        # a certain premise leaves no not-A case
    assert one.strength_range is None and one.tv == pytest.approx((0.5, 0.70), abs=TOL)
    known = tp.value_route(ROUTE, "uptake_v1", without=(0.1, 1.0))      # a stated otherwise-rate gives a point
    assert known.strength_range is None and known.strength == pytest.approx(0.5 * 0.5 + 0.5 * 0.1, abs=TOL)


def test_beta_variance_with_the_unknown_without_side():
    at_800 = tp.value_route(ROUTE, "beta_variance")
    assert at_800.strength == pytest.approx(0.50, abs=TOL) and at_800.confidence == pytest.approx(0.0135, abs=5e-5)
    assert at_800.policy == "beta_variance(k=800)"
    at_1 = tp.value_route(ROUTE, "beta_variance", k=1)
    assert at_1.strength == pytest.approx(0.50, abs=TOL) and at_1.confidence == pytest.approx(0.8104, abs=5e-5)
    # the arithmetic of the k = 1 row, by hand: Va = 0.25 / 4, Vna = 1/12, Vz = 0.25 / (7/3 + 1)
    variance = 0.25 * 0.0625 + 0.25 / 12 + 0.075 * (0.0625 + 1 / 12)
    assert at_1.variance == pytest.approx(variance, abs=TOL)
    assert at_1.confidence == pytest.approx((0.25 / variance - 1) / (0.25 / variance), abs=TOL)


def test_the_side_by_side_table_of_finding_1():
    table = tp.compare(ROUTE)
    assert list(table) == ["legacy", "libpln", "uptake_v1", "beta_variance(k=800)", "beta_variance(k=1)"]
    # the table as the action points print it, to two decimals (0.525 prints as 0.53 there)
    printed = {"legacy": (0.25, 0.47), "libpln": (0.26, 0.53), "uptake_v1": (0.25, 0.53),
               "beta_variance(k=800)": (0.50, 0.01), "beta_variance(k=1)": (0.50, 0.81)}
    for label, v in table.items():
        assert v.tv == pytest.approx(printed[label], abs=0.0051), label
    assert table["uptake_v1"].strength_range == pytest.approx((0.25, 0.75), abs=TOL)


def test_a_single_link_from_a_certain_premise_is_the_link_under_every_policy():
    for link in ((0.6, 0.85), (0.3, 0.5), (0.9, 0.35)):
        for label, v in tp.compare([link]).items():
            assert v.tv == pytest.approx(link, abs=1e-9), label
        assert tp.value_route([link], "sampled", samples=20_000).strength == pytest.approx(link[0], abs=0.02)


# ══════════════════════════════ each port against its source ════════════════════

@real_petta
def test_the_libpln_port_is_the_vendored_library_on_petta():
    """Truth_ModusPonens and Truth_Revision as the library evaluates them, against the Python port."""
    pairs = [((1.0, 1.0), (0.5, 0.7)), ((0.5, 0.7), (0.5, 0.75)), ((0.26, 0.525), (0.9, 0.65)), ((0.0, 0.4), (1.0, 0.999))]
    calls = [f"!(Truth_ModusPonens (stv {pc.fnum(a[0])} {pc.fnum(a[1])}) (stv {pc.fnum(b[0])} {pc.fnum(b[1])}))" for a, b in pairs]
    calls += [f"!(Truth_Revision (stv {pc.fnum(a[0])} {pc.fnum(a[1])}) (stv {pc.fnum(b[0])} {pc.fnum(b[1])}))"
              for a, b in pairs if a[1] < 1.0]
    out = PettaRuntime().run_program(pc.library_text(), calls)
    got = [pc._stv_of(o[0]) for o in out]
    assert got[:len(pairs)] == [pytest.approx(tp.libpln_modus_ponens(a, b), abs=TOL) for a, b in pairs]
    assert got[len(pairs):] == [pytest.approx(tp.libpln_revision(a, b), abs=TOL) for a, b in pairs if a[1] < 1.0]
    # the route is the fold of the library's Modus Ponens
    expr = "(stv 1.0 1.0)"
    for s, c in ROUTE:
        expr = f"(Truth_ModusPonens {expr} (stv {pc.fnum(s)} {pc.fnum(c)}))"
    (folded,) = PettaRuntime().run_program(pc.library_text(), ["!" + expr])
    assert pc._stv_of(folded[0]) == pytest.approx(tp.value_route(ROUTE, "libpln").tv, abs=TOL)


def test_libpln_and_legacy_combine_with_the_library_s_revision():
    a, b = (0.6, 0.85), (0.45, 0.12)
    expected = drugage_fold.revision(a, b)
    assert tp.combine([a, b], "libpln").tv == expected and tp.combine([a, b], "legacy").tv == expected
    assert tp.combine([a], "legacy").tv == a
    with pytest.raises(tp.TvPolicyError, match="no result"):          # the library gives none at c = 1
        tp.combine([(0.5, 1.0), (0.5, 0.5)], "libpln")


def test_beta_variance_counts_and_variances_are_the_file_s():
    k = 800.0
    assert tp.confidence_to_count(0.5, k) == pytest.approx(800.0) and tp.count_to_confidence(800.0, k) == pytest.approx(0.5)
    # action points, finding 2: a 60-mouse cohort is 0.98 at k = 1 and 0.07 at k = 800
    assert tp.count_to_confidence(60, 1) == pytest.approx(0.98, abs=0.005)
    assert tp.count_to_confidence(60, 800) == pytest.approx(0.07, abs=0.005)
    assert tp.beta_variance(0.3, 0.0, k) == pytest.approx(1 / 12)      # no evidence: the uniform prior, whatever s
    assert tp.beta_variance(0.3, 1.0, k) == 0.0                        # a certain value is a point
    n = tp.confidence_to_count(0.7, k)
    assert tp.beta_variance(0.5, 0.7, k) == pytest.approx(0.25 / (n + 1))
    assert tp.beta_confidence_from_variance(0.5, 0.25 / (n + 1), k) == pytest.approx(0.7)       # and back
    assert tp.beta_confidence_from_variance(0.5, 0.0, k) == 1.0
    assert tp.beta_confidence_from_variance(0.5, 99.0, k) == pytest.approx(1e-6)   # clamped to s (1 - s), floored


def test_beta_variance_modus_ponens_is_the_formula_and_its_guards():
    k = 1.0
    s, c, var = tp.beta_modus_ponens((0.8, 0.9), (0.9, 0.9), (0.1, 0.5), k)
    va, vna, vz = tp.beta_variance(0.9, 0.9, k), tp.beta_variance(0.1, 0.5, k), tp.beta_variance(0.8, 0.9, k)
    assert s == pytest.approx(0.9 * 0.8 + 0.1 * 0.2)
    assert var == pytest.approx(0.64 * va + 0.04 * vna + 0.64 * vz + vz * (va + vna))
    assert c == pytest.approx(tp.beta_confidence_from_variance(s, var, k))
    # selecting a branch with no evidence gives that branch, unconfirmed
    assert tp.beta_modus_ponens((1.0, 1.0), (0.7, 0.0), (0.5, 0.0), k)[:2] == (0.7, 0.0)
    assert tp.beta_modus_ponens((0.0, 1.0), (0.7, 0.6), (0.5, 0.0), k)[:2] == (0.5, 0.0)
    # a certain premise and a stated link: the link, whatever the "without" side
    assert tp.beta_modus_ponens((1.0, 1.0), (0.7, 0.6), (0.5, 0.0), 800.0)[:2] == pytest.approx((0.7, 0.6))


def test_beta_variance_revision_adds_counts():
    k = 800.0
    a, b = (0.5, tp.count_to_confidence(10, k)), (1.0, tp.count_to_confidence(30, k))
    s, c = tp.beta_revision(a, b, k)
    assert s == pytest.approx((0.5 * 10 + 1.0 * 30) / 40) and c == pytest.approx(tp.count_to_confidence(40, k))
    assert tp.beta_revision((0.2, 1.0), (0.9, 0.5), k) == (0.2, 1.0)           # a certain value is left unchanged
    assert tp.beta_revision((0.2, 1.0), (0.4, 1.0), k) == pytest.approx((0.3, 1.0))
    assert tp.beta_revision((0.2, 0.0), (0.4, 0.0), k) == pytest.approx((0.3, 0.0))
    # at k = 1 adding counts is lib_pln's Truth_Revision
    x, y = (0.6, 0.85), (0.45, 0.12)
    assert tp.beta_revision(x, y, 1.0) == pytest.approx(drugage_fold.revision(x, y), abs=TOL)
    assert tp.combine([x, y], "beta_variance", k=1).tv == pytest.approx(tp.combine([x, y], "libpln").tv, abs=TOL)
    # ... and k cancels in a revision: n1 + n2 over n1 + n2 + k is (w1 + w2) / (w1 + w2 + 1) for every k
    assert tp.combine([x, y], "beta_variance").tv == pytest.approx(tp.combine([x, y], "libpln").tv, abs=TOL)


def test_uptake_v1_reproduces_the_draft_s_worked_chain():
    """"Confidence at Uptake", section 9: a = 0.8, r = 0.9, q0 = 0.1, c_A = 0.8, c_rule = 0.9 gives s_C = 0.74,
    c_C = 0.72, W_C = 18/7; a next rule 0.8 / 0.05 / 0.8 gives s_D = 0.605, c_D = 0.576; with the first otherwise-rate
    unknown the first reading is [0.72, 0.92]."""
    (lo, hi), c = tp.uptake_deduction(0.8, (0.9, 0.9), 0.8, 0.1)
    assert (lo, hi, c) == pytest.approx((0.74, 0.74, 0.72))
    assert c / (1 - c) == pytest.approx(18 / 7)
    (lo, hi), c = tp.uptake_deduction(0.74, (0.8, 0.8), 0.72, 0.05)
    assert (lo, hi, c) == pytest.approx((0.605, 0.605, 0.576)) and c / (1 - c) == pytest.approx(72 / 53)
    assert tp.uptake_deduction(0.8, (0.9, 0.9), 0.8, None)[0] == pytest.approx((0.72, 0.92))
    # the same through the policy, the premise carrying the read 0.8 at confidence 0.8
    v = tp.get_policy("uptake_v1", without=(0.1, 1.0)).route([(0.9, 0.9)], premise=(0.8, 0.8))
    assert v.tv == pytest.approx((0.74, 0.72))
    # a range-valued premise read uses the expression's corners
    assert tp.uptake_deduction((0.72, 0.92), (0.8, 0.8), 0.72, None)[0] == pytest.approx((0.72 * 0.8, 1 - 0.72 * 0.2))


def test_uptake_v1_pooling_is_the_draft_s():
    """Section 3.9: two independent records of weight 0.8281 at 0.85 and 0.10 give W = 1.6562, f = 0.475,
    c = 0.6235223251; a third at r = 0.95, w = 0.9801 gives W = 2.6363, f = 0.651591, c = 0.724995."""
    c1 = 0.8281 / 1.8281
    (lo, hi), c = tp.uptake_pool([((0.85, 0.85), c1), ((0.10, 0.10), c1)])
    assert (lo, hi) == pytest.approx((0.475, 0.475)) and c == pytest.approx(0.6235223251, abs=1e-9)
    (lo, hi), c = tp.uptake_pool([((0.85, 0.85), c1), ((0.10, 0.10), c1), ((0.95, 0.95), 0.9801 / 1.9801)])
    assert lo == pytest.approx(0.651591, abs=1e-6) and c == pytest.approx(0.724995, abs=1e-6)
    # a range is pooled endpoint by endpoint, with the same weights
    (lo, hi), c = tp.uptake_pool([((0.25, 0.75), 0.5), ((0.6, 0.6), 0.5)])
    assert (lo, hi, c) == pytest.approx((0.425, 0.675, 2 / 3))
    merged = tp.get_policy("uptake_v1").combine([tp.value_route(ROUTE, "uptake_v1"), (0.6, 0.85)])
    assert merged.strength_range is not None and merged.strength == pytest.approx(merged.strength_range[0])
    with pytest.raises(tp.TvPolicyError):
        tp.uptake_pool([((0.5, 0.5), 1.0), ((0.5, 0.5), 0.5)])


# ══════════════════════════════ the sampling check ══════════════════════════════

SAMPLED_CASES = [
    (ROUTE, 800.0, (0.5, 0.0)),
    (ROUTE, 1.0, (0.5, 0.0)),
    ([(0.9, 0.65), (0.9, 0.65), (0.7, 0.35), (0.8, 0.35)], 800.0, (0.5, 0.0)),
    ([(0.9, 0.65), (0.6, 0.85), (0.3, 0.5)], 1.0, (0.5, 0.0)),
    ([(0.7, 0.85), (0.8, 0.5), (0.4, 0.7)], 25.0, (0.1, 0.9)),          # a stated "without" side
    ([(0.2, 0.5), (0.9, 0.9)], 1.0, (0.05, 0.6)),
]


@pytest.mark.parametrize("links, k, without", SAMPLED_CASES)
def test_beta_variance_agrees_with_sampling(links, k, without):
    """The ground truth: draw every link (and "without" side) from its Beta, evaluate u z + v (1 - z) along the route,
    and compare the mean and the variance with the closed form. 60,000 draws: the mean within 5 standard errors, the
    variance within 4 percent."""
    formula = tp.value_route(links, "beta_variance", k=k, without=without)
    sampled = tp.value_route(links, "sampled", k=k, without=without, samples=60_000)
    se = sampled.detail["standard_error"]
    assert abs(sampled.strength - formula.strength) < 5 * se, (sampled.strength, formula.strength, se)
    assert sampled.variance == pytest.approx(formula.variance, rel=0.04)
    # the confidence read back from the sampled variance is the formula's, to the same precision
    assert tp.confidence_to_count(sampled.confidence, k) + 1 == pytest.approx(
        tp.confidence_to_count(formula.confidence, k) + 1, rel=0.05)


def test_sampling_reproduces_the_reference_rows_and_is_reproducible():
    at_800 = tp.value_route(ROUTE, "sampled", k=800, samples=60_000)
    at_1 = tp.value_route(ROUTE, "sampled", k=1, samples=60_000)
    assert at_800.strength == pytest.approx(0.50, abs=0.005) and at_800.confidence == pytest.approx(0.0135, abs=0.001)
    assert at_1.strength == pytest.approx(0.50, abs=0.005) and at_1.confidence == pytest.approx(0.8104, abs=0.01)
    again = tp.value_route(ROUTE, "sampled", k=800, samples=60_000)
    assert again.tv == at_800.tv and again.variance == at_800.variance           # the same seed, the same draws
    other = tp.value_route(ROUTE, "sampled", k=800, samples=60_000, seed=7)
    assert other.tv != at_800.tv and other.strength == pytest.approx(at_800.strength, abs=0.01)


# ══════════════════════════════ explicit parameters ═════════════════════════════

def test_every_policy_echoes_its_name_version_k_and_without_side():
    for name in tp.POLICY_NAMES:
        info = tp.get_policy(name).describe()
        assert info["name"] == name and info["version"] == f"{name}/1" and info["source"] and info["formulas"]["route"]
        assert info["k"] == (800.0 if name in ("beta_variance", "sampled") else 1.0)
        assert info["k_is_fixed"] is (name not in ("beta_variance", "sampled"))
        if name in ("beta_variance", "uptake_v1", "sampled"):
            assert info["without"] == {"strength": 0.5, "confidence": 0.0, "known": False, "meaning": info["without"]["meaning"]}
        else:
            assert info["without"] is None
    info = tp.get_policy("beta_variance", k=1, without=(0.1, 0.9)).describe()
    assert info["k"] == 1.0 and info["label"] == "beta_variance(k=1)" and info["without"]["known"] is True
    assert tp.get_policy("uptake_v1").describe()["parameters"]["q0"] is None
    assert tp.get_policy("legacy").describe()["parameters"] == {"hop_discount": 0.9}
    assert tp.get_policy("libpln").describe()["parameters"] == {"leak": 0.02}


def test_a_parameter_a_policy_does_not_take_is_refused_not_ignored():
    for name in ("legacy", "libpln", "uptake_v1"):
        with pytest.raises(tp.TvPolicyError, match="k = 1"):
            tp.get_policy(name, k=800)
        assert tp.get_policy(name, k=1).k == 1.0
    for name in ("legacy", "libpln"):
        with pytest.raises(tp.TvPolicyError, match="without"):
            tp.get_policy(name, without=(0.1, 0.9))
    with pytest.raises(tp.TvPolicyError, match="unknown truth-value policy"):
        tp.get_policy("product")
    with pytest.raises(tp.TvPolicyError, match="does not take"):
        tp.get_policy("legacy", leak=0.02)
    for bad in (0, -1, float("nan"), "x"):
        with pytest.raises(tp.TvPolicyError):
            tp.get_policy("beta_variance", k=bad)
    with pytest.raises(tp.TvPolicyError, match="at least one link"):
        tp.value_route([], "legacy")
    with pytest.raises(tp.TvPolicyError, match=r"outside \[0, 1\]"):
        tp.value_route([(1.2, 0.5)], "libpln")


def test_the_library_imports_no_engine():
    source = (PLN_CHAT / "core" / "tv_policy.py").read_text(encoding="utf-8") + (PLN_CHAT / "core" / "atlas_tv.py").read_text(encoding="utf-8")
    imports = [line.strip() for line in source.split("\n") if line.startswith(("import ", "from "))]
    assert not any(word in line for line in imports for word in ("hyperon", "janus", "petta", "pln_chainer", "metta_runtime",
                                                                 "atlas_ranker")), imports


# ══════════════════════════════ the read-out under a policy ═════════════════════

def test_the_legacy_policy_reproduces_the_engine_s_numbers_on_the_recorded_responses():
    """`legacy` must equal today's numbers: the Python read-out, run with the legacy policy on responses recorded before
    this layer existed, gives every route, side and score the engine gave, and the same order."""
    responses = _golden()
    assert len(responses) >= 3 and sum(len(r["items"]) for r in responses) >= 10
    for response in responses:
        parity = atlas_tv.legacy_parity(response)
        assert parity["errors"] == [] and parity["same_order"] is True
        assert max(parity["max_abs_difference"].values()) < 1e-12, parity


def test_revaluing_does_not_change_the_response_it_reads():
    response = _golden()[0]
    before = copy.deepcopy(response)
    result = atlas_tv.revalue_response(response, tp.get_policy("beta_variance"))
    assert response == before
    assert set(result["items"]) == {it["name"] for it in response["items"]}
    assert sorted(result["order"]) == sorted(result["default_order"]) == sorted(it["name"] for it in response["items"])
    assert result["policy"]["name"] == "beta_variance" and result["policy"]["k"] == 800.0 and result["errors"] == []
    for name, block in result["items"].items():
        item = next(it for it in response["items"] if it["name"] == name)
        assert block["default"] == {"score": item["score"], "rank": item["rank"], "section_rank": item["section_rank"]}
        vn = block["protective"]["value"] if block["protective"] else 0.0
        vp = block["harmful"]["value"] if block["harmful"] else 0.0
        assert block["score"] == pytest.approx(vn - vp, abs=TOL)
        assert [r["nodes"] for r in sorted(block["routes"], key=lambda r: r["nodes"])] == \
               [r["nodes"] for r in sorted(item["routes"], key=lambda r: r["nodes"])]


def test_the_read_out_rule_is_applied_to_the_policy_s_truth_values():
    """A hand-made item: two routes that share a unit (never merged), an independent third, and a null. Under any policy
    the side is max(best route, merge) of the policy's own truth values, with the null merged in where units allow."""
    def route(nodes, links, stamp, units=None, sign="Neg"):
        s = math.prod(x for x, _ in links)
        c = math.prod(x for _, x in links) * 0.9 ** (len(links) - 1)
        return {"nodes": nodes, "sign": sign, "kind": "direct" if len(links) == 1 else "mechanistic", "hops": len(links),
                "strength": s, "confidence": c, "stamp": stamp, "units": units or stamp,
                "evidence": [{"strength": x, "confidence": y} for x, y in links]}
    item = {"name": "X", "rank": 1, "section": "investigational", "section_rank": 1, "score": 0.0,
            "routes": [route(["X", "D"], [(0.6, 0.85)], [1]),
                       route(["X", "M", "D"], [(0.9, 0.65), (0.7, 0.35)], [2, 3], units=[1, 3]),     # shares unit 1
                       route(["X", "N", "D"], [(0.8, 0.65), (0.5, 0.5)], [4, 5]),
                       route(["X", "H", "D"], [(0.4, 0.5), (0.5, 0.5)], [6, 7], sign="Pos")],
            "human_nulls": [{"pmid": "111", "strength": 0.0, "confidence": 0.5, "units": [9]}]}
    for policy in (tp.get_policy("legacy"), tp.get_policy("libpln"), tp.get_policy("beta_variance", k=1)):
        block = atlas_tv.revalue_item(item, policy)
        by_nodes = {tuple(r["nodes"]): r for r in block["routes"]}
        assert by_nodes[("X", "D")]["combined"] and by_nodes[("X", "N", "D")]["combined"]
        assert not by_nodes[("X", "M", "D")]["combined"]                              # it shares a unit with the best
        direct, third = policy.route([(0.6, 0.85)]), policy.route([(0.8, 0.65), (0.5, 0.5)])
        merged = policy.revise(direct, third)
        side = block["protective"]
        assert side["best_route"]["value"] == pytest.approx(direct.value, abs=TOL)
        assert (side["revision"]["strength"], side["revision"]["confidence"]) == pytest.approx(merged.tv, abs=TOL)
        assert side["supportive_value"] == pytest.approx(max(direct.value, merged.value), abs=TOL)
        with_null = [policy.revise(direct, (0.0, 0.5)), policy.revise(merged, (0.0, 0.5))]
        assert side["null_revision"]["best_route"]["nulls"] == ["111"]
        assert side["value"] == pytest.approx(max(v.value for v in with_null), abs=TOL)
        assert side["value"] < side["supportive_value"]                               # a null only lowers
        harm = policy.route([(0.4, 0.5), (0.5, 0.5)])
        assert block["harmful"]["value"] == pytest.approx(harm.value, abs=TOL)
        assert block["score"] == pytest.approx(side["value"] - harm.value, abs=TOL)
    ranged = atlas_tv.revalue_item(item, tp.get_policy("uptake_v1"))
    assert ranged["score_range"][0] <= ranged["score"] <= ranged["score_range"][1]
    assert ranged["protective"]["value_range"][0] == pytest.approx(ranged["protective"]["value"], abs=TOL)   # the lower end


def test_a_route_that_does_not_record_its_links_is_reported_per_item():
    response = copy.deepcopy(_golden()[0])
    victim = next(it for it in response["items"] if any(r["hops"] > 1 for r in it["routes"]))
    next(r for r in victim["routes"] if r["hops"] > 1)["evidence"].pop()
    result = atlas_tv.revalue_response(response, tp.get_policy("libpln"))
    assert [e["name"] for e in result["errors"]] == [victim["name"]] and "does not record all of its links" in result["errors"][0]["error"]
    assert victim["name"] not in result["order"] and len(result["order"]) == len(response["items"]) - 1


def test_order_change():
    base = ["a", "b", "c", "d"]
    same = atlas_tv.order_change(base, base)
    assert same["kendall_tau"] == 1.0 and same["moved"] == 0 and same["top10_changed"] is False
    flipped = atlas_tv.order_change(base, base[::-1])
    assert flipped["kendall_tau"] == -1.0 and flipped["moved"] == 4 and flipped["max_rank_change"] == 3
    top = atlas_tv.order_change(base, ["a", "c", "b", "d"], k=2)
    assert top["top2_changed"] and top["top2_entered"] == ["c"] and top["top2_left"] == ["b"]
    assert top["kendall_tau"] == pytest.approx(4 / 6) and atlas_tv.order_change(["a"], ["a"])["kendall_tau"] is None


def test_the_trace_names_the_policy_and_values_each_conclusion_under_it():
    trace = {"conclusions": [{"path": ["A", "B", "C"], "strength": 0.25, "confidence": 0.4725,
                              "steps": [{"hop": 1, "link": {"sign": "Pos", "strength": 0.5, "confidence": 0.70}},
                                        {"hop": 2, "link": {"sign": "Pos", "strength": 0.5, "confidence": 0.75}}],
                              "readout": {}}]}
    untouched = copy.deepcopy(trace)
    pln_trace.add_policy(trace, tp.get_policy("beta_variance"))
    assert {k: trace["tv_policy"][k] for k in ("name", "version", "k")} == {"name": "beta_variance", "version": "beta_variance/1", "k": 800.0}
    assert trace["tv_policy"]["without"] == tp.get_policy("beta_variance").describe()["without"]
    (c,) = trace["conclusions"]
    assert (c["strength"], c["confidence"]) == (0.25, 0.4725)                    # the default truth value stays
    assert c["tv_policy"]["policy"] == "beta_variance(k=800)" and c["tv_policy"]["confidence"] == pytest.approx(0.0135, abs=5e-5)
    assert [s["tv_policy"]["confidence"] for s in c["steps"]] == pytest.approx([0.70, 0.0135], abs=5e-5)
    level1 = pln_trace.limit_trace(trace, 1)
    assert "steps" not in level1["conclusions"][0] and level1["conclusions"][0]["tv_policy"] == c["tv_policy"]
    assert level1["tv_policy"]["version"] == "beta_variance/1"
    # a trace built without a policy has no such key anywhere
    assert "tv_policy" not in json.dumps(untouched)
    ranged = copy.deepcopy(untouched)
    pln_trace.add_policy(ranged, tp.get_policy("uptake_v1"))
    assert ranged["conclusions"][0]["tv_policy"]["strength_range"] == pytest.approx([0.25, 0.75])


# ══════════════════════════════ the request switch ══════════════════════════════

def _rank(**kwargs) -> dict:
    req = ar.AtlasRequest(LABEL, "M", ("PC1M", "PC5M"), "early", **kwargs)
    return ar.rank_atlas(req, data_dir=FIXTURE, drugage_source=ROWS)


_CACHE: dict = {}


def _cached(**kwargs) -> dict:
    key = json.dumps(kwargs, sort_keys=True)
    if key not in _CACHE:
        _CACHE[key] = _rank(**kwargs)
    return _CACHE[key]


def _without_policy_fields(response: dict) -> dict:
    """The response with everything the switch adds taken out, and the timings (they vary between runs)."""
    out = copy.deepcopy(response)
    out.pop("tv_policy", None)
    out["engine"].pop("tv_policy", None)
    out["engine"].pop("timing_s", None)
    out["semantics"].pop("tv_policy", None)
    for item in out["items"] + (out.get("blocked") or []):
        item.pop("tv_policy", None)
        trace = item.get("trace") or {}
        trace.pop("tv_policy", None)
        for c in trace.get("conclusions", ()):
            c.pop("tv_policy", None)
            for s in c.get("steps", ()):
                s.pop("tv_policy", None)
    return out


def test_the_request_fields_default_to_legacy_and_refuse_what_they_cannot_take():
    assert ar.AtlasRequest.from_dict({"disease": LABEL, "sex": "M", "pc_groups": ["PC1M"]}).tv_policy == "legacy"
    req = ar.AtlasRequest.from_dict({"disease": LABEL, "sex": "M", "pc_groups": ["PC1M"], "tv_policy": "beta_variance", "tv_k": 1})
    assert (req.tv_policy, req.tv_k) == ("beta_variance", 1)
    req.validate()
    for bad, code in (({"tv_policy": "sampled"}, "invalid_tv_policy"), ({"tv_policy": "product"}, "invalid_tv_policy"),
                      ({"tv_policy": "libpln", "tv_k": 800}, "invalid_tv_k"), ({"tv_policy": "legacy", "tv_k": 2}, "invalid_tv_k"),
                      ({"tv_policy": "beta_variance", "tv_k": 0}, "invalid_tv_k"),
                      ({"tv_policy": "beta_variance", "tv_k": "800"}, "invalid_tv_k"),
                      ({"tv_policy": "beta_variance", "tv_k": True}, "invalid_tv_k")):
        with pytest.raises(ar.AtlasError) as err:
            ar.AtlasRequest(LABEL, "M", ("PC1M",), **bad).validate()
        assert (err.value.status, err.value.code) == (422, code), bad
    ar.AtlasRequest(LABEL, "M", ("PC1M",), tv_policy="legacy", tv_k=1).validate()      # k = 1 is what legacy is


def test_the_new_fields_are_logged_as_sent():
    import api
    assert {"tv_policy", "tv_k"} <= api._LOGGED_KEYS["/atlas/rank"]
    assert api.AtlasRankRequest.model_fields["tv_policy"].default == "legacy"
    assert api.AtlasRankRequest.model_fields["tv_k"].default is None
    assert "sampled" not in str(api.AtlasRankRequest.model_fields["tv_policy"].annotation)


@real_petta
def test_the_default_response_has_no_policy_field_and_legacy_is_the_default():
    default = _cached()
    assert "tv_policy" not in json.dumps(default)
    explicit = _rank(tv_policy="legacy", tv_k=1)
    assert _without_policy_fields(explicit) == _without_policy_fields(default) and "tv_policy" not in json.dumps(explicit)
    # the Python read-out with the legacy policy is the engine's own
    parity = atlas_tv.legacy_parity(default)
    assert parity["same_order"] and max(parity["max_abs_difference"].values()) < 1e-12 and parity["errors"] == []


@real_petta
@pytest.mark.parametrize("name, k", [("libpln", None), ("beta_variance", None), ("beta_variance", 1), ("uptake_v1", None)])
def test_a_policy_is_reported_beside_the_default_and_changes_nothing_else(name, k):
    default = _cached(trace_level=2)
    got = _rank(trace_level=2, tv_policy=name, tv_k=k)
    assert _without_policy_fields(got) == _without_policy_fields(default)
    policy = tp.get_policy(name, k=k)
    engine = got["engine"]["tv_policy"]
    assert (engine["name"], engine["version"], engine["k"]) == (name, f"{name}/1", policy.k)
    assert engine["without"] == policy.describe()["without"]
    top = got["tv_policy"]
    assert top["policy"] == engine and top["default"]["name"] == "legacy"
    assert top["default_order"] == [it["name"] for it in default["items"]]
    assert sorted(top["order"]) == sorted(top["default_order"]) and top["errors"] == []
    assert "tv_policy" in got["semantics"]
    # the same result as valuing the default response again, offline
    offline = atlas_tv.revalue_response(default, atlas_tv.request_policy(name, k, leak=default["engine"]["leak"]))
    assert top["order"] == offline["order"] and top["comparison"] == offline["comparison"]
    for item in got["items"]:
        block = item["tv_policy"]
        assert block == offline["items"][item["name"]]
        assert block["rank"] == top["order"].index(item["name"]) + 1
        assert block["default"] == {"score": item["score"], "rank": item["rank"], "section_rank": item["section_rank"]}
        for mine in block["routes"]:
            links = [(e["strength"], e["confidence"]) for r in item["routes"] if r["nodes"] == mine["nodes"]
                     for e in r["evidence"]]
            assert (mine["strength"], mine["confidence"]) == pytest.approx(policy.route(links).tv, abs=TOL)
        # the trace names the policy, its version and k, and values each conclusion under it
        trace = item["trace"]
        assert (trace["tv_policy"]["name"], trace["tv_policy"]["version"], trace["tv_policy"]["k"]) == (name, f"{name}/1", policy.k)
        for c in trace["conclusions"]:
            assert c["tv_policy"]["policy"] == policy.label
            assert c["tv_policy"]["confidence"] == pytest.approx(c["steps"][-1]["tv_policy"]["confidence"], abs=TOL)


@real_petta
def test_a_policy_values_safety_findings_and_ranks_blocked_items_apart():
    patient = {"age": 70, "sex": "Male", "medications": ["Vfend", "Biaxin"],
               "conditions": ["acute liver failure", "heart failure"],
               "labs": {"creatinine": {"value": 2.0, "unit": "mg/dL"}, "alt": {"value": 150, "unit": "U/L", "uln": 40}},
               "weight_kg": 80}
    default = _rank(patient=patient)
    got = _rank(patient=patient, tv_policy="beta_variance", tv_k=1)
    assert default.get("blocked"), "the fixture patient blocks at least one item"
    assert _without_policy_fields(got) == _without_policy_fields(default)
    assert got["tv_policy"]["blocked_order"] and sorted(got["tv_policy"]["blocked_order"]) == sorted(b["name"] for b in got["blocked"])
    with_findings = [it for it in got["items"] + got["blocked"] if any(not f.get("superseded") for f in it.get("safety") or ())]
    assert with_findings
    for item in with_findings:
        live = [f for f in item["safety"] if not f.get("superseded")]
        assert [(r["default"]["strength"], r["default"]["confidence"]) for r in item["tv_policy"]["safety"]] == \
               [(f["strength"], f["confidence"]) for f in live]
        assert item["tv_policy"]["harmful"] is not None
    # the legacy read-out port is the engine's with a patient too (safety routes on the harmful side)
    parity = atlas_tv.legacy_parity(default)
    assert parity["same_order"] and max(parity["max_abs_difference"].values()) < 1e-12


def _post(monkeypatch, body: dict):
    pytest.importorskip("fastapi")
    httpx = pytest.importorskip("httpx")
    import api
    import core.executor as executor_module

    monkeypatch.setattr(api, "log_http_request", Mock())
    monkeypatch.setattr(executor_module, "PLN_WORKER_POOL_SIZE", 0)
    monkeypatch.setattr(ar, "ATLAS_DATA_DIR", FIXTURE)
    monkeypatch.setattr(ar, "ATLAS_DRUGAGE_SOURCE", ROWS)

    async def send():
        transport = httpx.ASGITransport(app=api.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.post("/atlas/rank", json=body)

    return asyncio.run(send())


_BODY = {"disease": LABEL, "sex": "M", "pc_groups": ["PC1M", "PC5M"], "risk_window": "early"}


def test_http_refuses_an_unknown_policy_or_k(monkeypatch):
    for extra in ({"tv_policy": "sampled"}, {"tv_policy": "product"}, {"tv_k": 0}, {"tv_k": -3}, {"tv_k": "many"}):
        response = _post(monkeypatch, {**_BODY, **extra})
        assert response.status_code == 422, (extra, response.text)
    response = _post(monkeypatch, {**_BODY, "tv_policy": "libpln", "tv_k": 800})
    assert response.status_code == 422 and response.json()["detail"]["code"] == "invalid_tv_k"


@real_petta
def test_http_without_a_policy_is_the_recorded_answer_and_with_one_carries_it(monkeypatch):
    """The first recorded request (tests/fixtures/atlas/no_patient_responses_4023917.json) answered now, with no
    `tv_policy`: the bytes recorded before the layer existed, timings aside. With a policy: the same, plus its fields."""
    recorded = json.loads(GOLDEN.read_text(encoding="utf-8"))["responses"][0]
    response = _post(monkeypatch, recorded["request"])
    assert response.status_code == 200, response.text
    body = response.json()
    body["engine"]["timing_s"] = {}
    assert json.dumps(body, sort_keys=True) == json.dumps(json.loads(recorded["body"]), sort_keys=True)
    legacy = _post(monkeypatch, {**recorded["request"], "tv_policy": "legacy"}).json()
    legacy["engine"]["timing_s"] = {}
    assert legacy == body
    with_policy = _post(monkeypatch, {**recorded["request"], "tv_policy": "beta_variance"})
    assert with_policy.status_code == 200, with_policy.text
    got = with_policy.json()
    assert got["engine"]["tv_policy"]["version"] == "beta_variance/1" and got["engine"]["tv_policy"]["k"] == 800.0
    assert got["tv_policy"]["default_order"] == [it["name"] for it in body["items"]]
    assert all("tv_policy" in it for it in got["items"])
    got["engine"]["timing_s"] = {}
    assert _without_policy_fields(got) == _without_policy_fields(body)


# ── the rank-movement report (scripts/atlas/eval/tv_policy_report.py) ───────────

def _report_run(tmp_path, responses: list[dict], *extra: str) -> tuple[int, Path]:
    """The report script on `responses`, stored as the first cases' recorded answers (no ranker is run: --reuse)."""
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from scripts.atlas.eval import tv_policy_report as report
    from scripts.atlas.eval.cases import build_cases, load_pc_rows

    cases = build_cases(load_pc_rows()[0])[:len(responses)]
    store = tmp_path / "runs" / "t" / "responses"
    store.mkdir(parents=True)
    for case, response in zip(cases, responses):
        (store / f"{case.case_id}.json").write_text(json.dumps(response), encoding="utf-8")
    code = report.main(["--reuse", "--limit", str(len(responses)), "--label", "t", "--runs-dir", str(tmp_path / "runs"),
                        "--report", str(tmp_path / "r.md"), "--json", str(tmp_path / "r.json"), "--samples", "300", *extra])
    return code, tmp_path


def test_the_report_script_compares_every_policy_with_legacy_on_recorded_responses(tmp_path):
    recorded = [r for r in _golden() if r.get("items")][:2]
    code, out = _report_run(tmp_path, recorded)
    assert code == 0
    res = json.loads((out / "r.json").read_text(encoding="utf-8"))
    assert res["cases_ranked"] == 2 and not res["failures"]
    assert res["parity"]["ok"] and res["parity"]["max_abs_difference"] < 1e-9
    ids = [p["id"] for p in res["policies"]]
    assert ids == ["libpln", "uptake_v1", "uptake_v1 (upper end)", "beta_variance k=800", "beta_variance k=1", "sampled k=800"]
    assert {p["id"]: p["k"] for p in res["policies"]}["beta_variance k=800"] == 800.0
    check = res["overall"]["legacy"]                       # the check row: the port with `legacy` is the engine's order
    assert check["tau"]["min"] == 1.0 and check["cases_top10_changed"] == 0 and check["sign_flips_total"] == 0
    for pid in ids:
        row = res["records"][0]["policies"][pid]
        assert -1.0 <= row["tau"] <= 1.0 and row["n"] == len(recorded[0]["items"]) and not row["errors"]
        assert len(row["top10"]) == min(10, row["n"])
    # the finding the task expects, on the fixture too: at k = 800 a multi-link route keeps almost no confidence
    assert res["overall"]["beta_variance k=800"]["multi_link_confidence"]["max"] < 0.05
    assert res["overall"]["beta_variance k=1"]["multi_link_confidence"]["min"] > 0.5
    text = (out / "r.md").read_text(encoding="utf-8")
    for heading in ("## Overall", "## Findings", "## Per case", "## Limits", "`beta_variance` at k = 800"):
        assert heading in text


def test_the_report_script_refuses_responses_that_do_not_record_link_truth_values(tmp_path):
    bare = copy.deepcopy(next(r for r in _golden() if r.get("items")))
    for item in bare["items"]:
        for route in item["routes"]:
            for link in route["evidence"]:
                link.pop("strength", None)
    code, out = _report_run(tmp_path, [bare])
    assert code == 2 and not (out / "r.json").exists()
