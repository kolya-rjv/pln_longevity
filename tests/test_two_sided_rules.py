"""Two-arm trials stated as rules on both sides (package B6 of call_transcripts/action_points_2026-12-11.md).

What is held here:

* the data file is exactly what the study records build, and the two pages are what it renders (the generators are
  idempotent, so a correction to B2's records cannot leave a stale file behind);
* a rule is taken only where the abstract states a count AND a denominator on both sides, one treated and one comparison
  arm, and nothing is imputed anywhere;
* the arithmetic: the two frequencies, the crude ratio, the knowledge base's own saturating map of it, and the
  confidence the group sizes are worth under a k, each reproduced from the counts written in the record;
* `tv_policy.Rule`: a link that states its own "without" side uses it in place of the policy's default, the step says
  which it used, a rule set that has no "without" side reports what it ignored, and the Monte-Carlo policy agrees with
  the closed form on a two-sided route;
* `atlas_tv`: a trial reaches a link only when the endpoints, the sign and the paper match; valuing from the counts
  keeps the knowledge base's quantity and sign; a response is not changed by being re-valued;
* the request field: `tv_two_sided` needs a non-default policy, is refused otherwise, and is logged as sent.
"""
from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
PLN_CHAT = REPO / "pln_chat"
for _p in (str(REPO), str(PLN_CHAT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core import atlas_ranker as ar  # noqa: E402
from core import atlas_tv  # noqa: E402
from core import tv_policy as tp  # noqa: E402
from core.atlas_evidence import hr_strength_saturating  # noqa: E402
from scripts.atlas import two_sided_rules as tsr  # noqa: E402
from scripts.atlas.eval import two_sided_report as tsreport  # noqa: E402
from scripts.atlas.study_records import RECORDS, outcome_of, two_sided  # noqa: E402

RULES_JSON = REPO / "data" / "atlas" / "two_sided_rules.json"
RULES_DOC = REPO / "docs" / "atlas_pln" / "TWO_SIDED_RULES.md"
REPORT_DOC = REPO / "docs" / "atlas_pln" / "eval" / "TWO_SIDED_REPORT.md"
REPORT_JSON = REPO / "docs" / "atlas_pln" / "eval" / "two_sided_report.json"
LABEL = "Cardiovascular disease including congestive cardiac failure"
GOLDEN = REPO / "tests" / "fixtures" / "atlas" / "no_patient_responses_4023917.json"
TOL = 1e-12


@pytest.fixture(scope="module")
def data() -> dict:
    return json.loads(RULES_JSON.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def records() -> dict:
    return json.loads(RECORDS.read_text(encoding="utf-8"))


# ══════════════════════════════ the generated files ════════════════════════════

def test_the_file_is_what_the_study_records_build(data, records):
    assert tsr.build(records) == data


def test_both_pages_are_what_the_file_renders(data):
    assert RULES_DOC.read_text(encoding="utf-8") == tsr.render(data)
    assert REPORT_DOC.read_text(encoding="utf-8") == tsreport.render(tsreport.build(data), data)
    assert json.loads(REPORT_JSON.read_text(encoding="utf-8")) == tsreport.build(data)


def test_the_file_names_the_records_it_was_built_from(data):
    import hashlib
    assert data["built_from"]["sha256"] == hashlib.sha256(RECORDS.read_bytes()).hexdigest()
    assert data["constants"]["k_saturation"] > 0 and data["constants"]["k_values"] == [1.0, 800.0]


# ══════════════════════════════ what is taken, and nothing else ════════════════

def test_every_rule_comes_from_an_outcome_that_states_both_sides_with_their_sizes(data, records):
    by_pmid = {r["pmid"]: r for r in records["records"]}
    for entry in data["links"]:
        record = by_pmid[entry["pmid"]]
        pointer = next(p for p in record["links"]
                       if (p["from"], p["to"], p["sign"]) == (entry["from"], entry["to"], entry["sign"]))
        both = two_sided(record, outcome_of(record, pointer))
        assert both and both["level"] == tsr.LEVEL
        assert len(both["treated"]) == 1 and len(both["comparison"]) == 1
        assert entry["rule"]["with"]["events"] == both["treated"][0]["events"]
        assert entry["rule"]["without"]["n"] == both["comparison"][0]["n"]


def test_the_links_of_the_study_records_that_state_both_sides_are_exactly_the_ones_here(data, records):
    expected = set()
    for record in records["records"]:
        for pointer in record.get("links") or ():
            both = two_sided(record, outcome_of(record, pointer))
            if both and both["level"] == tsr.LEVEL:
                expected.add((pointer["from"], pointer["to"], pointer["sign"], record["pmid"]))
    assert {(e["from"], e["to"], e["sign"], e["pmid"]) for e in data["links"]} == expected
    assert len(data["links"]) == data["counts"]["links"] == 46
    assert data["counts"]["refused"] == 0 and data["refused"] == []


def test_a_count_is_a_count_and_a_denominator_is_its_group(data):
    for entry in data["links"] + data["facts"]:
        for side in ("with", "without"):
            s = entry["rule"][side]
            assert isinstance(s["events"], int) and isinstance(s["n"], int)
            assert 0 <= s["events"] <= s["n"] and s["n"] > 0
            assert s["strength"] == pytest.approx(s["events"] / s["n"], abs=TOL)


def test_an_arm_without_a_denominator_is_refused_not_guessed():
    record = {"pmid": "1", "read": {"arms": [{"label": "drug", "role": "intervention"},
                                             {"label": "placebo", "role": "control", "n": 10}],
                                    "outcomes": [{"name": "death", "per_arm": [{"arm": 0, "events": 1},
                                                                               {"arm": 1, "events": 2}]}]},
              "links": [{"from": "A", "to": "B", "sign": "Neg", "outcome": 0}], "facts": []}
    assert tsr.rule_of(record, {"from": "A", "to": "B", "sign": "Neg", "outcome": 0}, 0.2) is None
    assert tsr.build(dict(schema="x", records=[record]))["links"] == []


def test_more_than_one_arm_on_a_side_is_refused_rather_than_pooled():
    record = {"pmid": "1", "read": {"arms": [{"label": "low", "role": "intervention", "n": 10},
                                             {"label": "high", "role": "intervention", "n": 10},
                                             {"label": "placebo", "role": "control", "n": 10}],
                                    "outcomes": [{"name": "death", "per_arm": [{"arm": 0, "events": 1},
                                                                               {"arm": 1, "events": 2},
                                                                               {"arm": 2, "events": 5}]}]}}
    with pytest.raises(tsr.TwoSidedError):
        tsr.rule_of(record, {"from": "A", "to": "B", "sign": "Neg", "outcome": 0}, 0.2)


# ══════════════════════════════ the arithmetic ═════════════════════════════════

def test_the_save_trial_is_read_as_written(data):
    """PMID 1386652 (SAVE): 228 of 1,115 on captopril died and 275 of 1,116 on placebo, from the abstract's own
    sentence. Every number of the record follows from those four."""
    entry = next(e for e in data["links"] if e["pmid"] == "1386652" and e["to"] == "CardiovascularDisease")
    w, wo = entry["rule"]["with"], entry["rule"]["without"]
    assert (w["events"], w["n"], wo["events"], wo["n"]) == (228, 1115, 275, 1116)
    assert w["strength"] == pytest.approx(228 / 1115, abs=TOL)
    assert wo["strength"] == pytest.approx(275 / 1116, abs=TOL)
    ratio = (228 / 1115) / (275 / 1116)
    assert entry["effect"]["risk_ratio"] == pytest.approx(ratio, abs=TOL)
    assert entry["effect"]["sign"] == "Neg" and entry["sign"] == "Neg"
    assert entry["effect"]["strength"] == pytest.approx(
        hr_strength_saturating(ratio, data["constants"]["k_saturation"]), abs=TOL)
    assert entry["rule"]["observations"] == {"treated": 1115, "comparison": 1116, "both": 2231, "events": 503}
    # the confidence a group size is worth: c = n / (n + k)
    assert w["confidence"]["k=1"] == pytest.approx(1115 / 1116, abs=TOL)
    assert w["confidence"]["k=800"] == pytest.approx(1115 / 1915, abs=TOL)


def test_the_strength_is_the_knowledge_base_s_own_map_of_the_crude_ratio(data):
    k = data["constants"]["k_saturation"]
    for entry in data["links"]:
        u, v = entry["rule"]["with"]["strength"], entry["rule"]["without"]["strength"]
        if not v > 0:
            assert entry["effect"]["strength"] is None
            continue
        assert entry["effect"]["risk_ratio"] == pytest.approx(u / v, abs=TOL)
        assert entry["effect"]["strength"] == pytest.approx(hr_strength_saturating(u / v, k), abs=TOL)
        assert entry["effect"]["sign"] == ("Neg" if u < v else "Pos" if u > v else "Zero")


def test_the_counts_never_contradict_the_direction_the_knowledge_base_stores(data):
    """The report says the sign never differs; if a correction to the records ever makes it differ, this fails rather
    than the page quietly saying something untrue."""
    differing = [e for e in data["links"] if e["effect"]["sign"] not in (None, e["sign"])]
    assert differing == [], differing


def test_the_agreement_with_the_stored_strength_is_recorded_both_ways(data):
    tol = data["constants"]["agreement"]
    for entry in data["links"]:
        stored, counts = entry["stored"]["strength"], entry["effect"]["strength"]
        if stored is None or counts is None:
            assert entry["agreement"]["agrees"] is None
            continue
        assert entry["agreement"]["difference"] == pytest.approx(counts - stored, abs=TOL)
        assert entry["agreement"]["agrees"] is (abs(counts - stored) <= tol)
    assert data["counts"]["agreeing_with_the_knowledge_base"] == sum(
        1 for e in data["links"] if e["agreement"]["agrees"])


# ══════════════════════════════ the policy layer ═══════════════════════════════

def test_a_rule_s_own_without_side_is_used_in_place_of_the_policy_default():
    rule = tp.Rule(with_side=(0.2, 0.9), without_side=(0.25, 0.9), source="PMID:1 death")
    assert rule.two_sided
    policy = tp.get_policy("beta_variance", k=800)
    step = policy.route([(0.5, 0.8), rule]).steps[1]
    assert step["without"] == [0.25, 0.9] and step["without_from_the_link"] is True
    assert step["without_source"] == "PMID:1 death"
    # the same route with the link as a bare pair falls back to the unknown default
    fallback = policy.route([(0.5, 0.8), (0.2, 0.9)]).steps[1]
    assert fallback["without"] == list(tp.UNKNOWN_WITHOUT) and fallback["without_from_the_link"] is False


def test_a_without_side_with_no_evidence_is_not_a_without_side():
    rule = tp.Rule(with_side=(0.2, 0.9), without_side=(0.25, 0.0))
    assert rule.two_sided is False
    step = tp.get_policy("beta_variance").route([rule]).steps[0]
    assert step["without"] == list(tp.UNKNOWN_WITHOUT) and step["without_from_the_link"] is False


def test_a_two_sided_rule_is_the_formula_with_that_side():
    """`route` must equal `beta_modus_ponens` called with the link's own two sides, not the policy's default."""
    k = 800.0
    premise, with_side, without_side = (0.6, 0.7), (0.2, 0.95), (0.3, 0.95)
    v = tp.get_policy("beta_variance", k=k).route([tp.Rule(with_side, without_side)], premise)
    s, c, var = tp.beta_modus_ponens(premise, with_side, without_side, k)
    assert (v.strength, v.confidence, v.variance) == pytest.approx((s, c, var), abs=TOL)
    assert v.detail["two_sided_links"] == 1


def test_the_otherwise_rate_of_confidence_at_uptake_comes_from_the_rule_too():
    """`uptake_v1` leaves q0 unknown, which makes a multi-link strength a range; a stated "without" side is that q0, so
    the range collapses to a point."""
    policy = tp.get_policy("uptake_v1")
    unknown = policy.route([(0.5, 0.7), (0.5, 0.75)])
    known = policy.route([(0.5, 0.7), tp.Rule((0.5, 0.75), (0.25, 0.9))])
    assert unknown.strength_range is not None and unknown.strength_range[0] < unknown.strength_range[1]
    assert known.strength_range is None
    assert known.steps[1]["q0"] == 0.25 and known.steps[1]["q0_from_the_link"] is True
    assert unknown.steps[1]["q0"] is None


@pytest.mark.parametrize("k", [1.0, 800.0])
def test_the_closed_form_agrees_with_sampling_on_a_two_sided_route(k):
    links = [(0.6, 0.8), tp.Rule(with_side=(0.2, 0.9), without_side=(0.35, 0.9))]
    closed = tp.get_policy("beta_variance", k=k).route(links)
    drawn = tp.get_policy("sampled", k=k, samples=20000).route(links)
    assert drawn.strength == pytest.approx(closed.strength, abs=0.01)
    assert drawn.confidence == pytest.approx(closed.confidence, abs=0.05)
    assert drawn.detail["two_sided_links"] == closed.detail["two_sided_links"] == 1


def test_a_rule_set_with_no_without_side_says_what_it_ignored():
    links = [tp.Rule(with_side=(0.5, 0.7), without_side=(0.25, 0.9)), (0.5, 0.75)]
    for name in ("legacy", "libpln"):
        v = tp.get_policy(name).route(links)
        assert v.detail == {"two_sided_links_ignored": 1}
        # the numbers are the ones the "with" sides alone give
        assert v.tv == pytest.approx(tp.get_policy(name).route([(0.5, 0.7), (0.5, 0.75)]).tv, abs=TOL)
    assert tp.get_policy("legacy").route([(0.5, 0.7)]).detail == {}


def test_a_rule_is_accepted_wherever_a_truth_value_is(data):
    rule = tp.Rule(with_side=(0.2, 0.9), without_side=(0.3, 0.9))
    assert tp._tv(rule) == (0.2, 0.9)
    assert tp.two_sided_count([rule, (0.5, 0.5), tp.Rule((0.1, 0.1))]) == 1
    for name in tp.POLICY_NAMES:
        policy = tp.get_policy(name, **({"samples": 200} if name == "sampled" else {}))
        assert policy.route([rule]).hops == 1


# ══════════════════════════════ the ranker's side ══════════════════════════════

def test_a_trial_reaches_a_link_only_when_the_endpoints_the_sign_and_the_paper_match():
    table = atlas_tv.load_two_sided()
    assert len(table) == 46
    link = {"from": "Captopril", "to": "CardiovascularDisease", "sign": "Neg", "papers": ["1386652"]}
    assert table.get(link)["pmid"] == "1386652"
    assert table.get({**link, "papers": ["99999999"]}) is None          # another paper's link
    assert table.get({**link, "study": ["99999999"], "papers": []}) is None
    # the engine names a route's studies with their scheme, beside the drug's registry entry
    assert table.get({**link, "papers": None, "study": ["CHEMBL1560:phase4", "PMID:1386652"]})["pmid"] == "1386652"
    assert table.get({**link, "papers": None, "study": ["CHEMBL1560:phase4", "PMID:99999999"]}) is None
    assert table.get({**link, "sign": "Pos"}) is None                   # the other direction
    assert table.get({**link, "to": "Stroke"}) is None                  # another disease
    assert table.get({"from": "Captopril", "to": "CardiovascularDisease", "sign": "Neg"})["pmid"] == "1386652"


def test_valuing_from_the_counts_keeps_the_knowledge_base_s_quantity(data):
    """`/atlas/rank` must not swap a frequency in where an effect belongs: `two_sided_pair` is the effect the counts
    imply (so a protective link stays strong), while `two_sided_rule` is the chainer's frequency pair."""
    entry = next(e for e in data["links"] if e["pmid"] == "1386652" and e["to"] == "CardiovascularDisease")
    s, c = atlas_tv.two_sided_pair(entry, 800.0)
    assert s == pytest.approx(entry["effect"]["strength"], abs=TOL) and s > 0.4
    assert c == pytest.approx(2231 / (2231 + 800), abs=TOL)
    rule = atlas_tv.two_sided_rule(entry, 800.0)
    assert rule.with_side[0] == pytest.approx(228 / 1115, abs=TOL)      # a frequency, not an effect
    assert rule.without_side[0] == pytest.approx(275 / 1116, abs=TOL)
    assert rule.with_side[1] == pytest.approx(1115 / 1915, abs=TOL)
    assert rule.detail == {"with": {"events": 228, "n": 1115}, "without": {"events": 275, "n": 1116}}


def test_a_route_s_links_are_replaced_one_by_one_and_recorded():
    table = atlas_tv.load_two_sided()
    route = {"nodes": ["Captopril", "CardiovascularDisease"], "sign": "Neg", "kind": "direct", "hops": 1,
             "stamp": [1], "units": [1], "strength": 0.492738, "confidence": 0.85,
             "evidence": [{"from": "Captopril", "to": "CardiovascularDisease", "sign": "Neg", "strength": 0.492738,
                           "confidence": 0.85, "papers": ["1386652"]}]}
    links, replaced = atlas_tv.route_links_two_sided(route, table, 800.0)
    assert len(links) == 1 and links[0] != (0.492738, 0.85)
    assert replaced[0]["stored"] == [0.492738, 0.85] and replaced[0]["pmid"] == "1386652"
    assert replaced[0]["observations"]["both"] == 2231
    # a hop with no trial keeps its stored pair
    other = copy.deepcopy(route)
    other["evidence"][0]["from"] = "Atorvastatin"
    assert atlas_tv.route_links_two_sided(other, table, 800.0) == ([(0.492738, 0.85)], [])


def test_a_missing_file_is_a_failure_not_a_silent_fallback(tmp_path):
    with pytest.raises(atlas_tv.RevalueError):
        atlas_tv.load_two_sided(tmp_path / "nope.json")


def test_revaluing_a_recorded_response_with_the_table_changes_nothing_it_reads():
    responses = [json.loads(e["body"]) for e in json.loads(GOLDEN.read_text(encoding="utf-8"))["responses"]
                 if e["status"] == 200]
    table = atlas_tv.load_two_sided()
    policy = tp.get_policy("beta_variance", k=800)
    for response in responses:
        before = copy.deepcopy(response)
        result = atlas_tv.revalue_response(response, policy, table)
        assert response == before
        assert result["two_sided"]["trials"] == len(table)
        assert result["two_sided"]["links_valued_from_counts"] == sum(
            b["two_sided"]["links_valued_from_counts"] for b in result["items"].values() if b.get("two_sided"))
        # without the table the blocks carry no two_sided record at all
        assert all("two_sided" not in b for b in atlas_tv.revalue_response(response, policy)["items"].values())


def test_a_response_whose_links_have_no_trial_is_valued_exactly_as_before():
    """The fixture's candidates have no two-arm trial in the table, so asking for the counts must give the same numbers
    as not asking: the switch may never move a link it has no trial for."""
    response = [json.loads(e["body"]) for e in json.loads(GOLDEN.read_text(encoding="utf-8"))["responses"]
                if e["status"] == 200][0]
    policy = tp.get_policy("beta_variance", k=800)
    plain = atlas_tv.revalue_response(response, policy)
    with_counts = atlas_tv.revalue_response(response, policy, atlas_tv.load_two_sided())
    assert with_counts["two_sided"]["links_valued_from_counts"] == 0
    assert with_counts["order"] == plain["order"]
    for name, block in plain["items"].items():
        assert with_counts["items"][name]["score"] == pytest.approx(block["score"], abs=TOL)


# ══════════════════════════════ the request field ══════════════════════════════

def test_the_request_field_needs_a_policy_and_defaults_to_off():
    assert ar.AtlasRequest.from_dict({"disease": LABEL, "sex": "M", "pc_groups": ["PC1M"]}).tv_two_sided is False
    req = ar.AtlasRequest.from_dict({"disease": LABEL, "sex": "M", "pc_groups": ["PC1M"],
                                     "tv_policy": "beta_variance", "tv_two_sided": True})
    assert req.tv_two_sided is True
    req.validate()
    with pytest.raises(ar.AtlasError) as err:
        ar.AtlasRequest(LABEL, "M", ("PC1M",), tv_two_sided=True).validate()
    assert (err.value.status, err.value.code) == (422, "invalid_tv_two_sided")


def test_the_field_is_logged_as_sent_and_documented():
    import api
    assert "tv_two_sided" in api._LOGGED_KEYS["/atlas/rank"]
    assert api.AtlasRankRequest.model_fields["tv_two_sided"].default is False
    assert "two_sided_rules.json" in atlas_tv.TWO_SIDED_SEMANTICS


# ══════════════════════════════ what the report claims ═════════════════════════

def test_the_report_s_route_sensitivity_is_the_finding_1_route(data):
    """The claim the page makes: with the "without" side unknown the two-link route of finding 1 gives strength 0.50 and,
    at k = 800, a confidence of about 0.0135; a real control-arm rate moves both."""
    report = tsreport.build(data)
    for key, block in report["route_sensitivity"].items():
        assert block["links"] == [[0.5, 0.7], [0.5, 0.75]]
        assert block["unknown_without"]["strength"] == pytest.approx(0.5, abs=1e-9)
        assert len(block["with_a_real_control_rate"]) == len(data["links"])
        assert block["summary"]["strength"]["max"] < 0.5          # every real rate moves it off the artefact
    k800 = report["route_sensitivity"]["k=800"]
    assert k800["unknown_without"]["confidence"] == pytest.approx(0.0135, abs=5e-4)
    assert k800["summary"]["confidence"]["median"] > 20 * k800["unknown_without"]["confidence"]


def test_the_report_counts_the_confidence_moves_each_way(data):
    report = tsreport.build(data)
    for key, block in report["per_k"].items():
        rows = [r["per_k"][key]["change"] for r in report["links"]]
        assert block["confidence_gained"] == sum(1 for c in rows if c > 0)
        assert block["confidence_lost"] == sum(1 for c in rows if c < 0)
        assert block["confidence_gained"] + block["confidence_lost"] == len(rows)
    # the tier's own count: 0.85 is worth k c / (1 - c) observations
    assert report["per_k"]["k=800"]["smallest_trial_that_keeps_its_tier"]["0.85"] == pytest.approx(
        800 * 0.85 / 0.15, rel=1e-9)


def test_a_direct_link_s_conclusion_is_its_with_side(data):
    """Why the counts do not change a direct link's strength: with a certain premise s = u a + v (1 - a) is u."""
    report = tsreport.build(data)
    rows = report["direct_rules"]["k=800"]
    assert rows and all(r["is_the_with_side"] for r in rows)
    assert all(not math.isnan(r["confidence"]) for r in rows)


@pytest.mark.skipif(not (REPO / ".petta" / "PeTTa").is_dir() or not (REPO / "build" / "drugage_etl.metta").is_file(),
                    reason="needs PeTTa and the DrugAge build (bash scripts/run_etl.sh)")
def test_the_engine_s_own_routes_reach_their_trials():
    """On a real ranking the field values links from counts: the engine's study ids (`PMID:...`) match the table's."""
    from core import atlas_ranker
    out = atlas_ranker.rank_atlas_outcome({"disease": "CardiovascularDisease", "sex": "M", "pc_groups": ["PC1M"],
                                           "tv_policy": "beta_variance", "tv_k": 800, "tv_two_sided": True})
    assert out["ok"], out.get("error")
    summary = out["response"]["tv_policy"]["two_sided"]
    assert summary["links_valued_from_counts"] > 0 and summary["items_with_a_link_from_counts"] > 0
    metoprolol = next(it for it in out["response"]["items"] if it["name"] == "Metoprolol")
    assert any(r["pmid"] == "10376614" for r in metoprolol["tv_policy"]["two_sided"]["links"])
