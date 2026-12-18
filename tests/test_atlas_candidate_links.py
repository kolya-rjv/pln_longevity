"""Candidate links: pairs the ranking supports through routes and no direct human trial link (item E1 of
docs/atlas_pln/ACTION_POINTS.md).

What is held here:

* the two generated files regenerate: the summary, the page, the registry marks and the numbers of the trace comparison are
  what the JSON's own records give (no engine), and, where the stored responses of the trace comparison are present, the
  records are what those responses give;
* the page opens with the statement the item asks for: no hit rate stands behind the ranking, and these are candidates for
  review, not predictions;
* the arithmetic of the movement, on a recorded response: one route added on its own evidence unit, valued as stored, the
  response itself untouched, a null never raising and a positive link never lowering a score in the data;
* a candidate has no human trial link, a score above zero under some rule set, and the marks are the registry's own
  (the pairs of the inventory carry its decision).
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
PLN_CHAT = REPO / "pln_chat"
for _p in (str(REPO), str(PLN_CHAT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core import atlas_tv  # noqa: E402
from scripts.atlas.eval import candidate_links as cl  # noqa: E402
from scripts.atlas.eval import trace_comparison as tc  # noqa: E402

GOLDEN = REPO / "tests" / "fixtures" / "atlas" / "no_patient_responses_4023917.json"
HAS_ENGINE = (REPO / ".petta" / "PeTTa").is_dir() and (REPO / "build" / "drugage_etl.metta").is_file()
HAS_STORED = all((cl.STORE / f"{c['case_id']}.json").is_file()
                 for c in json.loads(cl.TRACE_JSON.read_text(encoding="utf-8"))["cases"])


@pytest.fixture(scope="module")
def results() -> dict:
    return json.loads(cl.RESULTS.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def page() -> str:
    return cl.REPORT.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def recorded_response() -> dict:
    """A ranking recorded from the engine on the fixture knowledge base (no patient)."""
    return json.loads(next(e["body"] for e in json.loads(GOLDEN.read_text(encoding="utf-8"))["responses"] if e["status"] == 200))


# ══════════════════════════════ the files regenerate ══════════════════════════════

def test_the_summary_the_page_and_the_marks_are_what_the_records_give():
    assert cl.main(["--check"]) == 0


def test_a_number_changed_by_hand_is_caught(tmp_path, results, page):
    edited = copy.deepcopy(results)
    edited["summary"]["pairs"] += 1
    path, report = tmp_path / "candidate_links.json", tmp_path / "CANDIDATE_LINKS.md"
    path.write_text(cl.dumps(edited), encoding="utf-8")
    report.write_text(page, encoding="utf-8")
    assert cl.main(["--check", "--json", str(path), "--report", str(report)]) == 1


def test_a_score_that_differs_from_the_trace_comparison_is_caught(tmp_path, results, page):
    edited = copy.deepcopy(results)
    pair = edited["pairs"][0]
    gid = next(iter(pair["by_group"]))
    pair["by_group"][gid]["rows"]["legacy"][cl.C_SCORE] += 0.01
    path, report = tmp_path / "candidate_links.json", tmp_path / "CANDIDATE_LINKS.md"
    path.write_text(cl.dumps(edited), encoding="utf-8")
    report.write_text(page, encoding="utf-8")
    assert cl.main(["--check", "--json", str(path), "--report", str(report)]) == 1


def test_the_json_has_one_layout(results):
    assert cl.dumps(results) == cl.RESULTS.read_text(encoding="utf-8")


def test_every_score_and_rank_is_the_trace_comparisons(results):
    assert cl.check_against_trace(results) == []


@pytest.mark.skipif(not HAS_STORED, reason="the trace comparison's stored responses are not here (run it, or copy runs/)")
def test_the_records_are_what_the_stored_responses_give():
    assert cl.main(["--check", "--stored"]) == 0


@pytest.mark.skipif(not (HAS_ENGINE and HAS_STORED), reason="needs PeTTa and the DrugAge build (bash scripts/run_etl.sh)")
def test_the_records_are_what_the_ranker_gives_today(tmp_path):
    """Ranks the 35 cases again (about five minutes) and compares byte for byte."""
    fresh = cl.run(reuse=False, store=tmp_path, quiet=True)
    assert cl.stale(fresh) == []


# ══════════════════════════════ the page's first words ══════════════════════════════

def test_the_first_paragraph_says_no_hit_rate_stands_behind_the_ranking(page):
    paragraphs = [p for p in page.split("\n\n") if p.strip()]
    assert paragraphs[0].startswith("# ")
    first = paragraphs[1]
    assert "No hit rate stands behind this ranking" in first
    assert "could not separate the rule sets" in first
    assert "candidates for review, not predictions" in first


def test_the_first_paragraph_quotes_the_backtest_report(results, page):
    b = results["backtest"]
    stored = json.loads(cl.BACKTEST_JSON.read_text(encoding="utf-8"))["trial_outcomes"]["sets"]["registry"]
    assert b["units_with_a_route"] == stored["coverage"]["route_left"]["units"]
    assert b["pairs_told_apart"] == 0 and b["pairs_of_rule_sets"] == len(stored["differences"])
    assert all(v["low"] <= 0.5 <= v["high"] for v in b["auc"].values())
    first = [p for p in page.split("\n\n") if p.strip()][1]
    assert f"{b['units_with_a_route']} registry-drawn trial results" in first
    assert f"{results['summary']['pairs']} pairs" in first


# ══════════════════════════════ what a candidate is ══════════════════════════════

def test_a_candidate_has_no_human_trial_link_and_a_score_above_zero(results):
    assert results["pairs"]
    for pair in results["pairs"]:
        assert pair["group"] in cl.GROUPS
        direct = [e for r in pair["routes"] if r["kind"] == "direct" for e in r["evidence"]]
        assert not any(e["tier"] in cl.TRIAL_TIERS for e in direct), pair["compound"]
        assert (pair["group"] == "cohort_link_only") == bool(direct), pair["compound"]
        assert any(row[cl.C_SCORE] > 0 for rec in pair["by_group"].values() for row in rec["rows"].values()), pair["compound"]
        assert pair["section"] == "investigational"


def test_the_case_groups_hold_every_case_once(results):
    cases = [c for g in results["case_groups"].values() for c in g["cases"]]
    assert len(cases) == len(set(cases)) == results["summary"]["cases"] == 35


def test_the_tested_pairs_carry_the_inventorys_decision(results):
    decisions = {d["unit"] for d in json.loads(cl.HARM_DECISIONS.read_text(encoding="utf-8"))["decisions"]}
    pairs = {p["compound"]: p for p in results["pairs"]}
    for name in ("Lixisenatide", "Sitagliptin"):
        marks = [t for t in pairs[name]["trials"] if t["label"] == "null" and t["here"]]
        assert marks, name
        for t in marks:
            assert f"{name}|{t['disease']}|{t['nct']}" in decisions
            assert t["decision"] and t["decision"]["kind"] and t["decision"]["reason"]
            assert t["stored_null"], f"{name}: the registry trial is the stored null's"
    assert "Rapamycin" not in results["summary"]["tested_any"]
    assert set(results["summary"]["tested_any"]) >= {"Lixisenatide", "Sitagliptin", "Linagliptin", "SaxagliptinAnhydrous"}


def test_a_null_or_harm_result_is_never_hidden(results, page):
    """Every registry null or harm result of a candidate is a row of the page's table."""
    for pair in results["pairs"]:
        for t in pair["trials"]:
            if t["label"] != "benefit":
                assert t["nct"] in page, (pair["compound"], t["nct"])


# ══════════════════════════════ the movement ══════════════════════════════

def test_the_single_trial_confidence_is_the_stored_one(results):
    a = results["assumptions"]
    assert a["single_trial"]["confidence"] == a["single_trial"]["tier_table"] == 0.7
    assert a["decisive"] == {"strength": 1.0, "confidence": 0.7} and a["null"] == {"strength": 0.0, "confidence": 0.7}
    assert a["single_trial"]["strength_min"] <= a["typical"]["strength"] <= a["single_trial"]["strength_max"] < 1.0


def test_a_decisive_link_never_lowers_a_score_and_a_null_never_raises_one_in_the_data(results):
    for pair in results["pairs"]:
        for rec in pair["by_group"].values():
            for pid, row in rec["rows"].items():
                assert row[cl.C_POS] >= row[cl.C_SCORE] - 1e-9, (pair["compound"], pid)
                assert row[cl.C_TYP] >= row[cl.C_SCORE] - 1e-9 and row[cl.C_TYP] <= row[cl.C_POS] + 1e-9, (pair["compound"], pid)
                assert row[cl.C_NULL] <= row[cl.C_SCORE] + 1e-9, (pair["compound"], pid)
                # a better score can only move a pair up the list
                assert row[cl.C_POS_RANK] <= row[cl.C_RANK] and row[cl.C_NULL_RANK] >= row[cl.C_RANK]


def test_the_ranking_by_movement_is_the_summarys(results):
    views = results["summary"]["views"]
    order = results["summary"]["by_movement"]
    gains = [views[n]["gain"]["legacy"] for n in order]
    assert gains == sorted(gains, reverse=True)
    assert set(order) == {p["compound"] for p in results["pairs"]} and len(order) == len(set(order))
    spread = [views[n]["widest_spread"] for n in results["summary"]["by_spread"]]
    assert spread == sorted(spread, reverse=True)


def test_adding_a_link_is_one_route_on_its_own_unit_and_changes_nothing_else(recorded_response):
    item = next(it for it in recorded_response["items"] if cl.group_of(it) == "no_direct_link")
    before = copy.deepcopy(recorded_response)
    added = cl.with_trial(item, recorded_response["disease_symbol"], 1.0, 0.7)
    assert recorded_response == before
    assert len(added["routes"]) == len(item["routes"]) + 1
    route = added["routes"][-1]
    assert route["units"] == [cl.HYPOTHETICAL_UNIT] and route["hops"] == 1 and route["sign"] == "Neg"
    assert all(cl.HYPOTHETICAL_UNIT not in (r.get("units") or ()) for r in item["routes"])
    for pid, policy in tc.policies(recorded_response, atlas_tv.legacy_parity(recorded_response)["hop_discount"]).items():
        block = atlas_tv.revalue_item(added, policy)
        mine = [r for r in block["routes"] if r["stamp"] == [cl.HYPOTHETICAL_UNIT]]
        assert len(mine) == 1
        assert (mine[0]["strength"], mine[0]["confidence"]) == pytest.approx((1.0, 0.7), abs=1e-9), pid
        plain = atlas_tv.revalue_item(item, policy)
        assert block["score"] >= plain["score"] - 1e-9, pid


def test_one_link_that_is_the_best_route_is_the_whole_protective_side_under_legacy(recorded_response):
    """An item with no harmful route and a protective side below 1 x 0.7: the added link is its best route, so its score is 0.7
    under `legacy` (the number the page's note says)."""
    policy = atlas_tv.request_policy("legacy", None, hop_discount=atlas_tv.legacy_parity(recorded_response)["hop_discount"])
    seen = 0
    for item in recorded_response["items"]:
        if not cl.group_of(item) or item.get("harmful"):
            continue
        block = atlas_tv.revalue_item(cl.with_trial(item, recorded_response["disease_symbol"], 1.0, 0.7), policy)
        if block["protective"]["best_route"]["nodes"] == [item["name"], recorded_response["disease_symbol"]]:
            seen += 1
            assert block["score"] == pytest.approx(0.7, abs=1e-9) or block["score"] > 0.7
    assert seen, "no candidate in the recorded response"


def test_a_null_is_revised_into_the_protective_side_only(recorded_response):
    policy = atlas_tv.request_policy("legacy", None, hop_discount=atlas_tv.legacy_parity(recorded_response)["hop_discount"])
    for item in recorded_response["items"]:
        if not cl.group_of(item) or not item.get("protective"):
            continue
        plain = atlas_tv.revalue_item(item, policy)
        nulled = atlas_tv.revalue_item(cl.with_null(item, 0.7), policy)
        assert nulled["score"] <= plain["score"] + 1e-9
        assert (nulled["harmful"] or {}).get("value", 0.0) == pytest.approx((plain["harmful"] or {}).get("value", 0.0), abs=1e-12)


def test_the_candidate_rows_of_a_recorded_response_are_valued_under_every_rule_set(recorded_response):
    found = cl.case_candidates(recorded_response, {"single_trial": {"confidence": 0.7, "strength_median": 0.41}})
    assert found
    for name, entry in found.items():
        assert set(entry["rows"]) == set(tc.RULE_SET_IDS) and entry["group"] in cl.GROUPS
        for row in entry["rows"].values():
            assert len(row) == len(cl.COLUMNS["rows"])
            assert 1 <= row[cl.C_SEC] <= row[cl.C_RANK] and 1 <= row[cl.C_POS_SEC] <= row[cl.C_POS_RANK]
