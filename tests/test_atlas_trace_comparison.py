"""Which route decides a score under each rule set (item G2 of docs/atlas_pln/ACTION_POINTS.md).

What is held here:

* the two generated files regenerate: the summary is what the JSON's own records give and the page is what the JSON
  renders (no engine), and, where PeTTa and the DrugAge build are present, the records are what the ranker gives today;
* the record of one case, on a recorded response: one row per item and rule set, the `legacy` row reading the route the
  engine read, every counted route valued under every rule set, and nothing in the response changed;
* the classification the page counts with: one one-link route, one multi-link route, or a revision of which kinds;
* the fact the answer rests on: a route of one link has the same truth value under every rule set a request may name;
* the summary's own arithmetic: every place is classified once, the top 10 of a case is ten places, the shares are the
  counts, and the first paragraph of the page states the answer with the summary's numbers;
* the worked items are the ones the rule picks, their deciding route does change, and each trace is the engine's, with
  every rule application reproduced.
"""
from __future__ import annotations

import copy
import json
import random
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
PLN_CHAT = REPO / "pln_chat"
for _p in (str(REPO), str(PLN_CHAT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core import atlas_tv  # noqa: E402
from core import tv_policy as tp  # noqa: E402
from scripts.atlas.eval import trace_comparison as tc  # noqa: E402

GOLDEN = REPO / "tests" / "fixtures" / "atlas" / "no_patient_responses_4023917.json"
HAS_ENGINE = (REPO / ".petta" / "PeTTa").is_dir() and (REPO / "build" / "drugage_etl.metta").is_file()


@pytest.fixture(scope="module")
def results() -> dict:
    return json.loads(tc.RESULTS.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def page() -> str:
    return tc.REPORT.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def recorded_responses() -> list[dict]:
    """Rankings recorded from the engine on the fixture knowledge base (no patient)."""
    return [json.loads(e["body"]) for e in json.loads(GOLDEN.read_text(encoding="utf-8"))["responses"]
            if e["status"] == 200]


# ══════════════════════════════ the files regenerate ══════════════════════════════

def test_the_summary_and_the_page_are_what_the_records_give():
    assert tc.main(["--check"]) == 0


def test_a_summary_number_changed_by_hand_is_caught(tmp_path, results, page):
    edited = copy.deepcopy(results)
    edited["summary"]["scopes"]["all"]["rule_sets"]["legacy"]["top10"]["one_link"] -= 1
    path, report = tmp_path / "trace_comparison.json", tmp_path / "TRACE_COMPARISON.md"
    path.write_text(tc.dumps(edited), encoding="utf-8")
    report.write_text(page, encoding="utf-8")
    assert tc.main(["--check", "--json", str(path), "--report", str(report)]) == 1


def test_the_json_has_one_layout(results):
    text = tc.RESULTS.read_text(encoding="utf-8")
    assert tc.dumps(results) == text
    assert tc.dumps(json.loads(tc.dumps({"a": [[1, [2, 3]], [4, []]], "b": [{"c": [1, 2]}], "d": {}}))) == (
        '{\n "a": [\n  [1, [2, 3]],\n  [4, []]\n ],\n "b": [\n  {\n   "c": [1, 2]\n  }\n ],\n "d": {}\n}\n')


@pytest.mark.skipif(not HAS_ENGINE, reason="needs PeTTa and the DrugAge build (bash scripts/run_etl.sh)")
def test_the_records_are_what_the_ranker_gives_today(tmp_path):
    """Ranks the 35 cases and the two worked items again (about five minutes) and compares byte for byte."""
    fresh = tc.run(runs_dir=tmp_path, quiet=True)
    assert tc.stale(fresh) == []


# ══════════════════════════════ the record of one case ══════════════════════════════

def test_a_case_is_recorded_once_per_item_and_rule_set(recorded_responses):
    for response in recorded_responses:
        before = copy.deepcopy(response)
        table = tc.RouteTable()
        record = tc.case_record(response, table)
        assert response == before
        names = [it["name"] for it in sorted(response["items"], key=lambda it: it["rank"])]
        assert [row[0] for row in record["items"]] == names
        assert set(record["rule_sets"]) == set(tc.RULE_SET_IDS)
        assert record["parity"] <= tc.PARITY_TOL
        for pid, rows in record["rule_sets"].items():
            assert len(rows) == len(names) and all(len(row) == len(tc.COLUMNS["rows"]) for row in rows)
            assert sorted(row[tc.C_RANK] for row in rows) == list(range(1, len(names) + 1))
        # every counted route has a value under every rule set
        assert all(value is not None for row in table.rows for value in row[tc.R_VALUES:])
        # an item's routes are the ones that count toward its score, each once
        for item, row in zip(sorted(response["items"], key=lambda it: it["rank"]), record["items"]):
            assert len(row[2]) == len(tc._scored_routes(item))


def test_the_legacy_row_reads_what_the_engine_read(recorded_responses):
    """Under `legacy` nothing is re-decided: the rank, the score, the read-out and the best route are the engine's."""
    for response in recorded_responses:
        table = tc.RouteTable()
        record = tc.case_record(response, table)
        for item, row in zip(sorted(response["items"], key=lambda it: it["rank"]), record["rule_sets"]["legacy"]):
            assert row[tc.C_RANK] == item["rank"]
            assert row[tc.C_SCORE] == pytest.approx(item["score"], abs=1e-9)
            side = item["protective"]
            if side is None:
                assert row[tc.C_P_READ] is None and row[tc.C_P_ROUTE] is None
                continue
            assert row[tc.C_P_READ] == side["read_out"]
            assert table.rows[row[tc.C_P_ROUTE]][tc.R_PATH] == " > ".join(side["best_route"]["nodes"])
            assert row[tc.C_P_VALUE] == pytest.approx(side["value"], abs=1e-9)
            merged = [r for r in tc._scored_routes(item) if r["sign"] == "Neg" and r["combined"]]
            assert len(row[tc.C_P_MERGED]) == (len(merged) if side["read_out"] == "revision" else 0)


def test_the_one_link_score_is_the_score_without_the_longer_routes(recorded_responses):
    """An item with one-link routes only scores the same with the multi-link routes deleted; an item with none scores
    what its harmful one-link routes leave it."""
    seen = set()
    for response in recorded_responses:
        record = tc.case_record(response, tc.RouteTable())
        for item, row in zip(sorted(response["items"], key=lambda it: it["rank"]), record["rule_sets"]["legacy"]):
            lengths = {int(r["hops"]) for r in tc._scored_routes(item)}
            if lengths == {1}:
                seen.add("one-link only")
                assert row[tc.C_ONE_LINK_SCORE] == pytest.approx(row[tc.C_SCORE], abs=1e-12)
            elif 1 not in lengths:
                seen.add("multi-link only")
                assert row[tc.C_ONE_LINK_SCORE] == 0.0
    assert seen == {"one-link only", "multi-link only"}


def test_the_same_route_in_two_cases_is_one_row(recorded_responses):
    table = tc.RouteTable()
    tc.case_record(recorded_responses[0], table)
    n = len(table.rows)
    tc.case_record(copy.deepcopy(recorded_responses[0]), table)
    assert len(table.rows) == n


def test_a_case_with_a_patient_is_refused(recorded_responses):
    response = copy.deepcopy(recorded_responses[0])
    response["blocked"] = [response["items"][0]]
    with pytest.raises(tc.ComparisonError):
        tc.case_record(response, tc.RouteTable())


# ══════════════════════════════ how a side is read ══════════════════════════════

def test_a_side_is_classified_by_its_read_out_and_the_lengths_of_its_routes():
    table = {"routes": [["A > D", "Neg", "direct", 1], ["A > B > D", "Neg", "biomarker", 2],
                        ["A > X > Y > D", "Neg", "animal_lifespan", 3], ["A > E", "Neg", "direct", 1]]}
    assert tc.side_class(table, None, None, []) == "none"
    assert tc.side_class(table, "best_route", 0, []) == "one_link"
    assert tc.side_class(table, "best_route", 2, []) == "multi_link"
    assert tc.side_class(table, "revision", 0, [0, 3]) == "revision_one_link"
    assert tc.side_class(table, "revision", 0, [0, 1]) == "revision_mixed"
    assert tc.side_class(table, "revision", 1, [1, 2]) == "revision_multi_link"
    assert set(tc.CLASSES) == set(tc.CLASS_WORDS)


def test_a_one_link_route_is_the_same_under_every_rule_set():
    """The fact the answer rests on, from the rule sets themselves: one link from a certain premise is (s, c) again."""
    rng = random.Random(20261218)
    engine = {"engine": {"leak": 0.02, "discount": 0.9}}
    policies = tc.policies(engine, 0.9)
    assert set(policies) == set(tc.RULE_SET_IDS)
    assert {p.name for p in policies.values()} == set(tp.REQUEST_POLICIES)
    for _ in range(200):
        s, c = rng.uniform(0.01, 0.99), rng.uniform(0.01, 0.99)
        for pid, policy in policies.items():
            v = policy.route([(s, c)])
            assert v.strength == pytest.approx(s, abs=1e-9), pid
            assert v.confidence == pytest.approx(c, abs=1e-9), pid
            assert v.strength_range is None, pid
    # and a second link is where they part
    two = {pid: policy.route([(0.5, 0.85), (0.5, 0.75)]).value for pid, policy in policies.items()}
    assert len({round(x, 6) for x in two.values()}) == len(two)


def test_the_file_s_one_link_routes_carry_one_value(results):
    one = [row for row in results["routes"] if row[tc.R_LINKS] == 1]
    assert one and all(row[tc.R_KIND] == "direct" for row in one)
    for row in one:
        assert all(value == row[tc.R_VALUES] for value in row[tc.R_VALUES:])
    multi = [row for row in results["routes"] if row[tc.R_LINKS] > 1]
    assert multi and all(row[tc.R_KIND] in ("biomarker", "mechanistic", "animal_lifespan") for row in multi)
    invariance = results["summary"]["one_link_invariance"]
    assert all(v["routes"] == len(one) and v["max_abs_difference"] == 0 for v in invariance.values())


# ══════════════════════════════ the summary's arithmetic ══════════════════════════════

def test_the_cases_are_the_cardiovascular_cases_of_both_sexes(results):
    from scripts.atlas.eval.cases import build_cases
    cases = build_cases()
    assert [c["case_id"] for c in results["cases"]] == [c.case_id for c in cases]
    assert [c["request"] for c in results["cases"]] == [c.request for c in cases]
    assert {c["sex"] for c in results["cases"]} == {"M", "F"}
    scopes = results["summary"]["scopes"]
    assert scopes["M"]["cases"] + scopes["F"]["cases"] == scopes["all"]["cases"] == len(cases)
    assert scopes["all"]["distinct_cases"] == len(results["profiles"])
    assert [r["id"] for r in results["rule_sets"]] == list(tc.RULE_SET_IDS)
    assert results["parity"]["max_abs_difference"] <= results["parity"]["tolerance"]


def test_every_place_is_classified_once(results):
    for scope in results["summary"]["scopes"].values():
        slots = sum(min(tc.TOP, c["items"]) for c in results["cases"] if scope is results["summary"]["scopes"]["all"])
        for pid in tc.RULE_SET_IDS:
            block = scope["rule_sets"][pid]
            for group in (block["top10"], block["all"], *block["sections"].values()):
                assert sum(group["classes"].values()) == group["slots"]
                assert group["one_link"] == group["classes"]["one_link"]
                assert group["one_link_share"] == pytest.approx(group["one_link"] / group["slots"])
                assert group["whole_score_one_link"] <= group["one_link"] <= group["one_link_routes_only"]
                assert sum(group["single_multi_link_route_kinds"].values()) == group["classes"]["multi_link"]
            assert block["all"]["slots"] == scope["items"]["total"]
            assert block["top10"]["slots"] == block["top10_slots"]
            if slots:
                assert block["top10_slots"] == slots
            assert block["top10_kept_on_one_link_routes_alone"] <= block["top10_slots"]
            buckets = block["score_against_legacy"]
            assert buckets["legacy_one_link"]["places"] + buckets["legacy_other"]["places"] == scope["items"]["total"]
    sexes = results["summary"]["scopes"]
    for pid in tc.RULE_SET_IDS:
        for key in ("top10", "all"):
            for cls in tc.CLASSES:
                assert (sexes["M"]["rule_sets"][pid][key]["classes"][cls] + sexes["F"]["rule_sets"][pid][key]["classes"][cls]
                        == sexes["all"]["rule_sets"][pid][key]["classes"][cls])


def test_legacy_differs_from_legacy_nowhere(results):
    block = results["summary"]["scopes"]["all"]["rule_sets"]["legacy"]
    assert block["read_out_differs_from_legacy"] == {"top10": 0, "all": 0}
    assert block["top10_entered_against_legacy"] == 0
    assert all(b["same"] == b["places"] and b["max_abs_change"] == 0 for b in block["score_against_legacy"].values())


def test_a_place_counted_as_one_link_is_one_one_link_route(results):
    """The count the page leads with, taken again from the rows: a top-10 place of `legacy` counts when its protective
    read-out is the best route and that route has one link."""
    routes = results["routes"]
    count = places = 0
    for case in results["cases"]:
        rows = results["profiles"][case["profile"]]["rule_sets"]["legacy"]
        for row in sorted(rows, key=lambda r: r[tc.C_RANK])[:tc.TOP]:
            places += 1
            count += int(row[tc.C_P_READ] == "best_route" and routes[row[tc.C_P_ROUTE]][tc.R_LINKS] == 1)
    top = results["summary"]["scopes"]["all"]["rule_sets"]["legacy"]["top10"]
    assert (count, places) == (top["one_link"], top["slots"])


def test_a_score_is_its_two_sides(results):
    for profile in results["profiles"].values():
        for rows in profile["rule_sets"].values():
            for row in rows:
                assert row[tc.C_SCORE] == pytest.approx(row[tc.C_P_VALUE] - row[tc.C_H_VALUE], abs=1e-9)
                assert (row[tc.C_P_READ] is None) == (row[tc.C_P_ROUTE] is None)
                assert bool(row[tc.C_P_MERGED]) == (row[tc.C_P_READ] == "revision")


def test_the_first_paragraph_states_the_answer(results, page):
    lines = page.splitlines()
    assert lines[0].startswith("# ") and lines[1] == ""
    first = lines[2]
    assert first.startswith("**Answer.**") and first == tc.answer(results)
    top = results["summary"]["scopes"]["all"]["rule_sets"]["legacy"]["top10"]
    assert f"{top['slots']:,} top-10 places" in first
    assert "one-link route has the same truth value under every rule set" in first
    assert "do not edit either by hand" in page and tc.GENERATED_BY in page


# ══════════════════════════════ the worked items ══════════════════════════════

def test_the_worked_items_are_the_ones_the_rule_picks(results):
    picked = tc.pick_worked(results)
    assert [(p["name"], p["rule_set"]) for p in picked] == [(w["name"], w["rule_set"]) for w in results["worked"]]
    assert len(picked) == 2 and len({p["name"] for p in picked}) == 2
    assert all(w["case_id"] == tc.DEMO_CASE for w in results["worked"])


def test_a_worked_item_s_deciding_route_changes_between_the_two_rule_sets(results):
    for w in results["worked"]:
        base, other = w["rows"][tc.BASE], w["rows"][w["rule_set"]]
        read = lambda row: (row[tc.C_P_READ], row[tc.C_P_ROUTE], row[tc.C_P_MERGED])  # noqa: E731
        assert read(base) != read(other)
        assert base[tc.C_RANK] != other[tc.C_RANK]
        assert w["score_alone_minus_score_in_case"] <= tc.PARITY_TOL


def test_a_worked_item_s_trace_is_the_engine_s_at_level_two(results, page):
    for w in results["worked"]:
        request, trace = w["request"], w["trace"]
        assert request["trace_level"] == 2 and request["candidates"] == [w["name"]]
        rule_set = next(r for r in tc.RULE_SETS if r["id"] == w["rule_set"])
        assert request["tv_policy"] == rule_set["name"] and request.get("tv_k") == rule_set["k"]
        assert trace["level"] == 2 and trace["chainer"] == "pln" and trace["complete"]
        assert trace["tv_policy"]["name"] == rule_set["name"]
        check = trace["check"]
        assert check["applications"] > 0 and check["reproduced"] == check["applications"] and check["mismatched"] == 0
        # one conclusion per counted route, each valued under the rule set from the same links
        assert len(trace["conclusions"]) == len(w["routes"])
        for conclusion in trace["conclusions"]:
            assert "steps" in conclusion and "tv_policy" in conclusion and "error" not in conclusion["tv_policy"]
        paths = sorted(" > ".join(c["path"]) for c in trace["conclusions"])
        assert paths == sorted(results["routes"][r["id"]][tc.R_PATH] for r in w["routes"])
        assert "## Worked item" in page and f"`{w['name']}` in `{w['case_id']}`" in page


def test_the_trace_s_value_of_a_route_is_the_table_s(results):
    """The rule set's value of each traced route, as the engine's trace states it, is the one the comparison counted."""
    for w in results["worked"]:
        slot = tc.R_VALUES + tc.RULE_SET_IDS.index(w["rule_set"])
        table = sorted((results["routes"][r["id"]][tc.R_PATH], *results["routes"][r["id"]][slot]) for r in w["routes"])
        traced = sorted((" > ".join(c["path"]), c["tv_policy"]["strength"], c["tv_policy"]["confidence"])
                        for c in w["trace"]["conclusions"])
        for (path_a, s_a, c_a), (path_b, s_b, c_b) in zip(table, traced):
            assert path_a == path_b
            assert s_a == pytest.approx(s_b, abs=1e-9) and c_a == pytest.approx(c_b, abs=1e-9)


def test_the_request_policy_is_the_one_a_request_gets():
    policies = tc.policies({"engine": {"leak": 0.02, "discount": 0.9}}, 0.9)
    for rule_set in tc.RULE_SETS:
        want = atlas_tv.request_policy(rule_set["name"], rule_set["k"], leak=0.02, hop_discount=0.9)
        assert policies[rule_set["id"]].describe() == want.describe()
