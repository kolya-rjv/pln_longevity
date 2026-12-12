"""Item D1: the trial outcomes drawn from the registry (scripts/atlas/trial_outcomes.py; data/atlas/trial_outcomes.json;
docs/atlas_pln/eval/TRIAL_OUTCOMES.md).

The script reads no trial and decides nothing: readers and rulings do. What is pinned is the bookkeeping around them:

* two readings of one trial are compared per compound: both exclude, both include (the same areas and labels), or what
  they differ in;
* the set follows from the readings and the rulings alone: an agreed record stands, a difference needs a ruling, a
  ruling can overrule both readers, change a label with its own quoted sentence, or join two registrations of one trial;
* the counts of the page are those of the file;
* the committed file is consistent with itself and the knowledge base, and Part 2 of the page is what `render` writes.

Nothing here asks the registry or PubMed.

    pytest tests/test_atlas_trial_outcomes.py -q
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
for _p in (str(REPO / "pln_chat"), str(REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.atlas import trial_outcomes as to  # noqa: E402


def included(compound, area="Stroke", label="null", source="posted", quote="p-value 0.5"):
    return {"compound": compound, "include": True, "area": area, "label": label, "source": source, "quote": quote,
            "primary_outcome": "an event", "comparison": "against placebo"}


def excluded(compound, reason="no_compound_test"):
    return {"compound": compound, "include": False, "reason": reason, "note": ""}


def trial(compounds, a, b, linked=()):
    return {"scope": 1, "compounds": list(compounds), "first_pass": {"decision": "keep", "area": "Stroke"},
            "linked_pmids": list(linked), "reading": {"a": a, "b": b}}


def small() -> dict:
    """Six read trials and one dropped at the first pass: an agreed record, an agreed exclusion, a difference on
    inclusion, a record both readers gave and a ruling changes, and one trial registered twice."""
    return {
        "scopes": [{"scope": 1, "areas": ["Stroke", "CardiovascularDisease"]}],
        "trials": {
            "NCT00000001": trial(["A"], [included("A")], [included("A", quote="another sentence")], ["11"]),
            "NCT00000002": trial(["A", "B"], [excluded("A"), excluded("B", "not_clinical")],
                                 [excluded("A"), excluded("B", "other_scope")]),
            "NCT00000003": trial(["C"], [excluded("C")], [included("C", label="benefit", source="pmid:33")], ["33"]),
            "NCT00000004": trial(["D"], [included("D", "CardiovascularDisease", "benefit")],
                                 [included("D", "CardiovascularDisease", "benefit")], ["44", "45"]),
            "NCT00000005": trial(["E"], [included("E", label="benefit", source="pmid:55")],
                                 [included("E", label="benefit", source="pmid:55")], ["55"]),
            "NCT00000006": trial(["E"], [included("E", label="benefit", source="pmid:55")],
                                 [included("E", label="benefit", source="pmid:55")], ["55", "56"]),
            "NCT00000007": {"scope": 1, "compounds": ["A"], "first_pass": {"decision": "drop", "reason": "not_clinical"},
                            "check": {"decision": "drop", "reason": "not_clinical"}},
        },
        "rulings": [
            {"nct": "NCT00000003", "compound": "C", "kind": "readers differ", "why": "the abstract isolates C",
             "decision": {"include": True, "take": "b"}},
            {"nct": "NCT00000004", "compound": "D", "kind": "both readers overruled", "why": "stopped for harm",
             "decision": {"include": True, "label": "harm", "source": "pmid:45", "quote": "stopped for harm"}},
            {"nct": "NCT00000006", "compound": "E", "kind": "one trial, two registry records", "why": "the same paper",
             "decision": {"same_trial_as": "NCT00000005"}},
        ],
    }


def test_two_readings_are_compared_per_compound():
    data = small()["trials"]
    assert to.compare(data["NCT00000001"]["reading"], "A") == "both include"      # the quote may differ, not the label
    assert to.compare(data["NCT00000002"]["reading"], "B") == "both exclude"      # even for different reasons
    assert to.compare(data["NCT00000003"]["reading"], "C") == "inclusion"
    label = {"a": [included("X", label="null")], "b": [included("X", label="benefit")]}
    area = {"a": [included("X", "Stroke")], "b": [included("X", "CardiovascularDisease")]}
    two = {"a": [included("X", "Stroke"), included("X", "CardiovascularDisease")], "b": [included("X", "Stroke")]}
    assert (to.compare(label, "X"), to.compare(area, "X"), to.compare(two, "X")) == ("label", "area", "area")


def test_the_set_follows_from_the_readings_and_the_rulings():
    data = small()
    records, gone = to.settle(data)
    by = {(r["nct"], r["compound"]): r for r in records}
    assert list(by) == [("NCT00000001", "A"), ("NCT00000003", "C"), ("NCT00000004", "D"), ("NCT00000005", "E")]
    agreed = by[("NCT00000001", "A")]
    assert (agreed["disease"], agreed["label"], agreed["readers"], agreed["pmids"]) == ("Stroke", "null", "both include", ["11"])
    assert "ruling" not in agreed and agreed["quote"] == "p-value 0.5"            # reader A's sentence is the one kept
    ruled = by[("NCT00000003", "C")]
    assert (ruled["label"], ruled["source"], ruled["readers"], ruled["ruling"]) == ("benefit", "pmid:33", "inclusion", "readers differ")
    harm = by[("NCT00000004", "D")]
    assert (harm["label"], harm["source"], harm["quote"]) == ("harm", "pmid:45", "stopped for harm")
    assert harm["readers"] == "both include" and harm["ruling"] == "both readers overruled"
    joined = by[("NCT00000005", "E")]
    assert joined["other_nct"] == ["NCT00000006"] and joined["pmids"] == ["55", "56"]   # both registrations' papers
    assert [(g["nct"], g["compound"], g["reason"]) for g in gone] == [
        ("NCT00000002", "A", "no_compound_test"), ("NCT00000002", "B", "not_clinical"), ("NCT00000006", "E", "same_trial")]
    assert gone[1]["reasons"] == {"a": "not_clinical", "b": "other_scope"}

    # a difference with no ruling stops the build; so does a second registration of a trial that has no record
    unruled = copy.deepcopy(data)
    unruled["rulings"] = unruled["rulings"][1:]
    with pytest.raises(SystemExit, match="NCT00000003 / C: the readers differ"):
        to.settle(unruled)
    orphan = copy.deepcopy(data)
    orphan["rulings"][2]["decision"]["same_trial_as"] = "NCT00000002"
    with pytest.raises(SystemExit, match="no record of NCT00000002"):
        to.settle(orphan)
    # a ruling can also take a record both readers gave out of the set
    out = copy.deepcopy(data)
    out["rulings"].append({"nct": "NCT00000001", "compound": "A", "kind": "both readers overruled", "why": "pooled",
                           "decision": {"include": False, "reason": "no_result_readable"}})
    records, gone = to.settle(out)
    assert ("NCT00000001", "A") not in {(r["nct"], r["compound"]) for r in records}
    assert [g["reason"] for g in gone if g["nct"] == "NCT00000001"] == ["no_result_readable"]


def test_the_counts_are_those_of_the_file():
    data = small()
    data["records"], data["excluded"] = to.settle(data)
    s = to.summary(data)
    assert s["drawn"] == {"trials": 7, "trial_compound_pairs": 8}
    assert s["first_pass"] == {"kept": 6, "kept_with_a_doubt": 0, "dropped": 1, "dropped_by_reason": {"not_clinical": 1}}
    assert s["check_of_drops"] == {"sampled": 1, "dropped_again": 1, "same_reason": 1, "kept": [], "of_them_in_the_set": []}
    full = s["full_reading"]
    assert (full["trials"], full["trial_compound_pairs"], full["both_exclude"], full["both_exclude_same_reason"]) == (6, 7, 2, 1)
    assert full["both_include_same_areas_and_labels"] == 4 and full["differ"] == {"inclusion": 1}
    assert full["agreement_on_inclusion"] == pytest.approx(6 / 7) and full["records_both_readers_gave"] == 4
    assert s["rulings"] == {"both readers overruled": 1, "one trial, two registry records": 1, "readers differ": 1}
    assert s["set"]["by_label"] == {"benefit": 2, "null": 1, "harm": 1} and s["set"]["decided_by_a_ruling"] == 2
    assert (s["set"]["records"], s["set"]["trials"], s["set"]["compounds"], s["set"]["pairs"]) == (4, 4, 4, 4)
    assert s["set"]["by_source"] == {"linked abstract": 3, "posted results": 1}
    assert s["excluded"] == {"trial_compound_pairs": 3, "trials_with_no_record": 2,
                             "by_reason": {"no_compound_test": 1, "not_clinical": 1, "same_trial": 1}}


def test_the_committed_set_is_consistent():
    data = to.load_data()
    found, checked = to.problems(data, offline=True)
    assert found == []
    assert data["schema"] == to.SCHEMA and [scope["scope"] for scope in data["scopes"]] == [1]
    s = data["summary"]
    assert s["set"]["records"] == len(data["records"]) == sum(s["set"]["by_label"].values())
    assert s["drawn"]["trials"] == len(data["trials"]) == s["first_pass"]["kept"] + s["first_pass"]["dropped"]
    assert s["full_reading"]["trials"] == s["first_pass"]["kept"] + len(s["check_of_drops"]["kept"])
    # every difference between the readers has a ruling, and every record names its trial, sentence and source
    assert s["rulings"]["readers differ"] == sum(s["full_reading"]["differ"].values())
    for record in data["records"]:
        assert record["label"] in to.LABELS and record["quote"].strip()
        assert record["source"] == "posted" or record["source"][5:] in record["pmids"]
    # what the backtest reads of it
    from scripts.atlas.eval import backtest as bt
    drawn = bt.trial_units(bt.Kb.load(), to.DATA)
    assert len(drawn["units"]) == len(data["records"]) and not [u.key for u in drawn["units"] if u.not_runnable]


def test_part_two_of_the_page_is_what_render_writes(capsys):
    data = to.load_data()
    backtest = json.loads(to.BACKTEST_RESULTS.read_text(encoding="utf-8"))
    part = to.render_page(data, backtest)
    assert part == to.render_page(data, backtest)
    assert part.startswith(to.BEGIN) and part.endswith(to.END)
    order = ["## What was drawn", "## Screening", "## Two readers", "## The set", "## What the backtest found"]
    assert [line for line in part.split("\n") if line.startswith("## ")] == order
    assert "was not made from this file" not in part                        # the report beside it is of this file
    assert "was not made from this file" in to.render_page(data, None)
    assert to.main(["render", "--check"]) == 0
    assert to.main(["check", "--offline"]) == 0
    assert "0 problems" in capsys.readouterr().out


def test_the_committed_backtest_report_is_made_from_the_committed_set():
    import hashlib
    from scripts.atlas.eval import backtest as bt
    results = json.loads(bt.RESULTS.read_text(encoding="utf-8"))
    drawn = results["trial_outcomes"]
    assert drawn["sha256"] == hashlib.sha256(to.DATA.read_bytes()).hexdigest()
    assert drawn["records"] == len(to.load_data()["records"])
    assert bt.REPORT.read_text(encoding="utf-8") == bt.render(results)
    assert results["checks"]["ok"] and results["parity"]["ok"]
    assert all(part["checks"]["ok"] and part["parity"]["ok"] for part in drawn["sets"].values())
