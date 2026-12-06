"""The PC-sensitivity measurement (scripts/atlas/pc_sensitivity.py): the comparison only, offline.

The script ranks one request per PC row that lists a risk area and compares the answers of two different PC groups. These
tests pin what the comparison means (the report's numbers are only as good as this): Kendall's tau-b with ties, a candidate
one request does not score counting 0 there, which requests make a pair, and that the committed report is what the committed
runs give.

    pytest tests/test_atlas_pc_sensitivity.py -q
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("pc_sensitivity", REPO / "scripts" / "atlas" / "pc_sensitivity.py")
pcs = importlib.util.module_from_spec(_spec)
sys.modules["pc_sensitivity"] = pcs
_spec.loader.exec_module(pcs)

DOCS = REPO / "docs" / "atlas_pln" / "pc_sensitivity"


def _answer(scores: dict, sections: dict | None = None) -> dict:
    return {"scores": scores, "sections": sections or {k: "treatment" for k in scores}, "route_kinds": {k: ["direct"] for k in scores},
            "relevant_biomarkers": [], "relevant_mechanisms": []}


def test_kendall_tau_b():
    assert pcs.kendall_tau_b([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert pcs.kendall_tau_b([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert pcs.kendall_tau_b([1, 1, 1], [1, 2, 3]) is None            # a constant vector: undefined, not 0 and not 1
    assert pcs.kendall_tau_b([1.0], [2.0]) is None
    # ties count in the denominator (tau-b): one tied pair in x, the other two pairs concordant
    assert pcs.kendall_tau_b([1, 1, 2], [1, 2, 3]) == pytest.approx(2 / (2 * 3) ** 0.5)
    assert pcs.kendall_tau_b([0.425, 0.425 + 1e-12, 0.5], [1, 1, 2]) == pytest.approx(1.0)   # equal within the tolerance


def test_a_candidate_one_request_does_not_score_counts_zero_there():
    a = _answer({"X": 0.425, "Y": 0.14})
    b = _answer({"X": 0.425})
    c = pcs.compare(a, b)
    # b reads (0.425, 0.0): the same order as a's (0.425, 0.14), one score moved, and the two answers are not the same
    assert c == {"n": 2, "tau_b": pytest.approx(1.0), "changed": 1, "identical": False}
    # two candidates tied at the floor in one request: its vector is constant, so tau-b is undefined (the report's n/a)
    assert pcs.compare(_answer({"X": 0.425, "Y": 0.425}), a)["tau_b"] is None
    c = pcs.compare(_answer({"X": 0.425, "Y": 0.14, "Z": 0.3}), _answer({"X": 0.425, "Z": 0.3}))
    assert c["n"] == 3 and c["changed"] == 1 and c["tau_b"] == pytest.approx(1.0) and c["identical"] is False
    same = pcs.compare(a, _answer({"Y": 0.14, "X": 0.425}))
    assert same["identical"] is True and same["changed"] == 0
    # one section at a time
    mixed = _answer({"X": 0.425, "Y": 0.14}, {"X": "treatment", "Y": "investigational"})
    assert pcs.compare(mixed, _answer({"X": 0.425}, {"X": "treatment"}), "treatment")["identical"] is True
    assert pcs.compare(mixed, _answer({"X": 0.425}, {"X": "treatment"}), "investigational")["changed"] == 1


def test_a_pair_is_two_requests_of_one_sex_that_name_different_pc_groups():
    def req(group, window, scores):
        return {"pc_group": group, "sex": group[-1], "window": window, "request": {}, "answer": _answer(scores)}
    area = {"symbol": "Stroke", "rows_by": "disease", "requests": [
        req("PC1M", "early", {"X": 0.4}), req("PC1M", "late", {"X": 0.4, "Y": 0.1}),      # one group, two windows: no pair
        req("PC5M", "late", {"X": 0.4}), req("PC1F", "early", {"X": 0.4}),                 # the other sex: no pair with M
        {"pc_group": "PC9M", "sex": "M", "window": "early", "request": {}, "answer": {"error": {"code": "x"}}}]}
    s = pcs.summarise(area)
    assert (s["rows"], s["errors"], s["pairs"]) == (5, 1, 2)                               # PC1M early-PC5M late, PC1M late-PC5M late
    assert s["all"]["identical_share"] == 0.5 and s["scored_any"] == 2


def test_the_committed_report_is_what_the_committed_runs_give():
    before = json.loads((DOCS / "before.json").read_text(encoding="utf-8"))
    after = json.loads((DOCS / "after.json").read_text(encoding="utf-8"))
    assert pcs.report(before, after) == (DOCS / "REPORT.md").read_text(encoding="utf-8")
    assert len(before["areas"]) == len(after["areas"]) == 36
    assert not [q for a in after["areas"] for q in a["requests"] if "error" in q["answer"]]
    b = {a["symbol"]: pcs.summarise(a) for a in before["areas"]}
    a = {x["symbol"]: pcs.summarise(x) for x in after["areas"]}
    # what the layers changed: areas that gave one answer whatever the PC group, and no longer do
    opened = sorted(s for s in a if b[s]["all"]["identical_share"] == 1.0 and a[s]["all"]["identical_share"] < 1.0)
    assert opened == ["Arthritis", "ChronicLiverDisease", "CongestiveHeartFailure", "DiabeticPeripheralNeuropathy", "Hypertension"]
    # and what they cannot change by the read-out rule: the order of an area's approved drugs outside the documented case
    for sym in a:
        t_before, t_after = b[sym]["treatment"]["identical_share"], a[sym]["treatment"]["identical_share"]
        if sym not in ("CardiovascularDisease", "Stroke"):          # metolazone, losartan: a revision falls back to its best route
            assert t_before == t_after, sym
    audit = DOCS / "after_audit.json"
    if audit.exists():
        doc = json.loads(audit.read_text(encoding="utf-8"))
        assert doc["mode"] == "audit" and len(doc["audit_candidates"]) > 300
        assert pcs.report(json.loads((DOCS / "before_audit.json").read_text(encoding="utf-8")), doc) == \
            (DOCS / "REPORT_AUDIT.md").read_text(encoding="utf-8")
