"""What could count against a compound (item D5-inventory of docs/atlas_pln/ACTION_POINTS.md).

What is held here:

* the page regenerates byte for byte from `data/atlas/harm_side_decisions.json` and the data (`--check`), with no engine;
* the 68 results are the ones the backtest report names, and the count the brief gave is reproduced;
* the checks that make the decisions trustworthy fail when they should: a missing result, a harm label with the wrong
  kind, a safety finding that `safety.json` does not hold, an unknown kind;
* the counts on the page are the decisions' own: the first kinds add up to 68, and "reached" is first plus also.
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.atlas.eval import harm_side_inventory as hsi  # noqa: E402


@pytest.fixture(scope="module")
def data() -> dict:
    return hsi.load()


def _write(tmp_path: Path, mutate) -> Path:
    doc = json.loads(hsi.DECISIONS.read_text(encoding="utf-8"))
    mutate(doc)
    path = tmp_path / "decisions.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def test_the_page_is_what_the_data_renders():
    assert hsi.main(["--check"]) == 0


def test_check_fails_on_a_page_that_differs(tmp_path):
    page = tmp_path / "page.md"
    page.write_text(hsi.REPORT.read_text(encoding="utf-8") + "\nedited\n", encoding="utf-8")
    assert hsi.main(["--check", "--report", str(page)]) == 1
    assert hsi.main(["--check", "--report", str(tmp_path / "missing.md")]) == 1


def test_the_68_are_reproduced(data):
    backtest = json.loads(hsi.BACKTEST_JSON.read_text(encoding="utf-8"))["trial_outcomes"]
    assert len(data["units"]) == 68 == backtest["null_or_harm_with_a_route"]
    labels = [data["rows"][u]["label"] for u in data["units"]]
    assert labels.count("null") == 66 and labels.count("harm") == 2
    # every one keeps a route and every route kept is protective: the problem the page is about
    assert all(data["rows"][u]["status"] == "route" for u in data["units"])
    assert all(set(data["rows"][u]["patterns"].values()) == {"protective"} for u in data["units"])
    assert set(data["by_unit"]) == set(data["units"])


def test_the_counts_are_the_decisions(data):
    s = hsi.summarise(data)
    assert sum(s["primary"].values()) == 68
    for kind in hsi.KINDS:
        also = sum(1 for d in data["by_unit"].values() if kind in d.get("also", []))
        assert s["reached"].get(kind, 0) == s["primary"].get(kind, 0) + also
    assert s["primary"]["harm_trial"] == 2
    assert s["compounds"] == 32
    assert sum(s["compound_counts"].values()) == 68


def test_the_proposal_counts_are_computed(data):
    s = hsi.summarise(data)
    for h in s["harm_outcomes"]:
        assert h["records"] == len(h["units"]) == sum(h["compounds"].values())
        # a record is counted only when its compound has a relation of the candidate's classes in safety.json
        for unit in h["units"]:
            held = {r["class_name"] for r in data["safety"][unit.split("|")[0]]["relations"]}
            assert held & set(h["classes"])
    c = s["context"]
    assert c["results"] == len(c["units"]) == sum(t["in_68"] for t in c["table"])


def test_a_missing_result_is_refused(tmp_path):
    path = _write(tmp_path, lambda doc: doc["decisions"].pop())
    with pytest.raises(hsi.InventoryError, match="missing"):
        hsi.load(path)
    assert hsi.main(["--check", "--decisions", str(path)]) == 2


def test_a_harm_label_needs_the_harm_kind(tmp_path):
    def mutate(doc):
        for d in doc["decisions"]:
            if d["kind"] == "harm_trial":
                d["kind"] = "null_trial"
                break
    with pytest.raises(hsi.InventoryError, match="do not go together"):
        hsi.load(_write(tmp_path, mutate))


def test_a_safety_finding_must_be_in_safety_json(tmp_path):
    def mutate(doc):
        for d in doc["decisions"]:
            if d.get("safety"):
                d["safety"][0] = {"class_name": "Not A Condition", "rela": "ci_with"}
                break
    with pytest.raises(hsi.InventoryError, match="not a relation"):
        hsi.load(_write(tmp_path, mutate))


def test_an_unknown_kind_is_refused(tmp_path):
    def mutate(doc):
        doc["decisions"][0]["kind"] = "something_else"
    with pytest.raises(hsi.InventoryError, match="unknown kind"):
        hsi.load(_write(tmp_path, mutate))


def test_the_route_kind_is_read_from_the_path_structure():
    assert hsi.route_kind("compound → animal lifespan → lifespan → mortality") == "animal_lifespan"
    assert hsi.route_kind("compound → biomarker → disease") == "biomarker"
    assert hsi.route_kind("compound → gene → pathway → mechanism → disease") == "mechanism"
