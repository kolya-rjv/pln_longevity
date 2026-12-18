"""ITP cohort sizes (item B3-ITP of docs/atlas_pln/ACTION_POINTS.md).

What is held here:

* the page regenerates byte for byte from `data/atlas/itp_cohorts.json`, with no engine and no network;
* the JSON holds the 164 ITP rows of the DrugAge export, each with two readings, and the comparison stored in it is
  what the two readings give;
* the generic checks pass on the committed data and fail when they should: a number that is not in its quote, a
  reading changed after the comparison, a third look where the readings agree or on a value nobody read;
* the counts on the page are the JSON's own;
* the blank review sheet is unchanged, and nothing in the service reads the sizes.
"""
from __future__ import annotations

import copy
import csv
import io
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.atlas import itp_cohorts as itp  # noqa: E402


@pytest.fixture(scope="module")
def doc() -> dict:
    return itp.load()


def _first_cell(doc: dict) -> tuple[dict, str, str]:
    """A row and one filled (group, scope) of it."""
    for row in doc["rows"]:
        for key in row["cells"]:
            return (row, *key.split("."))
    raise AssertionError("no filled cell")


def test_the_page_is_what_the_json_renders(doc):
    assert itp.DOC.read_text(encoding="utf-8") == itp.render(doc)


def test_the_stored_comparison_is_what_the_readings_give(doc):
    assert itp.dump(itp.compared(doc)) == itp.DATA.read_text(encoding="utf-8")


def test_the_rows_are_the_itp_rows_of_drugage(doc):
    sheet = itp.sheet_rows()
    assert len(sheet) == 164 and len({r["pubmed_id"] for r in sheet}) == 15
    assert [r["row_id"] for r in doc["rows"]] == [r["row_id"] for r in sheet]
    assert set(doc["papers"]) == {r["pubmed_id"] for r in sheet}
    for row in doc["rows"]:
        assert set(row["readings"]) == set(itp.READERS)


def test_the_committed_data_passes_the_checks(doc):
    assert itp.problems(doc) == []


def test_every_size_is_written_in_its_quote(doc):
    for row in doc["rows"]:
        for reader in itp.READERS:
            for group in itp.GROUPS:
                for cell in row["readings"][reader].get(group, {}).values():
                    assert str(cell["n"]) in itp._numbers(cell["quote"]), (row["row_id"], reader)


def test_a_number_that_is_not_in_its_quote_is_caught(doc):
    bad = copy.deepcopy(doc)
    row, group, scope = _first_cell(bad)
    row["readings"]["first"][group][scope]["n"] += 1
    errs = itp.problems(bad)
    assert any("is not written in its quote" in e for e in errs)
    assert any("stored comparison" in e for e in errs)


def test_a_changed_reading_shows_as_a_difference(doc):
    bad = copy.deepcopy(doc)
    row, group, scope = _first_cell(bad)
    cell = row["readings"]["second"][group][scope]
    cell["quote"] = cell["quote"].replace(str(cell["n"]), str(cell["n"] + 1))
    cell["n"] += 1
    again = itp.compared(bad)
    got = next(r for r in again["rows"] if r["row_id"] == row["row_id"])["cells"][f"{group}.{scope}"]
    assert got["status"] == "differ" and "value" not in got and itp.final(got) is None
    del row["readings"]["second"][group][scope]
    again = itp.compared(bad)
    got = next(r for r in again["rows"] if r["row_id"] == row["row_id"])["cells"][f"{group}.{scope}"]
    assert got["status"] == "first_only" and itp.final(got) is None


def test_a_third_look_settles_only_a_difference_and_only_on_a_value_that_was_read(doc):
    bad = copy.deepcopy(doc)
    row, group, scope = _first_cell(bad)
    key = f"{row['row_id']}.{group}.{scope}"
    bad["reviews"] = {key: {"value": row["cells"][f"{group}.{scope}"]["value"], "reason": "looked again"}}
    assert any("nothing to settle" in e for e in itp.problems(itp.compared(bad)))

    cell = bad["rows"][doc["rows"].index(next(r for r in doc["rows"] if r["row_id"] == row["row_id"]))]
    second = cell["readings"]["second"][group][scope]
    second["quote"] = second["quote"].replace(str(second["n"]), str(second["n"] + 1))
    second["n"] += 1
    bad["reviews"][key]["value"] = second["n"] + 5
    assert any("neither reader recorded" in e for e in itp.problems(itp.compared(bad)))
    bad["reviews"][key]["value"] = second["n"]
    settled = itp.compared(bad)
    assert itp.problems(settled) == []
    got = next(r for r in settled["rows"] if r["row_id"] == row["row_id"])["cells"][f"{group}.{scope}"]
    assert itp.final(got) == second["n"]


def test_the_counts_add_up(doc):
    st = itp.stats(doc)
    assert st["rows"] == 164 and st["papers"] == 15
    assert st["rows_any"] + st["rows_none"] == st["rows"]
    assert sum(st["by_status"].values()) == st["cells"]
    assert st["usable_cells"] == st["by_status"]["agree"] + st["settled"]
    assert sum(itp.paper_stats(doc, p)["rows"] for p in doc["papers"]) == st["rows"]
    assert sum(itp.paper_stats(doc, p)["cells"] for p in doc["papers"]) == st["cells"]
    text = itp.DOC.read_text(encoding="utf-8")
    assert f"**{st['rows_any']} of {st['rows']}" in text
    assert f"**{st['rows_none']} rows have no size**" in text


def test_every_paper_has_its_link_and_coverage(doc):
    text = itp.DOC.read_text(encoding="utf-8")
    for pmid, paper in doc["papers"].items():
        assert f"https://doi.org/{paper['doi']}" in text
        assert paper["coverage"] in ("full", "partial", "no_sizes_in_text", "table_image")
        if paper["coverage"] != "full":
            assert paper["note"], pmid
        assert paper["source"]["kind"] in ("pmc_xml", "pmc_page") and paper["source"]["text_sha"]


def test_the_blank_sheet_is_unchanged_and_the_filled_one_holds_the_agreed_sizes(doc):
    out = io.StringIO()
    itp.write_sheet(out)
    blank = list(csv.DictReader(io.StringIO(out.getvalue())))
    assert len(blank) == 164
    assert all(r["treated_n"] == r["control_n"] == r["count_definition"] == "" for r in blank)
    out = io.StringIO()
    itp.write_sheet(out, doc)
    filled = {r["row_id"]: r for r in csv.DictReader(io.StringIO(out.getvalue()))}
    for row in doc["rows"]:
        for group in itp.GROUPS:
            size = itp.final(row["cells"].get(f"{group}.pooled"))
            assert filled[row["row_id"]][f"{group}_n"] == ("" if size is None else str(size))


def test_the_service_does_not_read_the_sizes():
    for path in (REPO / "pln_chat").rglob("*.py"):
        assert "itp_cohorts" not in path.read_text(encoding="utf-8"), path
