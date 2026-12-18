"""B7 source checks (item B7-sources): the page is what the data renders, and the data stays tied to the audit.

The verdicts are a reader's and are not tested here. What is tested is that the page cannot drift from the data file,
that the list of links is derived from the 56 observations and not chosen, and that a verdict cannot outlive the link
it was made for.
"""
import copy
import json
import sys
from collections import Counter
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.atlas import b7_source_checks as b7  # noqa: E402


@pytest.fixture(scope="module")
def data():
    return b7.load()


def _copy(tmp_path, data, change):
    """A changed copy of the data file; returns its path."""
    doc = copy.deepcopy(data["doc"])
    change(doc)
    path = tmp_path / "b7_source_checks.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


# ---------------------------------------------------------------- the page

def test_the_page_is_what_the_data_renders():
    assert b7.main(["--check"]) == 0


def test_check_fails_on_an_edited_page(tmp_path, data):
    page = tmp_path / "B7_SOURCE_CHECKS.md"
    page.write_text(b7.render(data).replace("not supported", "supported", 1), encoding="utf-8")
    assert b7.main(["--check", "--report", str(page)]) == 1
    assert b7.main(["--check", "--report", str(tmp_path / "missing.md")]) == 1


def test_the_page_gives_the_counts_of_the_data(data):
    page = b7.render(data)
    verdicts = Counter(e["verdict"] for e in data["doc"]["entries"])
    assert sum(verdicts.values()) == len(data["doc"]["entries"])
    assert (f"**Verdicts:** {verdicts['supported']} supported as stored, {verdicts['supported_narrower']} supported with a "
            f"narrower claim, {verdicts['not_supported']} not supported as stored.") in page
    for entry in data["doc"]["entries"]:
        assert f"`{entry['link']}`" in page
        assert entry["quote"].replace("|", "\\|") in page


def test_a_changed_verdict_changes_the_page(tmp_path, data):
    def change(doc):
        once = {(r["link"], r["pmid"]) for r in doc["second_read"]["not_read"]}  # no second verdict to contradict
        entry = next(e for e in doc["entries"] if (e["link"], e["pmid"]) in once and e["verdict"] == "not_supported")
        entry["verdict"] = "supported_narrower"
    assert b7.main(["--check", "--data", str(_copy(tmp_path, data, change))]) == 1


# ---------------------------------------------------------------- the list

def test_every_observation_of_the_audit_is_classed_once(data):
    audit = data["records"]["kb_observations"]
    rows = data["doc"]["derivation"]["observations"]
    assert [(r["pmid"], r["kind"]) for r in rows] == [(o["pmid"], o["kind"]) for o in audit]
    assert {r["status"] for r in rows} == {"open", "closed"}


def test_the_entries_are_the_links_of_the_open_observations(data):
    records = data["records"]
    expected = set()
    for row, obs in zip(data["doc"]["derivation"]["observations"], records["kb_observations"]):
        if row["status"] == "open":
            expected |= {(link, obs["pmid"]) for link in b7.expected_links(records, obs)}
    keys = [(e["link"], e["pmid"]) for e in data["doc"]["entries"]]
    assert len(keys) == len(set(keys))
    assert set(keys) == expected


def test_a_missing_or_an_extra_entry_is_refused(tmp_path, data):
    assert b7.main(["--check", "--data", str(_copy(tmp_path, data, lambda doc: doc["entries"].pop()))]) == 2

    def reopen(doc):
        row = next(r for r in doc["derivation"]["observations"] if r["status"] == "closed")
        row.update(status="open", question="follow_up")
    assert b7.main(["--check", "--data", str(_copy(tmp_path, data, reopen))]) == 2


# ---------------------------------------------------------------- the entries

def test_each_entry_is_complete(data):
    for entry in data["doc"]["entries"]:
        assert entry["verdict"] in b7.VERDICTS
        assert entry["quote"] and entry["location"]
        assert set(entry["checks"]) == set(b7.CHECKS)
        if entry["verdict"] != "supported":
            assert entry["proposal"] and entry["paper_supports"], entry["link"]
        if entry["certainty"] == "judgement":
            assert entry["uncertain_because"], entry["link"]


def test_an_abstract_only_read_is_marked(data):
    papers = data["doc"]["papers"]
    for entry in data["doc"]["entries"]:
        paper = papers[entry["pmid"]]
        assert paper["read"] in ("full_text", "abstract_only")
        assert (paper["read"] == "full_text") == bool(paper["pmcid"])
        if paper["read"] == "abstract_only":
            assert "abstract" in entry["location"].lower(), entry["link"]


def test_a_verdict_does_not_outlive_its_link(tmp_path, data):
    """If the stored link changes in study_records.json, the copy an entry was judged against no longer matches."""
    records = copy.deepcopy(data["records"])
    entry = data["doc"]["entries"][0]
    rec = next(r for r in records["records"] if r["pmid"] == entry["pmid"])
    link = next(item for item in rec["links"] if f"{item['from']}>{item['to']}" == entry["link"])
    link["note"] = link["note"] + " (reworded)"
    path = tmp_path / "study_records.json"
    path.write_text(json.dumps(records), encoding="utf-8")
    assert b7.main(["--check", "--records", str(path)]) == 2


@pytest.mark.parametrize("change", [
    lambda e: e.update(quote=""),
    lambda e: e.update(location=""),
    lambda e: e.update(verdict="partly"),
    lambda e: e.update(proposal=None),
    lambda e: e["checks"].pop("population"),
])
def test_a_malformed_entry_is_refused(data, change):
    doc = copy.deepcopy(data["doc"])
    change(next(e for e in doc["entries"] if e["verdict"] == "supported_narrower"))
    assert b7.validate(doc, data["records"])


def test_not_supported_names_the_check_that_fails(data):
    for entry in data["doc"]["entries"]:
        fits = {entry["checks"][c]["fits"] for c in b7.CHECKS}
        if entry["verdict"] == "not_supported":
            assert "no" in fits, entry["link"]
        if entry["verdict"] == "supported":
            assert "no" not in fits and "narrower" not in fits, entry["link"]


# ---------------------------------------------------------------- the second read

def test_the_second_read_covers_each_entry_once_or_says_why_not(data):
    second = data["doc"]["second_read"]
    keys = {(e["link"], e["pmid"]) for e in data["doc"]["entries"]}
    read = [(r["link"], r["pmid"]) for r in second["entries"]]
    skipped = [(r["link"], r["pmid"]) for r in second["not_read"]]
    assert len(read) == len(set(read)) and not set(read) & set(skipped)
    assert set(read) | set(skipped) == keys
    assert not skipped or second["not_read_reason"]


def test_where_the_two_reads_differ_both_are_shown(data):
    first = {(e["link"], e["pmid"]): e for e in data["doc"]["entries"]}
    page = b7.render(data)
    differ = [r for r in data["doc"]["second_read"]["entries"] if r["verdict"] != first[(r["link"], r["pmid"])]["verdict"]]
    same = len(data["doc"]["second_read"]["entries"]) - len(differ)
    assert f"Same verdict: **{same} of {len(data['doc']['second_read']['entries'])}**" in page
    for row in differ:
        assert row["reason"] and row["resolution"]
        assert first[(row["link"], row["pmid"])]["certainty"] == "judgement"
        assert row["resolution"].replace("|", "\\|") in page
