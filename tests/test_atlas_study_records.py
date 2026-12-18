"""Study records (scripts/atlas/study_records.py, data/atlas/study_records.json, docs/atlas_pln/STUDY_RECORDS.md).

What is pinned:

* the collector: which papers the atlas files cite, through a note, an EvidenceId, another atom or only a comment;
* numbers: how a number is read from a sentence, and that every number of a record must be written in the sentence
  quoted for it (with the two escapes: a number in words, a total given as its parts);
* the shape checks refuse what the format does not allow (a p-value with words, half an interval, more events than
  people, a link with no outcome and no reason);
* agreement with a note of the knowledge base is on the ratio scale: a stated 19% reduction is the ratio 0.81;
* the confidence a size gives is `pln_chat/core/tv_policy.py`'s formula;
* the second read: the sample is a fifth, fixed by a hash and by nothing in the records; agreement is counted per
  field; a difference nobody looked at fails;
* a group's size is not taken as the denominator of an outcome that was analysed in fewer people;
* `fetch` sends PubMed ids and nothing else;
* the stored files: the links are what the `.metta` files cite now, every cited paper has a record, every check
  passes (the quotes against the abstracts only where the local cache exists), and the page is what `render` writes.

    pytest tests/test_atlas_study_records.py -q
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path
from urllib.parse import parse_qs

import pytest

REPO = Path(__file__).resolve().parent.parent
for p in (str(REPO / "pln_chat"), str(REPO / "scripts" / "atlas")):
    if p not in sys.path:
        sys.path.insert(0, p)

import study_records as sr  # noqa: E402
from core import tv_policy  # noqa: E402


# ── the collector ─────────────────────────────────────────────────────────────────────────────────────────────

ATLAS = """
; a method paper, named only here: PMID:999
(Effect DrugA DiseaseX Neg (stv 0.6 0.85))
(EffectSource DrugA DiseaseX ChEMBLIndication "PMID:111; TRIAL; RCT; hazard ratio 0.8 (0.7-0.9) vs placebo" MultipleHumanTrials)
(EvidenceId DrugA DiseaseX "PMID:111")
(Effect DrugB DiseaseX Neg (stv 0.5 0.7))
(EffectSource DrugB DiseaseX PubMedRandomizedControlledTrial "PMID:222; one trial" SingleHumanTrial)
(EvidenceId DrugB DiseaseX "PMID:333")
(HumanNull DrugC DiseaseX "444" SingleHumanTrial)
(EvidenceId DrugZ DiseaseY "PMID:555")
"""


def _collected(tmp_path):
    (tmp_path / "atlas_x.metta").write_text(ATLAS, encoding="utf-8")
    return sr.collect(tmp_path)


def test_collect_finds_papers_in_notes_evidence_ids_facts_and_comments(tmp_path):
    got = _collected(tmp_path)
    assert list(got["papers"]) == ["111", "222", "333", "444"]
    (link,) = got["papers"]["111"]["links"]
    assert (link["from"], link["to"], link["sign"], link["stv"]) == ("DrugA", "DiseaseX", "Neg", [0.6, 0.85])
    assert link["cited_in"] == ["EffectSource", "EvidenceId"]
    assert link["category"] == "MultipleHumanTrials" and link["source_kind"] == "ChEMBLIndication"
    # an EvidenceId whose paper the note does not name still supports the link it sits on
    (by_id,) = got["papers"]["333"]["links"]
    assert (by_id["from"], by_id["cited_in"]) == ("DrugB", ["EvidenceId"])
    assert got["papers"]["444"]["links"] == [] and got["papers"]["444"]["facts"][0]["kind"] == "HumanNull"
    assert got["comment_only"] == {"999": ["atlas_x.metta"]}
    assert got["evidence_ids_without_link"] == [{"from": "DrugZ", "to": "DiseaseY", "pmid": "555", "file": "atlas_x.metta"}]
    assert got["counts"] == {"links": 2, "links_with_a_paper": 2, "papers": 4}


def test_an_effect_source_must_follow_its_effect(tmp_path):
    (tmp_path / "atlas_y.metta").write_text('(EffectSource DrugA DiseaseX Kind "PMID:1" Tier)', encoding="utf-8")
    with pytest.raises(ValueError):
        sr.collect(tmp_path)


def test_refresh_keeps_the_readers_pointer_and_lists_what_is_unread(tmp_path):
    got = _collected(tmp_path)
    doc = {"schema": sr.SCHEMA, "no_record": [], "records": [
        {"pmid": "111", "read": {"outcomes": [{"name": "death", "role": "primary", "quote": "x"}]},
         "links": [dict(got["papers"]["111"]["links"][0], outcome=0)], "facts": []}]}
    fresh = sr.refresh(doc, got, effects=[], tiers={"MultipleHumanTrials": 0.85})
    assert fresh["records"][0]["links"][0]["outcome"] == 0
    assert fresh["unread"] == ["222", "333", "444", "999"]
    assert fresh["collection"]["counts"]["papers"] == 4
    assert sr.coverage_problems(fresh, got) == [f"{p}: cited, with no record and no stated reason"
                                                for p in ("222", "333", "444", "999")]
    excused = dict(fresh, no_record=[{"pmid": p, "reason": "retracted"} for p in ("222", "333", "444", "999")])
    assert sr.coverage_problems(excused, got) == []


# ── numbers and quotes ────────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("text, expected", [
    ("We assigned 17,802 apparently healthy people", [17802.0]),
    ("hazard ratio 0·56 (95% CI 0·46-0·69; P<.001)", [0.56, 95.0, 0.46, 0.69, 0.001]),
    ("HbA1c fell in NCT00239681", []),
    ("in 2115 cases and 67 259 controls", [2115.0, 67.0, 259.0, 67259.0]),
])
def test_numbers_in(text, expected):
    assert sorted(sr.numbers_in(text)) == sorted(expected)


def _record(**read):
    return {"pmid": "1", "read": read, "links": [], "facts": []}


def test_every_number_must_be_written_in_its_quote():
    quote = "We assigned 17,802 people to rosuvastatin, 20 mg daily, or placebo."
    assert sr.check_numbers(_record(participants={"value": 17802, "quote": quote})) == []
    assert sr.check_numbers(_record(participants={"value": 17803, "quote": quote})) == [
        "participants.value: 17803 is not written in the quote"]
    # a number inside a text of the field counts too: the dose in an arm's label
    arms = [{"label": "rosuvastatin 40 mg", "role": "intervention", "quote": quote}]
    assert sr.check_numbers(_record(arms=arms)) == ["arms[0].label: 40 is not written in the quote"]


def test_a_number_in_words_and_a_total_given_as_parts():
    nine = {"value": 9, "quote": "Nine trials were included.", "written": "Nine"}
    assert sr.check_numbers(_record(studies=nine)) == []
    assert sr.check_numbers(_record(studies=dict(nine, written="Ten"))) == ["studies: 'Ten' is not in the quote"]
    parts = {"value": 2254, "sum_of": [1505, 749], "quote": "1505 were assigned to liraglutide and 749 to placebo."}
    assert sr.check_numbers(_record(participants=parts)) == []
    assert sr.check_numbers(_record(participants=dict(parts, value=2255))) == [
        "participants: value is not the sum of sum_of"]


def test_a_quote_must_be_in_the_abstract_that_was_read():
    entry = {"abstract": [{"label": "METHODS", "text": "We assigned 17,802 people."}]}
    rec = {"pmid": "1", "pubmed": {"abstract_sha": sr.abstract_sha(entry)},
           "read": {"participants": {"value": 17802, "quote": "We assigned 17,802 people."}}}
    assert sr.check_quotes(rec, entry) == []
    rec["read"]["participants"]["quote"] = "We assigned 17,802 patients."
    assert len(sr.check_quotes(rec, entry)) == 1
    changed = {"abstract": [{"label": "METHODS", "text": "We assigned 17,802 patients."}]}
    assert any("abstract_sha differs" in p for p in sr.check_quotes(rec, changed))


# ── shape ─────────────────────────────────────────────────────────────────────────────────────────────────────

def _trial():
    q = "x"
    return {"pmid": "1", "read": {
        "design": {"value": "randomised_trial", "quote": q},
        "participants": {"value": 200, "quote": q},
        "arms": [{"label": "drug", "role": "intervention", "n": 100, "quote": q},
                 {"label": "placebo", "role": "control", "n": 100, "quote": q}],
        "outcomes": [{"name": "death", "role": "primary", "quote": q,
                      "effect": {"measure": "hazard_ratio", "value": 0.8, "ci_low": 0.7, "ci_high": 0.9, "ci_level": 95,
                                 "p_value": "<0.001"},
                      "per_arm": [{"arm": 0, "events": 20}, {"arm": 1, "events": 25}]}],
        "follow_up": {"value": 2, "unit": "years", "statistic": "median", "quote": q}},
        "links": [{"file": "atlas_x.metta", "from": "DrugA", "to": "DiseaseX", "sign": "Neg", "outcome": 0}], "facts": []}


def test_a_well_formed_record_has_no_shape_problem():
    assert sr.check_shape(_trial()) == []


@pytest.mark.parametrize("change, problem", [
    (lambda r: r["read"]["design"].update(value="rct"), "design: 'rct' is not in the vocabulary"),
    (lambda r: r["read"]["outcomes"][0]["effect"].pop("ci_high"), "outcomes[0].effect: half an interval"),
    (lambda r: r["read"]["outcomes"][0]["effect"].update(ci_low=0.95), "outcomes[0].effect: interval bounds out of order"),
    (lambda r: r["read"]["outcomes"][0]["per_arm"][0].update(arm=2), "outcomes[0].per_arm[0]: arm 2 is not an index into arms"),
    (lambda r: r["read"]["outcomes"][0]["per_arm"][0].update(n=10),
     "outcomes[0].per_arm[0]: more with the event than the group has members"),
    (lambda r: r["read"]["outcomes"][0]["per_arm"][0].update(rate=1.2),
     "outcomes[0].per_arm[0]: a rate needs its unit, and a rate unit a rate"),
    (lambda r: r["read"]["outcomes"][0].update(hazard=1), "outcomes[0]: unknown key hazard"),
    (lambda r: r["read"]["follow_up"].update(unit="year"), "follow_up: unit 'year' is not in the vocabulary"),
    (lambda r: r["links"][0].pop("outcome"), "links[0]: no outcome pointer"),
    (lambda r: r["links"][0].update(outcome=None), "links[0]: no outcome and no reason"),
    (lambda r: r["links"][0].update(outcome=3), "links[0]: outcome 3 is not an index into outcomes"),
])
def test_the_shape_check_refuses(change, problem):
    rec = _trial()
    change(rec)
    assert problem in sr.check_shape(rec)


@pytest.mark.parametrize("p_value, ok", [
    ("<0.001", True), ("=0.03", True), ("=1.1 × 10-19", True),
    ("<0.001 for noninferiority", False), ("=0.03; unadjusted =0.05", False), ("0.03", False), ("<", False),
])
def test_a_p_value_is_a_sign_and_a_number_never_a_sentence(p_value, ok):
    rec = _trial()
    rec["read"]["outcomes"][0]["effect"]["p_value"] = p_value
    assert (sr.check_shape(rec) == []) is ok


# ── agreement with the knowledge base ─────────────────────────────────────────────────────────────────────────

def test_a_stated_reduction_agrees_with_the_ratio_the_note_carries():
    kb = {"measure": "relative risk", "value": 0.81, "ci_low": 0.68, "ci_high": 0.97}
    reduction = {"measure": "relative_reduction_percent", "value": 19, "ci_low": 3, "ci_high": 32}
    assert sr.ratio_forms(reduction) == [(0.81, 0.68, 0.97)]
    assert sr.agrees_with_kb(reduction, kb)
    assert sr.agrees_with_kb({"measure": "relative_risk", "value": 0.81, "ci_low": 0.68, "ci_high": 0.97}, kb)
    assert not sr.agrees_with_kb(dict(reduction, ci_high=31), kb)
    assert not sr.agrees_with_kb({"measure": "relative_risk", "value": 0.81}, kb)      # a note's interval must be read too
    assert not sr.agrees_with_kb(None, kb)
    assert sr.ratio_forms({"measure": "relative_increase_percent", "value": 48, "ci_low": 20, "ci_high": 83}) == [
        (1.48, 1.2, 1.83)]


def test_a_disagreement_needs_a_verdict_and_a_reader_error_must_be_gone():
    rec = _trial()
    rec["links"][0]["kb_effect"] = {"measure": "hazard ratio", "value": 0.76, "ci_low": 0.66, "ci_high": 0.86}
    doc = {"records": [rec], "kb_disagreements": []}
    (found,) = sr.all_kb_disagreements(doc)
    assert (found["pmid"], found["link"], found["file"]) == ("1", "DrugA>DiseaseX", "atlas_x.metta")
    assert len(sr.disagreement_problems(doc)) == 1
    doc["kb_disagreements"] = [dict(found, verdict="knowledge_base_error", note="the note has another trial's number")]
    assert sr.disagreement_problems(doc) == []
    doc["kb_disagreements"] = [dict(found, verdict="reader_error", note="misread")]
    assert any("still in the record" in p for p in sr.disagreement_problems(doc))
    assert sr.kb_comparison_counts(doc) == {"pairs": 1, "with_kb_effect": 1, "agree": 0, "differ": 1}


def test_direction_and_null_facts():
    assert sr.effect_direction({"measure": "hazard_ratio", "value": 0.8}) == "Neg"
    assert sr.effect_direction({"measure": "relative_reduction_percent", "value": 19}) == "Neg"
    assert sr.effect_direction({"measure": "relative_increase_percent", "value": 48}) == "Pos"
    assert sr.effect_direction({"measure": "mean_difference", "value": 8.8}) == "Pos"
    assert sr.effect_direction({"measure": "hazard_ratio", "value": 1.0}) is None
    assert sr.effect_direction({"measure": "other", "value": 3}) is None
    rec = _trial()
    rec["links"][0]["sign"] = "Pos"                    # the link says "raises", the read ratio is below 1
    doc = {"records": [rec], "kb_observations": []}
    assert len(sr.direction_problems(doc)) == 1
    doc["kb_observations"] = [{"pmid": "1", "link": "DrugA>DiseaseX", "kind": "stated_for_the_opposite_change",
                               "text": "the ratio is per decrease"}]
    assert sr.direction_problems(doc) == [] and sr.observation_problems(doc) == []
    rec["facts"] = [{"kind": "HumanNull", "file": "atlas_x.metta", "atom": '(HumanNull DrugA DiseaseX "1" SingleHumanTrial)',
                     "outcome": 0}]
    assert len(sr.null_fact_problems(doc)) == 1        # 0.7 to 0.9 does not include 1
    rec["read"]["outcomes"][0]["effect"].update(value=0.98, ci_low=0.88, ci_high=1.09)
    assert sr.null_fact_problems(doc) == []


# ── what a record gives downstream ────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("n", [17, 800, 1867, 17802])
@pytest.mark.parametrize("k", [sr.K_LIBPLN, sr.K_PETTACHAINER])
def test_the_confidence_of_a_size_is_tv_policys(n, k):
    assert sr.count_to_confidence(n, k) == tv_policy.count_to_confidence(n, k)


def test_the_two_ks_are_the_ones_the_policy_names():
    assert sr.K_PETTACHAINER == tv_policy.BETA_VARIANCE_K and sr.K_LIBPLN == 1.0


def test_study_size_prefers_participants_then_cases_and_controls_then_an_outcome():
    q = {"quote": "x"}
    assert sr.study_size(_record(participants=dict(q, value=200))) == {"n": 200, "basis": "participants"}
    assert sr.study_size(_record(cases=dict(q, value=30), controls=dict(q, value=70))) == {"n": 100, "basis": "cases + controls"}
    assert sr.study_size(_record(outcomes=[{"name": "a", "participants": 40}, {"name": "b", "participants": 90}])) == {
        "n": 90, "basis": "largest outcome"}
    assert sr.study_size(_record()) is None


def test_two_sided_levels():
    rec = _trial()
    outcome = rec["read"]["outcomes"][0]
    both = sr.two_sided(rec, outcome)
    assert both["level"] == "counts_and_sizes"
    assert [(r["events"], r["n"]) for r in both["treated"] + both["comparison"]] == [(20, 100), (25, 100)]
    del rec["read"]["arms"][1]["n"]
    assert sr.two_sided(rec, outcome)["level"] == "counts"
    outcome["per_arm"] = [{"arm": 0, "percent": 9.3, "n": 100}, {"arm": 1, "percent": 11.4, "n": 100}]
    assert sr.two_sided(rec, outcome)["level"] == "percent_and_sizes"
    outcome["per_arm"] = [{"arm": 0, "percent": 9.3}, {"arm": 1, "percent": 11.4}]
    assert sr.two_sided(rec, outcome)["level"] == "percent"
    outcome["per_arm"] = [{"arm": 0, "rate": 1.27, "rate_unit": "% per year"}, {"arm": 1, "rate": 1.6, "rate_unit": "% per year"}]
    assert sr.two_sided(rec, outcome)["level"] == "rates"
    outcome["per_arm"] = [{"arm": 0, "events": 20}]              # one side only
    assert sr.two_sided(rec, outcome) is None and sr.two_sided(rec, None) is None


def test_a_groups_size_is_not_the_denominator_of_an_outcome_analysed_in_fewer_people():
    rec = _trial()
    outcome = rec["read"]["outcomes"][0]
    assert sr.two_sided(rec, outcome)["level"] == "counts_and_sizes"
    outcome["participants"] = 190                                 # radiographs were obtained for 190 of the 200
    assert sr.two_sided(rec, outcome)["level"] == "counts"
    outcome["per_arm"] = [{"arm": 0, "events": 20, "n": 96}, {"arm": 1, "events": 25, "n": 94}]
    assert sr.two_sided(rec, outcome)["level"] == "counts_and_sizes"   # the denominators printed with the counts


# ── the second read ───────────────────────────────────────────────────────────────────────────────────────────

def test_the_sample_is_a_fifth_fixed_by_a_hash():
    pmids = [str(n) for n in range(1000, 1195)]
    sample = sr.sample_pmids(pmids)
    assert len(sample) == 39 and set(sample) <= set(pmids)
    assert sample == sr.sample_pmids(list(reversed(pmids))) == sorted(sample, key=int)
    assert len(sr.sample_pmids(pmids[:6])) == 2                   # a fifth, rounded up
    assert sr.sample_pmids([]) == []


def _second_of(rec):
    return {"records": [copy.deepcopy(rec)], "sample": {"pmids": [rec["pmid"]]}}


def test_agreement_is_counted_per_field_where_either_reader_filled_it():
    first = _trial()
    second = _second_of(first)
    rows = {r["field"]: r for r in sr.agreement({"1": first}, second)["fields"]}
    assert rows["participants"]["same"] == 1 and rows["effect value"]["same"] == 1
    assert rows["cases"]["both_empty"] == 1 and sr.agreement_rate(rows["cases"]) is None
    assert sr.agreement_rate(rows["interval"]) == 1.0
    other = second["records"][0]["read"]
    other["participants"]["value"] = 201
    other["outcomes"][0]["effect"].update(ci_low=0.71)
    del other["follow_up"]
    other["outcomes"][0]["effect"]["p_value"] = "<.001"           # the same p-value, printed without the zero
    result = sr.agreement({"1": first}, second)
    rows = {r["field"]: r for r in result["fields"]}
    assert rows["participants"]["differ"] == 1 and rows["interval"]["differ"] == 1
    assert rows["follow-up (value and unit)"]["first_only"] == 1 and rows["p-value"]["same"] == 1
    assert {(d["field"], d["kind"]) for d in result["differences"]} == {
        ("participants", "differ"), ("interval", "differ"), ("follow-up (value and unit)", "first_only"),
        ("follow-up statistic", "first_only")}


def test_a_difference_between_the_reads_must_be_looked_at():
    first = _trial()
    second = _second_of(first)
    second["records"][0]["read"]["participants"]["value"] = 201
    doc = {"records": [first]}
    assert any("has not been looked at" in p for p in sr.review_problems(doc, second))
    second["review"] = [{"pmid": "1", "fields": ["participants"], "cause": "second_read_error", "note": "201 is a typo"}]
    assert sr.review_problems(doc, second) == []
    second["review"].append({"pmid": "1", "fields": ["design"], "cause": "judgement", "note": "none"})
    assert any("do not differ there" in p for p in sr.review_problems(doc, second))
    # a correction of the first read keeps the record as it was, so the agreement as first measured can be recomputed
    second["review"] = [{"pmid": "1", "fields": ["participants"], "cause": "first_read_corrected", "note": "was 200"}]
    assert any("does not keep the record as it was" in p for p in sr.review_problems(doc, second))
    second["corrected_after"] = [{"pmid": "1", "what": "participants", "before": copy.deepcopy(first)}]
    first["read"]["participants"]["value"] = 201
    assert sr.review_problems(doc, second) == []
    assert sr.agreement({"1": first}, second)["differences"] == []


def test_a_link_said_to_rest_on_another_outcome_needs_that_outcome_in_the_first_read():
    first = _trial()
    closer = {"name": "admission to hospital", "role": "secondary", "quote": "x",
              "effect": {"measure": "hazard_ratio", "value": 0.6, "ci_low": 0.5, "ci_high": 0.7}}
    second = _second_of(first)
    second["records"][0]["read"]["outcomes"].append(copy.deepcopy(closer))
    second["records"][0]["links"][0]["outcome"] = 1
    doc = {"records": [first]}
    differing = sorted({d["field"] for d in sr.agreement({"1": first}, second)["differences"]})
    second["review"] = [{"pmid": "1", "anchors": ["DrugA>DiseaseX"], "fields": differing,
                         "cause": "link_rests_on_the_notes_outcome", "note": "the note gives death"}]
    assert sr.other_outcome_links(doc, second) == [
        {"pmid": "1", "anchor": "DrugA>DiseaseX", "named": True, "held_then": False, "held_now": False}]
    assert any("does not state the result of the outcome the second reader chose" in p
               for p in sr.review_problems(doc, second))
    # the first read is given the outcome it had left out: the link stays where it was, the record as it was is kept
    second["corrected_after"] = [{"pmid": "1", "what": "the closer outcome was added", "before": copy.deepcopy(first)}]
    first["read"]["outcomes"].append(copy.deepcopy(closer))
    assert sr.review_problems(doc, second) == []
    assert sr.other_outcome_links(doc, second)[0] == {
        "pmid": "1", "anchor": "DrugA>DiseaseX", "named": True, "held_then": False, "held_now": True}
    # an outcome with no estimate is held when every figure it gives per arm is
    counts = {"name": "x", "per_arm": [{"arm": 0, "events": 20}, {"arm": 1, "events": 25}]}
    assert sr.holds_outcome(first, counts)
    assert not sr.holds_outcome(first, {"name": "x", "per_arm": [{"arm": 0, "events": 21}, {"arm": 1, "events": 25}]})
    assert not sr.holds_outcome(first, {"name": "x"})
    # a link the second reader rested on no outcome at all
    second["records"][0]["links"][0].update(outcome=None, outcome_note="no result for the disease as a whole")
    assert sr.other_outcome_links(doc, second)[0]["named"] is False


def _numbered(n):
    rec = _trial()
    rec["pmid"] = str(n)
    return rec


def test_the_agreement_can_be_counted_for_one_round_of_the_second_read():
    a, b = _numbered(1), _numbered(2)
    second = {"records": [copy.deepcopy(a), copy.deepcopy(b)], "sample": {"pmids": ["1"]}, "rest": {"pmids": ["2"]}}
    second["records"][1]["read"]["participants"]["value"] = 201
    first = {"1": a, "2": b}
    assert sr.second_rounds(second) == [("sample", ["1"]), ("rest", ["2"])]
    assert sr.second_rounds({"sample": {"pmids": ["1"]}}) == [("sample", ["1"])]
    assert sr.agreement(first, second, ["1"])["differences"] == []
    assert [(d["pmid"], d["field"]) for d in sr.agreement(first, second, ["2"])["differences"]] == [("2", "participants")]
    row = {r["field"]: r for r in sr.agreement(first, second)["fields"]}["participants"]
    assert (row["same"], row["differ"]) == (1, 1)


def test_a_paper_read_twice_is_in_the_sample_or_listed_as_read_after_it():
    records = [_numbered(n) for n in range(1, 7)]
    doc = {"records": records}
    sample = sr.sample_pmids(r["pmid"] for r in records)
    others = [r["pmid"] for r in records if r["pmid"] not in sample]
    assert len(sample) == 2 and len(others) == 4
    by_pmid = {r["pmid"]: r for r in records}
    second = {"records": [copy.deepcopy(by_pmid[p]) for p in sample], "sample": {"pmids": sample}}

    def about_the_rounds():
        return [p for p in sr.second_read_problems(doc, second, None) if "sample" in p or "`rest`" in p]

    assert about_the_rounds() == []
    second["records"].append(copy.deepcopy(by_pmid[others[0]]))
    assert any("in neither the sample nor `rest`" in p for p in about_the_rounds())
    second["rest"] = {"pmids": [others[0]]}
    assert about_the_rounds() == []
    second["rest"]["pmids"] = [others[0], others[1]]
    assert any(f"{others[1]}: listed under `rest`, not read a second time" in p for p in about_the_rounds())
    second["rest"]["pmids"] = [others[0], sample[0]]
    assert any(f"{sample[0]}: listed under `rest`, but it is in the sample" in p for p in about_the_rounds())
    second["rest"]["pmids"] = [others[0], others[0]]
    assert any("names a paper twice" in p for p in about_the_rounds())


# ── fetch ─────────────────────────────────────────────────────────────────────────────────────────────────────

PUBMED_XML = """<?xml version="1.0"?>
<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>111</PMID><Article>
<Journal><JournalIssue><PubDate><Year>2008</Year></PubDate></JournalIssue><ISOAbbreviation>N Engl J Med</ISOAbbreviation></Journal>
<ArticleTitle>A trial.</ArticleTitle>
<Abstract><AbstractText Label="METHODS">We assigned <i>17,802</i> people.</AbstractText>
<AbstractText Label="RESULTS">The hazard ratio was 0.56.</AbstractText></Abstract>
<PublicationTypeList><PublicationType>Randomized Controlled Trial</PublicationType></PublicationTypeList>
</Article></MedlineCitation>
<PubmedData><ArticleIdList><ArticleId IdType="doi">10.1/x</ArticleId></ArticleIdList>
<ReferenceList><Reference><ArticleIdList><ArticleId IdType="doi">10.9/another-paper</ArticleId></ArticleIdList></Reference></ReferenceList>
</PubmedData></PubmedArticle></PubmedArticleSet>"""


def test_fetch_sends_pubmed_ids_and_nothing_else():
    httpx = pytest.importorskip("httpx")
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, text=PUBMED_XML)

    got = sr.fetch_abstracts(["111"], transport=httpx.MockTransport(handler))
    (request,) = seen
    assert request.method == "POST" and str(request.url) == sr.EUTILS
    assert parse_qs(request.content.decode()) == {"db": ["pubmed"], "id": ["111"], "retmode": ["xml"]}
    assert request.headers["user-agent"] == sr.USER_AGENT and "@" not in sr.USER_AGENT
    assert not {"cookie", "authorization", "from"} & set(request.headers)
    entry = got["111"]
    assert entry["doi"] == "10.1/x" and entry["year"] == 2008                 # its own DOI, not a reference's
    assert entry["abstract"][0] == {"label": "METHODS", "text": "We assigned 17,802 people."}
    assert [s["text"] for s in sr.abstract_sentences(entry)] == ["We assigned 17,802 people.", "The hazard ratio was 0.56."]
    with pytest.raises(ValueError):
        sr.fetch_abstracts(["111 OR cancer"], transport=httpx.MockTransport(handler))


# ── the stored files ──────────────────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def stored():
    doc = sr.load_doc()
    return {"doc": doc, "second": sr.load_second(), "collected": sr.collect(), "effects": sr.snapshot_effects(),
            "cache": sr.load_cache() or None}


def test_the_stored_links_are_what_the_knowledge_base_cites_now(stored):
    assert sr.refresh(stored["doc"], stored["collected"], stored["effects"]) == stored["doc"]


def test_every_cited_paper_has_a_record_or_a_stated_reason(stored):
    doc = stored["doc"]
    assert doc["unread"] == [] and sr.coverage_problems(doc, stored["collected"]) == []
    cited = set(stored["collected"]["papers"]) | set(stored["collected"]["comment_only"])
    assert {r["pmid"] for r in doc["records"]} | {n["pmid"] for n in doc["no_record"]} == cited


def test_every_check_passes_on_the_stored_records(stored):
    # without the local cache of abstracts (it is not committed) the quotes are not compared with PubMed's text
    failed = {what: problems[:5] for what, problems in sr.run_checks(
        stored["doc"], stored["second"], stored["cache"], stored["collected"], stored["effects"]) if problems}
    assert failed == {}


def test_no_abstract_is_stored_only_the_sentences_quoted_and_a_hash(stored):
    for rec in stored["doc"]["records"]:
        assert "abstract" not in rec["pubmed"] and len(rec["pubmed"]["abstract_sha"]) == 16


def test_the_second_read_is_the_hash_sample_then_the_rest_and_was_read_blind(stored):
    doc, second = stored["doc"], stored["second"]
    assert second is not None and second["schema"] == sr.SECOND_SCHEMA
    assert second["sample"]["pmids"] == sr.sample_pmids(r["pmid"] for r in doc["records"])
    rounds = dict(sr.second_rounds(second))
    rest = rounds.get("rest", [])
    assert not set(rounds["sample"]) & set(rest) and len(set(rest)) == len(rest)
    assert sorted(r["pmid"] for r in second["records"]) == sorted(rounds["sample"] + rest)
    for rec in second["records"]:                # a second-read record carries no note and no truth value
        assert all(set(l) <= {"file", "from", "to", "sign", "outcome", "outcome_note"} for l in rec["links"])
    raw = sr.agreement(sr.first_read_as_compared(doc, second), second)
    assert {(d["pmid"], d["anchor"], d["field"]) for d in raw["differences"]} == {u for u, _ in sr.review_units(second)}


def test_every_disagreement_with_a_note_has_a_verdict(stored):
    doc = stored["doc"]
    counts = sr.kb_comparison_counts(doc)
    open_entries = [e for e in doc["kb_disagreements"] if not e.get("resolved")]
    assert counts["differ"] == len(open_entries) and counts["agree"] + counts["differ"] == counts["with_kb_effect"]
    assert all(e["verdict"] in sr.VERDICTS and e["note"] for e in doc["kb_disagreements"])


def test_the_page_is_what_render_writes(stored):
    assert sr.DOC.read_text(encoding="utf-8") == sr.render(stored["doc"], stored["second"])


def test_the_command_line(stored, capsys):
    assert sr.main(["collect", "--check"]) == 0
    assert sr.main(["render", "--check"]) == 0
    assert sr.main(["check"] + ([] if stored["cache"] else ["--offline"])) == 0
    assert "FAIL" not in capsys.readouterr().out


def test_nonstandard_interval_coverage_survives_collection():
    effects = sr.snapshot_effects()
    valsartan = next(r for r in sr.load_doc()["records"] if r["pmid"] == "11759645")
    for link in valsartan["links"]:
        kb = sr.kb_effect_of(link, valsartan["pmid"], effects)
        assert kb["ci_level"] == 97.5
        assert not sr.agrees_with_kb(dict(kb, ci_level=95), kb)


def test_citation_role_separates_overlap_and_class_estimates_from_direct_measurements():
    papers = sr.collect()["papers"]

    def link(pmid, compound, target):
        return next(r for r in papers[pmid]["links"] if r["from"] == compound and r["to"] == target)

    assert link("28770324", "Metformin", "Biomarker_HbA1c")["citation_role"] == "overlap_only"
    assert "citation_role" not in link("9742977", "Metformin", "Biomarker_HbA1c")
    assert link("26000442", "Torsemide", "Biomarker_SystolicBloodPressure")["citation_role"] == "class_estimate"
    assert link("1386652", "Captopril", "CongestiveHeartFailure")["citation_role"] == "parent_ceiling"
