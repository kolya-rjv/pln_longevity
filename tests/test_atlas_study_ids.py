"""One paper is one study to the atlas ranker however its id was written (item G13 of docs/atlas_pln/ACTION_POINTS.md).

The defect: an Atlas link names a paper `PMID:27841876`, the DrugAge build names it `PMID_27841876`, and the ranker's
evidence units did not see one paper in the two spellings, so a candidate's direct link and its animal-lifespan route on
that paper were revised together as independent evidence.

What is pinned:

* `core/study_ids.py` reads every spelling as one id, and the ranker and the two-arm table use that one function;
* the wider reading changes no comparison the knowledge base makes today: on the Atlas files and on the test fixture,
  every `EvidenceId` and `HumanNull` id is grouped as before and cites the same references as before;
* the evidence units: with the request's `one_paper_one_unit` the two spellings name ONE unit, without it two, and two
  Atlas links that cite one paper are joined by neither (that stays the job of `EvidenceId`);
* the request field: off by default, accepted by the request, the HTTP model and the request log;
* on the engine (marker `petta`): with the switch off the response is the one of a request that never named it; with it
  on, the candidate whose direct link and DrugAge rows share a paper loses the weaker of the two routes from the revision,
  under the default rule set and inside a `tv_policy` block, and no other item moves.

The numbers of the real knowledge base are in docs/atlas_pln/eval/STUDY_ID_REPORT.md (scripts/atlas/eval/study_id_report.py):
the last tests hold that page to its JSON, the JSON's summary to its own records, and the inventory of comparisons to
the code it names. They need no engine; `python -m scripts.atlas.eval.study_id_report --check --engine` ranks again.

    pytest tests/test_atlas_study_ids.py -q
"""
from __future__ import annotations

import json
import re
import shutil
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
from core import pln_chainer as pc  # noqa: E402
from core import study_ids as si  # noqa: E402
from core.metta_runtime import PettaRuntime  # noqa: E402
from scripts.atlas.eval import study_id_report as report  # noqa: E402

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "atlas"
ROWS = FIXTURE / "atlas_drugage_rows.metta"
LABEL = "Cardiovascular disease including congestive cardiac failure"
TOL = 1e-12
PAPER = "900001"


def _real_petta_available() -> bool:
    try:
        return PettaRuntime().available() and PettaRuntime().run_program("", ["!(+ 1 2)"]) == [["3"]]
    except Exception:
        return False


REAL_PETTA = _real_petta_available()
requires_petta = pytest.mark.skipif(not REAL_PETTA, reason="PeTTa is not installed here (bash scripts/setup_petta.sh)")


def real_petta(fn):
    return pytest.mark.petta(requires_petta(fn))


# ── the one function ────────────────────────────────────────────────────────────

def test_every_spelling_of_a_paper_reads_as_one_id():
    spellings = ["PMID:27841876", "PMID_27841876", "PMID 27841876", " pmid: 27841876 ", "Pmid-27841876", "27841876",
                 "PMID_PMID_27841876"]
    assert {si.study_id(s) for s in spellings} == {"27841876"}
    assert {si.pubmed_id(s) for s in spellings} == {"27841876"}
    assert {si.study_key(s) for s in spellings} == {"PMID:27841876"}
    assert all(si.same_study(spellings[0], s) for s in spellings)
    assert not si.same_study("PMID:27841876", "PMID_2784187")


def test_an_id_of_another_scheme_is_left_as_written():
    for sid in ("CHEMBL13:phase4", "FDA set_id:ff06d68f-d65f-d097-e053-6294a90a7e5f", "NCT00000001", "Approval:CHEMBL1487",
                "fixture:colchicine-rct"):
        assert si.study_id(f"  {sid} ") == sid and si.study_key(sid) == sid and si.pubmed_id(sid) is None
    # "PMID" is a mark only when a separator follows it, and a number of ten digits is not a PubMed id
    assert si.study_id("PMIDX1") == "PMIDX1" and si.pubmed_id("PMID:1234567890") is None
    assert si.study_id("PMID_FIXTURE_1") == si.study_id("PMID:FIXTURE_1") == "FIXTURE_1" and si.pubmed_id("PMID_FIXTURE_1") is None


def test_the_papers_a_reference_cites():
    ref = "PMID:18997196; JUPITER; RCT; hazard ratio 0.56 (0.46-0.69) vs placebo; overlaps PMID_27841876 and pmid 7; PMID:18997196"
    assert si.cited_pubmed_ids(ref) == ["18997196", "27841876", "7"]
    assert si.cited_pubmed(ref) == [("18997196", "PMID:18997196"), ("27841876", "PMID_27841876"), ("7", "pmid 7")]
    assert si.cites(ref, "PMID_18997196") and si.cites(ref, "27841876") and si.cites(ref, "PMID:7")
    # a number is cited whole: PMID:123 is not in PMID:1234, and a word ending in "pmid" is not a mark
    assert not si.cites("PMID:1234", "PMID:123") and not si.cites("xpmid:55", "55")
    assert si.cites("CHEMBL13:phase4; label", "CHEMBL13:phase4") and not si.cites("", "PMID:1") and not si.cites(None, "")


def test_the_ranker_and_the_two_arm_table_read_ids_with_that_function():
    assert ar.study_id is si.study_id
    # the id the ranker has always compared: an EvidenceId against a HumanNull (tests/test_atlas_ranker.py)
    assert ar.study_id(" PMID: 33333333 ") == ar.study_id("pmid:33333333") == ar.study_id("33333333") == "33333333"
    table = atlas_tv.TwoSidedTable({"links": [{"from": "A", "to": "D", "sign": "Neg", "pmid": "10376614"}]})
    link = {"from": "A", "to": "D", "sign": "Neg"}
    assert table.get(link) is not None                                       # a link that names no paper
    for named in ({"study": ["PMID:10376614"]}, {"papers": ["PMID_10376614"]}, {"study": ["10376614", "CHEMBL13:phase4"]}):
        assert table.get({**link, **named}) is not None, named
    assert table.get({**link, "study": ["PMID:10376615"]}) is None           # the trial of another paper
    assert table.get({**link, "sign": "Pos"}) is None


# ── nothing the knowledge base compares today reads differently ─────────────────

def _old_study_id(sid: str) -> str:
    """`atlas_ranker.study_id` as it was before G13 (commit 7afa6cf): only a leading "PMID:" dropped."""
    s = sid.strip()
    if s[:5].casefold() == "pmid:":
        s = s[5:].strip()
    return s


_EVIDENCE_ID = re.compile(r'^\(EvidenceId (\S+) (\S+) "([^"]*)"\)')
_HUMAN_NULL = re.compile(r'^\(HumanNull (\S+) (\S+) "([^"]*)" (\S+)\)')
_EFFECT_SOURCE = re.compile(r'^\(EffectSource (\S+) (\S+) (\S+) "([^"]*)" (\S+)\)')


def _atlas_files(where: Path) -> list[Path]:
    return sorted(set(where.glob("atlas_*.metta")) | set(where.glob("kb/**/atlas_*.metta")))


@pytest.mark.parametrize("where", [REPO, FIXTURE], ids=["knowledge_base", "fixture"])
def test_the_wider_reading_changes_no_comparison_made_today(where):
    """With the switch off the ranker compares what it always did: an `EvidenceId` against a `HumanNull`, and either
    against the text of an `EffectSource` reference. On every id and reference of the files, the new function groups
    the ids exactly as the old one did and finds the same citations."""
    ids: list[str] = []
    evidence: list[tuple[str, str, str]] = []
    nulls: list[str] = []
    references: dict[tuple[str, str], list[str]] = {}
    files = _atlas_files(where)
    assert files
    for path in files:
        for line in path.read_text(encoding="utf-8").splitlines():
            if (m := _EVIDENCE_ID.match(line)):
                evidence.append((m.group(1), m.group(2), m.group(3)))
                ids.append(m.group(3))
            elif (m := _HUMAN_NULL.match(line)):
                nulls.append(m.group(3))
                ids.append(m.group(3))
            elif (m := _EFFECT_SOURCE.match(line)):
                references.setdefault((m.group(1), m.group(2)), []).append(m.group(4))
    assert ids and references

    def groups(read) -> set[frozenset]:
        by: dict[str, set] = {}
        for sid in ids:
            by.setdefault(read(sid), set()).add(sid)
        return {frozenset(v) for v in by.values()}

    assert groups(si.study_id) == groups(_old_study_id)
    # `_evidence_units`: which of several links joining a pair an EvidenceId names (was: the id as a substring)
    for a, b, sid in evidence:
        for ref in references.get((a, b), ()):
            assert si.cites(ref, sid) == (sid in ref), (a, b, sid, ref)
    # `_human_nulls`: which links rest on a null's study (was: "PMID:<id>" not followed by a digit)
    every_reference = sorted({ref for refs in references.values() for ref in refs})
    for pmid in sorted(set(nulls)):
        old = re.compile(rf"PMID:\s*{re.escape(_old_study_id(pmid))}(?![0-9])")
        for ref in every_reference:
            new = si.pubmed_id(pmid) is not None and si.cites(ref, si.study_id(pmid))
            assert new == bool(old.search(ref)), (pmid, ref)


def test_no_two_arm_trial_sits_on_a_link_whose_papers_are_written_the_drugage_way():
    """`TwoSidedTable.get` now also reads `PMID_<number>`; that spelling is only on a pooled DrugAge link, which ends at
    the animal-lifespan node, and no two-arm trial is recorded for such a link."""
    table = atlas_tv.load_two_sided()
    assert len(table) > 0
    assert not [key for key in table.by_link if key[1] in (ar.ANIMAL_LIFESPAN, ar.LIFESPAN)]


# ── the evidence units ──────────────────────────────────────────────────────────

def _links() -> tuple[list, dict]:
    """Spermidine as the knowledge base holds it: a human cohort link citing PMID:27841876, the same claim again on
    another paper, the pooled DrugAge link whose rows are reported in PMID_27841876 and three other papers, and a
    neighbour whose two links cite one paper and no DrugAge row does."""
    cohort = pc.Link("Spermidine", "CardiovascularDisease", "Neg", 0.5, 0.6, source="atlas_compounds_cvd.metta:613", id=1)
    again = pc.Link("Spermidine", "CardiovascularDisease", "Neg", 0.5, 0.6, source="atlas_compounds_cvd.metta:615", id=2)
    animal = pc.Link("Spermidine", ar.ANIMAL_LIFESPAN, "Pos", 0.53, 0.8, kind="drugage", needs_continuation=True, id=3,
                     detail={"rows": ("DrugAgeRow_2126",), "papers": ("PMID_27841876", "PMID_19801973", "PMID_1", "")})
    hop = pc.Link(ar.ANIMAL_LIFESPAN, ar.LIFESPAN, "Pos", 1.0, 0.65, kind="translation", id=4,
                  detail={"candidate": "Spermidine"})
    other_a = pc.Link("Other", "Biomarker_X", "Neg", 0.5, 0.6, source="f.metta:1", id=5)
    other_b = pc.Link("Other", "CardiovascularDisease", "Neg", 0.5, 0.6, source="f.metta:3", id=6)
    sources = {
        "atlas_compounds_cvd.metta:613": ar.EffectSourceRow("PubMedObservationalCohort", "PMID:27841876", "Epidemiological"),
        "atlas_compounds_cvd.metta:615": ar.EffectSourceRow("PubMedObservationalCohort", "PMID:36249217", "Epidemiological"),
        "f.metta:1": ar.EffectSourceRow("PubMedRCT", "PMID:555; TRIAL; RCT", "SingleHumanTrial"),
        "f.metta:3": ar.EffectSourceRow("PubMedRCT", "PMID:555; TRIAL; RCT", "SingleHumanTrial"),
    }
    return [cohort, again, animal, hop, other_a, other_b], sources


def _no_evidence_ids(expr: str) -> list:
    return []


def test_without_the_switch_the_two_spellings_are_two_units():
    links, sources = _links()
    warnings: list = []
    units, studies, shared = ar.AtlasStep._evidence_units(_no_evidence_ids, links, sources, warnings)
    assert units == {link.id: link.id for link in links}          # every link a unit of its own: today's behaviour
    assert studies == {} and shared == {} and warnings == []


def test_with_the_switch_the_two_spellings_name_one_evidence_unit():
    links, sources = _links()
    joined: list = []
    units, studies, shared = ar.AtlasStep._evidence_units(_no_evidence_ids, links, sources, [], joined)
    cohort, again, animal, hop, other_a, other_b = links
    assert units[cohort.id] == units[animal.id] == 1               # PMID:27841876 and PMID_27841876: one unit
    assert units[again.id] == again.id and units[hop.id] == hop.id  # the second citation and the translation hop: their own
    # two Atlas links that cite one paper, with no DrugAge row on it, are not joined here: that is what EvidenceId is for
    assert units[other_a.id] == other_a.id and units[other_b.id] == other_b.id
    assert studies == {cohort.id: ["PMID:27841876"], animal.id: ["PMID:27841876"]}
    assert [l.id for l in shared["PMID:27841876"]] == [animal.id, cohort.id] and set(shared) == {"PMID:27841876"}
    (paper,) = joined
    assert paper["paper"] == "PMID:27841876" and paper["spellings"] == ["PMID:27841876", "PMID_27841876"]
    assert [(l["from"], l["to"], l["kind"], l["written"], l["papers_pooled"]) for l in paper["links"]] == [
        ("Spermidine", ar.ANIMAL_LIFESPAN, "drugage", ["PMID_27841876"], 3),
        ("Spermidine", "CardiovascularDisease", "curated", ["PMID:27841876"], None)]


def test_a_link_named_by_an_evidence_id_joins_the_paper_too():
    """The study of a link is its `EvidenceId` as well as what its reference cites; the id may be written either way."""
    links, sources = _links()
    cohort, again, animal, hop, other_a, other_b = links
    sources[cohort.source] = ar.EffectSourceRow("PubMedObservationalCohort", "a cohort; no id in the text", "Epidemiological")
    sources[again.source] = ar.EffectSourceRow("PubMedObservationalCohort", "PMID:27841876 restated", "Epidemiological")

    def ev(expr: str) -> list:
        return ['(E Other Biomarker_X "PMID:19801973")', '(E Other CardiovascularDisease "PMID:19801973")']

    off, _, _ = ar.AtlasStep._evidence_units(ev, links, sources, [])
    assert off[other_a.id] == off[other_b.id] == other_a.id and off[animal.id] == animal.id      # EvidenceId alone, as today
    joined: list = []
    on, studies, _ = ar.AtlasStep._evidence_units(ev, links, sources, [], joined)
    # PMID_19801973 is behind the pooled link and behind both of Other's links; PMID:27841876 behind the second citation
    assert on[animal.id] == on[other_a.id] == on[other_b.id] == on[again.id] == min(again.id, animal.id, other_a.id)
    assert on[cohort.id] == cohort.id and on[hop.id] == hop.id
    assert [p["paper"] for p in joined] == ["PMID:19801973", "PMID:27841876"]
    assert studies[animal.id] == ["PMID:19801973", "PMID:27841876"]


# ── the request field ───────────────────────────────────────────────────────────

def test_the_switch_is_off_by_default_and_travels_with_the_request():
    plain = {"disease": LABEL, "sex": "M", "pc_groups": ["PC1M"]}
    assert ar.AtlasRequest.from_dict(plain).one_paper_one_unit is False
    assert ar.AtlasRequest.from_dict({**plain, "one_paper_one_unit": False}) == ar.AtlasRequest.from_dict(plain)
    on = ar.AtlasRequest.from_dict({**plain, "one_paper_one_unit": True})
    assert on.one_paper_one_unit is True
    on.validate()                                                   # needs no other field, unlike tv_two_sided
    import api
    assert api.AtlasRankRequest.model_fields["one_paper_one_unit"].default is False
    assert "one_paper_one_unit" in api._LOGGED_KEYS["/atlas/rank"]
    assert "decision 2" in ar.ONE_PAPER_SEMANTICS and "one_paper_one_unit" not in ar.SEMANTICS


# ── on the engine ───────────────────────────────────────────────────────────────

TWIN = f"""
(CandidateFor CardiovascularDisease PaperTwin)
(Effect PaperTwin CardiovascularDisease Neg (stv 0.5 0.6))
(EffectSource PaperTwin CardiovascularDisease PubMedObservationalCohort "PMID:{PAPER}" Epidemiological)
"""

TWIN_ROWS = f"""
(InstanceOf AtlasFixtureRow_91 Experiment)
(UsesIntervention AtlasFixtureRow_91 PaperTwin)
(UsesSpecies AtlasFixtureRow_91 Mus_musculus)
(HasSex AtlasFixtureRow_91 Male)
(ReportedIn AtlasFixtureRow_91 PMID_{PAPER})
(AvgLifespanChangePercent AtlasFixtureRow_91 11.0)
(AvgLifespanSignificance AtlasFixtureRow_91 Significant)

(InstanceOf AtlasFixtureRow_92 Experiment)
(UsesIntervention AtlasFixtureRow_92 PaperTwin)
(UsesSpecies AtlasFixtureRow_92 Mus_musculus)
(HasSex AtlasFixtureRow_92 Female)
(ReportedIn AtlasFixtureRow_92 PMID_900002)
(AvgLifespanChangePercent AtlasFixtureRow_92 8.0)
(AvgLifespanSignificance AtlasFixtureRow_92 Significant)
"""

_CACHE: dict = {}


def _twin(tmp_path_factory, **fields) -> dict:
    """The fixture plus PaperTwin, a candidate whose cohort link cites PMID:900001 and whose DrugAge rows are reported in
    PMID_900001 and PMID_900002, ranked for the row in which the disease is a cause of death (PC1M, early). The copy is
    made in a temporary directory: no .metta file of the repository is written."""
    if "dir" not in _CACHE:
        copy = tmp_path_factory.mktemp("study_ids") / "atlas"
        shutil.copytree(FIXTURE, copy)
        for name, extra in (("atlas_compounds_cvd.metta", TWIN), (ROWS.name, TWIN_ROWS)):
            path = copy / name
            path.write_text(path.read_text(encoding="utf-8") + "\n" + extra, encoding="utf-8")
        _CACHE["dir"] = copy
    key = json.dumps(fields, sort_keys=True)
    if key not in _CACHE:
        req = ar.AtlasRequest.from_dict({"disease": LABEL, "sex": "M", "pc_groups": ["PC1M", "PC5M"], "risk_window": "early",
                                         **fields})
        _CACHE[key] = ar.rank_atlas(req, data_dir=_CACHE["dir"], drugage_source=_CACHE["dir"] / ROWS.name)
    return _CACHE[key]


def _item(result: dict, name: str) -> dict:
    return next(it for it in result["items"] if it["name"] == name)


def _steady(result: dict) -> dict:
    """The response without what differs between two runs of one request (the clock)."""
    out = json.loads(json.dumps(result))
    out["engine"].pop("timing_s", None)
    return out


@real_petta
def test_with_the_switch_off_the_response_is_that_of_a_request_that_never_named_it(tmp_path_factory):
    never = _twin(tmp_path_factory)
    off = _twin(tmp_path_factory, one_paper_one_unit=False)
    assert _steady(off) == _steady(never)
    assert "one_paper_one_unit" not in never["engine"] and "one_paper_one_unit" not in never["semantics"]
    twin = _item(never, "PaperTwin")
    (direct,) = twin["routes"]
    (animal,) = twin["animal_lifespan"]["routes"]
    assert twin["animal_lifespan"]["papers"] == [f"PMID_{PAPER}", "PMID_900002"] and "study" not in direct["evidence"][0]
    # today's behaviour, the defect: the two routes rest on one paper and are revised together as independent evidence
    assert not set(direct["units"]) & set(animal["units"])
    assert direct["combined"] is True and animal["combined"] is True and twin["protective"]["revision"]["routes"] == 2
    assert twin["protective"]["read_out"] == "revision" and twin["score"] > direct["strength"] * direct["confidence"] + 1e-6


@real_petta
def test_with_the_switch_on_the_two_routes_of_one_paper_are_not_revised_together(tmp_path_factory):
    off = _twin(tmp_path_factory)
    on = _twin(tmp_path_factory, one_paper_one_unit=True)
    assert on["engine"]["kb_version"] == off["engine"]["kb_version"] and on["engine"]["complete"] is True
    (paper,) = on["engine"]["one_paper_one_unit"]["papers"]
    assert paper["paper"] == f"PMID:{PAPER}" and paper["spellings"] == [f"PMID:{PAPER}", f"PMID_{PAPER}"]
    assert [(l["from"], l["to"], l["papers_pooled"]) for l in paper["links"]] == [
        ("PaperTwin", ar.ANIMAL_LIFESPAN, 2), ("PaperTwin", "CardiovascularDisease", None)]
    assert {"study": f"PMID:{PAPER}", "links": [f"PaperTwin -> {ar.ANIMAL_LIFESPAN}", "PaperTwin -> CardiovascularDisease"]} \
        in on["engine"]["shared_evidence"]
    assert on["semantics"]["one_paper_one_unit"] == ar.ONE_PAPER_SEMANTICS

    twin = _item(on, "PaperTwin")
    (direct,) = twin["routes"]
    (animal,) = twin["animal_lifespan"]["routes"]
    assert set(direct["units"]) & set(animal["units"])               # one evidence unit in both routes
    assert direct["evidence"][0]["study"] == [f"PMID:{PAPER}"] and animal["evidence"][0]["study"] == [f"PMID:{PAPER}"]
    # the read-out's rule for a shared study, unchanged: the better route stands, the other is left out
    assert direct["combined"] is True and animal["combined"] is False
    assert twin["protective"]["revision"]["routes"] == 1 and twin["protective"]["read_out"] == "best_route"
    assert abs(twin["score"] - direct["strength"] * direct["confidence"]) < TOL
    before = _item(off, "PaperTwin")
    assert before["score"] - twin["score"] > 1e-6                    # the paper is no longer counted twice
    assert (direct["strength"], direct["confidence"]) == (before["routes"][0]["strength"], before["routes"][0]["confidence"])

    # nothing else moves: every other item has the score, the routes and the units it had
    assert [it["name"] for it in on["items"] if it["name"] != "PaperTwin"] == \
           [it["name"] for it in off["items"] if it["name"] != "PaperTwin"]
    for it in off["items"]:
        if it["name"] != "PaperTwin":
            after = _item(on, it["name"])
            assert after["score"] == it["score"] and after["routes"] == it["routes"], it["name"]
            assert after["animal_lifespan"] == it["animal_lifespan"], it["name"]
    assert on["not_scored"] == off["not_scored"]


@real_petta
def test_a_rule_set_block_reads_the_same_units(tmp_path_factory):
    """`tv_policy` values the recorded routes again in Python (core/atlas_tv.py) from the units the ranker recorded, so
    the switch reaches every rule set. At k = 1 the animal route is the better one, and it is the direct link that is
    left out."""
    fields = {"tv_policy": "beta_variance", "tv_k": 1}
    off = _item(_twin(tmp_path_factory, **fields), "PaperTwin")["tv_policy"]
    on = _item(_twin(tmp_path_factory, one_paper_one_unit=True, **fields), "PaperTwin")["tv_policy"]
    assert off["protective"]["revision"]["routes"] == 2 and on["protective"]["revision"]["routes"] == 1
    assert [r["combined"] for r in off["routes"] + off["animal_lifespan"]["routes"]] == [True, True]
    taken = [r["nodes"] for r in on["routes"] + on["animal_lifespan"]["routes"] if r["combined"]]
    assert taken == [on["protective"]["best_route"]["nodes"]] and len(taken[0]) in (2, 4)
    assert on["score"] <= off["score"] + TOL


# ── the report ──────────────────────────────────────────────────────────────────

def test_the_report_is_what_its_records_give():
    """No engine: the committed JSON's summary is what its records give, and the page is what the JSON renders."""
    held = report.recorded()
    assert report.stale(held) == []
    assert report.main(["--check"]) == 0


def test_the_inventory_names_code_that_is_there():
    assert report.check_inventory() == []
    served = {row["where"]: row["served"] for row in report.INVENTORY}
    assert served["`AtlasStep._evidence_units`"] == served["`AtlasStep._human_nulls`"] == served["`TwoSidedTable.get`"] == "yes"


def test_the_report_states_that_the_switch_stays_off_and_what_moved():
    held = report.recorded()
    page = report.REPORT.read_text(encoding="utf-8")
    top = page.split("## The answer")[0]
    assert "**The switch stays off.**" in top and "decision 2" in top and "one observation or two" in top
    summary = held["summary"]
    # the papers the engine joined are the papers the files name both ways
    assert [p["paper"] for p in summary["papers"]] == [b["paper"] for b in held["knowledge_base"]["named_both_ways"]]
    for paper in summary["papers"]:
        assert len(paper["spellings"]) > 1 and {si.study_key(s) for s in paper["spellings"]} == {paper["paper"]}
    # every compound listed has a score and a rank before and after under every rule set, in every case that counts
    # both of its routes; and the page names it
    assert summary["compounds"]
    for compound in summary["compounds"]:
        assert compound["display_name"] in page and set(compound["rule_sets"]) == set(report.RULE_SET_IDS)
    for profile in held["profiles"].values():
        for share in profile["sharing"]:
            for pid in report.RULE_SET_IDS:
                row = share["rule_sets"][pid]
                assert len(row) == len(report.COLUMNS)
                assert row[report.R_SCORE_ON] <= row[report.R_SCORE_OFF] + report.SAME      # the switch only takes a route out
    # with the switch off, the rankings are the ones recorded before this change
    same = held["without_the_switch_against_the_trace_comparison"]
    assert same["compared"] is True and same["cases"] == summary["cases"] == 35
    assert same["max_score_difference"] <= report.SAME and same["ranks_that_differ"] == 0
