"""Package D: the backtest of the atlas ranker's indirect routes against held-out human results
(scripts/atlas/eval/backtest.py; docs/atlas_pln/eval/BACKTEST_REPORT.md).

What is pinned:

* reading: the stack's links, nulls and evidence ids with their lines; what counts as a disease; a link atom the reader
  cannot place is an error, because a line it missed is a line the hold-out would leave in;
* units and labels: benefit, harm, null and mixed from the records themselves; a pair the ranker cannot be asked about
  is kept and named;
* the hold-out: the direct links to the disease and its subtypes, the nulls, and every other link on the same study (an
  `EvidenceId`, with or without "PMID:", or a PMID cited in a reference); the copy keeps every line number; no source
  file is written;
* the figures: AUC with ties, the Wilson interval, the seeded bootstrap over whole compounds, the fixed score bins, sign
  agreement, route patterns and the two-link pattern by the node in the middle;
* candidate negatives come from the snapshots' own records and notes, by rule or by a pointer whose text is checked;
* analysis and report from stored runs: the discount of a request that derived nothing, the class balance first, wording
  that follows the result, a failed check, a dry run, the same bytes from a second run and from `--reuse`;
* trial outcomes drawn from the registry (`--trial-outcomes`): a record is a unit and a pair of them a pair unit; a
  compound outside the pool is ranked by an audit request; the hold-out also hides every link on the trial itself (a
  PMID the registry links to it, or its NCT id, both registrations when there are two); a trial the knowledge base
  already holds for the same pair is counted once in the combined set; the difference between two rule sets has its
  own interval; the option changes nothing that is reported of the knowledge base's own units;
* with PeTTa (marker `petta`): a held-out unit has no direct route and keeps its mechanism route; a link on the hidden
  study does not carry the result back and a hidden null is not seen; the Python read-out equals the engine's and the
  stored routes value as `atlas_tv.revalue_response` values the full response; the whole run twice gives the same results
  and leaves the knowledge base files as they were.

    pytest tests/test_atlas_backtest.py -q
"""
from __future__ import annotations

import copy
import hashlib
import json
import shutil
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
for _p in (str(REPO / "pln_chat"), str(REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.atlas.eval import backtest as bt  # noqa: E402
from core import atlas_ranker as ar  # noqa: E402
from core import atlas_tv  # noqa: E402
from core import tv_policy as tvp  # noqa: E402
from core.metta_runtime import PettaRuntime  # noqa: E402

FIXTURE = REPO / "tests" / "fixtures" / "atlas"
ROWS = FIXTURE / "atlas_drugage_rows.metta"
CVD = "atlas_compounds_cvd.metta"
RISKS = "atlas_compounds_risks.metta"
BIOMARKERS = "atlas_biomarkers_cvd.metta"
LEGACY = tvp.get_policy("legacy", hop_discount=0.9)
MECHANISM = "compound → gene → pathway → mechanism → disease"
BIOMARKER = "compound → biomarker → disease"
ANIMAL = "compound → animal lifespan → lifespan → mortality"

#: the fixture with a null unit that keeps a mechanism route (Navitoclax), a null beside a trial link (Colchicine: mixed),
#: and a study that the Colchicine trial link shares with one of its mechanism links ("PMID:900003" and "900003")
EXTRA = {CVD: ['(HumanNull Navitoclax CardiovascularDisease "900001" SingleHumanTrial)',
               '(HumanNull Colchicine CardiovascularDisease "900002" SingleHumanTrial)',
               '(EvidenceId Colchicine CardiovascularDisease "PMID:900003")',
               '(EvidenceId Colchicine Gene_TUBB "900003")']}
#: and, for the hold-out alone: an approval id shared by two indications, a biomarker link that cites the trial of a
#: direct link, and a biomarker link on another study
SAME_STUDY = {
    CVD: EXTRA[CVD] + ['(EvidenceId Atorvastatin CardiovascularDisease "Approval:CHEMBL1487")'],
    BIOMARKERS: ['(Effect Atorvastatin Biomarker_LDLCholesterol Neg (stv 0.5 0.7))',
                 '(EffectSource Atorvastatin Biomarker_LDLCholesterol PubMedRandomizedControlledTrial '
                 '"PMID:16899775; SPARCL; LDL cholesterol" SingleHumanTrial)',
                 '(Effect Colchicine Biomarker_CRP Neg (stv 0.5 0.7))',
                 '(EffectSource Colchicine Biomarker_CRP PubMedRandomizedControlledTrial "PMID:800001; another trial" '
                 'SingleHumanTrial)'],
}


def _real_petta_available() -> bool:
    try:
        return PettaRuntime().available() and PettaRuntime().run_program("", ["!(+ 1 2)"]) == [["3"]]
    except Exception:
        return False


REAL_PETTA = _real_petta_available()
requires_petta = pytest.mark.skipif(not REAL_PETTA, reason="PeTTa is not installed here (bash scripts/setup_petta.sh)")


def real_petta(fn):
    return pytest.mark.petta(requires_petta(fn))


def fixture_copy(tmp_path: Path, appended: dict | None = None) -> Path:
    """A copy of the fixture knowledge base with lines appended to some of its files."""
    target = tmp_path / "atlas"
    shutil.copytree(FIXTURE, target)
    for name, lines in (appended or {}).items():
        with (target / name).open("a", encoding="utf-8") as handle:
            handle.write("\n" + "\n".join(lines) + "\n")
    return target


def digest(folder: Path) -> dict:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.iterdir()) if p.is_file()}


def unit(kb: bt.Kb, key: str) -> bt.Unit:
    return next(u for u in bt.find_units(kb) if u.key == key)


# ── reading the knowledge base ───────────────────────────────────────────────────

def test_the_reader_takes_the_fixture_stack_apart():
    kb = bt.Kb.load(FIXTURE)
    assert not kb.nulls
    assert {(r.src, r.dst, r.study) for r in kb.rows} == {("Atorvastatin", "Stroke", "Approval:CHEMBL1487"),
                                                         ("Warfarin", "Stroke", "Approval:CHEMBL1464")}
    assert sorted(kb.pools) == ["CardiovascularDisease", "Stroke"]
    assert kb.pools["Stroke"] == {"Atorvastatin", "Warfarin", "Rapamycin"}
    assert "PC1M" in kb.pc_groups["M"] and kb.pc_groups["F"] == []
    assert kb.causes_of_death == {"CardiovascularDisease", "Stroke"}
    assert kb.chain_discount == 0.9 and kb.tier_confidence["MultipleHumanTrials"] == 0.85
    # a disease is typed, has a pool, or is a subtype of one; the stack's other Inheritance trees are not diseases
    assert kb.diseases == {"CardiovascularDisease", "CongestiveHeartFailure", "CoronaryHeartDisease", "Stroke"}
    assert kb.disease_targets("CardiovascularDisease") == ["CardiovascularDisease", "CongestiveHeartFailure",
                                                           "CoronaryHeartDisease"]
    link = next(l for l in kb.links if (l.src, l.dst) == ("Atorvastatin", "Stroke"))
    assert (link.sign, link.strength, link.confidence) == ("Neg", 0.45, 0.85)
    assert (link.kind, link.tier, link.pmids) == ("ChEMBLIndication", "MultipleHumanTrials", ("16899775",))
    assert kb.lines[RISKS][link.line - 1].startswith("(Effect Atorvastatin Stroke ")
    assert kb.lines[RISKS][link.source_line - 1].startswith("(EffectSource Atorvastatin Stroke ")
    assert kb.study_ids(link) == {"16899775", "Approval:CHEMBL1487"}        # the cited PMID and the EvidenceId
    assert kb.find_compounds("atorva") == ["Atorvastatin"] and kb.find_compounds("") == []
    assert bt.node_kind("Gene_HMGCR") == "gene" and bt.node_kind("AnimalLifespan") == "animal lifespan"
    assert bt.node_kind("Atorvastatin") is None


@pytest.mark.parametrize("text, problem", [
    ('  (Effect A B Neg (stv 0.5 0.5))\n', "does not start its line"),
    ('(Effect A B Neg (stv 0.5 0.5)) (EffectSource A B Kind "r" SingleHumanTrial)\n', "cannot read"),
    ('(Effect A B Neg (stv 0.5 0.5))\n(Effect A C Neg (stv 0.5 0.5))\n(EffectSource A B Kind "r" SingleHumanTrial)\n',
     "not the sibling"),
    ('(HumanNull A B 123 SingleHumanTrial)\n', "cannot read"),
    ('(CandidateFor D X)\n(CandidateFor X Y)\n', "as a candidate and as a disease"),
])
def test_a_link_atom_the_reader_cannot_place_is_an_error(tmp_path, text, problem):
    path = tmp_path / CVD
    path.write_text(text, encoding="utf-8")
    with pytest.raises(bt.BacktestError, match=problem):
        bt.Kb([path], [CVD])


def test_only_the_data_files_are_read_strictly(tmp_path):
    path = tmp_path / "rules.metta"
    path.write_text('  (Effect A B Neg (stv 0.5 0.5))\n(= (chain-discount) 0.8)\n', encoding="utf-8")
    kb = bt.Kb([path], [])
    assert kb.links == [] and kb.chain_discount == 0.8


# ── units and labels ─────────────────────────────────────────────────────────────

def test_units_and_their_labels_come_from_the_records(tmp_path):
    kb = bt.Kb.load(fixture_copy(tmp_path, EXTRA))
    units = {u.key: u for u in bt.find_units(kb)}
    assert {key: u.label for key, u in units.items()} == {
        "Atorvastatin|CardiovascularDisease": "benefit", "Atorvastatin|Stroke": "benefit",
        "Colchicine|CardiovascularDisease": "mixed", "Navitoclax|CardiovascularDisease": "null",
        "Rosiglitazone|CongestiveHeartFailure": "harm", "Warfarin|Stroke": "benefit"}
    assert list(units) == sorted(units)
    assert units["Atorvastatin|Stroke"].basis == "outcome study cited"
    assert units["Atorvastatin|CardiovascularDisease"].basis == "approval only"
    assert units["Navitoclax|CardiovascularDisease"].basis == "null study"
    assert units["Colchicine|CardiovascularDisease"].basis == "records disagree"
    # the ranker has no pool for a subtype here, so it cannot be asked; the unit is kept and says why
    assert "no candidate pool" in units["Rosiglitazone|CongestiveHeartFailure"].not_runnable
    assert all(u.not_runnable is None for key, u in units.items() if not key.startswith("Rosiglitazone"))
    # a link to a gene at a human-trial tier is no unit (Warfarin -> Gene_VKORC1)
    assert {u.disease for u in units.values()} <= kb.diseases
    records = units["Colchicine|CardiovascularDisease"].records()
    assert [r["record"] for r in records] == ["link", "null"] and records[1]["pmids"] == ["900002"]


def test_a_label_is_what_the_records_say():
    assert bt.label_of(["Neg"], False) == "benefit"
    assert bt.label_of(["Pos", "Pos"], False) == "harm"
    assert bt.label_of([], True) == "null"
    assert bt.label_of(["Neg"], True) == "mixed" and bt.label_of(["Neg", "Pos"], False) == "mixed"
    with pytest.raises(bt.BacktestError):
        bt.label_of([], False)


# ── the hold-out ─────────────────────────────────────────────────────────────────

def test_the_hold_out_hides_the_result_and_every_link_on_the_same_study(tmp_path):
    kb = bt.Kb.load(fixture_copy(tmp_path, SAME_STUDY))
    held = bt.holdout(kb, "Atorvastatin", "Stroke")
    assert [(l.src, l.dst) for l in held.hidden_links] == [("Atorvastatin", "Stroke")]
    assert held.studies == ("16899775", "Approval:CHEMBL1487")
    # the approval id is shared with the other indication, and the trial with a biomarker link that cites it
    assert {(l.src, l.dst) for l in held.same_study} == {("Atorvastatin", "CardiovascularDisease"),
                                                         ("Atorvastatin", "Biomarker_LDLCholesterol")}
    assert set(held.blanked) == {CVD, RISKS, BIOMARKERS}
    for name, numbers in held.blanked.items():
        before, after = kb.lines[name], bt.filtered_text(kb, name, numbers).split("\n")
        assert len(after) == len(before)                                    # every file:line stays valid
        assert [i + 1 for i, (a, b) in enumerate(zip(before, after)) if a != b] == numbers
        assert all(after[n - 1] == "" for n in numbers)
    gone = sorted(kb.lines[name][n - 1].split(" ")[0] for name, numbers in held.blanked.items() for n in numbers)
    assert gone == ["(Effect"] * 3 + ["(EffectSource"] * 3 + ["(EvidenceId"] * 2

    held = bt.holdout(kb, "Colchicine", "CardiovascularDisease")
    assert [(l.src, l.dst) for l in held.hidden_links] == [("Colchicine", "CardiovascularDisease")]
    assert [n.pmid for n in held.hidden_nulls] == ["900002"]
    assert held.studies == ("900002", "900003")
    # "PMID:900003" and "900003" are one study; the biomarker link on another trial stays
    assert [(l.src, l.dst) for l in held.same_study] == [("Colchicine", "Gene_TUBB")]

    held = bt.holdout(kb, "Navitoclax", "CardiovascularDisease")
    assert not held.hidden_links and not held.same_study and [n.pmid for n in held.hidden_nulls] == ["900001"]
    assert held.blanked == {CVD: [next(n.line for n in kb.nulls if n.compound == "Navitoclax")]}

    # a direct link to a subtype is a direct route of the request for the parent, so it is hidden too
    held = bt.holdout(kb, "Rosiglitazone", "CardiovascularDisease")
    assert [(l.src, l.dst) for l in held.hidden_links] == [("Rosiglitazone", "CongestiveHeartFailure")]
    summary = held.summary()
    assert summary["targets"][0] == "CardiovascularDisease" and summary["lines_blanked"] == {CVD: 2}


def test_the_filtered_stack_is_written_beside_the_sources_not_over_them(tmp_path):
    data = fixture_copy(tmp_path, SAME_STUDY)
    before = digest(data)
    kb = bt.Kb.load(data)
    held = bt.holdout(kb, "Atorvastatin", "Stroke")
    folder = tmp_path / "held"
    files = bt.write_holdout(kb, held, folder)
    assert [p.name for p in files] == [p.name for p in kb.paths]            # the same stack, by name and in order
    changed = {p.name for p in files if p.parent == folder}
    assert changed == {CVD, RISKS, BIOMARKERS} == {p.name for p in folder.iterdir()}
    assert all(p == q for p, q in zip(files, kb.paths) if p.name not in changed)
    assert digest(data) == before
    text = (folder / RISKS).read_text(encoding="utf-8")
    assert "(Effect Atorvastatin Stroke" not in text and "(Effect Warfarin Stroke" in text
    assert '"Approval:CHEMBL1487"' not in text and '"Approval:CHEMBL1464"' in text


# ── the figures ──────────────────────────────────────────────────────────────────

def test_auc_counts_a_tie_as_one_half():
    assert bt.auc([0.3, 0.2], [0.1]) == 1.0
    assert bt.auc([0.1], [0.3, 0.2]) == 0.0
    assert bt.auc([0.2, 0.2], [0.2]) == 0.5
    assert bt.auc([0.3, 0.1], [0.2, 0.1]) == pytest.approx(2.5 / 4)
    assert bt.auc([], [0.1]) is None and bt.auc([0.1], []) is None


def test_the_wilson_interval():
    assert bt.wilson(0, 0) is None
    low, high = bt.wilson(5, 10)
    assert (low, high) == (pytest.approx(0.2366, abs=1e-4), pytest.approx(0.7634, abs=1e-4))
    low, high = bt.wilson(4, 4)
    assert (low, high) == (pytest.approx(0.5101, abs=1e-4), pytest.approx(1.0))
    assert bt.wilson(0, 4)[0] == pytest.approx(0.0)
    assert bt.needed_for_half_width(0.10) == 33 and bt.needed_for_half_width(0.05) == 129


def test_the_bootstrap_is_seeded_and_resamples_whole_compounds():
    rows = [("A", 1.0), ("A", 1.0), ("A", 1.0), ("B", 0.0)]
    seen = []

    def statistic(sample):
        seen.append(list(sample))
        return sum(v for _, v in sample) / len(sample) if len({c for c, _ in sample}) > 1 else None

    one = bt.bootstrap_interval(rows, statistic, cluster=lambda r: r[0], draws=200, seed=7)
    two = bt.bootstrap_interval(rows, statistic, cluster=lambda r: r[0], draws=200, seed=7)
    assert one == two and one["clusters"] == 2 and one["draws"] == 200
    assert 0 < one["undefined_draws"] < 200                       # a resample of one compound alone has no value
    assert one["low"] == one["high"] == 0.75                      # each compound once is the only resample that has one
    assert all(sum(1 for c, _ in sample if c == "A") % 3 == 0 for sample in seen)     # A's rows go in or out together
    other = [bt.bootstrap_interval(rows, statistic, cluster=lambda r: r[0], draws=200, seed=s)["undefined_draws"]
             for s in range(8, 14)]
    assert len(set(other + [one["undefined_draws"]])) > 1         # another seed is another set of resamples
    empty = bt.bootstrap_interval([], statistic, cluster=lambda r: r[0], draws=10)
    assert empty["low"] is None and empty["high"] is None


def test_the_score_bins_are_fixed_and_cover_every_score():
    labels = bt.score_bin_labels()
    assert labels == ["below 0", "0", "(0, 0.001]", "(0.001, 0.01]", "(0.01, 0.05]", "(0.05, 0.1]", "(0.1, 0.2]",
                      "above 0.2"]
    cases = {-0.3: "below 0", 0.0: "0", 0.001: "(0, 0.001]", 0.0011: "(0.001, 0.01]", 0.05: "(0.01, 0.05]",
             0.1434375: "(0.1, 0.2]", 0.2: "(0.1, 0.2]", 0.9: "above 0.2"}
    assert {score: labels[bt.score_bin(score)] for score in cases} == cases


def test_a_score_agrees_with_a_trial_only_in_its_direction():
    assert bt.agrees("benefit", 0.1) and bt.agrees("harm", -0.1)
    assert not bt.agrees("benefit", -0.1) and not bt.agrees("harm", 0.1)
    assert not bt.agrees("null", 0.1) and not bt.agrees("null", -0.1)       # a null trial found no direction
    assert not bt.agrees("benefit", 0.0) and not bt.agrees("mixed", 0.1)


def test_a_route_pattern_is_the_kinds_of_node_along_the_route():
    assert bt.route_pattern({"nodes": ["X", "Biomarker_HbA1c", "CoronaryHeartDisease"]}) == ("compound", "biomarker",
                                                                                            "disease")
    assert bt.pattern_name(bt.route_pattern({"nodes": ["X", "Gene_A", "Pathway_B", "Mech_C", "Stroke"]})) == MECHANISM
    assert bt.route_pattern({"nodes": ["X", "AnimalLifespan", "Lifespan", "Mortality"]}) == bt.ANIMAL_PATTERN
    assert bt.route_pattern({"nodes": ["X", "Stroke", "Dementia"]}, {"Stroke"}) == ("compound", "disease", "disease")
    assert bt.route_pattern({"nodes": ["X", "Thing", "Dementia"]}) == ("compound", "other", "disease")
    assert bt.pattern_name(bt.ANIMAL_PATTERN, counted=False) == ANIMAL + " (reported only)"


# ── stored runs without the engine ───────────────────────────────────────────────

def link(src, dst, sign, strength, confidence, source="Fixture", tier="SingleHumanTrial") -> dict:
    return {"from": src, "to": dst, "sign": sign, "strength": strength, "confidence": confidence, "evidence_id": None,
            "kind": "curated", "source": source, "tier": tier, "file": None}


def route(links, ids, kind="mechanistic") -> dict:
    """A recorded route with the default rule set's own truth value (product of strengths; product of confidences
    times 0.9 per extra hop) and the sign of its links multiplied."""
    value = LEGACY.route([(l["strength"], l["confidence"]) for l in links])
    sign = "Neg" if sum(l["sign"] == "Neg" for l in links) % 2 else "Pos"
    return {"nodes": [links[0]["from"]] + [l["to"] for l in links], "sign": sign, "kind": kind, "hops": len(links),
            "strength": value.strength, "confidence": value.confidence, "stamp": sorted(ids), "units": sorted(ids),
            "evidence": links}


def biomarker_route(compound, biomarker, disease, first) -> dict:
    return route([link(compound, biomarker, "Neg", 0.5, 0.85, "PubMedMetaAnalysis", "MultipleHumanTrials"),
                  link(biomarker, disease, "Pos", 0.5, 0.75, "PubMedMendelianRandomization", "MendelianRandomization")],
                 [first, first + 1], kind="biomarker")


def animal_route(compound, first) -> dict:
    return route([link(compound, "AnimalLifespan", "Pos", 0.2, 0.9, "DrugAge", None),
                  link("AnimalLifespan", "Lifespan", "Pos", 1.0, 0.65, "AnimalToHumanTranslation",
                       "AnimalStudies_Replicated"),
                  link("Lifespan", "Mortality", "Neg", 1.0, 1.0, None, None)],
                 [first, first + 1, first + 2], kind="animal_lifespan")


def stored(kb, u, routes=(), animal=(), in_score=False, discount=0.9) -> dict:
    """A stored run in the shape `run_unit` writes (one male request), the engine's numbers being the default read-out."""
    held = bt.holdout(kb, u.compound, u.disease, u.extra_studies)
    counted = list(routes) + (list(animal) if in_score else [])
    run = {"status": "scored" if counted else "not_scored", "targets": list(held.targets), "relevant_mechanisms": [],
           "relevant_biomarkers": [], "mortality_in_score": in_score, "discount": discount if counted else 0.0,
           "chain_confidence": "legacy", "leak": 0.02, "complete": True, "warnings": [], "resolved_as": [u.compound],
           "engine_routes": len(routes) or None, "animal": {"in_score": in_score, "routes": list(animal) if counted else []},
           "animal_papers_of_hidden_studies": []}
    if counted:
        mine = atlas_tv.revalue_item(bt._item(u.compound, routes, animal, in_score), LEGACY)
        run.update(score=mine["score"], protective=(mine["protective"] or {}).get("value", 0.0),
                   harmful=(mine["harmful"] or {}).get("value", 0.0), routes=list(routes), human_nulls=[],
                   dropped_routes=0, section="investigational")
    else:
        run.update(reason="no route from it reaches the disease or a subtype", animal_reported_only=False, routes=[])
    return {"compound": u.compound, "disease": u.disease, "stack_sha256": kb.stack_sha256, "holdout": held.summary(),
            "runs": {"M": run}}


def scenario() -> dict:
    """What the stand-in engine leaves for each unit of the EXTRA fixture: a benefit and a null with the same biomarker
    route value, a benefit with the animal route alone, a mixed unit with two routes, and a benefit with nothing."""
    return {
        "Atorvastatin|CardiovascularDisease":
            dict(routes=[biomarker_route("Atorvastatin", "Biomarker_LDLCholesterol", "CoronaryHeartDisease", 1)]),
        "Atorvastatin|Stroke": dict(),
        "Colchicine|CardiovascularDisease":
            dict(routes=[biomarker_route("Colchicine", "Biomarker_HbA1c", "CoronaryHeartDisease", 5)],
                 animal=[animal_route("Colchicine", 50)], in_score=True),
        "Navitoclax|CardiovascularDisease":
            dict(routes=[biomarker_route("Navitoclax", "Biomarker_HbA1c", "CoronaryHeartDisease", 9)]),
        "Warfarin|Stroke": dict(animal=[animal_route("Warfarin", 60)], in_score=True),
    }


@pytest.fixture
def stand_in(monkeypatch):
    """`run_unit` replaced by the scenario: the pipeline around the engine, offline. Yields the keys it was asked for."""
    asked: list[str] = []
    plan = scenario()

    def fake(kb, u, *, data_dir=None, drugage_source=None, settings=None):
        asked.append(u.key)
        return stored(kb, u, **plan[u.key])

    monkeypatch.setattr(bt, "run_unit", fake)
    return asked


def offline(tmp_path, data, label="t", **more) -> dict:
    more.setdefault("atlas_data", tmp_path / "no-snapshots")
    return bt.run(label, workers=1, runs_dir=tmp_path / "runs", data_dir=data, drugage_source=ROWS, draws=200,
                  samples=400, human_evidence=tmp_path / "none.metta", progress=lambda text: None, **more)


def test_a_units_routes_are_the_union_over_its_requests():
    one = biomarker_route("X", "Biomarker_HbA1c", "Stroke", 1)
    two = biomarker_route("X", "Biomarker_LDLCholesterol", "Stroke", 3)

    def run(routes):
        return {"status": "scored", "routes": routes, "animal": {"in_score": False, "routes": []}}

    record = {"compound": "X", "disease": "Stroke", "runs": {"M": run([one]), "F": run([one, two])}}
    merged = bt.merge_runs(record)
    assert [r["nodes"][1] for r in merged["routes"]] == ["Biomarker_HbA1c", "Biomarker_LDLCholesterol"]
    assert merged["sex_specific_routes"] == 1 and merged["sexes"] == ["F", "M"] and not merged["in_score"]
    # one filtered knowledge base serves both requests, so a link has one id; two stamps for one route is a broken record
    record["runs"]["F"] = run([{**one, "stamp": [7, 8]}])
    with pytest.raises(bt.BacktestError, match="different link ids"):
        bt.merge_runs(record)
    record["runs"]["F"] = {"status": "error", "error": {"status": 422, "code": "x", "message": "refused"}}
    assert len(bt.merge_runs(record)["routes"]) == 1


def test_a_unit_is_valued_from_its_stored_routes(tmp_path):
    kb = bt.Kb.load(fixture_copy(tmp_path, EXTRA))
    plan = scenario()
    policies = {"legacy": LEGACY, "uptake_v1": tvp.get_policy("uptake_v1")}
    u = unit(kb, "Navitoclax|CardiovascularDisease")
    row, detail, checks = bt.value_unit(u, stored(kb, u, **plan[u.key]), policies, LEGACY, kb.diseases)
    assert (row["label"], row["status"], row["routes"], row["animal_routes"]) == ("null", "route", 1, 0)
    assert row["scores"]["legacy"]["score"] == pytest.approx(0.25 * 0.85 * 0.75 * 0.9)          # 0.1434375
    assert row["scores"]["uptake_v1"]["score"] == pytest.approx(0.25 * 0.85 * 0.75)             # no per-hop discount
    assert row["scores"]["legacy"]["protective_strength"] == pytest.approx(0.25)
    assert row["patterns"][BIOMARKER]["direction"] == "protective"
    assert row["patterns"][BIOMARKER]["via"] == {"Biomarker_HbA1c": "protective"}
    assert list(detail) == [BIOMARKER] and checks["parity"] <= 1e-12 and checks["requests"] == 1
    assert all(checks[key] == 0 for key in bt._CHECKS_ZERO)

    u = unit(kb, "Atorvastatin|Stroke")                                     # nothing left: no prediction, scored 0
    row, detail, checks = bt.value_unit(u, stored(kb, u), policies, LEGACY, kb.diseases)
    assert row["status"] == "no_route" and row["scores"]["legacy"]["score"] == 0.0 and not detail
    assert row["scores"]["legacy"]["protective_strength"] is None and row["study_cited"]

    u = unit(kb, "Warfarin|Stroke")                                         # the animal route alone, in the score
    row, detail, checks = bt.value_unit(u, stored(kb, u, **plan[u.key]), policies, LEGACY, kb.diseases)
    assert row["status"] == "route" and row["animal_in_score"] and list(row["patterns"]) == [ANIMAL]
    assert row["scores"]["legacy"]["score"] == pytest.approx(0.2 * 0.9 * 0.65 * 0.81)
    record = stored(kb, u, animal=[animal_route("Warfarin", 60)], in_score=False)
    row, _, _ = bt.value_unit(u, record, policies, LEGACY, kb.diseases)
    assert row["status"] == "no_route"                                      # reported only is not a prediction


def test_what_a_hold_out_must_not_leave_is_counted(tmp_path):
    kb = bt.Kb.load(fixture_copy(tmp_path, EXTRA))
    u = unit(kb, "Navitoclax|CardiovascularDisease")
    direct = route([link("Navitoclax", "CardiovascularDisease", "Neg", 0.5, 0.7)], [3], kind="direct")
    record = stored(kb, u, routes=[direct])
    record["runs"]["M"].update(human_nulls=["900001"], resolved_as=["SomethingElse"], dropped_routes=2,
                               warnings=["EvidenceId Navitoclax X names no link"], targets=["Stroke"],
                               animal_papers_of_hidden_studies=["PMID_900001"])
    _, _, checks = bt.value_unit(u, record, {"legacy": LEGACY}, LEGACY, kb.diseases)
    assert {key: checks[key] for key in bt._CHECKS_ZERO} == {
        "direct_routes_left": 1, "nulls_left": 1, "dropped_routes": 2, "targets_differ": 1, "unresolved": 1,
        "evidence_id_warnings": 1, "animal_papers_of_hidden_studies": 1}
    record["runs"]["M"] = {"status": "error", "error": {"status": 422, "code": "no_pool", "message": "refused"}}
    row, _, checks = bt.value_unit(u, record, {"legacy": LEGACY}, LEGACY, kb.diseases)
    assert row["status"] == "error" and checks["errors"][0]["unit"] == u.key


def test_the_discount_of_a_request_that_derived_nothing_is_not_a_second_discount(tmp_path):
    kb = bt.Kb.load(fixture_copy(tmp_path, EXTRA))
    units = bt.find_units(kb)
    plan = scenario()
    records = {u.key: stored(kb, u, **plan[u.key]) for u in units if not u.not_runnable}
    # the engine reports 0.0 where it had nothing to chain (atlas_ranker.py) and 0.9 elsewhere
    assert {r["runs"]["M"]["discount"] for r in records.values()} == {0.0, 0.9}
    results = bt.analyse(kb, units, records, samples=300, draws=50)
    assert results["hand_set"]["discount_used_by_the_engine"] == 0.9 and results["parity"]["ok"]
    records["Warfarin|Stroke"] = stored(kb, unit(kb, "Warfarin|Stroke"), **plan["Warfarin|Stroke"], discount=0.8)
    with pytest.raises(bt.BacktestError, match="different chain discounts"):
        bt.analyse(kb, units, records, samples=300, draws=50)


def test_the_run_states_the_balance_the_scores_and_the_patterns(tmp_path, stand_in):
    results = offline(tmp_path, fixture_copy(tmp_path, EXTRA))
    assert stand_in == sorted(scenario())                                   # every runnable unit once, by name
    units, cov = results["units"], results["coverage"]
    assert (units["total"], units["ranked"], units["sampled"]) == (6, 5, False)
    assert units["by_label"] == {"benefit": 3, "null": 1, "harm": 1, "mixed": 1}
    assert [u["unit"] for u in units["not_runnable"]] == ["Rosiglitazone|CongestiveHeartFailure"]
    assert {k: cov["route_left"][k] for k in ("units", "benefit", "null", "harm", "mixed")} == {
        "units": 4, "benefit": 2, "null": 1, "harm": 0, "mixed": 1}
    assert cov["no_route_left"]["units"] == 1 and cov["ranked"]["benefit_approval_only"] == 2
    assert results["checks"]["ok"] and results["parity"]["ok"] and results["requests"] == {"total": 5, "errors": []}
    assert results["holdout"]["links_hidden"] == 4 and results["holdout"]["nulls_hidden"] == 2
    assert results["holdout"]["same_study_indirect_links"] == 1            # Colchicine -> Gene_TUBB

    assert [p["id"] for p in results["policies"]] == ["legacy", "libpln", "uptake_v1", "uptake_v1 (upper end)",
                                                      "beta_variance k=800", "beta_variance k=1", "sampled k=800"]
    legacy = results["by_policy"]["legacy"]["comparisons"]
    # benefit 0.1434 and 0.0948 against the null's 0.1434: one tie and one loss
    assert legacy["route_left"]["auc"] == 0.25 and (legacy["route_left"]["benefit"], legacy["route_left"]["other"]) == (2, 1)
    assert legacy["all_units"]["auc"] == pytest.approx(0.5 / 3)             # the unit with nothing left scores 0
    assert legacy["route_left_mixed_as_null"]["auc"] == 0.125
    assert legacy["route_left_benefit_vs_harm"]["auc"] is None and legacy["route_left_benefit_vs_harm"]["interval"] is None
    assert legacy["route_left_outcome_cited"]["auc"] is None               # the one label that cites a study has no route
    interval = legacy["route_left"]["interval"]
    assert interval["draws"] == 200 and 0.0 <= interval["low"] <= 0.25 <= interval["high"] <= 1.0
    assert results["by_policy"]["legacy"]["other_scores"] == {"n": 1, "above_zero": 1, "median": 0.1434375}
    agreement = results["by_policy"]["legacy"]["sign_agreement"]
    assert (agreement["agree"], agreement["n"]) == (2, 3)                   # the null is scored protective
    bins = {b["bin"]: b for b in results["by_policy"]["legacy"]["bins"]}
    assert (bins["0"]["units"], bins["0"]["benefit"]) == (1, 1)
    assert (bins["(0.1, 0.2]"]["benefit"], bins["(0.1, 0.2]"]["null"], bins["(0.1, 0.2]"]["agree"]) == (1, 1, 1)
    assert bins["(0.05, 0.1]"]["benefit"] == 1 and sum(b["units"] for b in bins.values()) == 5
    calibration = results["by_policy"]["legacy"]["calibration"]
    assert (calibration["n"], calibration["benefit"]) == (3, 2)

    patterns = {p["pattern"]: p for p in results["patterns"]}
    assert list(patterns) == [BIOMARKER, ANIMAL]
    biomarker = patterns[BIOMARKER]
    assert (biomarker["units"], biomarker["labelled"], biomarker["hits"], biomarker["other_called_protective"]) == (3, 2, 1, 1)
    assert biomarker["hit_share"] == 0.5 == biomarker["benefit_share"] and biomarker["hits_share_of_all_units"] == 0.2
    assert biomarker["hand_set"]["hops"] == 2 and biomarker["hand_set"]["hop_discount_factor"] == 0.9
    assert biomarker["hand_set"]["strength_median"] == 0.25 and biomarker["hand_set"]["confidence_median"] == 0.57375
    assert [(l["hop"], l["joins"], l["tier"]) for l in biomarker["hand_set"]["links"]] == [
        (1, "compound → biomarker", "MultipleHumanTrials"), (2, "biomarker → disease", "MendelianRandomization")]
    assert biomarker["confidence_of_count"] == {"k=1": pytest.approx(2 / 3), "k=800": pytest.approx(2 / 802)}
    nodes = {n["node"]: n for n in biomarker["by_node"]}
    assert (nodes["Biomarker_HbA1c"]["units"], nodes["Biomarker_HbA1c"]["labelled"], nodes["Biomarker_HbA1c"]["hits"]) == (2, 1, 0)
    assert (nodes["Biomarker_LDLCholesterol"]["labelled"], nodes["Biomarker_LDLCholesterol"]["hits"]) == (1, 1)
    assert (patterns[ANIMAL]["units"], patterns[ANIMAL]["labelled"], patterns[ANIMAL]["hits"]) == (2, 1, 1)
    assert patterns[ANIMAL]["by_node"] == [] and patterns[ANIMAL]["hand_set"]["hop_discount_factor"] == 0.81

    others = {e["unit"]: e for e in results["other_units"]}
    assert list(others) == ["Navitoclax|CardiovascularDisease", "Colchicine|CardiovascularDisease"]   # null, then mixed
    assert others["Navitoclax|CardiovascularDisease"]["scores"]["legacy"]["benefit_units_below"] == 0.75
    assert others["Navitoclax|CardiovascularDisease"]["via"] == {BIOMARKER: ["Biomarker_HbA1c"]}
    assert len(results["unit_rows"]) == 5 and results["unit_rows"][0]["unit"] == "Atorvastatin|CardiovascularDisease"
    # nothing in the results says when or how long
    assert not any(word in json.dumps(results) for word in ("seconds", "generated_at", "duration", "elapsed"))


def test_the_report_puts_the_class_balance_first_and_renders_the_same_from_the_json(tmp_path, stand_in):
    results = offline(tmp_path, fixture_copy(tmp_path, EXTRA))
    text = bt.render(results)
    summary = bt.findings(results)
    assert summary[0].startswith("**Class balance.** 6 units: 3 benefit, 1 null, 1 harm and 1 mixed")
    assert "5 of them were run." in summary[0] and "rests on those 1 null or harm unit, from 1 compound" in summary[0]
    sections = [line for line in text.split("\n") if line.startswith("## ")]
    assert sections == ["## What was found", "## Class balance", "## What was run", "## Headline per rule set",
                        "## The units that are not a plain benefit, one by one", "## Agreement by score bin",
                        "## Stated strength against observed outcome", "## Route patterns",
                        "## Candidate negatives to add", "## Limits", "## Checks"]
    assert "| harm | 1 | 0 | 0 | 0 |" in text                               # the harm unit exists and could not be run
    assert "Rosiglitazone / CongestiveHeartFailure (harm)" in text
    assert "| Navitoclax / CardiovascularDisease | null | 900001 |" in text
    assert "| `Biomarker_HbA1c` | 2 | 0 | 1 | 0 | 1 | 0 of 1 (0%) |" in text
    assert "dry run" not in text and "FAILED" not in text
    assert "Not found: data/atlas/compounds_cvd.json could not be read." in text    # no snapshot was given here
    assert bt.render(json.loads(json.dumps(results))) == text
    assert json.loads(json.dumps(results)) == results


def test_the_wording_follows_the_result(tmp_path, stand_in):
    results = offline(tmp_path, fixture_copy(tmp_path, EXTRA))

    def with_intervals(low, high, auc):
        changed = copy.deepcopy(results)
        for policy in changed["by_policy"].values():
            policy["comparisons"]["route_left"].update(auc=auc, interval={"low": low, "high": high, "draws": 200,
                                                                         "undefined_draws": 0, "clusters": 4})
        return changed

    spanning = "\n".join(bt.findings(with_intervals(0.3, 0.7, 0.5)))
    assert "Every interval contains 0.5, which is no separation." in spanning
    assert "intervals from 0.30 to 0.70 are compatible with a useful ranker and with a useless one" in spanning
    assert "the harness does what it says" in spanning and "cannot rank them" in spanning
    above = "\n".join(bt.findings(with_intervals(0.6, 0.9, 0.8)))
    assert "No interval contains 0.5." in above and "the interval lies above 0.5" in above
    assert "compatible with a useful ranker" not in above
    below = "\n".join(bt.findings(with_intervals(0.1, 0.4, 0.2)))
    assert "the interval lies below 0.5" in below and "orders benefit below null and harm" in below

    failed = copy.deepcopy(with_intervals(0.3, 0.7, 0.5))
    failed["checks"].update(ok=False, direct_routes_left=1)
    lines = bt.findings(failed)
    assert lines[0].startswith("**A check failed") and "the harness does what it says" not in "\n".join(lines)
    assert "direct routes left 1" in bt.render(failed) and "FAILED" in bt.render(failed)

    none = copy.deepcopy(results)
    for policy in none["by_policy"].values():
        policy["comparisons"]["route_left"].update(auc=None, interval=None)
    assert any(line.startswith("**No AUC can be computed**") for line in bt.findings(none))
    bt.render(none)


def test_a_second_run_and_a_reused_run_give_the_same_results(tmp_path, stand_in):
    data = fixture_copy(tmp_path, EXTRA)
    before = digest(data)
    first = offline(tmp_path, data, label="a")
    second = offline(tmp_path, data, label="b")
    assert len(stand_in) == 10
    reused = offline(tmp_path, data, label="a", reuse=True)
    assert len(stand_in) == 10                                              # read from the store, the engine not asked
    assert {**first, "label": ""} == {**second, "label": ""} and first == reused
    assert bt.render(first) == bt.render(reused)
    assert digest(data) == before
    stored_files = sorted(p.name for p in (tmp_path / "runs" / "a" / "units").iterdir())
    assert stored_files[0] == "Atorvastatin__CardiovascularDisease.json" and len(stored_files) == 5

    # a store made from another knowledge base is refused, not mixed in
    other = fixture_copy(tmp_path / "other", SAME_STUDY)
    with pytest.raises(bt.BacktestError, match="another knowledge base"):
        bt.run("a", workers=1, runs_dir=tmp_path / "runs", data_dir=other, drugage_source=ROWS, reuse=True, draws=50,
               samples=300, atlas_data=tmp_path / "no-snapshots", human_evidence=tmp_path / "none.metta",
               progress=lambda text: None)


def test_a_dry_run_says_so(tmp_path, stand_in):
    results = offline(tmp_path, fixture_copy(tmp_path, EXTRA), limit=2)
    assert results["limited_to_first_units"] == 2 and results["units"]["ranked"] == 2
    assert stand_in == ["Atorvastatin|CardiovascularDisease", "Atorvastatin|Stroke"]
    assert "**This is a dry run on the first 2 units by name, not the backtest.**" in bt.render(results)


def _command(tmp_path, data, name, *extra) -> tuple[int, Path, Path]:
    report, results = tmp_path / f"{name}.md", tmp_path / f"{name}.json"
    code = bt.main(["--label", "t", "--runs-dir", str(tmp_path / "runs"), "--data-dir", str(data), "--drugage", str(ROWS),
                    "--workers", "1", "--draws", "200", "--samples", "400", "--report", str(report),
                    "--json", str(results), *extra])
    return code, report, results


def test_the_command_writes_the_same_bytes_twice(tmp_path, stand_in, capsys):
    data = fixture_copy(tmp_path, EXTRA)
    one = _command(tmp_path, data, "one")
    two = _command(tmp_path, data, "two")
    three = _command(tmp_path, data, "three", "--reuse")
    assert one[0] == two[0] == three[0] == 0 and len(stand_in) == 10
    assert one[1].read_bytes() == two[1].read_bytes() == three[1].read_bytes()
    assert one[2].read_bytes() == two[2].read_bytes() == three[2].read_bytes()
    results = json.loads(one[2].read_text(encoding="utf-8"))
    assert results["generated_by"] == "scripts/atlas/eval/backtest.py" and results["units"]["ranked"] == 5
    assert one[1].read_text(encoding="utf-8") == bt.render(results)
    assert "5 units, 4 with a route left" in capsys.readouterr().out


def test_the_command_fails_when_a_hold_out_check_fails(tmp_path, monkeypatch, capsys):
    plan = scenario()
    plan["Navitoclax|CardiovascularDisease"] = dict(routes=[route([link("Navitoclax", "CardiovascularDisease", "Neg",
                                                                        0.5, 0.7)], [3], kind="direct")])
    monkeypatch.setattr(bt, "run_unit", lambda kb, u, **_: stored(kb, u, **plan[u.key]))
    code, report, _ = _command(tmp_path, fixture_copy(tmp_path, EXTRA), "bad")
    assert code == 3 and "FAILED: checks" in capsys.readouterr().err
    text = report.read_text(encoding="utf-8")
    assert "- **A check failed" in text and "direct routes left 1" in text


def test_a_dry_run_cannot_overwrite_the_report(tmp_path, monkeypatch, stand_in, capsys):
    monkeypatch.setattr(bt, "REPORT", tmp_path / "BACKTEST_REPORT.md")
    monkeypatch.setattr(bt, "RESULTS", tmp_path / "backtest_report.json")
    arguments = ["--label", "t", "--runs-dir", str(tmp_path / "runs"), "--data-dir", str(FIXTURE), "--workers", "1",
                 "--limit", "2"]
    assert bt.main(arguments + ["--report", str(bt.REPORT), "--json", str(tmp_path / "dry.json")]) == 2
    assert bt.main(arguments + ["--report", str(tmp_path / "dry.md"), "--json", str(bt.RESULTS)]) == 2
    assert "does not overwrite the report" in capsys.readouterr().err
    assert stand_in == [] and not list(tmp_path.iterdir())


def test_the_command_writes_nothing_when_no_unit_was_ranked(tmp_path, monkeypatch, stand_in):
    monkeypatch.setattr(bt, "find_units", lambda kb: [])
    code, report, results = _command(tmp_path, FIXTURE, "none")
    assert code == 2 and not report.exists() and not results.exists() and stand_in == []


# ── candidate negatives ──────────────────────────────────────────────────────────

# ── trial outcomes drawn from the registry ───────────────────────────────────────

TWO = "Atorvastatin|CardiovascularDisease|NCT00000001"


def registry_file(tmp_path: Path, records: list | None = None) -> Path:
    """Trial outcomes over the EXTRA fixture: one trial read in two areas, which the knowledge base already holds for
    one of them (Atorvastatin and stroke, PMID 16899775); two trials of one pair that disagree (Metformin); a compound
    outside the disease's pool whose trial was registered twice (Warfarin); a null in the pool with nothing left
    (Tocopherol); and a disease with no pool."""
    if records is None:
        records = [
            {"nct": "NCT00000001", "compound": "Atorvastatin", "disease": "Stroke", "label": "benefit", "pmids": ["16899775"]},
            {"nct": "NCT00000001", "compound": "Atorvastatin", "disease": "CardiovascularDisease", "label": "benefit",
             "pmids": ["16899775"]},
            {"nct": "NCT00000002", "compound": "Metformin", "disease": "CardiovascularDisease", "label": "null",
             "pmids": ["700001"]},
            {"nct": "NCT00000003", "compound": "Metformin", "disease": "CardiovascularDisease", "label": "benefit", "pmids": []},
            {"nct": "NCT00000004", "compound": "Warfarin", "disease": "CardiovascularDisease", "label": "harm",
             "pmids": ["700002"], "other_nct": ["NCT00000005"]},
            {"nct": "NCT00000006", "compound": "Tocopherol", "disease": "CardiovascularDisease", "label": "null",
             "pmids": ["700003"]},
            {"nct": "NCT00000007", "compound": "Atorvastatin", "disease": "CongestiveHeartFailure", "label": "null", "pmids": []},
        ]
    path = tmp_path / "trial_outcomes.json"
    path.write_text(json.dumps({"schema": "atlas-trial-outcomes/1", "records": records}), encoding="utf-8")
    return path


def registry_scenario() -> dict:
    """What the stand-in engine leaves for each registry unit and pair, by unit key."""
    ldl = dict(routes=[biomarker_route("Atorvastatin", "Biomarker_LDLCholesterol", "CoronaryHeartDisease", 1)])
    hba1c = dict(routes=[biomarker_route("Metformin", "Biomarker_HbA1c", "CoronaryHeartDisease", 21)])
    animal = dict(animal=[animal_route("Warfarin", 60)], in_score=True)
    return {
        "Atorvastatin|Stroke|NCT00000001": dict(), "Atorvastatin|Stroke|registry-pair": dict(),
        TWO: ldl, "Atorvastatin|CardiovascularDisease|registry-pair": ldl,
        "Metformin|CardiovascularDisease|NCT00000002": hba1c, "Metformin|CardiovascularDisease|NCT00000003": hba1c,
        "Metformin|CardiovascularDisease|registry-pair": hba1c,
        "Warfarin|CardiovascularDisease|NCT00000004": animal, "Warfarin|CardiovascularDisease|registry-pair": animal,
        "Tocopherol|CardiovascularDisease|NCT00000006": dict(), "Tocopherol|CardiovascularDisease|registry-pair": dict(),
    }


@pytest.fixture
def registry_stand_in(monkeypatch):
    """`run_unit` replaced for the knowledge base's units and the registry's. Yields the keys it was asked for."""
    asked: list[str] = []
    plan = {**scenario(), **registry_scenario()}

    def fake(kb, u, *, data_dir=None, drugage_source=None, settings=None):
        asked.append(u.key)
        record = stored(kb, u, **plan[u.key])
        if u.trial:
            record.update(trial=u.trial, extra_studies=list(u.extra_studies), audit=u.audit)
        return record

    monkeypatch.setattr(bt, "run_unit", fake)
    return asked


def test_registry_records_become_units_and_pairs(tmp_path):
    kb = bt.Kb.load(fixture_copy(tmp_path, EXTRA))
    path = registry_file(tmp_path)
    drawn = bt.trial_units(kb, path)
    units = {u.key: u for u in drawn["units"]}
    assert list(units) == sorted(units) and len(units) == 7
    assert drawn["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest() and drawn["schema"] == "atlas-trial-outcomes/1"
    warfarin = units["Warfarin|CardiovascularDisease|NCT00000004"]
    assert (warfarin.label, warfarin.audit, warfarin.not_runnable) == ("harm", True, None)      # outside the pool
    assert (warfarin.basis, warfarin.study_cited) == ("registry trial", True)
    assert warfarin.extra_studies == ("NCT00000004", "NCT00000005", "700002")                  # both registrations
    assert warfarin.records() == [{"record": "registry trial", "nct": ["NCT00000004", "NCT00000005"], "pmids": ["700002"]}]
    assert not units["Tocopherol|CardiovascularDisease|NCT00000006"].audit
    assert "no candidate pool" in units["Atorvastatin|CongestiveHeartFailure|NCT00000007"].not_runnable

    pairs = {u.key: u for u in drawn["pairs"]}
    assert len(pairs) == 6
    metformin = pairs["Metformin|CardiovascularDisease|registry-pair"]
    assert metformin.label == "mixed" and metformin.basis == "registry trials of the pair"   # its two trials disagree
    assert metformin.extra_studies == ("NCT00000002", "700001", "NCT00000003")
    assert pairs["Warfarin|CardiovascularDisease|registry-pair"].label == "harm"
    assert pairs["Warfarin|CardiovascularDisease|registry-pair"].audit

    # a trial the knowledge base already holds: for the same pair it is the same unit, for another disease it is not
    own = bt.find_units(kb)
    assert bt.kb_twin(kb, own, units["Atorvastatin|Stroke|NCT00000001"]).key == "Atorvastatin|Stroke"
    assert bt.kb_twin(kb, own, units[TWO]) is None
    assert [u.key for u in bt.kb_cousins(kb, own, units[TWO])] == ["Atorvastatin|Stroke"]
    assert bt.kb_twin(kb, own, units["Tocopherol|CardiovascularDisease|NCT00000006"]) is None
    assert bt.kb_cousins(kb, own, units["Tocopherol|CardiovascularDisease|NCT00000006"]) == []

    good = {"nct": "NCT00000009", "compound": "Metformin", "disease": "CardiovascularDisease", "label": "null", "pmids": []}
    for bad in ([{**good, "label": "mixed"}], [{**good, "nct": "NCT9"}], [good, good]):
        with pytest.raises(bt.BacktestError):
            bt.trial_units(kb, registry_file(tmp_path / "bad", bad) if (tmp_path / "bad").mkdir(exist_ok=True) is None else None)


def test_a_registry_unit_hides_every_link_that_rests_on_its_trial(tmp_path):
    more = dict(SAME_STUDY)
    more[BIOMARKERS] = SAME_STUDY[BIOMARKERS] + [
        '(Effect Metformin Biomarker_HbA1c Neg (stv 0.5 0.7))',
        '(EffectSource Metformin Biomarker_HbA1c PubMedRandomizedControlledTrial "PMID:700001; the trial itself" '
        'SingleHumanTrial)',
        '(Effect Metformin Biomarker_CRP Neg (stv 0.5 0.7))',
        '(EffectSource Metformin Biomarker_CRP PubMedRandomizedControlledTrial "NCT00000005; named by its registry id" '
        'SingleHumanTrial)']
    kb = bt.Kb.load(fixture_copy(tmp_path, more))
    plain = bt.holdout(kb, "Metformin", "CardiovascularDisease")
    by_pmid = bt.holdout(kb, "Metformin", "CardiovascularDisease", ("NCT00000002", "700001"))
    by_second_registration = bt.holdout(kb, "Metformin", "CardiovascularDisease", ("NCT00000004", "NCT00000005"))
    assert plain.same_study == ()
    assert [l.dst for l in by_pmid.same_study] == ["Biomarker_HbA1c"]
    assert [l.dst for l in by_second_registration.same_study] == ["Biomarker_CRP"]
    assert "700001" in by_pmid.studies and by_pmid.blanked[BIOMARKERS] and BIOMARKERS not in plain.blanked
    # the trial's identifiers hide the same thing whichever compound's link rests on them
    assert [l.src for l in bt.holdout(kb, "Tocopherol", "CardiovascularDisease", ("700001",)).same_study] == ["Metformin"]


def _difference_rows(pairs: list) -> list[dict]:
    return [{"unit": f"C{i}|D", "compound": f"C{i}", "status": "route", "label": label, "study_cited": True,
             "scores": {"one": {"score": a}, "two": {"score": b}}} for i, (label, a, b) in enumerate(pairs)]


def test_the_difference_between_two_rule_sets_has_its_own_interval():
    # the same order under both rule sets: no difference, and an interval of exactly 0 does not tell them apart
    same = _difference_rows([("benefit", 0.3, 0.6), ("benefit", 0.2, 0.4), ("null", 0.1, 0.2), ("harm", 0.05, 0.1)] * 3)
    d, = bt.policy_differences(same, ["one", "two"], 200)
    assert (d["first"], d["second"], d["difference"], d["told_apart"]) == ("one", "two", 0.0, False)
    assert (d["interval"]["low"], d["interval"]["high"]) == (0.0, 0.0)
    # one orders every benefit above every null, the other the reverse: told apart, and seeded
    apart = _difference_rows([("benefit", 0.9, 0.1)] * 6 + [("null", 0.1, 0.9)] * 6)
    d, = bt.policy_differences(apart, ["one", "two"], 200)
    assert d["difference"] == 1.0 and d["told_apart"] and d["interval"]["low"] > 0
    assert bt.policy_differences(apart, ["one", "two"], 200) == [d]
    # one class missing: nothing to compare
    d, = bt.policy_differences(_difference_rows([("benefit", 0.9, 0.1)] * 3), ["one", "two"], 50)
    assert d["difference"] is None and d["interval"] is None and not d["told_apart"]
    assert [(d["first"], d["second"]) for d in bt.policy_differences(same, ["one", "two", "one"], 20)][0] == ("one", "two")


def test_the_run_with_trial_outcomes_reports_three_sets_and_changes_nothing_else(tmp_path, registry_stand_in):
    data = fixture_copy(tmp_path, EXTRA)
    path = registry_file(tmp_path)
    without = offline(tmp_path / "plain", data)
    asked_before = len(registry_stand_in)
    results = offline(tmp_path, data, trial_outcomes=path)
    assert {k: v for k, v in results.items() if k != "trial_outcomes"} == without
    assert len(registry_stand_in) - asked_before == 5 + 6 + 5          # the units, the registry units, their pairs
    drawn = results["trial_outcomes"]
    assert (drawn["records"], drawn["trials"], drawn["pairs"], drawn["audit_units"]) == (7, 6, 6, 1)
    assert drawn["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert (drawn["target_null_or_harm_with_a_route"], drawn["null_or_harm_with_a_route"]) == (40, 2)
    assert drawn["already_in_the_knowledge_base"] == [{
        "unit": "Atorvastatin|Stroke|NCT00000001", "label": "benefit", "knowledge_base_unit": "Atorvastatin|Stroke",
        "knowledge_base_label": "benefit", "agree": True, "knowledge_base_unit_ranked": True, "route_left": False}]
    assert drawn["same_trial_under_another_disease"] == [{
        "unit": TWO, "label": "benefit", "knowledge_base_unit": "Atorvastatin|Stroke", "knowledge_base_label": "benefit"}]

    sets = drawn["sets"]
    alone = sets["registry"]
    assert [u["unit"] for u in alone["units"]["not_runnable"]] == ["Atorvastatin|CongestiveHeartFailure|NCT00000007"]
    assert {k: alone["coverage"]["ranked"][k] for k in ("units", "benefit", "null", "harm")} == {
        "units": 6, "benefit": 3, "null": 2, "harm": 1}
    assert {k: alone["coverage"]["route_left"][k] for k in ("benefit", "null", "harm", "other_compounds")} == {
        "benefit": 2, "null": 1, "harm": 1, "other_compounds": 2}
    main = alone["by_policy"]["legacy"]["comparisons"]["route_left"]
    # two benefits at 0.1434 against a null at 0.1434 (two ties) and a harm at 0.0948 (two wins)
    assert main["auc"] == 0.75 and (main["benefit"], main["other"]) == (2, 2)
    assert alone["checks"]["ok"] and alone["parity"]["ok"]
    # without the compound only an audit request can rank
    pool = sets["registry_in_pool"]["by_policy"]["legacy"]["comparisons"]["route_left"]
    assert pool["auc"] == 0.5 and (pool["benefit"], pool["other"]) == (2, 1)
    # a pair at a time: the pair whose trials disagree is mixed and left out
    pairs = sets["registry_pairs"]
    assert {k: pairs["coverage"]["route_left"][k] for k in ("benefit", "null", "harm", "mixed")} == {
        "benefit": 1, "null": 0, "harm": 1, "mixed": 1}
    assert pairs["by_policy"]["legacy"]["comparisons"]["route_left"]["auc"] == 1.0
    # both: the trial the knowledge base already holds is its unit, once
    both = sets["both"]
    assert both["coverage"]["ranked"]["units"] == 5 + 5 and both["units"]["total"] == 6 + 6
    together = both["by_policy"]["legacy"]["comparisons"]["route_left"]
    assert (together["benefit"], together["other"]) == (4, 3) and together["auc"] == pytest.approx(6.5 / 12)
    assert len(alone["differences"]) == 21 and all(not d["told_apart"] for d in alone["differences"][:1])
    assert len(drawn["knowledge_base_differences"]) == 21
    rows = {r["unit"]: r for r in drawn["unit_rows"]}
    assert rows[TWO]["status"] == "route" and rows["Tocopherol|CardiovascularDisease|NCT00000006"]["status"] == "no_route"
    # the registry's null and harm units are listed one by one, once; a registry unit is named by its trial
    assert [e["unit"] for e in alone["other_units"]] == [
        "Metformin|CardiovascularDisease|NCT00000002", "Tocopherol|CardiovascularDisease|NCT00000006",
        "Warfarin|CardiovascularDisease|NCT00000004"]
    assert all("pmids" not in e for e in alone["other_units"]) and alone["other_units"][0]["label"] == "null"
    assert alone["other_units"][0]["scores"]["legacy"]["benefit_units_below"] == 0.5        # two benefits, both tied
    assert all("other_units" not in sets[name] for name in ("registry_in_pool", "registry_pairs", "both"))

    text = bt.render(results)
    sections = [line for line in text.split("\n") if line.startswith("## ")]
    at = sections.index("## With the trial outcomes drawn from the registry")
    assert sections[at - 1] == "## Headline per rule set"
    assert sections[at + 1] == "## The units that are not a plain benefit, one by one"
    assert [s for s in sections if s != sections[at]] == [l for l in bt.render(without).split("\n") if l.startswith("## ")]
    part = text[text.index(sections[at]):text.index(sections[at + 1])]
    assert part.index("### Class balance") < part.index("### Each rule set on the three sets")
    assert "| the registry-drawn units alone | 6 | 3 | 2 | 1 | 0 | 4 | 2 | 1 | 1 | 2 |" in part
    assert "It reached **2**, from 2 compounds" in part
    assert "| `legacy` | 0.25 (" in part and "; 2 / 1) | 0.75 (" in part and "; 4 / 3) |" in part
    assert "own label agree in 1 of 1 (100%)" in part and "removed 1 further link." in part
    assert "Atorvastatin / CardiovascularDisease / NCT00000001 (benefit) and Atorvastatin / Stroke (benefit)" in part
    assert "1 of 7 (14%) units are of a compound that is outside the candidate pool" in part
    assert "Atorvastatin / CongestiveHeartFailure / NCT00000007 (CongestiveHeartFailure has no candidate pool" in part
    assert "| Warfarin | 0 | 0 | 1 | 0.0948 |" in part and "| Metformin | 1 | 1 | 0 | 0.1434 |" in part
    summary = bt.findings(results)
    assert summary[:-1] == bt.findings(without)
    assert summary[-1].startswith("**With the trial outcomes drawn from the registry.** 7 trial results of 6 trials")
    assert "against 2 null or harm results from 2 compounds (the target was 40: not reached)" in summary[-1]
    assert bt.render(json.loads(json.dumps(results))) == text and json.loads(json.dumps(results)) == results
    assert "With the trial outcomes drawn" not in bt.render(without)


def test_the_wording_of_the_registry_section_follows_the_result():
    def by(low, high):
        return {"p": {"comparisons": {"route_left": {"interval": {"low": low, "high": high}}}}}
    assert bt._verdict(by(0.55, 0.7), ["p"]) == "`p` separates benefit from null and harm (the interval lies wholly above 0.5)"
    assert "orders benefit BELOW null and harm" in bt._verdict(by(0.2, 0.45), ["p"])
    assert bt._verdict(by(0.4, 0.6), ["p"]).startswith("no rule set separates benefit from null and harm")
    assert bt._verdict(by(0.5, 0.6), ["p"]).startswith("no rule set separates")          # 0.5 itself is not above 0.5
    assert bt._verdict({"p": {"comparisons": {"route_left": {"interval": None}}}}, ["p"]).startswith("no AUC")
    one = {"first": "a", "second": "b", "difference": -0.1, "interval": {"low": -0.2, "high": -0.01}, "told_apart": True}
    two = {"first": "a", "second": "c", "difference": 0.0, "interval": {"low": -0.1, "high": 0.1}, "told_apart": False}
    assert bt._apart([one, two]) == "1 of 2 pairs of rule sets are told apart: `a` below `b` by 0.100"
    assert bt._apart([two]) == "no two rule sets are told apart (each of the 1 intervals of a difference includes 0)"
    # what the registry-drawn units make of a pair the knowledge base's own units tell apart
    there = [{**one, "difference": 0.02, "told_apart": False}, two]
    assert bt._not_repeated([one, two], there) == (
        "of the 1 pair of rule sets that the knowledge base's own units tell apart, 0 are told apart on the "
        "registry-drawn units, and in 0 the difference has the same sign there")
    assert bt._not_repeated([two], there) is None
    assert bt.registry_finding({"policies": []}) is None and bt.render_registry({"policies": []}) == []


def test_the_command_with_trial_outcomes_writes_the_same_bytes_twice(tmp_path, registry_stand_in):
    data = fixture_copy(tmp_path, EXTRA)
    path = registry_file(tmp_path)
    one = _command(tmp_path, data, "one", "--trial-outcomes", str(path))
    two = _command(tmp_path, data, "two", "--trial-outcomes", str(path))
    asked = len(registry_stand_in)
    three = _command(tmp_path, data, "three", "--trial-outcomes", str(path), "--reuse")
    assert one[0] == two[0] == three[0] == 0 and len(registry_stand_in) == asked == 32
    assert one[1].read_bytes() == two[1].read_bytes() == three[1].read_bytes()
    assert one[2].read_bytes() == two[2].read_bytes() == three[2].read_bytes()
    assert "## With the trial outcomes drawn from the registry" in one[1].read_text(encoding="utf-8")
    plain = _command(tmp_path, data, "plain", "--reuse")
    assert plain[0] == 0 and "With the trial outcomes drawn" not in plain[1].read_text(encoding="utf-8")
    stored_files = sorted(p.name for p in (tmp_path / "runs" / "t" / "units").iterdir())
    assert "Warfarin__CardiovascularDisease__NCT00000004.json" in stored_files
    assert "Warfarin__CardiovascularDisease__registry-pair.json" in stored_files and len(stored_files) == 16

    # stored runs of another set of trial outcomes are refused, not mixed in
    records = json.loads(path.read_text(encoding="utf-8"))["records"]
    records[4]["pmids"] = ["700009"]
    with pytest.raises(bt.BacktestError, match="another set of trial outcomes"):
        _command(tmp_path, data, "four", "--trial-outcomes", str(registry_file(tmp_path, records)), "--reuse")


def _snapshots(folder: Path) -> Path:
    folder.mkdir()
    (folder / "compounds_cvd.json").write_text(json.dumps({
        "disease": "CardiovascularDisease",
        "outcome_effects": {"records": [
            {"compound": "Atorvastatin", "trial": "FLOOR-1", "pmid": "111", "use": "indication_floor", "hr": 0.97,
             "ci95": [0.9, 1.05], "endpoint": "death from any cause", "endpoint_role": "primary",
             "why": "the primary endpoint is null"},
            {"compound": "Colchicine", "trial": "EFFECT-1", "pmid": "112", "use": "effect", "hr": 0.7, "ci95": [0.6, 0.8]},
            {"compound": "Metformin", "trial": "FLOOR-2", "pmid": "113", "use": "indication_floor", "hr": 0.8,
             "ci95": [0.7, 0.9]}]},
        "human_evidence": [
            {"compound": "Rapamycin", "pmid": "114", "result": "ReportedNull", "use": "not_used",
             "outcome": "CardiovascularDisease", "hr": 1.0, "ci95": [0.9, 1.1], "endpoint_role": "secondary",
             "why": "not used: a secondary endpoint"},
            {"compound": "Navitoclax", "pmid": "900001", "result": "ReportedNull", "use": "null",
             "why": "recorded as a HumanNull"},
            {"compound": "Tocopherol", "pmid": "115", "result": "ReportedNull", "use": "link", "why": "made a link"}]}),
        encoding="utf-8")
    (folder / "outcomes_risks.json").write_text(json.dumps({
        "records": [
            {"compound": "Warfarin", "diseases": ["Stroke"], "trial": "W-1", "pmid": "116", "direction": "null",
             "use": "context", "why": "a reported null that was not made a link"},
            {"compound": "Atorvastatin", "diseases": ["Stroke"], "trial": "S-1", "pmid": "117", "direction": "null",
             "use": "link", "why": bt.SELECTION_MARKER + ": the class estimate gives it a surrogate route"},
            {"compound": "Colchicine", "diseases": ["Stroke"], "trial": "S-2", "pmid": "118", "direction": "benefit",
             "use": "link", "why": bt.SELECTION_MARKER + ": but a benefit"}],
        "not_curated": ["EXAMINE (alogliptin after acute coronary syndrome, PMID 23992602): no two-sided interval",
                        "another trial, PMID 1"]}), encoding="utf-8")
    (folder / "pathways.json").write_text(json.dumps({"refused_links": [
        {"to": "CongestiveHeartFailure", "pmids": ["33709785", "12796126"],
         "reason": "ATTACH concluded that infliximab did not improve heart failure"},
        {"to": "DiabetesMellitus", "pmids": ["29544870"], "reason": "a note that no longer names the trial"}]}),
        encoding="utf-8")
    (folder / "layers_risks.json").write_text(json.dumps({"drug_effects": []}), encoding="utf-8")
    return folder


def test_candidate_negatives_are_what_the_snapshots_themselves_say(tmp_path):
    data = fixture_copy(tmp_path, {CVD: EXTRA[CVD] + ["(CandidateFor CoronaryHeartDisease Navitoclax)"]})
    kb = bt.Kb.load(data)
    evidence = tmp_path / "human_evidence.metta"
    evidence.write_text(
        '(HumanEvidence Trial1_Rapamycin Rapamycin PulmonaryFunction\n'
        '   (design OpenLabelPilot) (n 14) (result ReportedNull)\n   (pmid "119") (found "unchanged"))\n'
        '(HumanEvidence Trial2_Rapamycin Rapamycin Stroke (design RCT) (n 90) (result ReportedBenefit) (pmid "120"))\n'
        '(HumanEvidence Trial3_Other NotInAPool Stroke (design RCT) (n 90) (result ReportedNull) (pmid "121"))\n',
        encoding="utf-8")
    rows = [{"unit": "Navitoclax|CardiovascularDisease", "label": "null", "basis": "null study", "status": "route",
             "scores": {"legacy": {"score": 0.1}}},
            {"unit": "Atorvastatin|CardiovascularDisease", "label": "benefit", "basis": "approval only",
             "status": "route", "scores": {"legacy": {"score": 0.05}}},
            {"unit": "Warfarin|Stroke", "label": "benefit", "basis": "approval only", "status": "no_route",
             "scores": {"legacy": {"score": 0.0}}}]
    found = bt.candidate_negatives(kb, rows, _snapshots(tmp_path / "snapshots"), evidence)
    listed = {(e["compound"], tuple(e["diseases"]), e["trial"], e["pmid"]): e for e in found["entries"]}
    assert list(listed) == [
        ("Atorvastatin", ("CardiovascularDisease",), "FLOOR-1", "111"),     # an approval at the floor, interval spans 1
        ("Rapamycin", ("CardiovascularDisease",), None, "114"),             # a reported null that was not made a link
        ("Warfarin", ("Stroke",), "W-1", "116"),
        ("alogliptin", ("CardiovascularDisease",), "EXAMINE", "23992602"),   # pointers into the free-text notes
        ("infliximab", ("CongestiveHeartFailure",), "ATTACH", "12796126"),
        ("Navitoclax", ("CoronaryHeartDisease",), None, "900001"),           # a null filed at the parent disease
        ("Rapamycin", (), "Trial1_Rapamycin", "119"),                        # a study record with a null result
    ]
    floor = listed[("Atorvastatin", ("CardiovascularDisease",), "FLOOR-1", "111")]
    assert floor["stated"] == {"ratio": 0.97, "interval": [0.9, 1.05], "endpoint": "death from any cause",
                               "endpoint_role": "primary"}
    assert floor["note"] == "the primary endpoint is null" and floor["found_by"].startswith("rule: an approval kept")
    assert floor["kb_units"] == [{"unit": "Atorvastatin|CardiovascularDisease", "label": "benefit",
                                  "basis": "approval only", "status": "route", "legacy_score": 0.05}]
    assert floor["in_pool_of"] == ["CardiovascularDisease"] and floor["source"].startswith("data/atlas/compounds_cvd.json")
    pointer = listed[("infliximab", ("CongestiveHeartFailure",), "ATTACH", "12796126")]
    assert pointer["found_by"].startswith("pointer:") and pointer["stated"] is None and pointer["pools"] == []
    assert pointer["note"] == "ATTACH concluded that infliximab did not improve heart failure"     # the note's own words
    parent = listed[("Navitoclax", ("CoronaryHeartDisease",), None, "900001")]
    assert parent["source"].startswith(CVD + ":") and "HumanNull Navitoclax CardiovascularDisease" in parent["note"]
    record = listed[("Rapamycin", (), "Trial1_Rapamycin", "119")]
    assert "not a risk-area disease of the atlas" in record["note"] and "found: unchanged" in record["note"]
    # the knowledge base already grades Navitoclax / CardiovascularDisease as a null: not a candidate
    assert found["already_recorded"] == ["Navitoclax / CardiovascularDisease"]
    # a pointer whose note no longer names the compound, the trial and the outcome area is dropped and said so
    assert len(found["missing"]) == 4 and all("no single note there names" in text for text in found["missing"])
    assert any("canakinumab, CANTOS, diabetes" in text for text in found["missing"])
    # nothing here is typed in: every figure of an entry is in the snapshot it names
    snapshot_text = "".join(p.read_text(encoding="utf-8") for p in (tmp_path / "snapshots").iterdir())
    for entry in found["entries"]:
        if entry["stated"]:
            assert json.dumps(entry["stated"]["ratio"]) in snapshot_text

    marked = bt.selection_records(tmp_path / "snapshots")
    assert marked == [{"compound": "Atorvastatin", "diseases": ["Stroke"], "pmid": "117", "direction": "null",
                       "trial": "S-1"}]
    assert bt.selection_records(tmp_path / "nowhere") == []


def test_the_pointers_of_this_repository_still_find_their_notes():
    """The free-text notes the report quotes are in data/atlas today; when one is rewritten the list says so and this
    test names which, so the pointer can be read again."""
    kb = bt.Kb.load()
    found = bt.candidate_negatives(kb, [])
    assert found["missing"] == []
    pointed = [e for e in found["entries"] if e["found_by"].startswith("pointer:")]
    assert len(pointed) == len(bt.NOTE_POINTERS)
    for entry, pointer in zip(pointed, bt.NOTE_POINTERS):
        assert all(word.lower() in entry["note"].lower() for word in (pointer["compound"], pointer["trial"]))


# ── with the engine ──────────────────────────────────────────────────────────────

def _request(kb: bt.Kb, u: bt.Unit) -> ar.AtlasRequest:
    return ar.AtlasRequest(disease=u.disease, sex="M", pc_groups=tuple(kb.pc_groups["M"]), risk_window=None,
                           candidates=(u.compound,))


@real_petta
def test_a_held_out_unit_has_no_direct_route_and_keeps_its_mechanism_route():
    kb = bt.Kb.load(FIXTURE)
    u = unit(kb, "Atorvastatin|CardiovascularDisease")
    plain = ar.rank_atlas(_request(kb, u), data_dir=FIXTURE, drugage_source=ROWS)
    item = next(it for it in plain["items"] if it["name"] == "Atorvastatin")
    assert any(r["hops"] == 1 for r in item["routes"])                      # the result the hold-out is there to hide

    record = bt.run_unit(kb, u, data_dir=FIXTURE, drugage_source=ROWS)
    assert set(record["runs"]) == {"M"} and record["stack_sha256"] == kb.stack_sha256      # no female PC group here
    run = record["runs"]["M"]
    assert run["status"] == "scored" and run["discount"] == 0.9 and run["resolved_as"] == ["Atorvastatin"]
    assert [r["nodes"] for r in run["routes"]] == [["Atorvastatin", "Gene_HMGCR", "Pathway_CholesterolSynthesis",
                                                    "Mech_VascularAging", "CardiovascularDisease"]]
    assert all(len(r["evidence"]) == r["hops"] == 4 for r in run["routes"])
    assert 0 < run["score"] < item["score"]
    row, detail, checks = bt.value_unit(u, record, {"legacy": LEGACY}, LEGACY, kb.diseases)
    assert all(checks[key] == 0 for key in bt._CHECKS_ZERO) and checks["parity"] <= 1e-12
    assert row["status"] == "route" and list(row["patterns"]) == [MECHANISM]
    assert row["patterns"][MECHANISM]["direction"] == "protective"
    assert row["scores"]["legacy"]["score"] == pytest.approx(run["score"], abs=1e-12)

    # with its only link to the disease hidden, an approved drug that has no other route is not scored at all
    stroke = bt.run_unit(kb, unit(kb, "Warfarin|Stroke"), data_dir=FIXTURE, drugage_source=ROWS)["runs"]["M"]
    assert stroke["status"] == "not_scored" and stroke["routes"] == [] and stroke["discount"] == 0.0


@real_petta
def test_a_link_on_the_hidden_study_does_not_carry_the_result_back(tmp_path):
    data = fixture_copy(tmp_path, EXTRA)
    before = digest(data)
    kb = bt.Kb.load(data)
    u = unit(kb, "Colchicine|CardiovascularDisease")
    plain = ar.rank_atlas(_request(kb, u), data_dir=data, drugage_source=ROWS)
    item = next(it for it in plain["items"] if it["name"] == "Colchicine")
    assert {r["nodes"][1] for r in item["routes"]} >= {"CardiovascularDisease", "Gene_TUBB", "Gene_NLRP3"}
    assert [n["pmid"] for n in item["human_nulls"]] == ["900002"]

    record = bt.run_unit(kb, u, data_dir=data, drugage_source=ROWS)
    run = record["runs"]["M"]
    assert record["holdout"]["same_study_links"][0].startswith("Colchicine -> Gene_TUBB")
    assert run["status"] == "scored" and run["human_nulls"] == [] and run["dropped_routes"] == 0
    # the trial link is gone, and so is the mechanism link the same study reported; the other gene's routes stay
    assert {r["nodes"][1] for r in run["routes"]} == {"Gene_NLRP3"} and all(r["hops"] == 4 for r in run["routes"])
    _, _, checks = bt.value_unit(u, record, {"legacy": LEGACY}, LEGACY, kb.diseases)
    assert all(checks[key] == 0 for key in bt._CHECKS_ZERO) and checks["parity"] <= 1e-12
    assert digest(data) == before


@real_petta
def test_the_stored_routes_value_as_the_whole_response_does(tmp_path):
    """The backtest keeps a compact copy of each route and values it with `atlas_tv.revalue_item`; that is the number
    `atlas_tv.revalue_response` gives the item in the ranker's full held-out response, under every policy."""
    from scripts.atlas.eval.tv_policy_report import policy_specs

    data = fixture_copy(tmp_path, EXTRA)
    kb = bt.Kb.load(data)
    policies = {"legacy": LEGACY, **{spec["id"]: spec["policy"] for spec in policy_specs(400)}}
    for key in ("Colchicine|CardiovascularDisease", "Navitoclax|CardiovascularDisease"):
        u = unit(kb, key)
        files = bt.write_holdout(kb, bt.holdout(kb, u.compound, u.disease), tmp_path / u.compound)
        raw = ar.rank_atlas(_request(kb, u), kb_files=files, data_dir=data, drugage_source=ROWS)
        row, _, _ = bt.value_unit(u, bt.run_unit(kb, u, data_dir=data, drugage_source=ROWS), policies, LEGACY,
                                  kb.diseases)
        for pid, policy in policies.items():
            block = atlas_tv.revalue_response(raw, policy)["items"][u.compound]
            mine = row["scores"][pid]
            assert mine["score"] == pytest.approx(block["score"], abs=1e-12), (key, pid)
            assert mine["protective"] == pytest.approx(block["protective"]["value"], abs=1e-12), (key, pid)
            assert mine["harmful"] == pytest.approx((block["harmful"] or {}).get("value", 0.0), abs=1e-12), (key, pid)
        assert row["scores"]["legacy"]["score"] == pytest.approx(
            next(it for it in raw["items"] if it["name"] == u.compound)["score"], abs=1e-12)


@real_petta
def test_the_whole_run_is_repeatable_and_leaves_the_knowledge_base_alone(tmp_path, monkeypatch):
    data = fixture_copy(tmp_path, EXTRA)
    before = digest(data)
    first = offline(tmp_path, data, label="a")
    second = offline(tmp_path, data, label="b")
    assert digest(data) == before and digest(FIXTURE) == digest(FIXTURE)
    assert {**first, "label": ""} == {**second, "label": ""}
    assert bt.render(first).replace("(run `a`)", "") == bt.render(second).replace("(run `b`)", "")

    assert (first["units"]["total"], first["units"]["ranked"]) == (6, 5)
    assert first["checks"]["ok"] and first["parity"]["ok"] and first["requests"] == {"total": 5, "errors": []}
    held = first["holdout"]
    assert (held["links_hidden"], held["nulls_hidden"], held["same_study_links"]) == (4, 2, 1)
    assert (held["same_study_indirect_links"], held["of_those_no_route_left"]) == (1, 0)
    cov = first["coverage"]
    assert {k: cov["route_left"][k] for k in ("units", "benefit", "null", "mixed")} == {
        "units": 3, "benefit": 1, "null": 1, "mixed": 1}
    assert cov["no_route_left"]["units"] == 2                               # the two approvals for stroke
    rows = {r["unit"]: r for r in first["unit_rows"]}
    benefit, null = rows["Atorvastatin|CardiovascularDisease"], rows["Navitoclax|CardiovascularDisease"]
    assert benefit["patterns"] == null["patterns"] == {MECHANISM: "protective"}
    assert rows["Warfarin|Stroke"]["status"] == "no_route" and rows["Warfarin|Stroke"]["scores"]["legacy"] == 0.0
    for policy in first["policies"]:
        comparison = first["by_policy"][policy["id"]]["comparisons"]["route_left"]
        assert comparison["auc"] == bt.auc([benefit["scores"][policy["id"]]], [null["scores"][policy["id"]]])
        assert null["scores"][policy["id"]] > 0                             # the null is scored protective by its route
    pattern, = first["patterns"]
    assert (pattern["pattern"], pattern["units"], pattern["labelled"], pattern["hits"]) == (MECHANISM, 3, 2, 1)
    assert pattern["hand_set"]["hops"] == 4 and pattern["hand_set"]["hop_discount_factor"] == pytest.approx(0.729)

    # the stored runs give the same results with the engine out of reach
    def unreachable(*args, **kwargs):
        raise AssertionError("the engine was asked again")

    monkeypatch.setattr(bt, "run_unit", unreachable)
    assert offline(tmp_path, data, label="a", reuse=True) == first


@real_petta
def test_a_registry_unit_is_ranked_as_the_knowledge_bases_own_and_outside_the_pool_by_an_audit_request(tmp_path):
    data = fixture_copy(tmp_path, EXTRA)
    before = digest(data)
    kb = bt.Kb.load(data)
    units = {u.key: u for u in bt.trial_units(kb, registry_file(tmp_path))["units"]}

    # in the pool: the same request as the knowledge base's own unit, with the trial's other link hidden as well
    own = bt.run_unit(kb, unit(kb, "Atorvastatin|CardiovascularDisease"), data_dir=data, drugage_source=ROWS)
    drawn = bt.run_unit(kb, units[TWO], data_dir=data, drugage_source=ROWS)
    assert (drawn["trial"], drawn["audit"], drawn["extra_studies"]) == ("NCT00000001", False, ["NCT00000001", "16899775"])
    assert any(text.startswith("Atorvastatin -> Stroke") for text in drawn["holdout"]["same_study_links"])
    assert drawn["runs"]["M"]["status"] == "scored"
    assert [r["nodes"] for r in drawn["runs"]["M"]["routes"]] == [r["nodes"] for r in own["runs"]["M"]["routes"]]
    assert drawn["runs"]["M"]["score"] == pytest.approx(own["runs"]["M"]["score"], abs=1e-12)
    row, _, checks = bt.value_unit(units[TWO], drawn, {"legacy": LEGACY}, LEGACY, kb.diseases)
    assert all(checks[key] == 0 for key in bt._CHECKS_ZERO) and checks["parity"] <= 1e-12
    assert (row["label"], row["basis"], row["status"]) == ("benefit", "registry trial", "route")

    # outside the pool: a plain request would refuse the compound; the audit request answers, and looks nothing up
    warfarin = units["Warfarin|CardiovascularDisease|NCT00000004"]
    record = bt.run_unit(kb, warfarin, data_dir=data, drugage_source=ROWS)
    assert record["audit"] is True and record["runs"]["M"]["status"] in ("scored", "not_scored")
    assert record["runs"]["M"].get("resolved_as") == ["Warfarin"]
    _, _, checks = bt.value_unit(warfarin, record, {"legacy": LEGACY}, LEGACY, kb.diseases)
    assert all(checks[key] == 0 for key in bt._CHECKS_ZERO) and not checks["errors"]
    assert digest(data) == before


def test_full_kb_holdout_replaces_the_original_without_loading_it_again(tmp_path):
    from core import pln_runner
    from core.knowledge_base import full_kb_paths

    kb = bt.Kb.load()
    assert set(full_kb_paths()) <= set(kb.paths)
    held = bt.holdout(kb, "Spermidine", "CardiovascularDisease")
    files = bt.write_holdout(kb, held, tmp_path)
    originals = set(pln_runner.atlas_stack())
    replaced = {p for p in originals if p.name in held.blanked}
    assert replaced and not replaced.intersection(files)
    assert {p.name for p in files} == {p.name for p in kb.paths}
    for p in files:
        assert "(Effect Spermidine CardiovascularDisease " not in p.read_text(encoding="utf-8")
