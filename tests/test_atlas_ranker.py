"""The atlas ranker (core/atlas_ranker.py, atlas_ranking.metta, POST /atlas/rank) on the fixture KB tests/fixtures/atlas/.

What is pinned (docs/atlas_pln/CONTRACT.md, "Ranking"):

* the ordering of the fixture's candidates and that each score is s_Neg * c_Neg - s_Pos * c_Pos of the revised conclusions;
* the revision of stamp-disjoint routes equals lib_pln's own Truth_Revision, evaluated by the library on PeTTa (and the Python
  port in ontology/drugage_fold.py as a cross-check);
* routes sharing a link are not revised together: the best stands, the other is `combined: false`;
* a harmful route lowers the score; a candidate with no route is in `not_scored` with the reason;
* relevance by PC group and window: a route through a mechanism the request does not make relevant does not count;
* the animal lifespan block enters the score only when the disease is a cause of death in a requested PC row;
* the control: the planner's refusal and a `partial` derivation are reported in `engine.complete` and never returned as a
  complete ranking unless the caller asks for it flagged;
* rows with no window (UnspecifiedWindow) count for any window; screening items are listed apart from lifestyle;
* `tier_overrides` (the harness's sensitivity knob) works for one Python run and is not reachable over HTTP;
* the evidence of each route (file:line, source, reference, tier) and the reasoning trace;
* kb_version, the stack being its own, the global PLN_RUNTIME / PLN_CHAINER defaults untouched, and the HTTP contract.

Everything that runs the engine needs PeTTa (marker `petta`) and is skipped without it. No test calls a model.

    pytest tests/test_atlas_ranker.py -q
"""
from __future__ import annotations

import asyncio
import hashlib
import shutil
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

REPO = Path(__file__).resolve().parent.parent
PLN_CHAT = REPO / "pln_chat"
if str(PLN_CHAT) not in sys.path:
    sys.path.insert(0, str(PLN_CHAT))

import config  # noqa: E402
from core import atlas_ranker as ar  # noqa: E402
from core import pln_chainer as pc  # noqa: E402
from core import pln_runner  # noqa: E402
from core.metta_runtime import PettaRuntime  # noqa: E402

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "atlas"
ROWS = FIXTURE / "atlas_drugage_rows.metta"
LABEL = "Cardiovascular disease including congestive cardiac failure"
TOL = 1e-12


def _real_petta_available() -> bool:
    try:
        return PettaRuntime().available() and PettaRuntime().run_program("", ["!(+ 1 2)"]) == [["3"]]
    except Exception:
        return False


REAL_PETTA = _real_petta_available()
requires_petta = pytest.mark.skipif(not REAL_PETTA, reason="PeTTa is not installed here (bash scripts/setup_petta.sh)")


def real_petta(fn):
    return pytest.mark.petta(requires_petta(fn))


def _rank(groups=("PC1M", "PC5M"), window="early", **kwargs) -> dict:
    settings = kwargs.pop("settings", None)
    req = ar.AtlasRequest(kwargs.pop("disease", LABEL), kwargs.pop("sex", "M"), tuple(groups), window, **kwargs)
    return ar.rank_atlas(req, data_dir=FIXTURE, drugage_source=ROWS, settings=settings)


_CACHE: dict = {}


def _canonical() -> dict:
    if "canonical" not in _CACHE:
        _CACHE["canonical"] = _rank()
    return _CACHE["canonical"]


def _item(result: dict, name: str) -> dict:
    return next(it for it in result["items"] if it["name"] == name)


def _library_revision(pairs: list[tuple[float, float]]) -> tuple[float, float]:
    """A left fold of lib_pln's Truth_Revision, evaluated by the library itself on PeTTa."""
    expr = f"(stv {pc.fnum(pairs[0][0])} {pc.fnum(pairs[0][1])})"
    for s, c in pairs[1:]:
        expr = f"(Truth_Revision {expr} (stv {pc.fnum(s)} {pc.fnum(c)}))"
    out = PettaRuntime().run_program(pc.library_text(), ["!" + expr])
    return pc._stv_of(out[0][0])


# ══════════════════════════════ no engine ═══════════════════════════════════════

def test_the_atlas_stack_is_its_own():
    """New atlas files join no existing stack (CONTRACT hard rule 2); the data files are one list, swapped by a directory."""
    import api
    atlas_names = set(pln_runner.ATLAS_DATA_FILES) | {pln_runner.ATLAS_RANKING_FILE}
    assert not atlas_names & set(api._INFERENCE_STACK)
    for stack in (pln_runner.DRUGAGE_STACK, pln_runner.CELLAGE_STACK, pln_runner.NHANES_PATIENT_STACK,
                  pln_runner.LINAGE2_PATIENT_STACK):
        assert not atlas_names & {p.name for p in stack}
    assert [p.name for p in pln_runner.ATLAS_STACK] == [p.name for p in pln_runner.atlas_stack(FIXTURE)]
    assert {p.parent for p in pln_runner.atlas_stack(FIXTURE) if p.name in pln_runner.ATLAS_DATA_FILES} == {FIXTURE}
    assert pln_runner.ATLAS_STACK[-1].name == pln_runner.ATLAS_RANKING_FILE


def test_the_fixture_follows_the_contract():
    """Every Effect has an EffectSource sibling naming its endpoints, its confidence is its category's tier, none is 1.0."""
    blocks = [(p.name, p.read_text(encoding="utf-8")) for p in sorted(FIXTURE.glob("atlas_*.metta"))]
    sources, problems = ar.effect_sources(blocks)
    assert problems == []
    effects = sum(1 for _, text in blocks for line in text.split("\n") if line.startswith("(Effect "))
    assert len(sources) == effects == 29
    tiers = {"AnimalStudies_Replicated": 0.65, "InVitro": 0.35, "Epidemiological": 0.6, "MultipleHumanTrials": 0.85,
             "SingleHumanTrial": 0.7}
    for name, text in blocks:
        for line in text.split("\n"):
            if line.startswith("(Effect "):
                assert "1.0)" not in line
    assert {s.category for s in sources.values()} <= set(tiers)


def test_request_validation_refuses_before_anything_runs():
    for kwargs, code in [({"sex": "X"}, "invalid_sex"), ({"groups": ("PC1F",)}, "invalid_pc_groups"),
                         ({"groups": ("PC1",)}, "invalid_pc_groups"), ({"groups": ()}, "invalid_pc_groups"),
                         ({"window": "middle"}, "invalid_risk_window"), ({"candidates": ("Bad Name",)}, "invalid_candidates")]:
        groups = kwargs.pop("groups", ("PC1M",))
        window = kwargs.pop("window", "early")
        req = ar.AtlasRequest(LABEL, kwargs.pop("sex", "M"), tuple(groups), window, **kwargs)
        with pytest.raises(ar.AtlasError) as err:
            req.validate()
        assert err.value.status == 422 and err.value.code == code


def test_the_prefilter_keeps_only_links_that_can_lie_on_a_counted_route():
    """Per candidate, the library is handed the links on a walk through a relevant mechanism to a target, the direct links,
    and the DrugAge lift; a route through an irrelevant mechanism costs nothing."""
    links: list[pc.Link] = []
    for _, text in [(p.name, p.read_text(encoding="utf-8")) for p in sorted(FIXTURE.glob("atlas_*.metta"))]:
        for line in text.split("\n"):
            if line.startswith("(Effect "):
                tree = pc.parse_sexpr(line)
                links.append(pc.Link(tree[1], tree[2], tree[3], float(tree[4][1]), float(tree[4][2])))
    pc.assign_ids(links)
    targets = ["CardiovascularDisease", "CoronaryHeartDisease", "CongestiveHeartFailure"]
    relevant = ["Mech_VascularAging", "Mech_Inflammation"]
    colchicine = ar.prune_links(links, "Colchicine", relevant, targets)
    assert {(l.src, l.dst) for l in colchicine} == {
        ("Colchicine", "Gene_TUBB"), ("Colchicine", "Gene_NLRP3"), ("Colchicine", "CardiovascularDisease"),
        ("Gene_TUBB", "Pathway_NFKBSignaling"), ("Gene_NLRP3", "Pathway_IL6Signaling"),
        ("Pathway_NFKBSignaling", "Mech_Inflammation"), ("Pathway_IL6Signaling", "Mech_Inflammation"),
        ("Pathway_IL6Signaling", "Mech_VascularAging"), ("Mech_Inflammation", "CardiovascularDisease"),
        ("Mech_VascularAging", "CardiovascularDisease")}
    assert ar.prune_links(links, "Navitoclax", relevant, targets) == []
    assert ar.prune_links(links, "Navitoclax", ["Mech_CellularSenescence"], targets)
    assert ar.prune_links(links, "Metformin", relevant, targets) == []
    assert {(l.src, l.dst) for l in ar.prune_links(links, "Atorvastatin", [], targets)} == {("Atorvastatin", "CardiovascularDisease")}


# ══════════════════════════════ the ranking ═════════════════════════════════════

@real_petta
def test_the_fixture_ranking_and_its_scores():
    r = _canonical()
    assert [it["name"] for it in r["items"]] == ["Atorvastatin", "Rapamycin", "Colchicine", "Metformin", "Rosiglitazone"]
    assert [it["rank"] for it in r["items"]] == [1, 2, 3, 4, 5]
    assert r["engine"]["complete"] is True and r["engine"]["runtime"] == "petta" and r["engine"]["chainer"] == "pln"
    assert r["disease_symbol"] == "CardiovascularDisease"
    assert r["disease_targets"] == ["CardiovascularDisease", "CoronaryHeartDisease", "CongestiveHeartFailure"]
    assert r["relevant_mechanisms"] == ["Mech_VascularAging", "Mech_Inflammation", "Mech_MetabolicAging"]
    assert r["lifestyle"] == ["Lifestyle_IncreaseExercise", "Lifestyle_ReduceCaloricIntake"]
    assert r["screening"] == ["Screening_CardiovascularDisease"]
    assert r["windows"] == ["EarlyWindow", "UnspecifiedWindow"]
    for it in r["items"]:
        p, h = it["protective"] or {"strength": 0, "confidence": 0}, it["harmful"] or {"strength": 0, "confidence": 0}
        assert abs(it["score"] - (p["strength"] * p["confidence"] - h["strength"] * h["confidence"])) < TOL
    scores = [it["score"] for it in r["items"]]
    assert scores == sorted(scores, reverse=True)
    assert _item(r, "Atorvastatin")["approved"] is True and _item(r, "Atorvastatin")["evidence_kinds"] == ["approved", "mechanistic"]
    assert _item(r, "Colchicine")["evidence_kinds"] == ["human_trial", "mechanistic"]
    assert _item(r, "Rapamycin")["evidence_kinds"] == ["drugage", "mechanistic"]


@real_petta
def test_each_route_is_the_chainer_s_conclusion():
    """A route's strength is the product of its link strengths and its confidence the product of theirs times 0.9 per extra hop
    (the pln chainer's read-out); its sign is the parity of its Neg links."""
    for it in _canonical()["items"]:
        for route in it["routes"]:
            strength = confidence = 1.0
            negs = 0
            for e in route["evidence"]:
                strength *= e["strength"]
                confidence *= e["confidence"]
                negs += e["sign"] == "Neg"
            assert len(route["evidence"]) == route["hops"] == len(route["nodes"]) - 1
            assert abs(route["strength"] - strength) < 1e-9
            assert abs(route["confidence"] - confidence * 0.9 ** (route["hops"] - 1)) < 1e-9
            assert route["sign"] == ("Neg" if negs % 2 else "Pos")


@real_petta
def test_stamp_disjoint_routes_are_revised_by_the_library_s_truth_revision():
    from ontology.drugage_fold import revision
    ator = _item(_canonical(), "Atorvastatin")
    assert [r["combined"] for r in ator["routes"]] == [True, True]
    assert not set(ator["routes"][0]["stamp"]) & set(ator["routes"][1]["stamp"])
    pairs = [(r["strength"], r["confidence"]) for r in ator["routes"]]
    s, c = _library_revision(pairs)
    assert abs(ator["protective"]["strength"] - s) < TOL and abs(ator["protective"]["confidence"] - c) < TOL
    ps, pcf = revision(pairs[0], pairs[1])                       # the Python port, a cross-check only
    assert abs(ps - s) < 1e-12 and abs(pcf - c) < 1e-12
    # the revised conclusion is stronger in confidence than either route, as revision of independent evidence is
    assert ator["protective"]["confidence"] > max(c for _, c in pairs)


@real_petta
def test_routes_sharing_a_link_are_not_revised_together():
    """Colchicine: TUBB->NFKB->Inflammation and NLRP3->IL6->Inflammation share Inflammation -> CVD; NLRP3->IL6->VascularAging
    shares the first two links with the second. The best of each overlapping set stands; the protective conclusion is the
    revision of the direct route, the TUBB route and the VascularAging route, nothing else."""
    colc = _item(_canonical(), "Colchicine")
    by_path = {" > ".join(r["nodes"]): r for r in colc["routes"]}
    left = by_path["Colchicine > Gene_NLRP3 > Pathway_IL6Signaling > Mech_Inflammation > CardiovascularDisease"]
    assert left["combined"] is False
    taken = [r for r in colc["routes"] if r["combined"]]
    assert len(taken) == 3
    assert all(set(left["stamp"]) & set(t["stamp"]) for t in taken if t["kind"] == "mechanistic")
    for a in taken:
        for b in taken:
            if a is not b:
                assert not set(a["stamp"]) & set(b["stamp"])
    s, c = _library_revision([(r["strength"], r["confidence"]) for r in taken])
    assert abs(colc["protective"]["strength"] - s) < TOL and abs(colc["protective"]["confidence"] - c) < TOL
    every = _library_revision([(r["strength"], r["confidence"]) for r in colc["routes"]])
    assert abs(every[1] - colc["protective"]["confidence"]) > 1e-6      # double counting would have raised the confidence


@real_petta
def test_a_harmful_route_lowers_the_score():
    rosi = _item(_canonical(), "Rosiglitazone")
    assert rosi["harmful"] == {"strength": 0.4, "confidence": 0.85}
    protective_only = rosi["protective"]["strength"] * rosi["protective"]["confidence"]
    assert rosi["score"] < 0 < protective_only
    assert abs(rosi["score"] - (protective_only - 0.4 * 0.85)) < TOL
    assert rosi["rank"] == len(_canonical()["items"])
    harmful = [r for r in rosi["routes"] if r["sign"] == "Pos"]
    assert [r["nodes"] for r in harmful] == [["Rosiglitazone", "CongestiveHeartFailure"]]     # a subtype of the disease


@real_petta
def test_candidates_with_no_route_are_not_scored_with_the_reason():
    reasons = {n["name"]: n["reason"] for n in _canonical()["not_scored"]}
    assert set(reasons) == {"Navitoclax", "Tocopherol", "IcosapentEthyl"}
    assert "not relevant" in reasons["Navitoclax"] and "Mech_CellularSenescence" in reasons["Navitoclax"]
    assert "no route" in reasons["Tocopherol"]
    assert "no Effect link" in reasons["IcosapentEthyl"]


@real_petta
def test_a_route_through_an_irrelevant_mechanism_does_not_count():
    """PC1M early makes VascularAging and Inflammation relevant, not MetabolicAging: Metformin (only through MetabolicAging)
    is not scored and Rapamycin keeps only its animal evidence; PC3M makes CellularSenescence relevant and Navitoclax scores."""
    pc1 = _rank(("PC1M",))
    names = [it["name"] for it in pc1["items"]]
    assert "Metformin" not in names and "Navitoclax" not in names
    assert "not relevant" in {n["name"]: n["reason"] for n in pc1["not_scored"]}["Metformin"]
    rapa = _item(pc1, "Rapamycin")
    assert rapa["routes"] == [] and rapa["animal_lifespan"]["in_score"] is True
    assert abs(rapa["score"] - rapa["animal_lifespan"]["protective"]["strength"]
               * rapa["animal_lifespan"]["protective"]["confidence"]) < TOL
    pc3 = _rank(("PC3M",))
    navi = _item(pc3, "Navitoclax")
    assert navi["routes"][0]["through"] == ["Mech_CellularSenescence"] and navi["score"] > 0
    assert "Rapamycin" not in [it["name"] for it in pc3["items"]]       # PC3M: no cause of death, no relevant mechanism


@real_petta
def test_the_window_selects_the_rows():
    late = _rank(("PC1M",), "late")
    assert late["relevant_mechanisms"] == ["Mech_CellularSenescence"]
    assert late["lifestyle"] == ["Lifestyle_QuitSmoking"]
    assert "Navitoclax" in [it["name"] for it in late["items"]]
    assert _item(late, "Atorvastatin")["routes"][0]["kind"] == "direct"
    assert "cause of death" in {n["name"]: n["reason"] for n in late["not_scored"]}["Rapamycin"]
    both = _rank(("PC1M",), None)
    assert both["relevant_mechanisms"] == ["Mech_VascularAging", "Mech_Inflammation", "Mech_CellularSenescence"]


@real_petta
def test_rows_with_no_window_count_for_either_window():
    """PC33M has only an UnspecifiedWindow row (workstream A's addition): it counts for an early, a late or no window."""
    for window in ("early", "late", None):
        r = _rank(("PC33M",), window)
        assert r["relevant_mechanisms"] == ["Mech_CellularSenescence"], window
        assert "Navitoclax" in [it["name"] for it in r["items"]]
    assert _rank(("PC33M",), None)["windows"] == ["EarlyWindow", "LateWindow", "UnspecifiedWindow"]


@real_petta
def test_the_table_s_own_disease_text_is_a_label_too(tmp_path):
    copy = tmp_path / "atlas"
    shutil.copytree(FIXTURE, copy)
    path = copy / "atlas_linage2_pc.metta"
    path.write_text(path.read_text(encoding="utf-8") + '\n(DiseaseText CardiovascularDisease "Cardiovascular disease")\n',
                    encoding="utf-8")
    r = ar.rank_atlas(ar.AtlasRequest("cardiovascular  Disease", "M", ("PC1M",), "early"), data_dir=copy, drugage_source=ROWS)
    assert r["disease_symbol"] == "CardiovascularDisease"


@real_petta
def test_tier_overrides_replace_a_tier_for_one_python_run_only():
    """The comparison harness's sensitivity rows: `rank(request, tier_overrides=)` replaces (evidence-confidence <Tier>) for that
    run: the literal confidences of links whose EffectSource names the tier, and the table the DrugAge lift reads."""
    body = {"disease": LABEL, "sex": "M", "pc_groups": ["PC1M", "PC5M"], "risk_window": "early"}
    r = ar.rank(body, data_dir=FIXTURE, drugage_source=ROWS,
                tier_overrides={"MultipleHumanTrials": 0.5, "ITP_Positive": 0.6})
    ator = _item(r, "Atorvastatin")
    direct = next(x for x in ator["routes"] if x["kind"] == "direct")
    assert direct["confidence"] == 0.5 and direct["evidence"][0]["tier"] == "MultipleHumanTrials"
    rapa_before = _item(_canonical(), "Rapamycin")["animal_lifespan"]["protective"]["confidence"]
    assert _item(r, "Rapamycin")["animal_lifespan"]["protective"]["confidence"] < rapa_before
    assert r["engine"]["tier_overrides"] == {"MultipleHumanTrials": 0.5, "ITP_Positive": 0.6}
    assert r["engine"]["kb_version"] != _canonical()["engine"]["kb_version"]
    assert r["engine"]["warnings"] == []
    again = ar.rank(body, data_dir=FIXTURE, drugage_source=ROWS)            # nothing carries over to the next run
    assert again["engine"]["kb_version"] == _canonical()["engine"]["kb_version"]
    assert [it["score"] for it in again["items"]] == [it["score"] for it in _canonical()["items"]]
    with pytest.raises(ar.AtlasError) as err:
        ar.rank(body, data_dir=FIXTURE, drugage_source=ROWS, tier_overrides={"InVitro": 1.0})
    assert err.value.code == "invalid_tier_overrides"


def test_tier_overrides_are_not_reachable_over_http():
    import api
    assert "tier_overrides" not in api.AtlasRankRequest.model_fields
    assert "tier_overrides" not in ar.AtlasRequest.__dataclass_fields__


@real_petta
def test_animal_lifespan_is_its_own_block_and_scores_only_through_a_cause_of_death():
    """PC5M has no PCCauseOfDeath row: Rapamycin's DrugAge evidence is reported, not scored."""
    pc5 = _rank(("PC5M",))
    rapa = _item(pc5, "Rapamycin")
    animal = rapa["animal_lifespan"]
    assert animal["in_score"] is False and "reported only" in animal["note"]
    assert animal["papers"] == ["PMID_FIXTURE_1", "PMID_FIXTURE_2", "PMID_FIXTURE_3"] and animal["rows"] == 3
    (route,) = rapa["routes"]
    assert abs(rapa["score"] - route["strength"] * route["confidence"]) < TOL
    canonical = _item(_canonical(), "Rapamycin")
    assert canonical["animal_lifespan"]["in_score"] is True
    assert canonical["animal_lifespan"]["routes"][0]["combined"] is True
    s, c = _library_revision(sorted([(route["strength"], route["confidence"]),
                                     (canonical["animal_lifespan"]["protective"]["strength"],
                                      canonical["animal_lifespan"]["protective"]["confidence"])],
                                    key=lambda t: (-t[0] * t[1], -t[1])))
    assert abs(canonical["protective"]["strength"] - s) < TOL and abs(canonical["protective"]["confidence"] - c) < TOL
    assert pc5["engine"]["mortality_in_score"] is False and _canonical()["engine"]["mortality_in_score"] is True


@real_petta
def test_the_evidence_of_each_route_names_file_line_source_reference_and_tier():
    tiers = {"AnimalStudies_Replicated": 0.65, "InVitro": 0.35, "Epidemiological": 0.6, "MultipleHumanTrials": 0.85,
             "SingleHumanTrial": 0.7}
    files = {p.name: p.read_text(encoding="utf-8").split("\n") for p in FIXTURE.glob("atlas_*.metta")}
    for it in _canonical()["items"]:
        for route in it["routes"]:
            for e in route["evidence"]:
                name, line = e["file"].rsplit(":", 1)
                atom = files[name][int(line) - 1]
                assert atom.startswith(f"(Effect {e['from']} {e['to']} {e['sign']} ")
                assert files[name][int(line)].startswith(f"(EffectSource {e['from']} {e['to']} {e['source']} \"{e['reference']}\" {e['tier']})")
                assert tiers[e["tier"]] == e["confidence"]
    animal = _item(_canonical(), "Rapamycin")["animal_lifespan"]["routes"][0]["evidence"]
    assert animal[0]["source"] == "DrugAge" and animal[0]["papers"] and animal[0]["file"] is None
    assert animal[1]["file"].startswith("drugage_calibration.metta:")
    assert _canonical()["engine"]["warnings"] == []


@real_petta
def test_the_reasoning_trace_reuses_pln_trace_and_reproduces_every_rule_application():
    r = _rank(trace_level=2, candidates=("Atorvastatin",))
    trace = r["items"][0]["trace"]
    assert trace["chainer"] == "pln" and trace["level"] == 2
    assert {tuple(c["path"]) for c in trace["conclusions"]} == {tuple(x["nodes"]) for x in r["items"][0]["routes"]}
    assert trace["check"]["applications"] > 0 and trace["check"]["mismatched"] == 0
    assert trace["check"]["reproduced"] == trace["check"]["applications"]


@real_petta
def test_the_candidate_restriction_lists_unknown_names():
    r = _rank(candidates=("Colchicine", "Aspirin"))
    assert [it["name"] for it in r["items"]] == ["Colchicine"]
    assert {n["name"]: n["reason"] for n in r["not_scored"]}["Aspirin"].startswith("not in the candidate pool")


@real_petta
def test_an_unknown_disease_or_pc_group_is_refused():
    with pytest.raises(ar.AtlasError) as err:
        _rank(disease="Heartburn")
    assert err.value.status == 422 and err.value.code == "unknown_disease" and "CardiovascularDisease" in err.value.extra["known_diseases"]
    with pytest.raises(ar.AtlasError) as err:
        _rank(("PC9M",))
    assert err.value.code == "unknown_pc_group"
    assert _rank(disease="CardiovascularDisease")["items"][0]["name"] == "Atorvastatin"     # the symbol works as well


# ══════════════════════════════ the control ═════════════════════════════════════

@real_petta
def test_small_queues_give_a_partial_ranking_that_says_so():
    """A belief queue too small for Colchicine's sub-graph cuts its derivation: `partial`, never `complete`."""
    small = pc.ChainSettings(queue_size=12, rungs=1, on_incomplete="partial")
    r = _rank(settings=small, require_complete=False)
    assert r["engine"]["complete"] is False
    status = r["engine"]["candidates"]
    assert status["Colchicine"]["status"] == "partial"
    assert any(not it["complete"] for it in r["items"])
    with pytest.raises(ar.AtlasError) as err:
        _rank(settings=small)
    assert err.value.status == 502 and err.value.code == "atlas_incomplete" and "Colchicine" in err.value.extra["candidates"]


@real_petta
def test_the_planner_refuses_a_candidate_the_queues_cannot_hold():
    """Contract mode with a largest queue below Colchicine's walks: refused in the planner, before the library runs."""
    tight = pc.ChainSettings(queue_size=16, rungs=1)
    r = _rank(settings=tight, require_complete=False)
    assert r["engine"]["candidates"]["Colchicine"]["status"] == "refused"
    assert r["engine"]["complete"] is False
    assert "refused by the planner" in {n["name"]: n["reason"] for n in r["not_scored"]}["Colchicine"]
    assert "Colchicine" not in [it["name"] for it in r["items"]]
    with pytest.raises(ar.AtlasError) as err:
        _rank(settings=tight)
    assert err.value.code == "atlas_incomplete"


# ══════════════════════════════ version and isolation ═══════════════════════════

@real_petta
def test_kb_version_is_the_sha256_of_what_was_loaded(tmp_path):
    files = pln_runner.atlas_stack(FIXTURE)
    blocks, _ = ar.assemble_kb(files, ROWS)
    blocks = ar.load_order(blocks)
    expected = hashlib.sha256("\n".join(t for _, t in blocks).encode("utf-8")).hexdigest()
    assert _canonical()["engine"]["kb_version"] == expected
    copy = tmp_path / "atlas"
    shutil.copytree(FIXTURE, copy)
    path = copy / "atlas_compounds_cvd.metta"
    path.write_text(path.read_text(encoding="utf-8").replace("(stv 0.3 0.7)", "(stv 0.35 0.7)"), encoding="utf-8")
    other = ar.rank_atlas(ar.AtlasRequest(LABEL, "M", ("PC1M", "PC5M"), "early"), data_dir=copy, drugage_source=ROWS)
    assert other["engine"]["kb_version"] != expected


@real_petta
def test_the_global_runtime_and_chainer_defaults_are_untouched(monkeypatch):
    monkeypatch.setattr(config, "PLN_RUNTIME", "hyperon")
    monkeypatch.setattr(config, "PLN_CHAINER", "legacy")
    r = _rank(candidates=("Atorvastatin",))
    assert r["engine"]["runtime"] == "petta" and r["engine"]["chainer"] == "pln"
    assert config.PLN_RUNTIME == "hyperon" and config.PLN_CHAINER == "legacy"
    assert pc.chainer_mode() == "legacy"


def test_without_petta_the_ranker_fails_and_never_falls_back(monkeypatch):
    import core.metta_runtime as mr
    monkeypatch.setattr(mr, "runtime_available_for", lambda name, petta_home=None: name != "petta")
    with pytest.raises(ar.AtlasError) as err:
        _rank()
    assert err.value.status == 503 and err.value.code == "petta_unavailable"


def test_a_missing_stack_file_is_a_503(tmp_path):
    with pytest.raises(ar.AtlasError) as err:
        ar.rank_atlas(ar.AtlasRequest(LABEL, "M", ("PC1M",), "early"), data_dir=tmp_path) if REAL_PETTA else \
            ar.assemble_kb(pln_runner.atlas_stack(tmp_path))
    assert err.value.status == 503 and err.value.code in ("atlas_kb_missing", "petta_unavailable")


# ══════════════════════════════ HTTP ════════════════════════════════════════════

def _post(monkeypatch, body: dict):
    pytest.importorskip("fastapi")
    httpx = pytest.importorskip("httpx")
    import api
    import core.executor as executor_module

    monkeypatch.setattr(api, "log_http_request", Mock())
    monkeypatch.setattr(executor_module, "PLN_WORKER_POOL_SIZE", 0)       # inline, in this test process
    monkeypatch.setattr(ar, "ATLAS_DATA_DIR", FIXTURE)
    monkeypatch.setattr(ar, "ATLAS_DRUGAGE_SOURCE", ROWS)

    async def send():
        transport = httpx.ASGITransport(app=api.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.post("/atlas/rank", json=body)

    return asyncio.run(send())


_BODY = {"disease": LABEL, "sex": "M", "pc_groups": ["PC1M", "PC5M"], "pc_contributions": {"PC1M": 2.1, "PC5M": 0.7},
         "risk_window": "early"}


@real_petta
def test_http_answers_the_contract_s_output(monkeypatch):
    from config import PLN_API_VERSION
    response = _post(monkeypatch, _BODY)
    assert response.status_code == 200, response.text
    assert response.headers["X-API-Version"] == PLN_API_VERSION
    body = response.json()
    for key in ("disease", "sex", "pc_groups", "relevant_mechanisms", "items", "lifestyle", "engine", "not_scored"):
        assert key in body
    assert [it["name"] for it in body["items"]] == [it["name"] for it in _canonical()["items"]]
    first = body["items"][0]
    for key in ("name", "rank", "score", "protective", "harmful", "routes", "approved", "animal_lifespan", "evidence_kinds"):
        assert key in first
    evidence = first["routes"][0]["evidence"][0]
    for key in ("from", "to", "source", "reference", "tier", "file"):
        assert key in evidence
    for key in ("runtime", "chainer", "complete", "kb_version"):
        assert key in body["engine"]
    assert body["engine"]["kb_version"] == _canonical()["engine"]["kb_version"]
    assert {n["name"] for n in body["not_scored"]} == {"Navitoclax", "Tocopherol", "IcosapentEthyl"}
    assert body["screening"] == ["Screening_CardiovascularDisease"]
    sneaked = _post(monkeypatch, {**_BODY, "tier_overrides": {"MultipleHumanTrials": 0.1}})     # an unknown field is ignored
    assert sneaked.status_code == 200 and sneaked.json()["engine"]["kb_version"] == body["engine"]["kb_version"]


def test_http_refuses_a_malformed_request_with_422(monkeypatch):
    for body in ({**_BODY, "pc_groups": ["PC1F"]}, {**_BODY, "sex": "X"}, {**_BODY, "pc_groups": []},
                 {**_BODY, "risk_window": "soon"}):
        response = _post(monkeypatch, body)
        assert response.status_code == 422, (body, response.text)


@real_petta
def test_http_failures_are_http_failures(monkeypatch):
    response = _post(monkeypatch, {**_BODY, "disease": "Heartburn"})
    assert response.status_code == 422 and response.json()["detail"]["code"] == "unknown_disease"
    monkeypatch.setattr(ar, "default_settings", lambda trace=False: pc.ChainSettings(queue_size=16, rungs=1))
    response = _post(monkeypatch, _BODY)
    assert response.status_code == 502 and response.json()["detail"]["code"] == "atlas_incomplete"
    response = _post(monkeypatch, {**_BODY, "require_complete": False})
    assert response.status_code == 200 and response.json()["engine"]["complete"] is False


def test_http_without_petta_is_a_503(monkeypatch):
    import core.metta_runtime as mr
    monkeypatch.setattr(mr, "runtime_available_for", lambda name, petta_home=None: name != "petta")
    response = _post(monkeypatch, _BODY)
    assert response.status_code == 503 and response.json()["detail"]["code"] == "petta_unavailable"
