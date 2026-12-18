"""The atlas ranker (core/atlas_ranker.py, atlas_ranking.metta, POST /atlas/rank) on the fixture KB tests/fixtures/atlas/.

What is pinned (docs/atlas_pln/CONTRACT.md, "Ranking"):

* the ordering of the fixture's candidates and that each score is protective value - harmful value, a side's value being
  max(its best single route's s * c, its revised conclusion's s * c), so a weaker independent route never lowers a side
  below its best route;
* the revision of stamp-disjoint routes equals lib_pln's own Truth_Revision, evaluated by the library on PeTTa (and the Python
  port in ontology/drugage_fold.py as a cross-check);
* routes sharing a link are not revised together: the best stands, the other is `combined: false`;
* a harmful route lowers the score; a candidate with no route is in `not_scored` with the reason;
* a human null (HumanNull) is revised into the protective conclusions by the library's Truth_Revision: it lowers the protective
  value, never touches the harmful side, is not revised against a direct route on the same trial, drops a surrogate route
  resting on its study, is refused at confidence 1.0; more supportive evidence never lowers the side;
* relevance by PC group and window: a route through a mechanism the request does not make relevant does not count;
* the animal lifespan block reaches Mortality only through the animal -> human translation hop (its tier by the rows'
  species), and enters the score only when the disease is a cause of death in a requested PC row;
* sections (treatment / investigational) and sign-aware evidence_kinds;
* refusals: a disease with no candidate pool (422), a missing DrugAge build (503), a link with c = 1 (left out, named);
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


def _value(side) -> float:
    return side["value"] if side else 0.0


def _fixture_copy(tmp_path: Path, edits: dict) -> Path:
    """A copy of the fixture with {file name: function(text) -> text} applied."""
    copy = tmp_path / "atlas"
    shutil.copytree(FIXTURE, copy)
    for name, edit in edits.items():
        path = copy / name
        path.write_text(edit(path.read_text(encoding="utf-8")), encoding="utf-8")
    return copy


def _append(extra: str):
    return lambda text: text + "\n" + extra + "\n"


def _ranking_ev():
    """An evaluator over the vendored library and atlas_ranking.metta, as the step loads them (one PeTTa run per call)."""
    text = pc.library_text("restricted") + "\n" + (REPO / pln_runner.ATLAS_RANKING_FILE).read_text(encoding="utf-8")
    return lambda expr: [str(x) for x in PettaRuntime().run_program(text, ["!" + expr])[0]]


def _route(s: float, c: float, stamp, hops: int = 2) -> dict:
    return {"strength": s, "confidence": c, "stamp": list(stamp), "hops": hops, "nodes": ["X"] + ["N"] * hops,
            "combined": False}


def _library_revision(pairs: list[tuple[float, float]]) -> tuple[float, float]:
    """A left fold of lib_pln's Truth_Revision, evaluated by the library itself on PeTTa."""
    expr = f"(stv {pc.fnum(pairs[0][0])} {pc.fnum(pairs[0][1])})"
    for s, c in pairs[1:]:
        expr = f"(Truth_Revision {expr} (stv {pc.fnum(s)} {pc.fnum(c)}))"
    out = PettaRuntime().run_program(pc.library_text(), ["!" + expr])
    return pc._stv_of(out[0][0])


# ══════════════════════════════ no engine ═══════════════════════════════════════

def test_atlas_data_is_shared_and_fixture_paths_are_explicit():
    from core.knowledge_base import full_kb_paths
    assert set(pln_runner.ATLAS_DATA_FILES) <= {p.name for p in full_kb_paths()}
    assert [p.name for p in pln_runner.ATLAS_STACK] == [p.name for p in pln_runner.atlas_stack(FIXTURE)]
    assert {p.parent for p in pln_runner.atlas_stack(FIXTURE) if p.name in pln_runner.ATLAS_DATA_FILES} == {FIXTURE}
    assert pln_runner.ATLAS_STACK[-1].name == pln_runner.ATLAS_RANKING_FILE


def test_the_fixture_follows_the_contract():
    """Every Effect has an EffectSource sibling naming its endpoints, its confidence is its category's tier, none is 1.0."""
    blocks = [(p.name, p.read_text(encoding="utf-8")) for p in sorted(FIXTURE.glob("atlas_*.metta"))]
    sources, problems = ar.effect_sources(blocks)
    assert problems == []
    effects = sum(1 for _, text in blocks for line in text.split("\n") if line.startswith("(Effect "))
    assert len(sources) == effects == 32     # 29 cardiovascular + 3 of the second risk area (atlas_compounds_risks.metta)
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
                         ({"window": "middle"}, "invalid_risk_window"),
                         # a candidate is free text since the name tables (core/atlas_names.py): an empty, non-string,
                         # non-printable or over-long one is refused; "Bad Name" is a name that resolves to nothing (it is
                         # reported in not_scored), not a malformed request. Audit mode needs candidates.
                         ({"candidates": ("",)}, "invalid_candidates"), ({"candidates": ("x" * 201,)}, "invalid_candidates"),
                         ({"candidates": (7,)}, "invalid_candidates"), ({"audit": True}, "invalid_candidates"),
                         # `$` matches before a trailing newline; the patterns end with \Z
                         ({"groups": ("PC1M\n",)}, "invalid_pc_groups"), ({"candidates": ("Atorvastatin\n",)}, "invalid_candidates")]:
        groups = kwargs.pop("groups", ("PC1M",))
        window = kwargs.pop("window", "early")
        req = ar.AtlasRequest(LABEL, kwargs.pop("sex", "M"), tuple(groups), window, **kwargs)
        with pytest.raises(ar.AtlasError) as err:
            req.validate()
        assert err.value.status == 422 and err.value.code == code


def test_an_effect_source_naming_other_endpoints_is_a_problem_not_a_source():
    blocks = [("x.metta", "(Effect A B Neg (stv 0.5 0.6))\n(EffectSource A C PubMedRCT \"ref\" Epidemiological)\n"
                          "(Effect A D Pos (stv 0.5 0.6))\n;; a comment between\n(EffectSource A D PubMedRCT \"r2\" Epidemiological)\n")]
    sources, problems = ar.effect_sources(blocks)
    assert list(sources) == ["x.metta:3"] and sources["x.metta:3"] == ar.EffectSourceRow("PubMedRCT", "r2", "Epidemiological")
    assert len(problems) == 1 and problems[0].startswith("x.metta:2:") and "A -> C" in problems[0]


def test_the_semantics_follow_the_confidence_mode():
    assert "0.9 per extra hop" in ar.semantics("legacy")["strength_confidence"]
    native = ar.semantics("native")["strength_confidence"]
    assert "no per-hop discount" in native and "native" in native and "legacy" not in native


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
    # Rapamycin below Colchicine since its animal evidence passes the translation hop (0.65) on its way to Mortality
    assert [it["name"] for it in r["items"]] == ["Atorvastatin", "Colchicine", "Rapamycin", "Metformin", "Rosiglitazone"]
    assert [it["rank"] for it in r["items"]] == [1, 2, 3, 4, 5]
    assert r["engine"]["complete"] is True and r["engine"]["runtime"] == "petta" and r["engine"]["chainer"] == "pln"
    assert r["disease_symbol"] == "CardiovascularDisease"
    assert r["disease_targets"] == ["CardiovascularDisease", "CoronaryHeartDisease", "CongestiveHeartFailure"]
    assert r["relevant_mechanisms"] == ["Mech_VascularAging", "Mech_Inflammation", "Mech_MetabolicAging"]
    assert r["lifestyle"] == ["Lifestyle_IncreaseExercise", "Lifestyle_ReduceCaloricIntake"]
    assert r["screening"] == ["Screening_CardiovascularDisease"]
    assert r["windows"] == ["EarlyWindow", "UnspecifiedWindow"]
    for it in r["items"]:
        assert abs(it["score"] - (_value(it["protective"]) - _value(it["harmful"]))) < TOL
        for side in (it["protective"], it["harmful"]):
            if side:
                assert abs(side["value"] - max(side["best_route"]["value"], side["revision"]["value"])) < TOL
                assert abs(side["value"] - side["strength"] * side["confidence"]) < TOL
                assert side[side["read_out"]]["value"] == side["value"]
    scores = [it["score"] for it in r["items"]]
    assert scores == sorted(scores, reverse=True)
    assert _item(r, "Atorvastatin")["approved"] is True and _item(r, "Atorvastatin")["evidence_kinds"] == ["approved", "mechanistic"]
    assert _item(r, "Colchicine")["evidence_kinds"] == ["human_trial", "mechanistic"]
    assert _item(r, "Rapamycin")["evidence_kinds"] == ["drugage", "mechanistic"]
    # sign-aware: Rosiglitazone's human trial evidence is harmful
    assert _item(r, "Rosiglitazone")["evidence_kinds"] == ["human_trial_harm", "mechanistic"]
    assert r["engine"]["drugage_source"] == "atlas_drugage_rows.metta" and r["engine"]["drugage_rows"] == 3
    assert r["engine"]["drugage_path"] == "tests/fixtures/atlas/atlas_drugage_rows.metta"
    assert r["semantics"]["strength_confidence"].endswith("(PLN_CHAIN_CONFIDENCE=legacy)")


@real_petta
def test_sections_split_treatment_from_investigational():
    """treatment = (Approved <candidate> <the disease or a subtype>); section_rank counts within the section, rank stays global."""
    r = _canonical()
    assert [(it["name"], it["section"], it["section_rank"]) for it in r["items"]] == [
        ("Atorvastatin", "treatment", 1), ("Colchicine", "investigational", 1), ("Rapamycin", "investigational", 2),
        ("Metformin", "investigational", 3), ("Rosiglitazone", "investigational", 4)]


@real_petta
def test_approved_counts_only_for_the_disease_or_a_subtype(tmp_path):
    """An Approved fact for another disease does not make a candidate approved, nor a treatment, for this one."""
    copy = _fixture_copy(tmp_path, {"atlas_compounds_cvd.metta": _append(
        "(Approved Colchicine Gout)\n(Approved Rosiglitazone CongestiveHeartFailure)")})
    r = ar.rank_atlas(ar.AtlasRequest(LABEL, "M", ("PC1M", "PC5M"), "early"), data_dir=copy, drugage_source=ROWS)
    colc, rosi = _item(r, "Colchicine"), _item(r, "Rosiglitazone")
    assert colc["approved"] is False and colc["section"] == "investigational" and "approved" not in colc["evidence_kinds"]
    assert rosi["approved"] is True and rosi["section"] == "treatment" and rosi["evidence_kinds"][0] == "approved"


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
    revised = ator["protective"]["revision"]
    assert abs(revised["strength"] - s) < TOL and abs(revised["confidence"] - c) < TOL and revised["routes"] == 2
    ps, pcf = revision(pairs[0], pairs[1])                       # the Python port, a cross-check only
    assert abs(ps - s) < 1e-12 and abs(pcf - c) < 1e-12
    # the revised conclusion is stronger in confidence than either route, as revision of independent evidence is
    assert revised["confidence"] > max(c for _, c in pairs)
    # ... and its s * c is just below the label route's: the side keeps the best route (the max of the two)
    best = max(pairs, key=lambda p: p[0] * p[1])
    assert ator["protective"]["read_out"] == "best_route" and ator["protective"]["value"] == best[0] * best[1]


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
    revised = colc["protective"]["revision"]
    assert abs(revised["strength"] - s) < TOL and abs(revised["confidence"] - c) < TOL
    every = _library_revision([(r["strength"], r["confidence"]) for r in colc["routes"]])
    assert abs(every[1] - revised["confidence"]) > 1e-6      # double counting would have raised the confidence


@real_petta
def test_the_strongest_of_overlapping_routes_is_the_one_revised_in():
    """Best (s * c) first: X and Y share evidence id 2, Z is disjoint from both. X is taken, Y left out, Z revised in. A
    worst-first walk would take Z and Y and leave X out."""
    step = ar.AtlasStep(ar.AtlasRequest(LABEL, "M", ("PC1M",)), (), pc.ChainSettings())
    x, y, z = _route(0.8, 0.7, (1, 2)), _route(0.3, 0.5, (2, 3)), _route(0.2, 0.4, (4,))
    out = step._combine(_ranking_ev(), [y, z, x])
    assert (x["combined"], y["combined"], z["combined"]) == (True, False, True)
    s, c = _library_revision([(0.8, 0.7), (0.2, 0.4)])
    assert abs(out["strength"] - s) < TOL and abs(out["confidence"] - c) < TOL and out["routes"] == 2
    assert sorted(out["stamp"]) == [1, 2, 4]


@real_petta
def test_a_harmful_route_lowers_the_score():
    rosi = _item(_canonical(), "Rosiglitazone")
    assert (rosi["harmful"]["strength"], rosi["harmful"]["confidence"]) == (0.4, 0.85)
    protective_only = rosi["protective"]["value"]
    assert rosi["score"] < 0 < protective_only
    assert abs(rosi["score"] - (protective_only - 0.4 * 0.85)) < TOL
    assert rosi["rank"] == len(_canonical()["items"])
    harmful = [r for r in rosi["routes"] if r["sign"] == "Pos"]
    assert [r["nodes"] for r in harmful] == [["Rosiglitazone", "CongestiveHeartFailure"]]     # a subtype of the disease


@real_petta
def test_a_weaker_independent_route_never_lowers_a_side(tmp_path):
    """The read-out's max with the best route: one more independent, weaker route of a side's sign (Truth_Revision alone
    would average its strength in and lower s * c) leaves the side's value where it was, so neither a harmful finding raises
    the score nor a protective one lowers it."""
    copy = _fixture_copy(tmp_path, {"atlas_compounds_cvd.metta": _append(
        "(Effect Rosiglitazone CoronaryHeartDisease Pos (stv 0.1 0.6))\n"
        "(EffectSource Rosiglitazone CoronaryHeartDisease PubMedObservationalCohort \"fixture:weak-harm\" Epidemiological)\n"
        "(Effect Atorvastatin CoronaryHeartDisease Neg (stv 0.1 0.6))\n"
        "(EffectSource Atorvastatin CoronaryHeartDisease PubMedObservationalCohort \"fixture:weak-benefit\" Epidemiological)")})
    more = ar.rank_atlas(ar.AtlasRequest(LABEL, "M", ("PC1M", "PC5M"), "early"), data_dir=copy, drugage_source=ROWS)
    base = _canonical()
    for name, side in (("Rosiglitazone", "harmful"), ("Atorvastatin", "protective")):
        before, after = _item(base, name)[side], _item(more, name)[side]
        assert after["revision"]["routes"] == before["revision"]["routes"] + 1
        assert after["revision"]["value"] < before["revision"]["value"]          # what revision alone would have reported
        assert after["value"] >= before["value"] - TOL
    assert _item(more, "Rosiglitazone")["score"] <= _item(base, "Rosiglitazone")["score"] + TOL
    assert _item(more, "Atorvastatin")["score"] >= _item(base, "Atorvastatin")["score"] - TOL
    assert "human_cohort" in _item(more, "Atorvastatin")["evidence_kinds"]
    assert "human_cohort_harm" in _item(more, "Rosiglitazone")["evidence_kinds"]


@real_petta
def test_the_side_value_is_never_below_its_best_route():
    """Over random routes, through the engine's own atlas-combine and atlas-side-value: a side's value is at least its best
    single route's s * c, and adding a weaker disjoint route to a one-route side never lowers it."""
    import random
    rnd = random.Random(7)
    step = ar.AtlasStep(ar.AtlasRequest(LABEL, "M", ("PC1M",)), (), pc.ChainSettings())
    ev = _ranking_ev()
    for _ in range(6):
        a = _route(rnd.uniform(0.05, 1.0), rnd.uniform(0.05, 0.95), (1,))
        sa = step._side(ev, [a])
        b = _route(rnd.uniform(0.0, 1.0), rnd.uniform(0.05, 0.95), (2,))
        if b["strength"] * b["confidence"] > a["strength"] * a["confidence"]:
            a, b = b, a
            sa = step._side(ev, [a])
        both = step._side(ev, [dict(a), dict(b)])
        assert abs(sa["value"] - a["strength"] * a["confidence"]) < TOL
        assert both["value"] >= sa["value"] - TOL
        assert both["value"] >= both["best_route"]["value"] - TOL and both["value"] >= both["revision"]["value"] - TOL


# ── human null outcome evidence (HumanNull, workstream G) ──

def _null_ev():
    """_ranking_ev plus the tier table, which atlas-null-truth reads."""
    text = (pc.library_text("restricted") + "\n" + (REPO / "kb/rules/epistemic_calibration.metta").read_text(encoding="utf-8") + "\n"
            + (REPO / pln_runner.ATLAS_RANKING_FILE).read_text(encoding="utf-8"))
    return lambda expr: [str(x) for x in PettaRuntime().run_program(text, ["!" + expr])[0]]


def _null(pmid: str, tier: str, c: float, units) -> dict:
    return {"pmid": pmid, "disease": "CardiovascularDisease", "tier": tier, "strength": 0.0, "confidence": c,
            "units": list(units), "same_study": []}


def _rank_copy(copy: Path, groups=("PC1M", "PC5M")) -> dict:
    return ar.rank_atlas(ar.AtlasRequest(LABEL, "M", tuple(groups), "early"), data_dir=copy, drugage_source=ROWS)


@real_petta
def test_a_human_null_lowers_the_protective_value(tmp_path):
    """(HumanNull Colchicine CardiovascularDisease ...) at SingleHumanTrial: the protective conclusion read out is revised with
    (stv 0.0 0.7) by the library's Truth_Revision, so the protective value falls; the value before nulls is reported."""
    from ontology.drugage_fold import revision
    copy = _fixture_copy(tmp_path, {"atlas_compounds_cvd.metta": _append(
        '(HumanNull Colchicine CardiovascularDisease "11111111" SingleHumanTrial)')})
    r = _rank_copy(copy)
    base, colc = _item(_canonical(), "Colchicine"), _item(r, "Colchicine")
    prot = colc["protective"]
    assert prot["supportive_value"] == base["protective"]["value"]
    assert prot["value"] < prot["supportive_value"]
    assert abs(colc["score"] - (prot["value"] - _value(colc["harmful"]))) < TOL
    assert abs(prot["value"] - prot["strength"] * prot["confidence"]) < TOL
    [null] = colc["human_nulls"]
    assert (null["pmid"], null["tier"], null["strength"], null["confidence"]) == ("11111111", "SingleHumanTrial", 0.0, 0.7)
    assert null["applied"] is True and "human_null" in colc["evidence_kinds"]
    assert colc["evidence_kinds"].index("human_null") == colc["evidence_kinds"].index("human_trial") + 1
    # each conclusion revised with the null equals lib_pln's own Truth_Revision (and the Python port, a cross-check)
    for which in ("best_route", "revision"):
        sup = prot[which]
        s, c = _library_revision([(sup["strength"], sup["confidence"]), (0.0, 0.7)])
        got = prot["null_revision"][which]
        assert abs(got["strength"] - s) < TOL and abs(got["confidence"] - c) < TOL and got["nulls"] == ["11111111"]
        ps, pcf = revision((sup["strength"], sup["confidence"]), (0.0, 0.7))
        assert abs(ps - s) < 1e-12 and abs(pcf - c) < 1e-12
    assert prot["value"] == max(prot["null_revision"]["best_route"]["value"], prot["null_revision"]["revision"]["value"])
    assert prot["null_revision"][prot["read_out"]]["value"] == prot["value"]
    # the ranking moves: Colchicine falls below Rapamycin
    names = [it["name"] for it in r["items"]]
    assert names.index("Colchicine") > names.index("Rapamycin")


@real_petta
def test_a_null_never_touches_the_harmful_side(tmp_path):
    copy = _fixture_copy(tmp_path, {"atlas_compounds_cvd.metta": _append(
        '(HumanNull Rosiglitazone CongestiveHeartFailure "44444444" MultipleHumanTrials)')})
    base, rosi = _item(_canonical(), "Rosiglitazone"), _item(_rank_copy(copy), "Rosiglitazone")
    assert rosi["harmful"] == base["harmful"]
    assert rosi["protective"]["value"] < base["protective"]["value"]
    assert rosi["human_nulls"][0]["disease"] == "CongestiveHeartFailure"          # a subtype of the disease counts


@real_petta
def test_a_null_on_the_trial_of_a_direct_route_is_not_revised_against_it(tmp_path):
    """The same trial reported as a direct link and as a null: the null shares the link's evidence unit, so the conclusions
    built on that link are not revised with it, and the side keeps its value."""
    copy = _fixture_copy(tmp_path, {"atlas_compounds_cvd.metta": _append(
        '(EvidenceId Colchicine CardiovascularDisease "PMID:22222222")\n'
        '(HumanNull Colchicine CardiovascularDisease "22222222" SingleHumanTrial)')})
    base, colc = _item(_canonical(), "Colchicine"), _item(_rank_copy(copy), "Colchicine")
    direct = next(r for r in colc["routes"] if r["kind"] == "direct")
    [null] = colc["human_nulls"]
    assert null["units"] == direct["units"] and null["same_study"] == ["Colchicine -> CardiovascularDisease"]
    assert null["applied"] is False and "same study" in null["reason"]
    assert colc["protective"]["value"] == base["protective"]["value"] and colc["score"] == base["score"]
    assert colc["dropped_routes"] == []


_SURROGATE = ("(BiomarkerRelevance Biomarker_HbA1c Mech_Inflammation)\n"
              "(Effect Biomarker_HbA1c CoronaryHeartDisease Pos (stv 0.6 0.75))\n"
              "(EffectSource Biomarker_HbA1c CoronaryHeartDisease PubMedMendelianRandomization \"fixture:hba1c-mr\" "
              "MendelianRandomization)\n"
              "(Effect Metformin Biomarker_HbA1c Neg (stv 0.5 0.85))\n"
              "(EffectSource Metformin Biomarker_HbA1c PubMedRCT \"fixture:ukpds-34\" MultipleHumanTrials)\n"
              "(EvidenceId Metformin Biomarker_HbA1c \"PMID:33333333\")\n"
              "(EvidenceId Metformin Biomarker_HbA1c \"PMID:9742977\")\n")


@real_petta
def test_a_surrogate_route_on_the_study_of_a_null_is_dropped(tmp_path):
    """Metformin -> Biomarker_HbA1c -> CoronaryHeartDisease rests on a trial (PMID 33333333) that also measured the outcome
    and found no effect (a HumanNull of the same PMID): the direct outcome result supersedes the surrogate inference, so the
    route is dropped and named with the reason. A null of another study leaves the route counted and revises it."""
    surrogate = ["Metformin", "Biomarker_HbA1c", "CoronaryHeartDisease"]
    plain = _rank_copy(_fixture_copy(tmp_path / "a", {"atlas_biomarkers_cvd.metta": _append(_SURROGATE)}))
    met0 = _item(plain, "Metformin")
    assert surrogate in [r["nodes"] for r in met0["routes"]] and "biomarker" in met0["evidence_kinds"]
    same = _rank_copy(_fixture_copy(tmp_path / "b", {
        "atlas_biomarkers_cvd.metta": _append(_SURROGATE),
        "atlas_compounds_cvd.metta": _append('(HumanNull Metformin CardiovascularDisease "33333333" MultipleHumanTrials)')}))
    met = _item(same, "Metformin")
    assert surrogate not in [r["nodes"] for r in met["routes"]] and "biomarker" not in met["evidence_kinds"]
    [gone] = met["dropped_routes"]
    assert gone["nodes"] == surrogate and gone["null"] == "33333333" and "superseded" in gone["reason"]
    assert met == _item(same, "Metformin") and "human_null" in met["evidence_kinds"]
    # the ids are compared with a leading "PMID:" and whitespace stripped on both sides
    assert ar.study_id(" PMID: 33333333 ") == ar.study_id("pmid:33333333") == ar.study_id("33333333") == "33333333"
    prefixed = _rank_copy(_fixture_copy(tmp_path / "d", {
        "atlas_biomarkers_cvd.metta": _append(_SURROGATE),
        "atlas_compounds_cvd.metta": _append('(HumanNull Metformin CardiovascularDisease "PMID: 33333333" MultipleHumanTrials)')}))
    assert [g["nodes"] for g in _item(prefixed, "Metformin")["dropped_routes"]] == [surrogate]
    other = _rank_copy(_fixture_copy(tmp_path / "c", {
        "atlas_biomarkers_cvd.metta": _append(_SURROGATE),
        "atlas_compounds_cvd.metta": _append('(HumanNull Metformin CardiovascularDisease "55555555" MultipleHumanTrials)')}))
    met2 = _item(other, "Metformin")
    assert surrogate in [r["nodes"] for r in met2["routes"]] and met2["dropped_routes"] == []
    assert met2["human_nulls"][0]["applied"] is True
    assert met2["protective"]["value"] < met0["protective"]["value"] == met2["protective"]["supportive_value"]


@real_petta
def test_a_null_at_confidence_one_is_left_out_by_name(tmp_path):
    copy = _fixture_copy(tmp_path, {"atlas_compounds_cvd.metta": _append(
        "(= (evidence-confidence RCT_Human) 1.0)\n"
        '(HumanNull Colchicine CardiovascularDisease "66666666" RCT_Human)')})
    r = _rank_copy(copy)
    assert _item(r, "Colchicine")["human_nulls"] == [] and _item(r, "Colchicine")["score"] == _item(_canonical(), "Colchicine")["score"]
    assert any(s["reason"] == "ConfidenceOne" and s["kind"] == "human_null" for s in r["engine"]["skipped"])
    assert any("66666666" in w for w in r["engine"]["warnings"])


@real_petta
def test_nulls_only_lower_and_more_supportive_evidence_never_lowers():
    """Through the engine's atlas-revise-nulls and atlas-side-value: a null never raises a side, the side never falls below its
    best route revised with the nulls, and adding a supportive route never lowers it, including a new best route of high
    strength and low confidence (revising only the supportive read-out would have fallen from 0.407 to 0.184 here)."""
    import random
    step = ar.AtlasStep(ar.AtlasRequest(LABEL, "M", ("PC1M",)), (), pc.ChainSettings())
    ev = _null_ev()
    nulls = [_null("1", "MultipleHumanTrials", 0.85, (99,))]
    x, b = _route(0.55, 0.95, (1,)), _route(1.0, 0.6, (2,))
    one = step._side(ev, [x], nulls)
    two = step._side(ev, [dict(x), dict(b)], nulls)
    assert two["supportive_read_out"] == "best_route" and two["best_route"]["value"] == 0.6
    assert two["null_revision"]["best_route"]["value"] < one["value"]                   # B alone, after the null
    assert two["value"] >= one["value"] - TOL and two["read_out"] == "revision"
    assert abs(one["value"] - 0.407142857142857) < 1e-9 and abs(two["null_revision"]["best_route"]["value"] - 0.183673469387755) < 1e-9
    assert abs(two["value"] - 0.439877300613497) < 1e-9
    rnd = random.Random(11)
    for _ in range(6):
        a = _route(rnd.uniform(0.05, 1.0), rnd.uniform(0.05, 0.95), (1,))
        n = [_null("2", rnd.choice(["SingleHumanTrial", "MultipleHumanTrials"]), 0.0, (98,))]
        n[0]["confidence"] = 0.7 if n[0]["tier"] == "SingleHumanTrial" else 0.85
        sa = step._side(ev, [dict(a)], n)
        assert sa["value"] <= sa["supportive_value"] + TOL
        assert sa["value"] >= sa["null_revision"]["best_route"]["value"] - TOL
        s, c = _library_revision([(a["strength"], a["confidence"]), (0.0, n[0]["confidence"])])
        assert abs(sa["value"] - s * c) < TOL
        # a disjoint route at least as strong as the side's value never lowers it
        c2 = _route(rnd.uniform(sa["value"], 1.0), rnd.uniform(0.05, 0.95), (2,))
        both = step._side(ev, [dict(a), c2], n)
        assert both["value"] >= sa["value"] - TOL
        assert both["value"] <= both["supportive_value"] + TOL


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
    # Rapamycin: its mechanistic route passes only Mech_MetabolicAging (not relevant here), and its animal evidence is not in
    # the score; the reason says both
    reason = {n["name"]: n["reason"] for n in late["not_scored"]}["Rapamycin"]
    assert "cause of death" in reason and "not relevant" in reason and "Mech_MetabolicAging" in reason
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
    assert _item(r, "Rapamycin")["animal_lifespan"]["routes"][0]["evidence"][1]["confidence"] == 0.65    # not overridden
    again = ar.rank(body, data_dir=FIXTURE, drugage_source=ROWS)            # nothing carries over to the next run
    assert again["engine"]["kb_version"] == _canonical()["engine"]["kb_version"]
    assert [it["score"] for it in again["items"]] == [it["score"] for it in _canonical()["items"]]
    with pytest.raises(ar.AtlasError) as err:
        ar.rank(body, data_dir=FIXTURE, drugage_source=ROWS, tier_overrides={"InVitro": 1.0})
    assert err.value.code == "invalid_tier_overrides"


@real_petta
def test_a_tier_override_applies_once_to_a_stored_tier_call(tmp_path):
    """A confidence written `(evidence-confidence <Tier>)` is reduced after the load from the rewritten table: it already holds
    the override and is not scaled a second time (which gave new^2 / old)."""
    copy = _fixture_copy(tmp_path, {"atlas_compounds_cvd.metta": lambda text: text.replace(
        "(Effect Atorvastatin Gene_HMGCR Neg (stv 0.9 0.65))",
        "(Effect Atorvastatin Gene_HMGCR Neg (stv 0.9 (evidence-confidence AnimalStudies_Replicated)))")})
    body = {"disease": LABEL, "sex": "M", "pc_groups": ["PC1M"], "risk_window": "early", "candidates": ["Atorvastatin", "Rapamycin"]}
    r = ar.rank(body, data_dir=copy, drugage_source=ROWS, tier_overrides={"AnimalStudies_Replicated": 0.3})
    links = [e for x in _item(r, "Atorvastatin")["routes"] for e in x["evidence"] if e["to"] == "Gene_HMGCR"]
    assert links and all(e["confidence"] == 0.3 for e in links)
    hop = _item(r, "Rapamycin")["animal_lifespan"]["routes"][0]["evidence"][1]
    assert hop["tier"] == "AnimalStudies_Replicated" and hop["confidence"] == 0.3     # the translation hop reads the table
    assert r["engine"]["warnings"] == []


@real_petta
def test_a_confidence_that_is_not_its_tier_is_warned(tmp_path):
    copy = _fixture_copy(tmp_path, {"atlas_compounds_cvd.metta": lambda text: text.replace(
        "(Effect Atorvastatin Gene_HMGCR Neg (stv 0.9 0.65))", "(Effect Atorvastatin Gene_HMGCR Neg (stv 0.9 0.6))")})
    r = ar.rank_atlas(ar.AtlasRequest(LABEL, "M", ("PC1M",), "early", candidates=("Atorvastatin",)), data_dir=copy,
                      drugage_source=ROWS)
    (warning,) = r["engine"]["warnings"]
    assert warning.startswith("atlas_compounds_cvd.metta:") and "is not (evidence-confidence AnimalStudies_Replicated) = 0.65" in warning


@real_petta
def test_a_link_with_confidence_one_is_left_out_by_name_and_the_rest_is_ranked(tmp_path):
    """Contract rule 5 forbids c = 1.0 (lib_pln's Truth_Revision gives no result there). Such a link is left out, named in
    engine.warnings and engine.skipped; the candidate keeps its other routes and the request answers."""
    copy = _fixture_copy(tmp_path, {"atlas_compounds_cvd.metta": _append(
        "(Effect Colchicine CoronaryHeartDisease Neg (stv 0.3 1.0))\n"
        "(EffectSource Colchicine CoronaryHeartDisease PubMedRandomizedControlledTrial \"fixture:rct\" RCT_Human)")})
    r = ar.rank_atlas(ar.AtlasRequest(LABEL, "M", ("PC1M", "PC5M"), "early"), data_dir=copy, drugage_source=ROWS)
    assert [it["name"] for it in r["items"]] == [it["name"] for it in _canonical()["items"]]
    colc = _item(r, "Colchicine")
    assert colc["score"] == _item(_canonical(), "Colchicine")["score"]
    assert all(x["nodes"] != ["Colchicine", "CoronaryHeartDisease"] for x in colc["routes"])
    (warning,) = r["engine"]["warnings"]
    assert "(Effect Colchicine CoronaryHeartDisease Neg (stv 0.3 1.0))" in warning and "atlas_compounds_cvd.metta:" in warning
    assert any(s["reason"] == "ConfidenceOne" and s["to"] == "CoronaryHeartDisease" for s in r["engine"]["skipped"])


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
    revised = canonical["protective"]["revision"]
    assert abs(revised["strength"] - s) < TOL and abs(revised["confidence"] - c) < TOL
    assert pc5["engine"]["mortality_in_score"] is False and _canonical()["engine"]["mortality_in_score"] is True


@real_petta
def test_animal_evidence_reaches_mortality_through_the_translation_hop(tmp_path):
    """<candidate> -> AnimalLifespan (the pooled DrugAge rows) -> Lifespan (the translation hop: strength 1.0, the confidence
    of AnimalStudies_Replicated for vertebrate rows, else AnimalStudies_Single, both read from the tier table) -> Mortality.
    The hop is a hop like any other: the route's confidence carries it, and the trace names it."""
    from core.metta_runtime import read_tier_table
    tiers = read_tier_table((REPO / "kb/rules/epistemic_calibration.metta").read_text(encoding="utf-8"))
    rapa = _item(_canonical(), "Rapamycin")
    (route,) = rapa["animal_lifespan"]["routes"]
    assert route["nodes"] == ["Rapamycin", "AnimalLifespan", "Lifespan", "Mortality"] and route["hops"] == 3
    drug, hop, bridge = route["evidence"]
    assert (hop["from"], hop["to"], hop["sign"], hop["strength"]) == ("AnimalLifespan", "Lifespan", "Pos", 1.0)
    assert hop["tier"] == "AnimalStudies_Replicated" and hop["confidence"] == float(tiers["AnimalStudies_Replicated"])
    assert abs(route["confidence"] - drug["confidence"] * hop["confidence"] * bridge["confidence"] * 0.9 ** 2) < 1e-9
    assert _canonical()["engine"]["translation"] == {"Rapamycin": "AnimalStudies_Replicated"}
    assert "translation" in _canonical()["semantics"]["animal_lifespan"]
    # rows only in a worm: the hop takes AnimalStudies_Single
    worm = tmp_path / "worm_rows.metta"
    worm.write_text(ROWS.read_text(encoding="utf-8").replace("Mus_musculus", "Caenorhabditis_elegans"), encoding="utf-8")
    r = ar.rank_atlas(ar.AtlasRequest(LABEL, "M", ("PC1M", "PC5M"), "early", candidates=("Rapamycin",)), data_dir=FIXTURE,
                      drugage_source=worm)
    assert r["engine"]["translation"] == {"Rapamycin": "AnimalStudies_Single"}
    hop = _item(r, "Rapamycin")["animal_lifespan"]["routes"][0]["evidence"][1]
    assert hop["tier"] == "AnimalStudies_Single" and hop["confidence"] == float(tiers["AnimalStudies_Single"])
    # the trace names the hop
    traced = _rank(trace_level=3, candidates=("Rapamycin",))
    text = repr(traced["items"][0]["trace"])
    assert "AnimalLifespan" in text and "atlas_ranking.metta" in text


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
    assert animal[1]["source"] == "AnimalToHumanTranslation" and animal[1]["file"].startswith("atlas_ranking.metta:")
    assert animal[2]["file"].startswith("drugage_calibration.metta:")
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
    """A plain `candidates` filter (no audit): a compound of another pool is 'not in the candidate pool'; a name the
    knowledge base does not record is listed as such, never looked up (only audit mode does that)."""
    r = _rank(candidates=("Colchicine", "Warfarin", "Aspirin"))
    assert [it["name"] for it in r["items"]] == ["Colchicine"]
    reasons = {n["name"]: n["reason"] for n in r["not_scored"]}
    assert reasons["Warfarin"].startswith("not in the candidate pool")          # the fixture's Stroke pool holds it
    assert reasons["Aspirin"].startswith("not a name the knowledge base records")
    assert [c["symbol"] for c in r["candidate_resolution"]] == ["Colchicine", "Warfarin", None]
    assert "audit" not in r


@real_petta
def test_an_unknown_disease_or_pc_group_is_refused():
    with pytest.raises(ar.AtlasError) as err:
        _rank(disease="Heartburn")
    assert err.value.status == 422 and err.value.code == "unknown_disease" and "CardiovascularDisease" in err.value.extra["known_diseases"]
    with pytest.raises(ar.AtlasError) as err:
        _rank(("PC9M",))
    assert err.value.code == "unknown_pc_group"
    assert _rank(disease="CardiovascularDisease")["items"][0]["name"] == "Atorvastatin"     # the symbol works as well


@real_petta
def test_a_disease_with_no_candidate_pool_is_refused():
    """CoronaryHeartDisease is a disease of the PC layer, but no pool covers it (the pool is the disease's and its subtypes',
    never a parent's): an empty ranking marked complete would read as 'nothing helps'."""
    with pytest.raises(ar.AtlasError) as err:
        _rank(disease="CoronaryHeartDisease")
    assert err.value.status == 422 and err.value.code == "no_candidate_pool"
    assert err.value.extra["diseases_with_pool"] == ["CardiovascularDisease", "Stroke"]


@real_petta
def test_a_route_that_passes_no_relevant_mechanism_is_dropped_after_derivation(tmp_path):
    """The pre-filter over-approximates: with a CardiovascularDisease -> CongestiveHeartFailure link, the walk
    Atorvastatin -> CVD -> CHF keeps all its links (a direct link, then a link out of a relevant mechanism's reach), and the
    chainer derives it; it ends at a target but passes no relevant mechanism and is no direct link, so it does not count."""
    copy = _fixture_copy(tmp_path, {"atlas_pathways.metta": _append(
        "(Effect CardiovascularDisease CongestiveHeartFailure Pos (stv 0.5 0.6))\n"
        "(EffectSource CardiovascularDisease CongestiveHeartFailure ReviewDirection \"fixture:cvd-chf\" Epidemiological)")})
    r = ar.rank_atlas(ar.AtlasRequest(LABEL, "M", ("PC1M",), "early", candidates=("Atorvastatin",)), data_dir=copy,
                      drugage_source=ROWS)
    paths = [x["nodes"] for x in _item(r, "Atorvastatin")["routes"]]
    assert ["Atorvastatin", "CardiovascularDisease"] in paths
    assert ["Atorvastatin", "CardiovascularDisease", "CongestiveHeartFailure"] not in paths
    assert all(x["hops"] == 1 or x["through"] for x in _item(r, "Atorvastatin")["routes"])
    assert r["engine"]["candidates"]["Atorvastatin"]["routes"] > len(paths)       # it was derived, and dropped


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
    monkeypatch.setattr(config, "PLN_CHAINER", "legacy")
    r = _rank(candidates=("Atorvastatin",))
    assert r["engine"]["runtime"] == "petta" and r["engine"]["chainer"] == "pln"
    assert config.PLN_CHAINER == "legacy"
    assert pc.chainer_mode() == "legacy"


def test_without_petta_the_ranker_fails_and_never_falls_back(monkeypatch):
    import core.metta_runtime as mr
    monkeypatch.setattr(mr.PettaRuntime, "available", lambda self: False)
    with pytest.raises(ar.AtlasError) as err:
        _rank()
    assert err.value.status == 503 and err.value.code == "petta_unavailable"


def test_a_missing_drugage_build_is_a_503_naming_the_build_command(monkeypatch, tmp_path):
    """The service reads the candidates' DrugAge rows from build/drugage_etl.metta; without it the answer is 503
    `atlas_kb_missing`, never a silent switch to the 41-compound sample. The sample is used only when passed explicitly."""
    import ontology.drugage_selector as sel
    monkeypatch.setattr(sel, "BUILD_DRUGAGE", tmp_path / "build" / "drugage_etl.metta")
    with pytest.raises(ar.AtlasError) as err:
        ar.assemble_kb(pln_runner.atlas_stack(FIXTURE))
    assert err.value.status == 503 and err.value.code == "atlas_kb_missing"
    assert "bash scripts/run_etl.sh" in err.value.message and err.value.extra["build_command"] == "bash scripts/run_etl.sh"
    _, info = ar.assemble_kb(pln_runner.atlas_stack(FIXTURE), sel.SAMPLE_DRUGAGE)
    assert info["drugage_source"] == "drugage_etl_short.metta" and info["drugage_path"] == "kb/evidence/drugage_etl_short.metta"
    assert info["drugage_rows"] == 0                     # the sample has no rows of the fixture's candidates
    _, info = ar.assemble_kb(pln_runner.atlas_stack(FIXTURE), ROWS)
    assert info == {"drugage_source": "atlas_drugage_rows.metta",
                    "drugage_path": "tests/fixtures/atlas/atlas_drugage_rows.metta", "drugage_rows": 3}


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
    for key in ("name", "rank", "section", "section_rank", "score", "protective", "harmful", "routes", "approved",
                "animal_lifespan", "evidence_kinds"):
        assert key in first
    assert first["protective"] == _canonical()["items"][0]["protective"]          # value, read_out, best_route, revision
    rosi = next(it for it in body["items"] if it["name"] == "Rosiglitazone")
    assert rosi["evidence_kinds"] == ["human_trial_harm", "mechanistic"]
    evidence = first["routes"][0]["evidence"][0]
    for key in ("from", "to", "source", "reference", "tier", "file"):
        assert key in evidence
    for key in ("runtime", "chainer", "complete", "kb_version", "drugage_source", "drugage_path", "drugage_rows", "translation"):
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
    response = _post(monkeypatch, {**_BODY, "disease": "CoronaryHeartDisease"})
    assert response.status_code == 422 and response.json()["detail"]["code"] == "no_candidate_pool"
    monkeypatch.setattr(ar, "default_settings", lambda trace=False: pc.ChainSettings(queue_size=16, rungs=1))
    response = _post(monkeypatch, _BODY)
    assert response.status_code == 502 and response.json()["detail"]["code"] == "atlas_incomplete"
    response = _post(monkeypatch, {**_BODY, "require_complete": False})
    assert response.status_code == 200 and response.json()["engine"]["complete"] is False


def test_http_without_petta_is_a_503(monkeypatch):
    import core.metta_runtime as mr
    monkeypatch.setattr(mr.PettaRuntime, "available", lambda self: False)
    response = _post(monkeypatch, _BODY)
    assert response.status_code == 503 and response.json()["detail"]["code"] == "petta_unavailable"


@real_petta
def test_signed_species_is_opt_in_and_reaches_the_ranker(monkeypatch):
    body = dict(_BODY, drugage_species="Mus_musculus", candidates=["Rapamycin"])
    response = _post(monkeypatch, body)
    assert response.status_code == 200, response.text
    result = response.json()
    policy = result["engine"]["drugage_policy"]
    assert policy["name"] == "signed_species_v1"
    estimate = policy["estimates"]["Rapamycin"]
    assert estimate["change_pct"] == pytest.approx(28/3)
    assert estimate["strength"] == pytest.approx(28/88)
    assert len(estimate["papers"]) == 3
    assert result["engine"]["translation"]["Rapamycin"] == "AnimalStudies_Replicated"
    assert result["items"][0]["animal_lifespan"]["rows"] == 3
    assert _post(monkeypatch, dict(body, drugage_species="(invalid)")).status_code == 422


@real_petta
def test_named_reliability_uses_existing_tier_path_once():
    changes = {"AnimalStudies_Replicated": {"value": 0.42, "source": "test only"}}
    body = dict(_BODY, drugage_species="Mus_musculus", candidates=["Rapamycin"])
    opts = dict(data_dir=FIXTURE, drugage_source=ROWS)
    new = ar.rank(body, reliability=changes, **opts)
    old = ar.rank(body, tier_overrides={"AnimalStudies_Replicated": 0.42}, **opts)
    assert new["items"] == old["items"]
    assert new["engine"]["reliability"] == changes
    with pytest.raises(ValueError):
        ar.rank(body, tier_overrides={}, reliability=changes, **opts)
    with pytest.raises(ar.AtlasError, match="absent"):
        ar.rank(dict(body, drugage_species="Unknown_species"), **opts)


@real_petta
def test_species_translation_does_not_borrow_the_other_species_tier(tmp_path):
    rows = tmp_path / "mixed.metta"
    rows.write_text(ROWS.read_text().replace("(UsesSpecies AtlasFixtureRow_1 Mus_musculus)",
                                             "(UsesSpecies AtlasFixtureRow_1 Caenorhabditis_elegans)"))
    request = dict(_BODY, drugage_species="Caenorhabditis_elegans", candidates=["Rapamycin"])
    result = ar.rank(request, data_dir=FIXTURE, drugage_source=rows)
    assert result["engine"]["translation"]["Rapamycin"] == "AnimalStudies_Single"
    assert result["engine"]["drugage_policy"]["estimates"]["Rapamycin"]["change_pct"] == 9
    assert result["items"][0]["animal_lifespan"]["rows"] == 1
