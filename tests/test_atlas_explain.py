"""Plain-language explanations of the atlas ranking (core/atlas_explain.py) and the Gradio "Atlas" tab (pln_chat/atlas_tab.py).

What is pinned:

* the text is derived only from the item's own fields: every PMID it names, and every trial it cites, is in that item's
  evidence (route evidence, human_nulls, dropped_routes), checked over the real knowledge base for several PC groups;
* what lowered a score is named in the affected item: a human null, a harmful finding, a dropped surrogate route;
* the KB's DisplayName atoms are used (Colchine -> Colchicine); 2-5 bullets; never "proven" or "recommended"; a randomized
  design "showed", a genetic / observational / animal source "suggests";
* every not_scored entry has a plain reason;
* the Atlas tab builds and renders a ranking for PC1M on the fixture KB through the same ranker call as the HTTP route, and a
  ranker failure is shown as its message, never a traceback.

    pytest tests/test_atlas_explain.py -q
"""
from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
PLN_CHAT = REPO / "pln_chat"
if str(PLN_CHAT) not in sys.path:
    sys.path.insert(0, str(PLN_CHAT))

from core import atlas_explain as ax  # noqa: E402
from core import atlas_ranker as ar  # noqa: E402
from core.metta_runtime import PettaRuntime  # noqa: E402

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "atlas"
ROWS = FIXTURE / "atlas_drugage_rows.metta"
BUILD = REPO / "build" / "drugage_etl.metta"
LABEL = "Cardiovascular disease including congestive cardiac failure"
FORBIDDEN = re.compile(r"\bprove[nd]?\b|\brecommend", re.I)
PMID_IN_TEXT = re.compile(r"PMID[ :]?\s*(\d+)")


def _real_petta_available() -> bool:
    try:
        return PettaRuntime().available() and PettaRuntime().run_program("", ["!(+ 1 2)"]) == [["3"]]
    except Exception:
        return False


REAL_PETTA = _real_petta_available()
real_petta = pytest.mark.skipif(not REAL_PETTA, reason="PeTTa is not installed here (bash scripts/setup_petta.sh)")
real_kb = pytest.mark.skipif(not (REAL_PETTA and BUILD.exists()),
                             reason="needs PeTTa and the DrugAge build (bash scripts/run_etl.sh)")


def _text(exp: dict) -> str:
    return exp["summary"] + "\n" + "\n".join(exp["bullets"])


def _item_pmids(item: dict) -> set[str]:
    """Every PMID the item's own fields hold: route evidence (references, studies), human nulls, dropped routes."""
    blobs: list[str] = []
    for r in item["routes"] + ((item.get("animal_lifespan") or {}).get("routes") or []):
        for e in r.get("evidence", ()):
            blobs.append(str(e.get("reference") or ""))
            blobs.extend(str(s) for s in e.get("study") or ())
    blobs.extend(n["pmid"] for n in item.get("human_nulls", ()))
    blobs.extend(f"PMID:{d['null']}" for d in item.get("dropped_routes", ()))
    out = {ar.study_id(b) for b in blobs if b.strip().isdigit()}
    for b in blobs:
        out.update(re.findall(r"PMID[:_ ]\s*(\d+)", b))
    return out


def _references(item: dict) -> str:
    return "\n".join(str(e.get("reference") or "") for r in item["routes"] for e in r.get("evidence", ()))


def _check_derived(item: dict) -> None:
    exp = item["explanation"]
    text = _text(exp)
    pmids = _item_pmids(item)
    for p in PMID_IN_TEXT.findall(text):
        assert p in pmids, (item["name"], p, text)
    for src in exp["sources"]:
        if src["pmid"]:
            assert src["pmid"] in pmids, (item["name"], src)
        if src["trial"]:
            assert src["trial"] in _references(item), (item["name"], src)
            assert src["trial"] in text
    assert 2 <= len(exp["bullets"]) <= 5, (item["name"], exp["bullets"])
    assert not FORBIDDEN.search(text), (item["name"], text)
    assert exp["summary"].startswith(item["display_name"])


# ══════════════════════════════ no engine ═══════════════════════════════════════

def _ev(src: str, dst: str, sign: str, reference: str, tier: str, source: str = "PubMedRandomizedControlledTrial",
        study=None) -> dict:
    return {"from": src, "to": dst, "sign": sign, "strength": 0.5, "confidence": 0.7, "evidence_id": 1, "kind": "curated",
            "source": source, "reference": reference, "tier": tier, "file": "x.metta:1", **({"study": study} if study else {})}


def _side(v: float, nodes: list[str], supportive: float = None) -> dict:
    return {"strength": v, "confidence": 1.0, "value": v, "read_out": "best_route",
            "best_route": {"strength": v, "confidence": 1.0, "value": v, "nodes": nodes},
            "revision": {"strength": v, "confidence": 1.0, "value": v, "routes": 1},
            "supportive_value": supportive if supportive is not None else v, "supportive_read_out": "best_route",
            "null_revision": None}


def _synthetic() -> dict:
    trial = _ev("Colchine", "CardiovascularDisease", "Neg",
                "FDA set_id:abc LODOCO; PMID:32865380; LoDoCo2; RCT; hazard ratio 0.69 (0.57-0.83) vs placebo",
                "MultipleHumanTrials", source="FDALabelIndication")
    harm = _ev("Colchine", "CongestiveHeartFailure", "Pos", "PMID:11111111", "SingleHumanTrial")
    return {
        "name": "Colchine", "display_name": "Colchicine", "rank": 3, "section": "treatment", "section_rank": 2,
        "score": 0.2, "approved": True, "complete": True, "animal_lifespan": None,
        "protective": _side(0.4, ["Colchine", "CardiovascularDisease"], supportive=0.5),
        "harmful": _side(0.2, ["Colchine", "CongestiveHeartFailure"]),
        "routes": [
            {"nodes": ["Colchine", "CardiovascularDisease"], "sign": "Neg", "kind": "direct", "combined": True,
             "strength": 0.6, "confidence": 0.85, "units": [1], "evidence": [trial]},
            {"nodes": ["Colchine", "CongestiveHeartFailure"], "sign": "Pos", "kind": "direct", "combined": True,
             "strength": 0.2, "confidence": 0.7, "units": [2], "evidence": [harm]}],
        "human_nulls": [{"pmid": "22222222", "disease": "CardiovascularDisease", "tier": "SingleHumanTrial",
                         "strength": 0.0, "confidence": 0.7, "units": [3], "same_study": [], "atom": "", "applied": True,
                         "reason": None}],
        "dropped_routes": [{"nodes": ["Colchine", "Biomarker_HbA1c", "CoronaryHeartDisease"], "sign": "Neg",
                            "null": "22222222", "reason": "surrogate route superseded"}],
        "evidence_kinds": ["approved", "human_trial", "human_trial_harm", "human_null"],
    }


def test_the_explanation_names_what_lowered_the_score_and_uses_the_display_name():
    item = _synthetic()
    exp = ax.explain_item(item, {"disease_symbol": "CardiovascularDisease", "pc_groups": ["PC1M"], "relevance": {}})
    text = _text(exp)
    assert "Colchicine" in text and "Colchine" not in text
    assert "LoDoCo2 (PMID 32865380), a randomized trial, showed hazard ratio 0.69 (0.57-0.83) vs placebo" in text
    assert "No-effect finding lowered the score: PMID 22222222" in text and "from 0.50 to 0.40" in text
    assert "Harmful finding: PMID 11111111" in text and "higher risk of congestive heart failure" in text
    assert "Dropped route" in text and "Colchicine -> HbA1c -> coronary heart disease" in text
    assert "lowered by a human no-effect finding, a dropped surrogate route and harmful findings" in exp["summary"]
    item["explanation"] = exp
    _check_derived(item)


def test_words_follow_the_design():
    assert ax.parse_reference({"reference": "PMID:1; JUPITER; RCT; hazard ratio 0.56 (0.46-0.69) vs placebo"}) == {
        "pmid": "1", "trial": "JUPITER", "design": "randomized trial", "randomized": True,
        "effect": "hazard ratio 0.56 (0.46-0.69) vs placebo"}
    mr = ax.parse_reference({"reference": "PMID:2; MendelianRandomization; odds ratio 1.5 per unit"})
    assert mr["randomized"] is False and "Mendelian" in mr["design"] and mr["trial"] is None
    cohort = ax.parse_reference({"reference": "PMID:27841876", "source": "PubMedObservationalCohort"})
    assert cohort == {"pmid": "27841876", "trial": None, "design": "observational cohort study", "randomized": False,
                      "effect": None}
    assert ax.plain("Biomarker_LDLCholesterol") == "LDL cholesterol"
    assert ax.plain("Mech_VascularAging") == "vascular aging" and ax.plain("CoronaryHeartDisease") == "coronary heart disease"


def test_every_not_scored_reason_has_plain_words():
    ctx = {"disease_symbol": "CardiovascularDisease", "pc_groups": ["PC5M"]}
    cases = {
        "not in the candidate pool of CardiovascularDisease": "not among the candidates",
        "no Effect link and no DrugAge row for it in the knowledge base": "no study link and no animal lifespan data",
        "derivation refused by the planner: too big": "technical limit",
        "its only counted route(s) were dropped: surrogate": "found no effect",
        "only animal lifespan evidence, and CardiovascularDisease is not a cause of death in the requested PC rows":
            "only animal lifespan evidence",
        "its routes to CardiovascularDisease pass only through mechanisms or biomarkers not relevant to PC5M in EarlyWindow "
        "(Biomarker_LDLCholesterol)": "only through LDL cholesterol, which PC5M does not list",
        "no route from it reaches CardiovascularDisease or a subtype": "none of its evidence",
    }
    for reason, words in cases.items():
        entry = {"name": "N_17alphaestradiol", "display_name": "Alfatradiol", "reason": reason,
                 "dropped_routes": [{"null": "28770324"}]}
        text = ax.explain_not_scored(entry, ctx)
        assert text.startswith("Alfatradiol is not ranked") and words in text, (reason, text)
        assert not FORBIDDEN.search(text)


# ══════════════════════════════ the engine ══════════════════════════════════════

def _fixture_rank(data_dir: Path = FIXTURE, groups=("PC1M",), window=None) -> dict:
    return ar.rank_atlas(ar.AtlasRequest(LABEL, "M", tuple(groups), window), data_dir=data_dir, drugage_source=ROWS)


@real_petta
def test_fixture_explanations_name_a_harm_and_are_derived():
    r = _fixture_rank(groups=("PC1M", "PC5M"))
    for item in r["items"]:
        _check_derived(item)
    rosi = next(it for it in r["items"] if it["name"] == "Rosiglitazone")
    assert any(b.startswith("Harmful finding:") and "congestive heart failure" in b for b in rosi["explanation"]["bullets"])
    assert "harmful findings" in rosi["explanation"]["summary"]
    mech = next(it for it in r["items"] if any(rt["kind"] == "mechanistic" for rt in it["routes"]))
    assert "as a mechanism" in _text(mech["explanation"]) and "It counts because PC1M lists" in _text(mech["explanation"])
    assert all(e["explanation"].endswith(".") for e in r["not_scored"])


_SURROGATE = ("(BiomarkerRelevance Biomarker_HbA1c Mech_Inflammation)\n"
              "(Effect Biomarker_HbA1c CoronaryHeartDisease Pos (stv 0.6 0.75))\n"
              "(EffectSource Biomarker_HbA1c CoronaryHeartDisease PubMedMendelianRandomization \"fixture:hba1c-mr\" "
              "MendelianRandomization)\n"
              "(Effect Metformin Biomarker_HbA1c Neg (stv 0.5 0.85))\n"
              "(EffectSource Metformin Biomarker_HbA1c PubMedRCT \"fixture:ukpds-34\" MultipleHumanTrials)\n"
              "(EvidenceId Metformin Biomarker_HbA1c \"PMID:33333333\")\n")


@real_petta
def test_fixture_null_and_dropped_surrogate_appear_in_the_affected_item(tmp_path):
    copy = tmp_path / "atlas"
    shutil.copytree(FIXTURE, copy)
    for name, extra in (("atlas_biomarkers_cvd.metta", _SURROGATE),
                        ("atlas_compounds_cvd.metta", '(HumanNull Metformin CardiovascularDisease "33333333" '
                                                      'MultipleHumanTrials)\n')):
        path = copy / name
        path.write_text(path.read_text(encoding="utf-8") + "\n" + extra, encoding="utf-8")
    r = _fixture_rank(copy, groups=("PC1M", "PC5M"), window="early")
    met = next(it for it in r["items"] if it["name"] == "Metformin")
    assert met["dropped_routes"] and met["human_nulls"]
    text = _text(met["explanation"])
    assert "Dropped route: the indirect argument Metformin -> HbA1c -> coronary heart disease" in text
    assert "PMID 33333333" in text and "found no effect" in text
    assert "a dropped surrogate route" in met["explanation"]["summary"]
    _check_derived(met)


@real_kb
@pytest.mark.parametrize("groups", [("PC1M",), ("PC5M",), ("PC1F",), ("PC1M", "PC5M")])
def test_real_kb_explanations_cite_only_the_item_s_own_evidence(groups):
    r = ar.rank({"disease": LABEL, "sex": groups[0][-1], "pc_groups": list(groups), "require_complete": False})
    assert r["items"]
    for item in r["items"]:
        _check_derived(item)
    for entry in r["not_scored"]:
        assert entry["explanation"] and not FORBIDDEN.search(entry["explanation"])
    by = {it["name"]: it for it in r["items"]}
    colc = by["Colchine"]
    assert colc["display_name"] == "Colchicine" and "Colchine" not in _text(colc["explanation"])
    if "Metformin" in by:
        met = _text(by["Metformin"]["explanation"])
        assert "No-effect finding lowered the score: PMID 28770324" in met
        if by["Metformin"]["dropped_routes"]:                 # HbA1c is relevant only where a row lists diabetes
            assert "Dropped route" in met and "HbA1c" in met
    if "PC1M" in groups:
        assert "Dropped route" in _text(by["Metformin"]["explanation"])
    harmed = [it for it in r["items"] if it["harmful"]]
    assert harmed and all("harmful" in _text(it["explanation"]) for it in harmed)
    rosu = _text(by["Rosuvastatin"]["explanation"])
    assert "JUPITER (PMID 18997196), a randomized trial, showed hazard ratio 0.56" in rosu


# ══════════════════════════════ the tab ═════════════════════════════════════════

def _tab_env(monkeypatch):
    pytest.importorskip("gradio")
    import core.executor as executor_module
    monkeypatch.setattr(executor_module, "PLN_WORKER_POOL_SIZE", 0)        # inline, in this test process
    monkeypatch.setattr(ar, "ATLAS_DATA_DIR", FIXTURE)
    monkeypatch.setattr(ar, "ATLAS_DRUGAGE_SOURCE", ROWS)
    import atlas_tab
    return atlas_tab


def test_the_tab_builds_and_lists_the_pc_groups_with_a_cardiovascular_disease(monkeypatch):
    atlas_tab = _tab_env(monkeypatch)
    import gradio as gr
    with gr.Blocks() as demo:
        with gr.Tabs():
            with gr.Tab("Atlas"):
                atlas_tab.build_tab()
    assert demo is not None
    assert "PC1M" in atlas_tab.pc_choices("M", FIXTURE)
    real = atlas_tab.pc_choices("M", REPO)
    assert "PC1M" in real and all(g.endswith("M") for g in real)
    assert all(g.endswith("F") for g in atlas_tab.pc_choices("F", REPO))
    status, *_ = atlas_tab.on_rank("M", [], "Both windows")
    assert "at least one PC group" in status


@real_petta
def test_the_tab_renders_a_ranking_for_pc1m_on_the_fixture(monkeypatch):
    atlas_tab = _tab_env(monkeypatch)
    status, treatments, investigational, explanations, not_scored = atlas_tab.on_rank("M", ["PC1M"], "Both windows")
    canonical = _fixture_rank()
    assert "ranked" in status and "PC1M" in status
    assert [row[1] for row in treatments] == [it.get("display_name") for it in canonical["items"]
                                              if it["section"] == "treatment"]
    assert len(treatments) + len(investigational) == len(canonical["items"])
    assert all(len(row) == 4 for row in treatments + investigational)
    assert explanations.count("<details>") == len(canonical["items"])
    first = canonical["items"][0]
    assert first["explanation"]["summary"].split(";")[0].replace("&", "&amp;") in explanations
    for entry in canonical["not_scored"]:
        assert entry["name"] in not_scored or entry["display_name"] in not_scored


def test_the_tab_shows_the_ranker_s_message_not_a_traceback(monkeypatch):
    atlas_tab = _tab_env(monkeypatch)
    import core.metta_runtime as mr
    monkeypatch.setattr(mr.PettaRuntime, "available", lambda self: False)
    status, treatments, investigational, explanations, not_scored = atlas_tab.on_rank("M", ["PC1M"], "Early")
    assert "petta_unavailable" in status and "Traceback" not in status and treatments == [] and explanations == ""
    monkeypatch.setattr(mr.PettaRuntime, "available", lambda self: True)
    import ontology.drugage_selector as sel
    monkeypatch.setattr(ar, "ATLAS_DRUGAGE_SOURCE", None)
    monkeypatch.setattr(sel, "BUILD_DRUGAGE", REPO / "no-such-dir" / "drugage_etl.metta")
    status, *_ = atlas_tab.on_rank("M", ["PC1M"], "Early")
    assert "atlas_kb_missing" in status and "bash scripts/run_etl.sh" in status


def _canned_outcome(payload):
    """A two-item answer of the ranker's shape, with the `tv_policy` blocks a non-default rule set adds."""
    items = [{"name": "DrugA", "display_name": "Drug A", "section": "treatment", "rank": 1, "section_rank": 1,
              "score": 0.6, "evidence_kinds": ["trial"], "explanation": {"summary": "a", "bullets": []}},
             {"name": "DrugB", "display_name": "Drug B", "section": "investigational", "rank": 2, "section_rank": 1,
              "score": 0.2, "evidence_kinds": ["animal"], "explanation": {"summary": "b", "bullets": []}},
             {"name": "DrugC", "display_name": "Drug C", "section": "investigational", "rank": 3, "section_rank": 2,
              "score": 0.1, "evidence_kinds": ["animal"], "explanation": {"summary": "c", "bullets": []}}]
    response = {"items": items, "not_scored": [], "disease_symbol": "CardiovascularDisease",
                "pc_groups": payload["pc_groups"], "windows": ["early"],
                "engine": {"runtime": "petta", "chainer": "pln", "kb_version": "0" * 40, "complete": True}}
    if payload.get("tv_policy"):
        k = payload.get("tv_k", 800 if payload["tv_policy"] == "beta_variance" else 1)
        label = f"beta_variance(k={k:g})" if payload["tv_policy"] == "beta_variance" else payload["tv_policy"]
        items[0]["tv_policy"] = {"policy": label, "score": 0.1, "rank": 2, "section_rank": 1}
        items[1]["tv_policy"] = {"policy": label, "score": 0.3, "rank": 1, "section_rank": 1}
        items[2]["tv_policy"] = {"policy": label, "error": "no record"}
        response["tv_policy"] = {
            "policy": {"name": payload["tv_policy"], "version": f"{payload['tv_policy']}/1", "label": label, "k": k,
                       "formulas": {"route": "route words", "combine": "combine words"}},
            "order": ["DrugB", "DrugA"], "default_order": ["DrugA", "DrugB"],
            "comparison": {"kendall_tau": -1.0, "n": 2, "moved": 2, "max_rank_change": 1, "top10_changed": True,
                           "top10_entered": [], "top10_left": []},
            "errors": [{"name": "DrugC", "error": "no record"}]}
        if payload.get("tv_two_sided"):
            response["tv_policy"]["two_sided"] = {"trials": 46, "items_with_a_link_from_counts": 1,
                                                  "links_valued_from_counts": 2}
    return {"ok": True, "response": response}


def test_the_tab_sends_the_picked_rule_set_and_its_tables_and_blocks_follow_it(monkeypatch):
    atlas_tab = _tab_env(monkeypatch)
    sent = []
    monkeypatch.setattr(ar, "rank_atlas_outcome", lambda payload, **kw: sent.append(dict(payload)) or _canned_outcome(payload))
    label = next(l for l, name in atlas_tab.POLICIES.items() if name == "beta_variance")

    status, treatments, investigational, explanations, _ns = atlas_tab.on_rank_policy(
        "M", ["PC1M"], "Both windows", label, 1, True)
    assert sent[-1]["tv_policy"] == "beta_variance" and sent[-1]["tv_k"] == 1 and sent[-1]["tv_two_sided"] is True
    # the tables are the picked rule set's: its rank and score, then today's, then the move
    assert treatments == [[1, "Drug A", 0.1, 1, 0.6, 0, "trial"]]
    assert investigational == [[1, "Drug B", 0.3, 1, 0.2, 0, "animal"]]            # Drug C was not valued: no row
    assert all(len(row) == len(atlas_tab.POLICY_HEADERS) for row in treatments + investigational)
    assert "3 ranked" in status and "beta_variance(k=1)" in status and "2 of 2 items change rank" in status
    assert "the same names in another order" in status and "2 links of 1 items" in status
    assert "Not valued under this rule set:** Drug C" in status and "route words" in status
    # the blocks follow it too, and say which numbers the plain-language text was written from
    assert "<b>1. Drug A</b> (score 0.10 under beta_variance(k=1); today 1., score 0.60)" in explanations
    assert "<b>Drug C</b> (not valued under beta_variance(k=1); today 2., score 0.10)" in explanations
    assert explanations.index("Drug B") < explanations.index("Drug C") and "Under today's rules:" in explanations

    # today's rule set: nothing about a policy is sent, even with k and the checkbox left as they were, and the tab is
    # what it was before the choice existed
    status, treatments, investigational, explanations, _ns = atlas_tab.on_rank_policy(
        "M", ["PC1M"], "Both windows", atlas_tab.DEFAULT_POLICY_LABEL, 800, True)
    assert not {"tv_policy", "tv_k", "tv_two_sided"} & set(sent[-1])
    assert treatments == [[1, "Drug A", 0.6, "trial"]] and len(investigational) == 2
    assert "Rule set" not in status and "Under today's rules:" not in explanations
    assert "<b>1. Drug A</b> (score 0.60)" in explanations
    assert (status, treatments, investigational, explanations, _ns) == atlas_tab.on_rank("M", ["PC1M"], "Both windows")

    # a rule set defined at k = 1 is never sent the k field
    fixed = next(l for l, name in atlas_tab.POLICIES.items() if name == "libpln")
    atlas_tab.on_rank_policy("M", ["PC1M"], "Both windows", fixed, 800, False)
    assert sent[-1]["tv_policy"] == "libpln" and "tv_k" not in sent[-1] and "tv_two_sided" not in sent[-1]


def test_the_tab_offers_exactly_the_rule_sets_a_request_may_name(monkeypatch):
    atlas_tab = _tab_env(monkeypatch)
    from core import tv_policy as tvp
    assert tuple(atlas_tab.POLICIES.values()) == tvp.REQUEST_POLICIES
    assert tvp.get_policy(atlas_tab.K_POLICY).fixed_k is None
    assert all(tvp.get_policy(name).fixed_k is not None for name in atlas_tab.POLICIES.values() if name != atlas_tab.K_POLICY)
    status, *_rest = atlas_tab.on_rank_policy("M", ["PC1M"], "Both windows",
                                             next(l for l, n in atlas_tab.POLICIES.items() if n == "beta_variance"), 0, False)
    assert "invalid_tv_k" in status and "Traceback" not in status


def test_without_a_derivation_level_the_blocks_are_as_before_and_no_trace_is_asked_for(monkeypatch):
    atlas_tab = _tab_env(monkeypatch)
    sent = []
    monkeypatch.setattr(ar, "rank_atlas_outcome", lambda payload, **kw: sent.append(dict(payload)) or _canned_outcome(payload))
    _s, _t, _i, explanations, *_ = atlas_tab.on_rank_policy("M", ["PC1M"], "Both windows")
    assert sent[-1]["trace_level"] == 0 and explanations.count("<details>") == 3 and "PLN statements" not in explanations
    atlas_tab.on_rank_policy("M", ["PC1M"], "Both windows", atlas_tab.DEFAULT_POLICY_LABEL, None, False, 2)
    assert sent[-1]["trace_level"] == 2
    atlas_tab.on_rank_policy("M", ["PC1M"], "Both windows", atlas_tab.DEFAULT_POLICY_LABEL, None, False, None)
    assert sent[-1]["trace_level"] == 0


def test_a_derivation_block_escapes_what_the_knowledge_base_wrote(monkeypatch):
    atlas_tab = _tab_env(monkeypatch)
    item = {"name": "Drug<A>", "score": 0.4, "protective": {"strength": 0.5, "confidence": 0.8, "value": 0.4,
                                                            "read_out": "best_route",
                                                            "best_route": {"nodes": ["Drug<A>", "Disease"]}},
            "harmful": None,
            "routes": [{"nodes": ["Drug<A>", "Disease"], "sign": "Neg", "strength": 0.5, "confidence": 0.8, "stamp": [1],
                        "combined": True,
                        "evidence": [{"from": "Drug<A>", "to": "Disease", "sign": "Neg", "strength": 0.5, "confidence": 0.8,
                                      "tier": "<script>", "file": "f.metta:1", "study": ["PMID:1"]}]}]}
    block = atlas_tab._derivation_html(item, "Disease", None, 2)
    assert "<script>" not in block and "Drug<A>" not in block and "Drug&lt;A&gt;" in block
    assert "(Effect Drug&lt;A&gt; Disease Neg (stv 0.5 0.8))" in block and "no route, so 0" in block


@real_petta
def test_the_tab_shows_each_item_s_statements_routes_conclusions_and_trace(monkeypatch):
    """On the fixture, with a rule set picked: every number in an item's derivation block is the response's."""
    atlas_tab = _tab_env(monkeypatch)
    label = next(l for l, name in atlas_tab.POLICIES.items() if name == "beta_variance")
    _status, treatments, investigational, explanations, _ns = atlas_tab.on_rank_policy("M", ["PC1M"], "Both windows", label,
                                                                                         800, False, 2)
    rows = treatments + investigational
    response = ar.rank({"disease": "CardiovascularDisease", "sex": "M", "pc_groups": ["PC1M"], "tv_policy": "beta_variance",
                        "tv_k": 800, "trace_level": 2})
    items = response["items"]
    assert explanations.count("PLN statements and derivation") == len(items) == len(rows)
    for section, table in (("treatment", treatments), ("investigational", investigational)):
        expected = sorted((it for it in items if it["section"] == section), key=lambda it: it["tv_policy"]["section_rank"])
        assert [row[1] for row in table] == [it["display_name"] for it in expected]
        assert [row[0] for row in table] == list(range(1, len(table) + 1))
        assert [row[3] - row[0] for row in table] == [row[5] for row in table]
    assert explanations.count("<details") == 2 * len(items)
    assert explanations.count("<details open>") == len(items) + 1            # every derivation, and the first item
    assert "Click a name to open" in explanations
    assert "beta_variance(k=800)" in explanations and "PLN reasoning trace" in explanations
    n = atlas_tab._n
    for it in items:
        for route in it["routes"]:
            for e in route["evidence"]:
                assert f"(Effect {e['from']} {e['to']} {e['sign']} (stv {n(e['strength'])} {n(e['confidence'])}))" in explanations
            assert f"({n(route['strength'])}, {n(route['confidence'])})" in explanations
        for route in it["tv_policy"]["routes"]:
            assert f"({n(route['strength'])}, {n(route['confidence'])})" in explanations
        assert f"<b>{n(it['score'])}</b>" in explanations and f"<b>{n(it['tv_policy']['score'])}</b>" in explanations
    assert "(Implication (State " in explanations


def test_the_pc_dropdown_labels_come_from_the_data_and_the_values_stay_bare_ids(monkeypatch):
    atlas_tab = _tab_env(monkeypatch)
    for base in (FIXTURE, REPO):
        for sex in ("M", "F"):
            pairs = atlas_tab.pc_labelled_choices(sex, base)
            assert [v for _, v in pairs] == atlas_tab.pc_choices(sex, base)
            assert all(re.fullmatch(r"PC\d+[MF]", v) for _, v in pairs)
            assert all(label.startswith(v) and len(label) <= atlas_tab.LABEL_WIDTH + 1 for label, v in pairs)
    labels = dict((v, label) for label, v in atlas_tab.pc_labelled_choices("M", FIXTURE))
    assert labels["PC1M"] == "PC1M — vascular aging, inflammation, cellular senescence"
    real = atlas_tab.pc_labelled_choices("M", REPO)
    assert real and all(label.startswith(f"{v} — ") for label, v in real)
    first = dict((v, label) for label, v in real)["PC1M"]
    assert "inflammation" in first.lower()


def test_the_status_names_the_mechanisms_and_biomarkers_the_groups_made_relevant(monkeypatch):
    atlas_tab = _tab_env(monkeypatch)
    line = atlas_tab.relevance_line({"pc_groups": ["PC1M", "PC5M"],
                                     "relevant_mechanisms": ["Mech_VascularAging", "Mech_Inflammation", "Mech_VascularAging"],
                                     "relevant_biomarkers": ["Biomarker_LDLCholesterol"]})
    assert line == ("Relevant for PC1M, PC5M: mechanisms vascular aging, inflammation; biomarkers LDL cholesterol.")
    assert "biomarkers none" in atlas_tab.relevance_line({"pc_groups": ["PC2F"], "relevant_mechanisms": ["Mech_Inflammation"]})
