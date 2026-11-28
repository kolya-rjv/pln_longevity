"""Workstream D: the blind comparison harness (scripts/atlas/eval). Offline and fast.

- the atlas v2 key, cap and cut reproduce hand-computed orders on fixture items
- DrugAge lifespan findings and the treatments ordering follow atlas_v2.py
- the blind shuffle is reproducible and the key never reaches the packet
- metrics and known-answer checks on known inputs, with offenders reported
- the feedback-tool handoff passes a port of ALIS's candidates_from_json
- the whole run works end to end on the fixture ranker
"""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.atlas.eval import baseline, cases, checks, feedback, metrics, packet  # noqa: E402
from scripts.atlas.eval.arms import ArmDisabled, ArmResult, LLMArm  # noqa: E402
from scripts.atlas.eval.baseline import BaselineFeatures as BF  # noqa: E402
from scripts.atlas.eval.features import Candidate, build_candidates  # noqa: E402
from scripts.atlas.eval.kb import KBIndex  # noqa: E402
from scripts.atlas.eval import ranker_client  # noqa: E402


def finding(species="Mus musculus", studies=1, itp=False, median=10.0, tier=None):
    return {"species": species, "tier": baseline.SPECIES_TIER.get(species, 3) if tier is None else tier,
            "median": median, "studies": studies, "pmids": [], "both_sexes": False, "itp": itp}


def paper(year):
    return {"pmid": str(10_000_000 + year), "year": year}


# ------------------------------------------------------------------ the baseline key

def test_key_orders_hand_computed():
    items = [
        BF("Animal_D", drugage=[finding(studies=3)], pathway_hits=["P1", "P2"]),           # (-1,2,0,-2,...)
        BF("Approved_F", approved=True, pathway_hits=["P1"]),                               # (-1,1,...)
        BF("Animal_E", drugage=[finding("Caenorhabditis elegans")], pathway_hits=["P1"],
           aging_targets=["Gene_X"]),                                                      # (-1,2,-1,...)
        BF("Approved_B", approved=True, human_papers=[paper(2018)]),                        # (-2,1,...)
        BF("Approved_C", approved=True, drugage=[finding("Drosophila melanogaster")]),      # (-2,0,...)
        BF("Full_A", approved=True, human_papers=[paper(2020)], drugage=[finding(studies=5, itp=True)]),  # (-3,...)
    ]
    res = baseline.order_investigational(items)
    # kinds first; then human_and_animal < human < animal; then aging targets; then pathway hits
    assert res["kept"] == ["Full_A", "Approved_C", "Approved_B", "Approved_F", "Animal_E", "Animal_D"]
    assert res["dropped"] == [] and res["capped"] == []


def test_key_tiebreaks_species_itp_studies_year_median():
    mouse_itp = BF("MouseITP", approved=True, drugage=[finding(itp=True, studies=1)])
    mouse_many = BF("MouseMany", approved=True, drugage=[finding(studies=4)])
    fly = BF("Fly", approved=True, drugage=[finding("Drosophila melanogaster", studies=9)])
    assert baseline.order_investigational([fly, mouse_many, mouse_itp])["kept"] == ["MouseITP", "MouseMany", "Fly"]
    new = BF("New", human_papers=[paper(2023)], pathway_hits=["P"])
    old = BF("Old", human_papers=[paper(2001)], pathway_hits=["P"])
    assert baseline.order_investigational([old, new])["kept"] == ["New", "Old"]
    big = BF("Big", drugage=[finding(median=40.0)], pathway_hits=["P"])
    small = BF("Small", drugage=[finding(median=6.0)], pathway_hits=["P"])
    assert baseline.order_investigational([small, big])["kept"] == ["Big", "Small"]
    # exact key tuple for one item (atlas_v2.py:480-483)
    assert baseline.rank_key(BF("K", approved=True, human_papers=[paper(2019)], drugage=[finding(studies=2, median=12.5)],
                                pathway_hits=["P1", "P2"], aging_targets=["G"])) == \
        (-3, 0, -1, -2, 0, True, -2, -2019, -12.5)


def test_animal_only_cap_and_cut_at_ten():
    humans = [BF(f"H{i:02d}", approved=True) for i in range(9)]
    animals = [BF(f"A{i}", drugage=[finding(median=50.0 - i)], pathway_hits=["P"]) for i in range(5)]
    res = baseline.order_investigational(animals + humans)
    assert res["capped"] == ["A3", "A4"]                       # only three animal-only items survive the cap
    assert res["kept"] == [f"H{i:02d}" for i in range(9)] + ["A0"]  # then the cut at 10
    assert res["cut"] == ["A1", "A2"]
    assert len(res["sorted"]) == 14


def test_admission_rules():
    res = baseline.order_investigational([
        BF("OnlyPathway", pathway_hits=["P"]),                 # line 446: no approval / paper / DrugAge
        BF("OnlyDrugAge", drugage=[finding()]),                # line 436: no approval / paper / pathway hit
        BF("Kept", drugage=[finding()], pathway_hits=["P"]),
    ])
    assert res["kept"] == ["Kept"]
    assert {d["name"]: d["reason"][-10:] for d in res["dropped"]} == {"OnlyPathway": "(line 446)", "OnlyDrugAge": "(line 436)"}


def test_lifespan_findings_follow_atlas_v2():
    rows = (
        [{"species": "Mus musculus", "avg_lifespan_change_percent": v, "pubmed_id": p, "gender": g}
         for v, p, g in (("10", "1", "Male"), ("20", "1", "Female"), ("30", "2", "Male"), ("-5", "3", "Male"))]
        + [{"species": "Caenorhabditis elegans", "avg_lifespan_change_percent": "3", "pubmed_id": "4", "gender": ""}]
        + [{"species": "Drosophila melanogaster", "avg_lifespan_change_percent": v, "pubmed_id": "5", "gender": ""}
           for v in ("15", "-15")]
        + [{"species": "Mus musculus", "avg_lifespan_change_percent": "", "pubmed_id": "6", "gender": ""}]
    )
    f = baseline.lifespan_findings(rows, itp_validated=True)
    assert len(f) == 1  # worm: median 3 < 5; fly: positives do not outnumber negatives; blank row skipped
    assert f[0] == {"species": "Mus musculus", "tier": 0, "median": 20.0, "studies": 2, "pmids": ["1", "2"],
                    "both_sexes": True, "itp": True}
    assert baseline.lifespan_phrase(f) == "Animal model: Mouse lifespan +20% (ITP-validated, 2 studies)"


def test_treatments_ordering():
    classes = [{"name": "A", "drugs": [], "label_count": 50, "trial_count": 1},
               {"name": "B", "drugs": [], "label_count": 10, "trial_count": 9},
               {"name": "C", "drugs": [], "label_count": 30, "trial_count": 9},
               {"name": "D", "drugs": [], "label_count": 5, "trial_count": 0}]
    # trial rank first (B and C tie on trials: label rank breaks it), then A, then D
    assert baseline.order_treatments(classes) == {"top": ["C", "B", "A"], "sorted": ["C", "B", "A", "D"]}


# ------------------------------------------------------------------ cases

def test_cases_from_snapshot():
    built = cases.build_cases()
    ids = [c.case_id for c in built]
    assert len(ids) == len(set(ids)) == 35
    assert ids == [c.case_id for c in cases.build_cases()]           # deterministic
    assert "cvd-M-early-PC1M+PC2M" in ids and "cvd-M-early-PC1M+PC5M" in ids
    assert "cvd-F-late-PC4F" in ids and "cvd-F-early-PC4F" not in ids  # PC4F has a late row only
    assert not any("PC13F" in i or "PC6M" in i for i in ids)          # Stroke-only and PAD-only rows are out
    c = next(c for c in built if c.case_id == "cvd-F-early-PC22F")
    assert c.mechanisms == [] and c.request == {"disease": "Cardiovascular disease including congestive cardiac failure",
                                                "sex": "F", "pc_groups": ["PC22F"], "risk_window": "early"}


def test_cases_accept_a_pc_groups_json(tmp_path):
    p = tmp_path / "pc_groups.json"
    p.write_text(json.dumps({"rows": [
        {"pc": "PC1M", "window": "EarlyWindow", "associated_diseases": ["CardiovascularDisease"], "mechanisms": ["M"]},
        {"pc": "PC2M", "window": "EarlyWindow", "associated_diseases": ["Stroke"]},
        {"pc": "PC3M", "window": "EarlyWindow", "associated_diseases": ["CongestiveHeartFailure"]}]}))
    rows, source = cases.load_pc_rows(p)
    assert [c.case_id for c in cases.build_cases(rows)] == ["cvd-M-early-PC1M", "cvd-M-early-PC3M",
                                                            "cvd-M-early-PC1M+PC3M"]


# ------------------------------------------------------------------ metrics

def test_kendall_tau_and_overlap():
    assert metrics.kendall_tau(list("abcd"), list("abcd"))["tau"] == 1.0
    assert metrics.kendall_tau(list("abcd"), list("dcba"))["tau"] == -1.0
    t = metrics.kendall_tau(list("abc"), list("acb"))
    assert (t["concordant"], t["discordant"]) == (2, 1) and abs(t["tau"] - 1 / 3) < 1e-12
    t = metrics.kendall_tau(list("abcx"), list("yacb"))       # only common items count
    assert t["n_common"] == 3 and abs(t["tau"] - 1 / 3) < 1e-12
    assert metrics.kendall_tau(["a"], ["a"])["tau"] is None
    o = metrics.topk_overlap(list("abcdef"), list("bxaycz"), 5)
    assert o["overlap"] == 0.6 and o["shared"] == ["a", "b", "c"] and o["only_a"] == ["d", "e"]


def test_rank_changes():
    rc = metrics.rank_changes(list("abcd"), list("bacx"))
    assert rc["moved"] == [{"name": "a", "from": 1, "to": 2, "delta": 1}, {"name": "b", "from": 2, "to": 1, "delta": -1}]
    assert rc["entered"] == ["x"] and rc["left"] == ["d"] and rc["max_abs_delta"] == 1 and rc["top10_changed"]


# ------------------------------------------------------------------ known-answer checks

def cand(name, *, approved=False, papers=(), drugage_pmids=(), nulls=(), item=None):
    return Candidate(name, item, BF(name, approved=approved, human_papers=list(papers)),
                     human_nulls=list(nulls), drugage_pmids=list(drugage_pmids))


@pytest.fixture
def ka():
    return checks.load_known_answers()


def test_known_answers_report_offenders(ka):
    route = {"nodes": ["Rapa", "Mortality"], "sign": "Neg", "strength": 0.7, "confidence": 0.65,
             "evidence": [{"from": "Rapa", "to": "Mortality", "source": "DrugAge"}]}
    cands = {
        "VitE": cand("VitE", nulls=[{"pmid": "1"}], drugage_pmids=["9", "8"]),
        "Ethanol": cand("Ethanol", drugage_pmids=["13369"]),
        "Rapa": cand("Rapa", drugage_pmids=["1", "2"], item={"routes": [route]}),
        "Worm": cand("Worm", drugage_pmids=["3", "4"]),
        "Statin": cand("Statin", approved=True),
        "Metformin": cand("Metformin", papers=[paper(2010)]),
        "Novel": cand("Novel"),
    }
    order = ["VitE", "Ethanol", "Rapa", "Worm", "Novel", "Statin", "Metformin"]
    arm = ArmResult("x", order, order[:10], scores={"Rapa": 0.5, "Statin": 0.4, "Metformin": 0.3, "Worm": 0.1})
    r = {c["id"][:3]: c for c in checks.run_checks(arm, cands, ka)}
    assert r["KA1"]["status"] == "fail" and [o["name"] for o in r["KA1"]["offenders"]] == order[:5]
    assert r["KA2"]["offenders"] == [{"position": 1, "name": "VitE", "above_approved": ["Statin"]}]
    assert [o["name"] for o in r["KA3"]["offenders"]] == ["Ethanol"]
    off = {(o["name"], o["above_human"]) for o in r["KA4"]["offenders"]}
    assert ("VitE", "Statin") in off and ("Worm", "Metformin") in off
    # Rapa outranks both human items, but its score is higher and its route carries DrugAge evidence
    assert not any(n == "Rapa" for n, _ in off)
    assert {(e["name"], e["above_human"]) for e in r["KA4"]["excused"]} == {("Rapa", "Statin"), ("Rapa", "Metformin")}
    # the same order without scores: nothing is excused
    r2 = {c["id"][:3]: c for c in checks.run_checks(ArmResult("y", order, order[:10]), cands, ka)}
    assert any(o["name"] == "Rapa" for o in r2["KA4"]["offenders"])


def test_known_answers_pass(ka):
    cands = {"Statin": cand("Statin", approved=True), "Metformin": cand("Metformin", papers=[paper(2010)]),
             "VitE": cand("VitE", nulls=[{"pmid": "1"}])}
    order = ["Statin", "Metformin", "VitE"]
    r = {c["id"][:3]: c["status"] for c in checks.run_checks(ArmResult("x", order, order), cands, ka)}
    assert r == {"KA1": "pass", "KA2": "pass", "KA3": "pass", "KA4": "n/a"}
    # a class member counts as approved even when the KB has no Approved fact for it
    r = checks.check_ka1(ArmResult("x", ["Rosuvastatin"], ["Rosuvastatin"]), {}, ka["KA1_approved_in_top5"])
    assert r["status"] == "pass"


# ------------------------------------------------------------------ KB reading

def test_effect_sources_pair_by_adjacency(tmp_path):
    p = tmp_path / "kb.metta"
    p.write_text('(Effect X CardiovascularDisease Neg (stv 0.6 0.85))\n'
                 '(EffectSource X CardiovascularDisease FDALabel "label" MultipleHumanTrials)\n'
                 '(Effect X CardiovascularDisease Pos (stv 0.3 0.7))\n'
                 '(EffectSource X CardiovascularDisease PubMedRCT "PMID:30221597" SingleHumanTrial)\n'
                 '(Effect Y CardiovascularDisease Neg (stv 0.6 0.7)) ; a trial\n'
                 '(EffectSource Y CardiovascularDisease PubMedRCT "PMID:12345678" SingleHumanTrial)\n'
                 '(PubMedID Pub_Y "12345678")\n(PublicationYear Pub_Y 2015)\n')
    kb = KBIndex.load([p], drugage=False, genes=False, scan_json=False)
    neg, pos = kb.effects[0], kb.effects[1]
    assert [s["source"] for s in neg.sources] == ["FDALabel"] and [s["source"] for s in pos.sources] == ["PubMedRCT"]
    assert neg.line.endswith("kb.metta:1")
    out = {"relevant_mechanisms": [], "items": [], "not_scored": [{"name": "X", "reason": "r"}, {"name": "Y", "reason": "r"}]}
    c = build_candidates(out, kb, {"pc_groups": []})
    assert c["X"].features.human_papers == []            # the PubMed source belongs to the harmful link
    assert c["Y"].features.human_papers[0]["year"] == 2015


# ------------------------------------------------------------------ blind packet

def _fixture_cases(n=3):
    kb = KBIndex.load([ranker_client.REPO / "scripts/atlas/eval/fixtures/fixture_kb.metta"], genes=False)
    from scripts.atlas.eval.arms import AtlasV2Arm, PLNArm
    out_cases = []
    for c in cases.build_cases()[:n]:
        out = ranker_client.get_ranking(c.request, mode="fixture")
        assert ranker_client.validate_output(out) == []
        cands = build_candidates(out, kb, c.request)
        out_cases.append({"case": c.to_dict(), "title": c.title(), "candidates": cands,
                          "lists": {"pln": PLNArm().rank(c.case_id, out, cands).top,
                                    "atlas_v2": AtlasV2Arm().rank(c.case_id, out, cands).top}})
    return out_cases


def test_shuffle_is_reproducible():
    ids = [c.case_id for c in cases.build_cases()]
    a = [packet.assignment(7, i) for i in ids]
    assert a == [packet.assignment(7, i) for i in ids]
    assert {x["List 1"] for x in a} == {"pln", "atlas_v2"}          # both arms come first somewhere
    assert a != [packet.assignment(8, i) for i in ids]               # and the seed matters


def test_key_never_leaks_into_packet(tmp_path):
    pc = _fixture_cases()
    key = packet.build_packet(pc, tmp_path / "packet", tmp_path / "key", seed=11)
    assert (tmp_path / "key" / "blind_key.json").exists()
    files = [p for p in (tmp_path / "packet").rglob("*") if p.is_file()]
    assert {p.name for p in files} >= {"index.html", "lists.csv", "rating_sheet.csv"}
    import re
    forbidden = re.compile(r"\bpln\b|atlas|score|random|baseline|truth value|blind_key", re.I)
    for p in files:
        text = p.read_text(encoding="utf-8")
        assert not forbidden.search(text), (p.name, forbidden.search(text).group(0))
        assert json.dumps(key["cases"]) not in text
    # the lists in the packet are the arms' lists, in the key's assignment
    import csv as _csv
    rows = list(_csv.DictReader((tmp_path / "packet" / "lists.csv").read_text(encoding="utf-8").splitlines()))
    first = pc[0]
    arm = key["cases"][first["case"]["case_id"]]["List 1"]
    shown = [r["item"] for r in rows if r["case_id"] == first["case"]["case_id"] and r["list"] == "List 1"]
    assert shown == [packet.display_name(n) for n in first["lists"][arm]]
    # an item reads the same in both lists
    html = (tmp_path / "packet" / "index.html").read_text(encoding="utf-8")
    assert "Which list would you rather start from?" in html and "Support" in html and "<script" in html
    assert "http://" not in html and "https://" not in html          # works offline
    with pytest.raises(ValueError):
        packet.build_packet(pc, tmp_path / "p2", tmp_path / "p2" / "key", seed=11)


def test_ratings_unblind_and_map_to_reviews(tmp_path):
    pc = _fixture_cases(1)
    key = packet.build_packet(pc, tmp_path / "packet", tmp_path / "key", seed=3)
    cid = pc[0]["case"]["case_id"]
    sheet = (tmp_path / "packet" / "rating_sheet.csv").read_text(encoding="utf-8").splitlines()
    import csv as _csv
    rows = list(_csv.DictReader(sheet))
    rows[0]["decision"] = "List 2"
    items = [r for r in rows if r["row_type"] == "item"]
    items[0]["decision"], items[0]["note"] = "Support", "first-line"
    items[1]["decision"] = "oppose"
    res = packet.unblind_ratings(rows, key, {cid: pc[0]["case"]["request"]["disease"]})
    assert res["preferences"][key["cases"][cid]["List 2"]] == 1
    assert sum(sum(v[d] for d in ("support", "oppose")) for v in res["decisions"].values()) == 2
    rv = {r["name"]: r for r in res["reviews"]}
    assert rv[items[0]["item_id"]]["decision"] == "support" and rv[items[0]["item_id"]]["rationale"] == "first-line"
    assert rv[items[1]["item_id"]]["rationale"] == "Blind packet rating; no note given"
    # the review is keyed by the id the feedback tool gives the handoff entry
    hand = json.loads((tmp_path / "packet" / "feedback_handoff" / f"{cid}.json").read_text(encoding="utf-8"))
    ids = {c["name"]: c["id"] for c in feedback.validate_handoff(hand)}
    assert rv[items[0]["item_id"]]["candidate_id"] == ids[items[0]["item_id"]]


# ------------------------------------------------------------------ feedback tool shape

def test_handoff_matches_the_feedback_tool_shape(tmp_path):
    pc = _fixture_cases(2)
    packet.build_packet(pc, tmp_path / "packet", tmp_path / "key", seed=5)
    for c in pc:
        cid = c["case"]["case_id"]
        hand = json.loads((tmp_path / "packet" / "feedback_handoff" / f"{cid}.json").read_text(encoding="utf-8"))
        entries = feedback.validate_handoff(hand)
        names = sorted(set(c["lists"]["pln"]) | set(c["lists"]["atlas_v2"]))
        assert [e["name"] for e in entries] == names                   # deduplicated, name order: no list origin
        for e in entries:
            assert set(e["data"]) == {"id", "name", "drugs", "why", "publications"}
            assert all(set(p) == {"pmid", "title", "url"} for p in e["data"]["publications"])
    # the example's shape (examples/feedback/prediabetes-remission.json at a8f141d) passes the same port
    example = {"demo_only": True, "patient_id": "synthetic", "risk_areas": [{"disease_name": "Prediabetes remission",
               "investigational_evidence": [{"name": "Metformin", "drugs": ["Metformin"], "why": "claim",
                                             "publications": [{"pmid": "1", "title": "t", "url": "u"}]}]}]}
    assert feedback.validate_handoff(example)[0]["id"] == feedback.digest(
        ["synthetic", "prediabetes remission", "investigational_evidence", "metformin"])
    for bad in ({"risk_areas": []}, {"patient_id": " ", "risk_areas": []},
                {"patient_id": "p", "risk_areas": [{"disease_name": "d", "investigational_evidence": [{"name": ""}]}]},
                {"patient_id": "p", "risk_areas": [{"disease_name": "d", "investigational_evidence": [
                    {"name": "A"}, {"name": "a"}]}]}):
        with pytest.raises(ValueError):
            feedback.validate_handoff(bad)
    with pytest.raises(ValueError):
        feedback.rating_to_review("c", "d", "n", "maybe", "")


# ------------------------------------------------------------------ arms and the ranker client

def test_llm_arm_is_off_and_needs_a_budget():
    arm = LLMArm()
    assert arm.runs is False
    with pytest.raises(ArmDisabled):
        arm.rank("c", {}, {})
    with pytest.raises(ArmDisabled):
        LLMArm({"enabled": True}).rank("c", {}, {})
    cfg = json.loads((REPO / "docs/atlas_pln/eval/llm_arm.config.json").read_text())
    assert cfg["enabled"] is False and cfg["max_usd_total"] == 0


def test_ranker_client_python_and_http(monkeypatch):
    seen = {}
    mod = types.ModuleType("pln_chat.core.atlas_ranker")
    mod.rank = lambda request: {"echo": request}
    monkeypatch.setitem(sys.modules, "pln_chat.core.atlas_ranker", mod)
    assert ranker_client.get_ranking({"a": 1}, mode="python") == {"echo": {"a": 1}}
    with pytest.raises(ranker_client.TierOverrideUnsupported):
        ranker_client.get_ranking({"a": 1}, mode="python", tier_overrides={"InVitro": 0.3})

    def rank2(request, tier_overrides=None):
        seen["over"] = tier_overrides
        return {"ok": True}
    mod.rank = rank2
    assert ranker_client.get_ranking({}, mode="python", tier_overrides={"InVitro": 0.3}) == {"ok": True}
    assert seen["over"] == {"InVitro": 0.3}
    with pytest.raises(ranker_client.TierOverrideUnsupported):
        ranker_client.get_ranking({}, mode="http", tier_overrides={"InVitro": 0.3})
    assert ranker_client.validate_output({"items": [{"name": "a", "rank": 2}]})  # problems are reported


# ------------------------------------------------------------------ end to end

def test_run_end_to_end_on_fixture(tmp_path):
    from scripts.atlas.eval import run
    report = tmp_path / "REPORT.md"
    assert run.main(["--mode", "fixture", "--cases", "cvd-M-early-PC1M", "--runs-dir", str(tmp_path / "runs"),
                     "--report", str(report)]) == 0
    res = json.loads((tmp_path / "runs" / "fixture" / "results.json").read_text(encoding="utf-8"))
    assert [c["case"]["case_id"] for c in res["cases"]] == ["cvd-M-early-PC1M", "cvd-M-early-PC1M+PC2M",
                                                           "cvd-M-early-PC1M+PC5M"]
    c = res["cases"][2]
    assert set(c["arms"]) == {"pln", "atlas_v2", "random"} and "llm" in c["skipped_arms"]
    assert c["schema_problems"] == [] and c["coverage"]["not_scored"] == 2
    assert {"swap_pc_order", "drop_weakest_pc"} <= set(c["stability"])
    assert any(k.startswith("tier ") for k in c["stability"])
    text = report.read_text(encoding="utf-8")
    for section in ("DRY RUN ON FIXTURES", "## Baseline fidelity", "## Agreement between arms",
                    "## Known-answer checks", "## Stability", "## Coverage", "can and cannot show"):
        assert section in text
    assert (tmp_path / "runs" / "fixture" / "key" / "blind_key.json").exists()
    assert not (tmp_path / "runs" / "fixture" / "packet" / "blind_key.json").exists()


def test_baseline_ignores_the_ranker_order():
    from scripts.atlas.eval.arms import AtlasV2Arm
    pc = _fixture_cases(1)[0]
    cands = pc["candidates"]
    a = AtlasV2Arm().rank("c", {}, cands).order
    reordered = dict(reversed(list(cands.items())))
    assert AtlasV2Arm().rank("c", {}, reordered).order == a
