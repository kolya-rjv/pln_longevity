"""Workstream D: the blind comparison harness (scripts/atlas/eval). Offline and fast.

- the atlas v2 key, cap and cut reproduce hand-computed orders on fixture items
- DrugAge lifespan findings and the treatments ordering follow atlas_v2.py
- the blind shuffle is reproducible and the key never reaches the packet
- metrics and known-answer checks on known inputs, with offenders reported
- the feedback-tool handoff passes a port of ALIS's candidates_from_json
- the whole run works end to end on the fixture ranker
- review fixes (findings ids in the test names): harmful human evidence shown and net-harmful PLN items
  left out of the display (1), DrugAge rows from the ranker's own source or a refusal (2), ITP only on a
  significant ITP gain (13), the KA4 excuse read from animal_lifespan routes (14, 17), overlap over the
  shorter list (15), ranker failures per case (29), the ranker's disease_targets (30), the checked schema
  fields (35), the README commands (37), sections and sign-aware evidence kinds
- risk areas: cardiovascular cases unchanged; another area's cases, ids, request label and wording; the
  per-area cap; an area no row lists; the checks' area-neutral parts; the per-area report on the fixture ranker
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
from scripts.atlas.eval import features  # noqa: E402
from scripts.atlas.eval.features import Candidate, build_candidates  # noqa: E402
from scripts.atlas.eval.kb import DrugAgeSourceError, KBIndex  # noqa: E402
from scripts.atlas.eval import ranker_client  # noqa: E402

REAL_OUT = REPO / "scripts" / "atlas" / "eval" / "fixtures" / "real_ranker_output.json"
ATLAS_FIX = REPO / "tests" / "fixtures" / "atlas"
ATLAS_ROWS = ATLAS_FIX / "atlas_drugage_rows.metta"
REAL_REQUEST = {"disease": "Cardiovascular disease including congestive cardiac failure", "sex": "M",
                "pc_groups": ["PC1M", "PC5M"], "risk_window": "early"}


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
        assert kb.use_ranker_drugage(out, [x for x, _, _ in features.pool(out)])["status"] == "checked"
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


# ------------------------------------------------------------------ review fixes

def real_case(out=None):
    """The real ranker's output on tests/fixtures/atlas (fixtures/real_ranker_output.json), with the baseline
    pointed at the DrugAge rows the ranker read."""
    out = out if out is not None else json.loads(REAL_OUT.read_text(encoding="utf-8"))
    kb = KBIndex.load(sorted(p for p in ATLAS_FIX.glob("atlas_*.metta") if p != ATLAS_ROWS), genes=False,
                      scan_json=False)
    check = kb.use_ranker_drugage(out, [n for n, _, _ in features.pool(out)], override=ATLAS_ROWS)
    return out, kb, check


def test_f1_harmful_human_evidence_is_shown_and_net_harmful_items_left_out(tmp_path):
    from scripts.atlas.eval.arms import PLNArm
    out, kb, _ = real_case()
    cands = build_candidates(out, kb, REAL_REQUEST)
    rosi = cands["Rosiglitazone"]
    assert "Human trial reporting harm" in rosi.kinds()
    assert "Human trial / meta-analysis reported harm on congestive heart failure" in rosi.evidence_text()
    assert rosi.features.human_papers == []                       # harm never counts as a benefit paper
    pln = PLNArm().rank("c", out, cands)
    assert "Rosiglitazone" in pln.order and "Rosiglitazone" not in pln.top
    assert pln.extra["nonpositive_left_out"] == ["Rosiglitazone"] and pln.extra["n_nonpositive_left_out"] == 1
    # the ranker's sign-aware kind alone is enough to show the harm, with the PMID when the route has one
    item = next(i for i in out["items"] if i["name"] == "Rosiglitazone")
    item["evidence_kinds"] = ["human_harm", "mechanistic"]
    for r in item["routes"]:
        for ev in r["evidence"]:
            if ev["to"] == "CongestiveHeartFailure":
                ev["reference"] = "PMID:17517853"
    bare = KBIndex.load([], drugage=False, genes=False, scan_json=False)
    c = features.build_candidate("Rosiglitazone", item, out, bare, REAL_REQUEST)
    assert "(PMID 17517853)" in c.evidence_text() and "Human trial reporting harm" in c.kinds()
    c = features.build_candidate("Rosiglitazone", {**item, "routes": []}, out, bare, REAL_REQUEST)
    assert "reported harm on cardiovascular outcomes" in c.evidence_text()
    # the packet stays blind with a harm line in it
    pc = [{"case": cases.build_cases()[0].to_dict(), "title": "t", "candidates": cands,
           "lists": {"pln": ["Rosiglitazone", "Atorvastatin"], "atlas_v2": ["Colchicine"]}}]
    packet.build_packet(pc, tmp_path / "packet", tmp_path / "key", seed=1)
    import re
    forbidden = re.compile(r"\bpln\b|atlas|score|random|baseline|truth value|blind_key", re.I)
    html = (tmp_path / "packet" / "index.html").read_text(encoding="utf-8")
    assert "Human trial reporting harm" in html and "reported harm on congestive heart failure" in html
    for f in (tmp_path / "packet").rglob("*"):
        if f.is_file():
            assert not forbidden.search(f.read_text(encoding="utf-8")), f.name


def test_f1_animal_only_sentence_not_shown_beside_human_evidence():
    c = Candidate("X", None, BF("X", drugage=[finding()]), human_nulls=[{"pmid": "1"}], drugage_pmids=["5"])
    assert "Animal studies only" not in c.evidence_text()
    c = Candidate("X", None, BF("X", drugage=[finding()]), drugage_pmids=["5"])
    assert "Animal studies only" in c.evidence_text()


def test_f2_baseline_reads_the_ranker_drugage_source():
    out, kb, check = real_case()
    assert check["status"] == "checked" and check["ranker_rows"] == check["harness_rows"] == 3
    assert check["via"].startswith("a local copy") and check["source"].endswith("atlas_drugage_rows.metta")
    cands = build_candidates(out, kb, REAL_REQUEST)
    assert cands["Rapamycin"].drugage_pmids == ["FIXTURE_1", "FIXTURE_2", "FIXTURE_3"]
    assert "atlas_drugage_rows.metta" in cands["Rapamycin"].features.provenance["drugage"]
    assert cands["Metformin"].drugage_pmids == []          # the release CSV has metformin rows; the ranker's file does not
    assert KBIndex.load([], genes=False, scan_json=False).drugage == {}   # nothing read by default


def test_f2_refuses_when_the_rows_cannot_be_the_rankers(tmp_path):
    base = json.loads(REAL_OUT.read_text(encoding="utf-8"))
    kb = KBIndex.load([], genes=False, scan_json=False)
    pool = [n for n, _, _ in features.pool(base)]
    no_field = json.loads(json.dumps(base))
    del no_field["engine"]["drugage_source"]
    with pytest.raises(DrugAgeSourceError, match="does not report engine.drugage_source"):
        kb.use_ranker_drugage(no_field, pool)
    with pytest.raises(DrugAgeSourceError, match="not readable here"):
        kb.use_ranker_drugage(base, pool)                            # a bare name found nowhere here
    other = tmp_path / "other.metta"
    other.write_text(ATLAS_ROWS.read_text())
    with pytest.raises(DrugAgeSourceError, match="is not the file the ranker read"):
        kb.use_ranker_drugage(base, pool, override=other)
    # a path the harness can read is used as is, and a cited row it lacks stops the run
    by_path = json.loads(json.dumps(base))
    by_path["engine"]["drugage_source"] = str(ATLAS_ROWS)
    assert kb.use_ranker_drugage(by_path, pool)["via"] == "the ranker's path"
    rapa = next(i for i in by_path["items"] if i["name"] == "Rapamycin")
    rapa["animal_lifespan"]["routes"][0]["evidence"][0]["rows"].append("DrugAgeRow_99")
    with pytest.raises(DrugAgeSourceError, match="Rapamycin: DrugAgeRow_99"):
        kb.use_ranker_drugage(by_path, pool)
    # no DrugAge at all on the ranker's side: none on the baseline's either
    none = json.loads(json.dumps(base))
    none["engine"].update(drugage_source=None, drugage_rows=0)
    for it in none["items"]:
        it["animal_lifespan"] = None
    assert kb.use_ranker_drugage(none, pool)["status"] == "no DrugAge rows" and kb.drugage == {}


def test_f2_run_refuses_and_report_claims_only_what_was_checked(tmp_path, monkeypatch):
    from scripts.atlas.eval import report, run
    from scripts.atlas.eval.fixtures import fixture_ranker
    mod = types.ModuleType("pln_chat.core.atlas_ranker")

    def rank(request):
        out = fixture_ranker.rank(request)
        out["engine"].pop("drugage_source")
        return out
    mod.rank = rank
    monkeypatch.setitem(sys.modules, "pln_chat.core.atlas_ranker", mod)
    fixture_kb = str(REPO / "scripts/atlas/eval/fixtures/fixture_kb.metta")
    args = ["--mode", "python", "--kb", fixture_kb, "--cases", "cvd-M-early-PC1M+PC5M", "--no-stability",
            "--runs-dir", str(tmp_path / "runs"), "--report", str(tmp_path / "R.md")]
    assert run.main(args) == 3 and not (tmp_path / "R.md").exists()
    assert "not checked" in report._drugage_sentence([{"drugage": None}])
    differs = report._drugage_sentence([{"drugage": {"source": "f", "status": "row count differs", "detail": "d"}}])
    assert "may not have seen the same" in differs and "same file, `" not in differs


def test_f13_itp_validated_only_on_a_significant_itp_gain():
    from scripts.atlas.eval.kb import itp_validated
    mouse = {"species": "Mus musculus", "gender": "Male", "ITP": "Yes"}
    null_itp = [dict(mouse, avg_lifespan_change_percent=v, pubmed_id=str(i), avg_lifespan_significance="NS")
                for i, v in enumerate(("-1", "7", "1", "-5", "8"))]
    assert not itp_validated(null_itp)                             # Fisetin's ITP rows: all NS
    f = baseline.lifespan_findings(null_itp, itp_validated(null_itp))
    assert f and not f[0]["itp"] and "ITP" not in baseline.lifespan_phrase(f)
    gain = null_itp + [dict(mouse, avg_lifespan_change_percent="12", pubmed_id="9", avg_lifespan_significance="S")]
    assert itp_validated(gain)
    loss = null_itp + [dict(mouse, avg_lifespan_change_percent="-12", pubmed_id="9", avg_lifespan_significance="S")]
    assert not itp_validated(loss)
    assert not itp_validated([dict(mouse, ITP="No", avg_lifespan_change_percent="20", avg_lifespan_significance="S")])
    # the ETL file the real ranker reads: ITP and significance words map to the CSV's codes
    from scripts.atlas.eval.kb import load_drugage_rows
    rows = load_drugage_rows(ATLAS_ROWS)
    assert [(r["ITP"], r["avg_lifespan_significance"], r["species"]) for r in rows] == [
        ("Yes", "S", "Mus musculus"), ("Yes", "S", "Mus musculus"), ("No", "NS", "Mus musculus")]


def test_f14_f17_ka4_excuse_reads_the_animal_lifespan_routes(ka):
    from scripts.atlas.eval.arms import PLNArm
    out, kb, _ = real_case()
    rapa = next(i for i in out["items"] if i["name"] == "Rapamycin")
    assert not any(r["nodes"][-1] == "Mortality" for r in rapa["routes"])   # the real shape
    assert rapa["animal_lifespan"]["in_score"] is True
    cands = build_candidates(out, kb, REAL_REQUEST)
    assert cands["Rapamycin"].animal_only and cands["Colchicine"].human
    ka4 = checks.check_ka4(PLNArm().rank("c", out, cands), cands, ka["KA4_animal_only_not_above_human"])
    assert ka4["offenders"] == []
    assert {(e["name"], e["above_human"]) for e in ka4["excused"]} == {("Rapamycin", "Colchicine")}
    assert "Rapamycin > Lifespan > Mortality" in ka4["excused"][0]["excuse"]
    # animal evidence that is reported but not in the score excuses nothing
    rapa["animal_lifespan"]["in_score"] = False
    cands = build_candidates(out, kb, REAL_REQUEST)
    ka4 = checks.check_ka4(PLNArm().rank("c", out, cands), cands, ka["KA4_animal_only_not_above_human"])
    assert [(o["name"], o["above_human"]) for o in ka4["offenders"]] == [("Rapamycin", "Colchicine")]


def test_human_cohort_evidence_is_not_animal_only():
    from scripts.atlas.eval.features import BaselineFeatures, Candidate
    f = BaselineFeatures.__new__(BaselineFeatures)
    f.approved, f.human_papers = False, []
    animal = Candidate(name="A", item=None, features=f, drugage_pmids=["1"])
    cohort = Candidate(name="S", item=None, features=f, drugage_pmids=["1"],
                       human_cohorts=[{"outcome": "CVD", "pmid": "2", "reference": ""}])
    assert animal.animal_only and not cohort.animal_only


def test_pln_display_caps_animal_only_items_like_atlas_v2():
    from scripts.atlas.eval.arms import PLNArm
    from scripts.atlas.eval.baseline import MAX_ANIMAL_ONLY
    from scripts.atlas.eval.features import BaselineFeatures, Candidate
    f = BaselineFeatures.__new__(BaselineFeatures)
    f.approved, f.human_papers = False, []
    h = BaselineFeatures.__new__(BaselineFeatures)
    h.approved, h.human_papers = False, [{"pmid": "1", "year": "2020"}]
    names = ["A1", "H", "A2", "A3", "A4", "A5"]
    cands = {n: Candidate(name=n, item=None, features=(h if n == "H" else f), drugage_pmids=["9"]) for n in names}
    out = {"items": [{"name": n, "rank": i + 1, "score": 0.5 - i * 0.05} for i, n in enumerate(names)],
           "not_scored": []}
    res = PLNArm().rank("c", out, cands)
    assert res.order == names                                   # the ranking itself is untouched
    assert res.top == ["A1", "H", "A2", "A3"]                   # at most MAX_ANIMAL_ONLY animal-only shown
    assert res.extra["animal_only_capped"] == ["A4", "A5"] and MAX_ANIMAL_ONLY == 3


def test_f14_stability_scans_animal_route_tiers():
    from scripts.atlas.eval import run
    item = {"routes": [], "animal_lifespan": {"in_score": True, "routes": [
        {"nodes": ["R", "Lifespan", "Mortality"], "evidence": [{"tier": "ITP_Positive"}]}]}}
    assert run._evidence_tiers({"items": [item]}) == {"ITP_Positive"}


def test_f15_overlap_over_the_shorter_list():
    o = metrics.topk_overlap(list("ABC"), list("ABC"), 5)
    assert o["overlap"] == 1.0 and (o["len_a"], o["len_b"], o["denominator"]) == (3, 3, 3)
    o = metrics.topk_overlap(list("ABCDE"), list("ABCD"), 10)
    assert o["overlap"] == 1.0 and o["only_a"] == ["E"]
    assert metrics.topk_overlap(list("AB"), list("XB"), 10)["overlap"] == 0.5
    assert metrics.topk_overlap([], list("AB"), 10)["overlap"] is None


def test_f29_ranker_failures_are_recorded_per_case(tmp_path, monkeypatch):
    from scripts.atlas.eval import run
    from scripts.atlas.eval.fixtures import fixture_ranker

    class AtlasError(Exception):
        def __init__(self, status, code, message):
            super().__init__(message)
            self.status, self.code, self.message = status, code, message

    mod = types.ModuleType("pln_chat.core.atlas_ranker")

    def rank(request):
        if request["pc_groups"] == ["PC1M"]:
            raise AtlasError(503, "atlas_kb_missing", "missing atlas_compounds_cvd.metta")
        return fixture_ranker.rank(request)
    mod.rank = rank
    monkeypatch.setitem(sys.modules, "pln_chat.core.atlas_ranker", mod)
    fixture_kb = str(REPO / "scripts/atlas/eval/fixtures/fixture_kb.metta")
    common = ["--mode", "python", "--kb", fixture_kb, "--no-stability", "--report", str(tmp_path / "R.md")]
    assert run.main(common + ["--cases", "cvd-M-early-PC1M", "--runs-dir", str(tmp_path / "runs")]) == 0
    res = json.loads((tmp_path / "runs" / "python" / "results.json").read_text(encoding="utf-8"))
    assert res["errors"] == [{"case_id": "cvd-M-early-PC1M", "status": 503, "code": "atlas_kb_missing",
                              "message": "missing atlas_compounds_cvd.metta"}]
    assert res["n_cases"] == 2
    assert "## Cases the ranker failed" in (tmp_path / "R.md").read_text(encoding="utf-8")
    mod.rank = lambda request: (_ for _ in ()).throw(AtlasError(503, "atlas_kb_missing", "missing x"))
    assert run.main(common + ["--cases", "cvd-M-early-PC1M", "--runs-dir", str(tmp_path / "r2")]) == 2
    assert not (tmp_path / "r2").exists()


def test_f30_cvd_is_the_rankers_disease_targets(tmp_path):
    p = tmp_path / "kb.metta"
    p.write_text("(Inheritance CongestiveHeartFailure CardiovascularDisease)\n(Inheritance AcuteMI CoronaryHeartDisease)\n"
                 "(Inheritance CoronaryHeartDisease CardiovascularDisease)\n"
                 "(Approved X HeartFailure)\n(Approved Y CongestiveHeartFailure)\n")
    kb = KBIndex.load([p], genes=False, scan_json=False)
    assert kb.disease_targets() == ["CardiovascularDisease", "CongestiveHeartFailure", "CoronaryHeartDisease", "AcuteMI"]
    out = {"disease_targets": ["CardiovascularDisease", "CongestiveHeartFailure"], "items": [],
           "not_scored": [{"name": "X", "reason": "r"}, {"name": "Y", "reason": "r"}]}
    c = build_candidates(out, kb, {"pc_groups": []})
    assert not c["X"].features.approved and c["Y"].features.approved
    del out["disease_targets"]
    assert features.disease_targets(out, kb) == kb.disease_targets()


def test_f35_schema_check_covers_engine_and_evidence_fields():
    out, _, _ = real_case()
    assert ranker_client.validate_output(out) == []
    bad = json.loads(json.dumps(out))
    del bad["engine"]["kb_version"]
    bad["engine"]["complete"] = False
    del bad["items"][0]["routes"][0]["evidence"][0]["tier"]
    rapa = next(i for i in bad["items"] if i["name"] == "Rapamycin")
    del rapa["animal_lifespan"]["routes"][0]["evidence"][0]["file"]
    probs = " | ".join(ranker_client.validate_output(bad))
    for frag in ("engine missing 'kb_version'", "engine.complete is false", "evidence[0] missing 'tier'",
                 "animal_lifespan.routes[0].evidence[0] missing 'file'"):
        assert frag in probs
    # a richer side (best single route beside the revised conclusion) and new kinds are not problems
    rich = json.loads(json.dumps(out))
    rich["items"][0]["protective"] = {"best_route": {"strength": 0.5, "confidence": 0.6},
                                      "revised": {"strength": 0.6, "confidence": 0.7}}
    rich["items"][0]["evidence_kinds"] = ["approved", "human_cohort", "mechanistic_harm"]
    assert ranker_client.validate_output(rich) == []
    assert features.side_truth(rich["items"][0]["protective"]) == {
        "strength": 0.6, "confidence": 0.7, "other_fields": ["best_route", "revised"]}


def test_f37_readme_commands_parse():
    from scripts.atlas.eval import run
    text = (REPO / "docs/atlas_pln/eval/README.md").read_text(encoding="utf-8").replace("\\\n", " ")
    lines = [ln.split("#")[0] for ln in text.splitlines() if "-m scripts.atlas.eval.run" in ln]
    assert len(lines) >= 3
    for ln in lines:
        args = ln.split("-m scripts.atlas.eval.run", 1)[1].split()
        run.build_parser().parse_args(args)                       # raises SystemExit on a bad flag
    assert "atlas_kb_missing" in text and "build/drugage_etl.metta" in text
    report = (REPO / "docs/atlas_pln/eval/REPORT.md").read_text(encoding="utf-8")
    # the committed report says what it came from: a fixture dry run, or a named run of the real ranker
    assert "DRY RUN ON FIXTURES" in report or ("from run `" in report and "mode `python`" in report)


def test_sections_compare_investigational_with_investigational(ka):
    from scripts.atlas.eval.arms import AtlasV2Arm, PLNArm, RandomArm
    kb = KBIndex.load([REPO / "scripts/atlas/eval/fixtures/fixture_kb.metta"], genes=False, scan_json=False)
    c = next(x for x in cases.build_cases() if x.case_id == "cvd-M-early-PC1M+PC5M")
    out = ranker_client.get_ranking(c.request, mode="fixture")
    kb.use_ranker_drugage(out, [n for n, _, _ in features.pool(out)])
    cands = build_candidates(out, kb, c.request)
    pln, atlas, rnd = (a.rank(c.case_id, out, cands) for a in (PLNArm(), AtlasV2Arm(), RandomArm(1)))
    approved = {n for n, x in cands.items() if x.features.approved}
    assert approved and not approved & (set(pln.order) | set(atlas.order) | set(rnd.order))
    assert set(pln.extra["treatment_section"]) == approved & {i["name"] for i in out["items"]}
    assert atlas.extra["section"] == pln.extra["section"] == "investigational"
    assert "not compared" in atlas.extra["treatment_comparison"]
    ka1 = checks.check_ka1(pln, cands, ka["KA1_approved_in_top5"])
    assert ka1["status"] == "n/a" and "treatment section" in ka1["detail"]
    # without sections, every arm ranks the whole pool (approved drugs included): never mixed with sectioned
    for it in out["items"]:
        it.pop("section"), it.pop("section_rank")
    pln, atlas = PLNArm().rank("c", out, cands), AtlasV2Arm().rank("c", out, cands)
    assert pln.extra["section"] is None and atlas.extra["section"] is None
    assert approved & set(pln.order) and approved & set(atlas.order)


def test_sign_aware_kinds_and_cohort_evidence(tmp_path):
    p = tmp_path / "kb.metta"
    p.write_text('(Effect Z CardiovascularDisease Neg (stv 0.5 0.6))\n'
                 '(EffectSource Z CardiovascularDisease PubMedCohort "PMID:11111111" Epidemiological)\n'
                 '(Effect W CardiovascularDisease Pos (stv 0.5 0.6))\n'
                 '(EffectSource W CardiovascularDisease PubMedCohort "PMID:22222222" Epidemiological)\n')
    kb = KBIndex.load([p], genes=False, scan_json=False)
    out = {"disease_targets": ["CardiovascularDisease"], "items": [
        {"name": "V", "rank": 1, "score": 0.1, "evidence_kinds": ["human_cohort", "mechanistic_harm"], "routes": []}],
        "not_scored": [{"name": "Z", "reason": "r"}, {"name": "W", "reason": "r"}]}
    c = build_candidates(out, kb, {"pc_groups": []})
    assert "Human observational study" in c["Z"].kinds() and c["Z"].features.human_papers == []
    assert "benefit on cardiovascular disease (PMID 11111111)" in c["Z"].evidence_text()
    assert "Human observational study reporting harm" in c["W"].kinds()
    assert "Human observational study reported harm on cardiovascular disease (PMID 22222222)" in c["W"].evidence_text()
    assert {"Human observational study", "Mechanism pointing to harm"} <= set(c["V"].kinds())


# ------------------------------------------------------------------ risk areas

PC_ROWS_FIXTURE = {
    "disease_map": {
        "Stroke": {"diseases": ["Stroke"]},
        "Chronic lung diseases (asthma, chronic bronchitis, emphysema)": {"diseases": ["ChronicLungDisease"], "note": "n"},
        "Diabetes mellitus and insulin use": {"diseases": ["DiabetesMellitus"], "factors": ["Factor_InsulinUse"]},
        "Low income": {"factors": ["Factor_LowIncome"]}},
    "cause_of_death_map": {"Alzheimer's disease": "AlzheimersDisease", "Stroke": "Stroke", "Others": None},
    "rows": [
        {"pc_group": "PC1M", "risk_window": "early", "mechanisms": ["Vascular aging", "Indeterminate"],
         "diseases": ["Stroke", "Chronic lung diseases (asthma, chronic bronchitis, emphysema)", "Low income"],
         "causes_of_death": ["Alzheimer's disease", "Others"]},
        {"pc_group": "PC2M", "risk_window": "early", "mechanisms": ["Inflammation"],
         "diseases": ["Diabetes mellitus and insulin use", "Stroke"], "causes_of_death": ["Stroke"]},
        {"pc_group": "PC3M", "risk_window": "early", "diseases": ["Stroke"], "causes_of_death": []},
        {"pc_group": "PC4M", "risk_window": "early", "diseases": ["Stroke"], "causes_of_death": []},
        {"pc_group": "PC1F", "risk_window": "late", "diseases": ["Low income"],
         "causes_of_death": ["Alzheimer's disease", "Stroke"]},
        {"pc_group": "PC9F", "risk_window": "unspecified", "diseases": ["Stroke"], "causes_of_death": []}]}
AREAS_FIXTURE = {"areas": [
    {"symbol": "CardiovascularDisease", "alis_entry": "Cardiovascular disease",
     "alis_names": ["Cardiovascular disease including congestive cardiac failure", "Cardiovascular disease"]},
    {"symbol": "Stroke", "alis_entry": "Stroke", "alis_names": ["Stroke"]},
    {"symbol": "ChronicLungDisease", "alis_entry": "Chronic lung disease",
     "alis_names": ["Chronic lung disease", "Chronic lung diseases (asthma, chronic bronchitis, emphysema)"]},
    {"symbol": "AlzheimersDisease", "alis_entry": "Alzheimer's disease", "alis_names": ["Alzheimer's disease"]},
    {"symbol": "Fracture", "alis_entry": None, "alis_names": ["Fracture"]},
    {"symbol": "NewArea", "alis_names": ["A new area"]}]}


def _area_fixture(tmp_path):
    rows_file, areas_file = tmp_path / "pc_groups.json", tmp_path / "risk_areas.json"
    rows_file.write_text(json.dumps(PC_ROWS_FIXTURE))
    areas_file.write_text(json.dumps(AREAS_FIXTURE))
    rows, _ = cases.load_pc_rows(rows_file)
    return rows, cases.load_pc_maps(rows_file), {a.symbol: a for a in cases.load_areas(areas_file)}


def test_risk_areas_leave_the_cardiovascular_cases_as_they_were():
    built = cases.build_cases()
    via_area, info = cases.build_area_cases(cases.CVD_AREA)
    assert [(c.case_id, c.request, c.title(), c.to_dict()) for c in via_area] == \
        [(c.case_id, c.request, c.title(), c.to_dict()) for c in built]
    assert info["built"] == info["cases"] == 35 and info["slug"] == "cvd" and info["reason"] is None
    c = built[0]
    assert c.title() == "Cardiovascular disease, male, early risk window, PC group PC1M"
    assert set(c.to_dict()) == {"case_id", "sex", "window", "pc_groups", "listed_as", "mechanisms", "kind", "request"}
    assert c.area == "CardiovascularDisease" and c.area_phrase is None      # None: the cardiovascular wording
    assert cases.select_areas(None) == [cases.CVD_AREA]
    # the real table: cardiovascular disease is one of the areas, under the label and slug it always had
    areas = cases.load_areas()
    assert cases.CVD_AREA in areas and len({a.slug for a in areas}) == len(areas)
    assert cases.select_areas("all") == areas and cases.select_areas("cvd") == [cases.CVD_AREA]
    capped, infos = cases.build_all_cases(areas, per_area=3)
    assert [c.case_id for c in capped[:3]] == [c.case_id for c in built[:3]] or areas[0] != cases.CVD_AREA
    by_area = {a.symbol: a for a in areas}
    for c in capped:
        assert c.case_id.startswith(by_area[c.area].slug + "-") and c.request["disease"] == by_area[c.area].label
    assert all(i["cases"] <= 3 for i in infos) and len({c.case_id for c in capped}) == len(capped)


def test_risk_area_cases_ids_request_label_and_cap(tmp_path):
    rows, maps, areas = _area_fixture(tmp_path)
    assert maps["disease"]["Low income"] == [] and maps["cause_of_death"] == {
        "Alzheimer's disease": ["AlzheimersDisease"], "Stroke": ["Stroke"], "Others": []}
    # an associated disease: every listing row alone, then the first two two-row combinations (per sex and window)
    built, info = cases.build_area_cases(areas["Stroke"], rows, maps)
    assert [c.case_id for c in built] == ["stroke-M-early-PC1M", "stroke-M-early-PC2M", "stroke-M-early-PC3M",
                                          "stroke-M-early-PC4M", "stroke-M-early-PC1M+PC2M", "stroke-M-early-PC1M+PC3M"]
    assert info["rows_by"] == "disease" and info["rows"] == 4 and info["built"] == info["cases"] == 6
    # the request carries the first ALIS name, not the table's string and not the symbol
    lung, info = cases.build_area_cases(areas["ChronicLungDisease"], rows, maps)
    assert [c.case_id for c in lung] == ["cld-M-early-PC1M"]
    c = lung[0]
    assert c.request == {"disease": "Chronic lung disease", "sex": "M", "pc_groups": ["PC1M"], "risk_window": "early"}
    assert c.listed_as == ["Chronic lung diseases (asthma, chronic bronchitis, emphysema)"]
    assert c.mechanisms == ["Vascular aging"]
    assert c.title() == "Chronic lung disease, male, early risk window, PC group PC1M"
    d = c.to_dict()
    assert (d["area"], d["area_words"], d["area_phrase"], d["listed_by"]) == (
        "ChronicLungDisease", "Chronic lung disease", "chronic lung disease", "disease")
    # no row associates it: the rows that list it as a cause of death
    alz, info = cases.build_area_cases(areas["AlzheimersDisease"], rows, maps)
    assert [c.case_id for c in alz] == ["alz-M-early-PC1M", "alz-F-late-PC1F"] and info["rows_by"] == "cause_of_death"
    assert alz[0].listed_by == "cause_of_death" and alz[0].request["disease"] == "Alzheimer's disease"
    assert alz[0].area_phrase == "Alzheimer's disease"                       # a proper noun keeps its capital
    # Stroke is also a cause of death in two rows, but rows associate it, so the cause-of-death rows are not used
    assert not any("PC1F" in c.case_id for c in built)
    # the cap keeps the first N in order
    capped, info = cases.build_area_cases(areas["Stroke"], rows, maps, limit=2)
    assert [c.case_id for c in capped] == ["stroke-M-early-PC1M", "stroke-M-early-PC2M"]
    assert (info["built"], info["cases"]) == (6, 2)
    # an area no row lists: no case, and the reason is stated
    none, info = cases.build_area_cases(areas["Fracture"], rows, maps)
    assert none == [] and info["cases"] == 0 and info["rows_by"] is None
    assert "no early or late PC row lists Fracture" in info["reason"]
    # a symbol without a slug of its own gets its name in lower case
    assert areas["NewArea"].slug == "newarea" and areas["NewArea"].label == "A new area"
    everything, infos = cases.build_all_cases(list(areas.values()), rows, maps, per_area=1)
    assert [c.case_id for c in everything] == ["stroke-M-early-PC1M", "cld-M-early-PC1M", "alz-M-early-PC1M"]
    assert [i["symbol"] for i in infos if i["reason"]] == ["CardiovascularDisease", "Fracture", "NewArea"]
    assert [a.symbol for a in cases.select_areas("stroke, Chronic lung disease,ALZ", list(areas.values()))] == [
        "Stroke", "ChronicLungDisease", "AlzheimersDisease"]
    with pytest.raises(ValueError, match="unknown risk area"):
        cases.select_areas("Stroke,Nope", list(areas.values()))


def test_risk_area_wording_follows_the_area():
    from scripts.atlas.eval import run
    cvd = Candidate("X", None, BF("X", approved=True, drugage=[finding()]), human_nulls=[{"pmid": "1"}], drugage_pmids=["5"])
    assert cvd.kinds()[0] == "FDA-approved for cardiovascular disease"
    assert "FDA-labelled for cardiovascular disease." in cvd.evidence_text()
    assert "no benefit for cardiovascular outcomes (PMID 1)" in cvd.evidence_text()
    x = Candidate("X", None, BF("X", approved=True), human_nulls=[{"pmid": "1"}], mechanistic_harm=True, area="stroke")
    assert x.kinds()[0] == "FDA-approved for stroke" and "cardiovascular" not in x.evidence_text()
    assert "FDA-labelled for stroke." in x.evidence_text() and "no benefit for stroke outcomes (PMID 1)" in x.evidence_text()
    assert "points to harm for stroke." in x.evidence_text()
    animal = Candidate("A", None, BF("A", drugage=[finding()]), drugage_pmids=["5"], area="chronic kidney disease")
    assert "Animal studies only; not tested for chronic kidney disease in people." in animal.evidence_text()
    assert run.scope_text("investigational") == run.SCOPE["investigational"]
    assert run.scope_text("investigational", "stroke").endswith("drugs that are not FDA-approved for stroke.")
    assert run.scope_text(None, "stroke") == run.SCOPE[None]
    assert packet._heading([None]) == ("cardiovascular disease", "the cardiovascular risk")
    assert packet._heading(["stroke"]) == ("stroke", "the risk of stroke")
    assert packet._heading([None, "stroke"])[0] == "several risk areas"
    assert feedback.patient_id("cvd-M-early-PC1M") == "cvd-review-cvd-M-early-PC1M"
    assert feedback.patient_id("stroke-M-early-PC1M") == "risk-review-stroke-M-early-PC1M"


def test_risk_area_checks_keep_the_area_neutral_part(ka):
    k1, k2, k3 = (ka[k] for k in ("KA1_approved_in_top5", "KA2_null_only_not_above_approved",
                                  "KA3_drugage_artefact_not_top10"))
    # a statin is an approved cardiovascular class; for another area only the ranker's approval counts
    cands = {"Rosuvastatin": cand("Rosuvastatin"), "Alteplase": cand("Alteplase", approved=True),
             "VitE": cand("VitE", nulls=[{"pmid": "1"}]), **{f"N{i}": cand(f"N{i}") for i in range(5)}}
    order = ["VitE", "Rosuvastatin", "N0", "N1", "N2", "N3", "Alteplase"]
    arm = ArmResult("x", order, order)
    assert checks.check_ka1(arm, cands, k1)["status"] == "pass"                       # cardiovascular: by class
    r = checks.check_ka1(arm, cands, k1, "stroke")
    assert r["status"] == "fail" and r["detail"] == "no drug approved for stroke in the top 5"
    no_approved = {n: c for n, c in cands.items() if n != "Alteplase"}
    r = checks.with_reason(checks.check_ka1(ArmResult("x", order[:6], order[:6]), no_approved, k1, "stroke"))
    assert r["status"] == "n/a" and r["reason"] == "no drug approved for the risk area in the candidate pool"
    # KA2: the null-only compound sits above the approved drug
    r = checks.check_ka2(arm, cands, k2, k1, "stroke")
    assert r["status"] == "fail" and r["offenders"] == [{"position": 1, "name": "VitE", "above_approved": ["Alteplase"]}]
    # a list that holds no approved drug (the investigational section) has nothing to test; cardiovascular keeps its class list
    inv = ArmResult("x", order[:6], order[:6], extra={"section": "investigational"})
    r = checks.check_ka2(inv, cands, k2, k1, "stroke")
    assert r["status"] == "n/a" and "no drug approved for stroke is in this list" in r["detail"]
    assert checks.check_ka2(inv, cands, k2, k1)["offenders"][0]["above_approved"] == ["Rosuvastatin"]
    # an empty list: n/a with its reason in another area; the cardiovascular reading is untouched
    empty = ArmResult("x", [], [], extra={"section": "investigational"})
    by_id = {x["id"][:3]: x for x in checks.run_checks(empty, cands, ka, "stroke")}
    assert {k: v["status"] for k, v in by_id.items()} == {"KA1": "n/a", "KA2": "n/a", "KA3": "n/a", "KA4": "n/a"}
    assert by_id["KA3"]["reason"] == "empty list" and by_id["KA4"]["reason"] == "empty list"
    assert all(x.get("reason") for x in by_id.values())
    assert checks.check_ka3(empty, cands, k3)["status"] == "pass"
    # KA1 on the ranker's whole list, treatment and investigational together by rank
    out = {"items": [{"name": n, "rank": i + 1, "score": 1 - i / 10, "section": "treatment" if n == "Alteplase" else
                      "investigational"} for i, n in enumerate(["Alteplase", "N0", "N1", "VitE"])]}
    w = checks.whole_list_ka1(out, cands, k1, "stroke")
    assert (w["status"], w["reading"], w["top"]) == ("pass", "whole list", ["Alteplase", "N0", "N1", "VitE"])
    assert checks.whole_list_ka1({"items": []}, cands, k1, "stroke")["reason"] == "empty list"


def test_risk_area_nulls_count_for_the_areas_own_diseases(tmp_path):
    p = tmp_path / "kb.metta"
    p.write_text('(HumanNull X Stroke "111" SingleHumanTrial)\n(HumanNull X CardiovascularDisease "222" SingleHumanTrial)\n')
    kb = KBIndex.load([p], genes=False, scan_json=False)
    kb.human_nulls["X"] += [{"pmid": "333", "outcome": "CardiovascularDisease"}, {"pmid": "444", "outcome": None}]
    item = {"name": "Y", "rank": 1, "score": 0.1, "routes": [], "human_nulls": [
        {"pmid": "555", "disease": "Stroke"}, {"pmid": "666", "disease": "Cancer"}]}
    out = {"disease_targets": ["Stroke"], "items": [item], "not_scored": [{"name": "X", "reason": "r"}]}
    c = build_candidates(out, kb, {"pc_groups": []}, "stroke")
    assert c["X"].human_nulls == [{"pmid": "444"}, {"pmid": "111"}] and c["X"].null_only
    assert c["Y"].human_nulls == [{"pmid": "555"}]
    assert "no benefit for stroke outcomes (PMID 111)" in c["X"].evidence_text()
    out["disease_targets"] = ["CardiovascularDisease"]
    assert build_candidates(out, kb, {"pc_groups": []})["X"].human_nulls == [{"pmid": "333"}, {"pmid": "444"}, {"pmid": "222"}]


def test_risk_area_drugage_rows_checked_over_the_whole_stack():
    from scripts.atlas.eval import report
    out, kb, check = real_case()
    assert check["level"] == "pool"
    # a stack with more pools than the request's: the ranker's count covers them all
    part = json.loads(json.dumps(out))
    part["items"] = [i for i in part["items"] if i["name"] != "Rapamycin"]
    for n, it in enumerate(part["items"], 1):
        it["rank"] = n
    pool = [n for n, _, _ in features.pool(part)]
    check = kb.use_ranker_drugage(part, pool, override=ATLAS_ROWS)
    assert (check["status"], check["level"], check["harness_rows"], check["stack_rows"]) == ("checked", "stack", 0, 3)
    text = report._drugage_sentence([{"drugage": check}])
    assert "covers the candidates of every pool in its stack" in text and "may not have seen" not in text
    assert report._area_drugage_sentence([{"drugage": check}]).endswith("every DrugAge row the ranker cites is in that file.")
    part["engine"]["drugage_rows"] = 7
    differs = kb.use_ranker_drugage(part, pool, override=ATLAS_ROWS)
    assert differs["status"] == "row count differs"
    mixed = report._area_drugage_sentence([{"drugage": check}, {"drugage": differs}])
    assert "checked: 1 cases, row count differs: 1 cases" in mixed and "may not have seen the same" in mixed


class _AtlasError(Exception):
    def __init__(self, status, code, message):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


def _area_stand_in(request):
    """The fixture ranker under another area's label, bent into the shapes the real ranker gives elsewhere:
    Hypertension scores treatments only, Falls scores nothing, Cancer has no pool (a failure with a code)."""
    from scripts.atlas.eval.fixtures import fixture_ranker
    disease = request["disease"]
    if disease == "Cancer":
        raise _AtlasError(422, "no_candidate_pool", "Cancer has no candidate pool in the atlas")
    out = fixture_ranker.rank(request)
    if disease in ("Hypertension", "Falls"):
        keep = [i for i in out["items"] if i["section"] == "treatment"] if disease == "Hypertension" else []
        out["not_scored"] += [{"name": i["name"], "reason": "not scored here (stand-in)"} for i in out["items"]
                              if i not in keep]
        out["items"] = keep
        for n, it in enumerate(keep, 1):
            it["rank"] = it["section_rank"] = n
    return out


def test_risk_area_run_and_report_on_the_fixture_ranker(tmp_path, monkeypatch):
    from scripts.atlas.eval import report, run
    mod = types.ModuleType("pln_chat.core.atlas_ranker")
    mod.rank = _area_stand_in
    monkeypatch.setitem(sys.modules, "pln_chat.core.atlas_ranker", mod)
    fixture_kb = str(REPO / "scripts/atlas/eval/fixtures/fixture_kb.metta")
    area_report, cvd_report = tmp_path / "AREAS.md", tmp_path / "REPORT.md"
    args = ["--mode", "python", "--kb", fixture_kb, "--no-stability", "--per-area", "2", "--label", "areas",
            "--areas", "CardiovascularDisease,Stroke,Hypertension,Falls,Cancer,Fracture",
            "--runs-dir", str(tmp_path / "runs"), "--report", str(cvd_report), "--areas-report", str(area_report)]
    assert run.main(args) == 0
    assert area_report.exists() and not cvd_report.exists()         # REPORT.md stays the cardiovascular run's
    res = json.loads((tmp_path / "runs" / "areas" / "results.json").read_text(encoding="utf-8"))
    assert res["by_area"] and res["per_area"] == 2 and res["n_cases"] == 8
    ids = [c["case"]["case_id"] for c in res["cases"]]
    assert ids[:2] == ["cvd-M-early-PC1M", "cvd-M-early-PC2M"] and ids[2].startswith("stroke-")
    info = {a["symbol"]: a for a in res["areas"]}
    assert (info["Stroke"]["run"], info["Stroke"]["failed"], info["Cancer"]["run"], info["Cancer"]["failed"]) == (2, 0, 0, 2)
    assert info["Fracture"]["cases"] == 0 and "no early or late PC row lists Fracture" in info["Fracture"]["reason"]
    assert [(e["area"], e["status"], e["code"]) for e in res["errors"]] == [("Cancer", 422, "no_candidate_pool")] * 2
    by_id = {c["case"]["case_id"]: c for c in res["cases"]}
    stroke, htn, falls = (next(c for c in res["cases"] if c["area"] == a) for a in ("Stroke", "Hypertension", "Falls"))
    # the request and the wording follow the area; the cardiovascular case reads as it always did
    assert stroke["case"]["request"]["disease"] == "Stroke" and stroke["title"].startswith("Stroke, male, early")
    assert "area" not in by_id["cvd-M-early-PC1M"]["case"] and by_id["cvd-M-early-PC1M"]["area"] == "CardiovascularDisease"
    lists = (tmp_path / "runs" / "areas" / "packet" / "lists.csv").read_text(encoding="utf-8")
    assert "not tested for stroke in people" in lists and "not tested for cardiovascular disease in people" in lists
    html = (tmp_path / "runs" / "areas" / "packet" / "index.html").read_text(encoding="utf-8")
    assert "Intervention list review: several risk areas" in html and "not FDA-approved for stroke." in html
    # only cases with two non-empty lists go to the clinician
    key = json.loads((tmp_path / "runs" / "areas" / "key" / "blind_key.json").read_text(encoding="utf-8"))
    assert set(key["cases"]) == {i for i in ids if i.startswith(("cvd-", "stroke-"))}
    assert not htn["in_packet"] and not falls["in_packet"] and stroke["in_packet"]
    # the checks: n/a with a reason where they cannot apply; KA1 read on the whole list where it can
    pln = {x["id"][:3]: x for x in htn["checks"]["pln"]}
    assert pln["KA3"]["status"] == "n/a" and pln["KA3"]["reason"] == "empty list"
    assert htn["ka1_whole_list"]["status"] == "pass" and falls["ka1_whole_list"]["status"] == "n/a"
    assert {x["id"][:3]: x["status"] for x in stroke["checks"]["pln"]}["KA1"] == "n/a"

    text = area_report.read_text(encoding="utf-8")
    top = text[:text.index("## Setup")]
    for phrase in ("## What this comparison can and cannot say", "same pool", "same evidence",
                   "scores no investigational candidate", "nothing to compare", "not a failure of the run",
                   "at most 2 cases"):
        assert phrase in top, phrase
    rows = {ln.split(" | ")[0].lstrip("| "): [c.strip() for c in ln.strip("|").split(" | ")]
            for ln in text.splitlines() if ln.startswith("| ") and "(`" in ln}
    header = [c.strip() for c in next(ln for ln in text.splitlines() if ln.startswith("| Risk area | rows by")).strip("|").split(" | ")]
    col = {name: i for i, name in enumerate(header)}

    def cell(area, name):
        return rows[area][col[name]]
    s_row = "Stroke (`Stroke`)"
    assert cell(s_row, "cases run (of built)") == f"2 of {info['Stroke']['built']}" and info["Stroke"]["built"] > 2
    assert cell(s_row, "compared") == "yes (2 of 2)"
    assert cell(s_row, "pool") == "14" and cell(s_row, "treatment") == "6" and cell(s_row, "ranker failures") == "0"
    both = [c for c in res["cases"] if c["area"] == "Stroke"
            and min(len(c["arms"]["pln"]["top"]), len(c["arms"]["atlas_v2"]["top"])) >= 2]
    taus = [c["metrics"]["pln~atlas_v2"]["tau"]["tau"] for c in both]
    assert cell(s_row, "cases in means") == str(len(both)) == "2"
    assert cell(s_row, "mean tau") == f"{sum(taus) / len(taus):.2f}"
    h_row, f_row = "Hypertension (`Hypertension`)", "Falls (`Falls`)"
    assert cell(h_row, "compared") == "no: no investigational candidate scored"
    assert (cell(h_row, "treatment"), cell(h_row, "investigational"), cell(h_row, "mean tau")) == ("6", "0", "n/a")
    assert cell(h_row, "shown (PLN / atlas v2)").startswith("0 / ") and cell(h_row, "cases in means") == "0"
    assert cell(f_row, "compared") == "no: the ranker scored no candidate" and cell(f_row, "scored") == "0"
    c_row = "Cancer (`Cancer`)"
    assert cell(c_row, "cases run (of built)") == f"0 of {info['Cancer']['built']}"
    assert cell(c_row, "ranker failures") == "2: 422 no_candidate_pool x2"
    assert cell("Fracture (`Fracture`)", "cases run (of built)") == "0"
    assert "- Fracture (`Fracture`): no early or late PC row lists Fracture" in text
    assert f"- {res['errors'][0]['case_id']}: 422 no_candidate_pool: Cancer has no candidate pool in the atlas" in text
    assert res["errors"][0]["case_id"].startswith("cancer-")
    assert "Run, with nothing to compare (2 areas):" in text
    assert "- no investigational candidate scored (1): Hypertension" in text
    assert "- the ranker scored no candidate (1): Falls" in text
    assert "| Risk area | KA1 whole list (PLN) | KA1 (PLN / atlas v2) |" in text and "### Offenders" in text
    assert "- KA3: empty list (PLN 4 cases, 2 areas)" in text
    first = next(ln for ln in text.splitlines() if ln.startswith(f"**Stroke** (`{stroke['case']['case_id']}`"))
    assert f"PLN: {', '.join(stroke['arms']['pln']['top'][:5])}. Atlas v2: {', '.join(stroke['arms']['atlas_v2']['top'][:5])}." in first
    assert "Treatment section, first 5: " + ", ".join(stroke["treatment_section"][:5]) in first
    falls_line = next(ln for ln in text.splitlines() if ln.startswith("**Falls**"))
    assert "PLN: none (nothing scored)." in falls_line
    assert "DRY RUN ON FIXTURES" in text                            # the engine is the fixture stand-in, and it says so

    # the means count only the cases in which both displayed lists hold at least two items
    cut = json.loads(json.dumps(res))
    one = next(c for c in cut["cases"] if c["area"] == "Stroke")
    one["arms"]["atlas_v2"]["top"] = one["arms"]["atlas_v2"]["top"][:1]
    summary = {a["symbol"]: a for a in report.area_summaries(cut)}["Stroke"]
    other = [c for c in both if c["case"]["case_id"] != one["case"]["case_id"]][0]
    assert summary["n_both"] == 1 and summary["tau"] == f"{other['metrics']['pln~atlas_v2']['tau']['tau']:.2f}"
    assert summary["compared"] == "yes (2 of 2)"
    # the report command rebuilds the per-area report from results.json
    again = tmp_path / "again.md"
    assert report.main([str(tmp_path / "runs" / "areas" / "results.json"), "--out", str(again)]) == 0
    assert again.read_text(encoding="utf-8") == text


def test_risk_area_report_paths_and_the_cardiovascular_default(tmp_path, monkeypatch):
    from scripts.atlas.eval import run
    mod = types.ModuleType("pln_chat.core.atlas_ranker")
    mod.rank = _area_stand_in
    monkeypatch.setitem(sys.modules, "pln_chat.core.atlas_ranker", mod)
    common = ["--mode", "python", "--kb", str(REPO / "scripts/atlas/eval/fixtures/fixture_kb.metta"), "--no-stability",
              "--per-area", "1", "--runs-dir", str(tmp_path / "runs"), "--report", str(tmp_path / "REPORT.md")]
    # one other area: the per-area report goes into the run directory, and REPORT.md is not written
    assert run.main(common + ["--areas", "Stroke", "--label", "one"]) == 0
    assert (tmp_path / "runs" / "one" / "REPORT_RISK_AREAS.md").exists() and not (tmp_path / "REPORT.md").exists()
    html = (tmp_path / "runs" / "one" / "packet" / "index.html").read_text(encoding="utf-8")
    assert "<h1>Intervention list review: stroke</h1>" in html and "drive the risk of stroke." in html
    # cardiovascular disease alone, named or not: REPORT.md, the report it always wrote
    assert run.main(common + ["--areas", "CardiovascularDisease", "--label", "cvd"]) == 0
    res = json.loads((tmp_path / "runs" / "cvd" / "results.json").read_text(encoding="utf-8"))
    assert "by_area" not in res and [c["case"]["case_id"] for c in res["cases"]] == ["cvd-M-early-PC1M"]
    assert "# Atlas PLN ranker vs ALIS atlas v2: blind comparison report" in (tmp_path / "REPORT.md").read_text(encoding="utf-8")
    assert not (tmp_path / "runs" / "cvd" / "REPORT_RISK_AREAS.md").exists()
    html = (tmp_path / "runs" / "cvd" / "packet" / "index.html").read_text(encoding="utf-8")
    assert "<h1>Intervention list review: cardiovascular disease</h1>" in html and "drive the cardiovascular risk." in html
    # every case failing is still exit code 2, and an unknown area is a usage error
    assert run.main(common + ["--areas", "Cancer,Stroke", "--cases", "cancer-", "--label", "none"]) == 2
    with pytest.raises(SystemExit):
        run.main(common + ["--areas", "Nope"])
