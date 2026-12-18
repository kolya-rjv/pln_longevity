"""The per-area layers (atlas_layers_risks.metta, scripts/atlas/build_risk_layers.py, data/atlas/layers_risks.json).

What is pinned (docs/atlas_pln/CONTRACT.md, "Layers of the other risk areas"):

* the generated file is what a fresh, offline build writes, and it follows the contract (an EffectSource after every
  Effect, the confidence its tier's, none 1.0, the strengths the cardiovascular builders' constants);
* a gene -> pathway role quotes the gene's UniProt FUNCTION text, is a member of the pathway, never enters a membership-only
  pathway, and no role is stated in two files;
* a biomarker -> disease link is Mendelian randomization at the strength floor, verified against PubMed; a drug -> biomarker
  link is randomized evidence, verified; every quote is at most 40 words; a class's members are the rule's result;
* the pairs refused on the 2026-11-29 surrogate lesson stay refused (they are the ones a later edit would most easily add);
* every pair of a biomarker and a risk area has a decision; every risk area with a PC row has both layers decided;
* links that rest on one trial carry one evidence id;
* on the real knowledge base (PeTTa): the PC rows decide which routes count; a route through bone mineral density is
  protective (the drug raises it, a higher value lowers fracture) and is worded so; semaglutide's retinopathy harm outweighs
  its glycaemic surrogate route; an antiplatelet drug's mechanistic route counts only where the row names smoking-related
  vascular ageing; the two requests of one risk area with different PC groups no longer give one answer.

    pytest tests/test_atlas_risk_layers.py -q
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
PLN_CHAT = REPO / "pln_chat"
for p in (str(PLN_CHAT), str(REPO / "scripts" / "atlas")):
    if p not in sys.path:
        sys.path.insert(0, p)

import build_compounds as bc  # noqa: E402
import build_risk_layers as brl  # noqa: E402
from core import atlas_ranker as ar  # noqa: E402
from core import pln_runner  # noqa: E402
from core.metta_runtime import PettaRuntime  # noqa: E402
from ontology.drugage_selector import BUILD_DRUGAGE  # noqa: E402

METTA = REPO / "atlas_layers_risks.metta"
SNAP = json.loads((REPO / "data" / "atlas" / "layers_risks.json").read_text(encoding="utf-8"))
PATHWAYS = json.loads((REPO / "data" / "atlas" / "pathways.json").read_text(encoding="utf-8"))
AREAS = [a["symbol"] for a in json.loads((REPO / "data" / "atlas" / "risk_areas.json").read_text(encoding="utf-8"))["areas"]]
CONF = bc.load_confidences()
EFFECT_RE = re.compile(r"^\(Effect (\S+) (\S+) (Pos|Neg) \(stv ([0-9.]+) ([0-9.]+)\)\)$")
SOURCE_RE = re.compile(r'^\(EffectSource (\S+) (\S+) (\S+) "([^"]+)" (\S+)\)$')
ID_RE = re.compile(r'^\(EvidenceId (\S+) (\S+) "([^"]+)"\)$')
B = "Biomarker_"


def _real_petta_available() -> bool:
    try:
        return PettaRuntime().available()
    except Exception:
        return False


real_kb = pytest.mark.skipif(not (_real_petta_available() and BUILD_DRUGAGE.is_file()),
                             reason="needs PeTTa and build/drugage_etl.metta (bash scripts/run_etl.sh)")


@pytest.fixture(scope="module")
def kb() -> dict:
    return brl.kb_facts()


@pytest.fixture(scope="module")
def built(kb) -> dict:
    return brl.assemble(SNAP, PATHWAYS, kb, CONF)


def _links() -> list[tuple]:
    lines = METTA.read_text(encoding="utf-8").splitlines()
    out = []
    for i, line in enumerate(lines):
        m = EFFECT_RE.match(line)
        if m:
            src = SOURCE_RE.match(lines[i + 1])
            assert src, f"{METTA.name}:{i + 2}: an Effect without its EffectSource on the next line"
            assert src.group(1, 2) == m.group(1, 2)
            out.append((m.group(1), m.group(2), m.group(3), float(m.group(4)), float(m.group(5)), src.group(3), src.group(4),
                        src.group(5)))
    return out


def _ids(path: Path = METTA) -> set[tuple[str, str, str]]:
    return {m.group(1, 2, 3) for line in path.read_text(encoding="utf-8").splitlines() if (m := ID_RE.match(line))}


# ── the file ────────────────────────────────────────────────────────────────────

def test_the_file_is_the_builders_output():
    assert brl.build() == METTA.read_text(encoding="utf-8"), "run python scripts/atlas/build_risk_layers.py render"


def test_the_file_follows_the_contract(built):
    links = _links()
    assert len(links) == len(built["roles"]) + len(built["biomarker_links"]) + len(built["drug_links"])
    assert len({(a, b) for a, b, *_ in links}) == len(links), "one link per pair"
    for a, b, sign, s, c, kind, ref, tier in links:
        assert c == CONF[tier] and 0.0 < c < 1.0, (a, b)
        if a.startswith("Gene_"):
            assert (s, tier, kind) == (bc.STRENGTH["gene_pathway"], bc.GENE_PATHWAY_CATEGORY, "UniProtFunction") and ref.startswith("UniProt:")
        else:
            assert s == brl.FLOOR == bc.FLOOR, (a, b)          # direction only: both biomarker links carry the floor
            assert ref.startswith("PMID:"), (a, b)
            if a.startswith(B):
                assert (tier, kind) == ("MendelianRandomization", "PubMedMendelianRandomization"), (a, b)
            else:
                assert tier in ("SingleHumanTrial", "MultipleHumanTrials") and b.startswith(B), (a, b)
    # the parts core/atlas_explain.py reads by position: PMID; trial; design; effect
    ref = next(ref for a, b, *_, ref, _t in links if (a, b) == ("Lovastatin", B + "LDLCholesterol"))
    assert [x.strip() for x in ref.split(";")][:3] == ["PMID:12829554", "Law 2003 meta-analysis of 164 placebo-controlled statin RCTs", "MetaAnalysisOfRCTs"]
    # every biomarker and drug link carries its study id; a gene -> pathway role carries none
    ids = {(a, b) for a, b, _ in _ids()}
    assert ids == {(a, b) for a, b, *_ in links if not a.startswith("Gene_")}


def test_the_file_is_in_the_atlas_stack_only():
    assert METTA.name in pln_runner.ATLAS_DATA_FILES
    assert pln_runner.ATLAS_DATA_FILES.index(METTA.name) > pln_runner.ATLAS_DATA_FILES.index("atlas_compounds_risks.metta")
    for name in ("LINAGE2_STACK", "CELLAGE_STACK", "DRUGAGE_STACK", "NHANES_STACK"):
        stack = getattr(pln_runner, name, None)
        if stack is not None:
            assert METTA.name not in [Path(x).name for x in stack], name
    for mod in ("api.py", "app.py"):
        assert METTA.name not in (PLN_CHAT / mod).read_text(encoding="utf-8")


# ── gene -> pathway ─────────────────────────────────────────────────────────────

def test_a_role_quotes_uniprot_and_never_signs_a_membership_only_pathway(kb, built):
    signed = {(a, b): sign for a, b, sign, *_ in built["roles"]}
    assert signed == {("Gene_TNF", "Pathway_NFKBSignaling"): "Pos", ("Gene_TLR7", "Pathway_NFKBSignaling"): "Pos",
                      ("Gene_TLR9", "Pathway_NFKBSignaling"): "Pos", ("Gene_TLR7", "Pathway_InnateImmuneActivation"): "Pos",
                      ("Gene_TLR9", "Pathway_InnateImmuneActivation"): "Pos", ("Gene_C5", "Pathway_InnateImmuneActivation"): "Pos",
                      ("Gene_P2RY12", "Pathway_PlateletAggregation"): "Pos"}
    members = {(m["gene"], m["pathway"]) for m in brl.gene_memberships(SNAP, PATHWAYS)} | kb["memberships"]
    for r in SNAP["gene_pathway_roles"]:
        pair = (f"Gene_{r['gene']}", r["pathway"])
        assert pair in members, pair
        fn = " ".join(SNAP["uniprot"][r["gene"]]["function"].split())
        assert " ".join(r["quote"].split()) in fn and len(r["quote"].split()) <= 40 and r["why"].strip(), pair
        if r["sign"]:
            assert r["pathway"] not in bc.NO_SIGN_PATHWAYS and pair not in kb["gene_roles"], pair
            assert any(g == r["gene"] for _, g in kb["gene_links"]), f"{r['gene']}: no candidate targets it"
    # recorded decisions NOT to sign, each the kind of inference membership alone would have made
    unsigned = {(r["gene"], r["pathway"]) for r in SNAP["gene_pathway_roles"] if not r["sign"]}
    assert {("MME", "Pathway_AmyloidClearance"), ("NR3C1", "Pathway_Neuroinflammation"), ("F2", "Pathway_PlateletAggregation"),
            ("VEGFA", "Pathway_EndothelialFunction")} <= unsigned
    # membership written here is only what the cardiovascular file does not state
    written = set(re.findall(r"^\(GeneInPathway (\S+) (\S+)\)$", METTA.read_text(encoding="utf-8"), re.M))
    assert written and not written & kb["memberships"]


def test_a_bad_role_is_refused(kb):
    def with_role(**over) -> dict:
        role = {**next(r for r in SNAP["gene_pathway_roles"] if r["gene"] == "TNF"), **over}
        return {**SNAP, "gene_pathway_roles": [role]}
    with pytest.raises(ValueError, match="not in the snapshot's UniProt"):
        brl.assemble(with_role(quote="TNF is the master switch of every inflammatory disease"), PATHWAYS, kb, CONF)
    with pytest.raises(ValueError, match="no membership"):
        brl.assemble(with_role(pathway="Pathway_AmyloidClearance"), PATHWAYS, kb, CONF)
    oxid = {**next(r for r in SNAP["gene_pathway_roles"] if r["gene"] == "TNF"), "gene": "PTGS2", "pathway": "Pathway_OxidativeStress"}
    snap = {**SNAP, "gene_pathway_roles": [oxid], "uniprot": {**SNAP["uniprot"], "PTGS2": {"accession": "X", "function": oxid["quote"]}}}
    oxid["reference"] = "UniProt:X"
    with pytest.raises(ValueError, match="membership-only"):
        brl.assemble(snap, PATHWAYS, kb, CONF)


# ── biomarker -> disease ────────────────────────────────────────────────────────

def test_every_biomarker_link_is_verified_mendelian_randomization(kb, built):
    assert len(SNAP["biomarker_links"]) == len(built["biomarker_links"]) == 23
    for b in SNAP["biomarker_links"]:
        what = (b["biomarker"], b["outcome"])
        assert b["design"] in brl.MR_TIER and re.fullmatch(r"\d{7,8}", b["pmid"]), what
        assert b["verified"]["ok"] is True and b["verified"]["problems"] == [], what
        assert 0 < len(b["quote"].split()) <= 40, what
        assert not [x for x in brl.effect_numbers(b) if x not in brl.numbers_in(b["quote"])], what
        assert b["outcome"] in AREAS and b["outcome"] != "CardiovascularDisease" and what not in kb["biomarker_pairs"], what
    signs = {(a, b): sign for a, b, sign, *_ in built["biomarker_links"]}
    # a higher bone mineral density LOWERS fracture; every other link here is a higher biomarker raising the disease
    assert {k for k, v in signs.items() if v == "Neg"} == {(B + "BoneMineralDensity", "Fracture"), (B + "BoneMineralDensity", "HipFracture")}
    assert SNAP["new_biomarkers"][0]["symbol"] == B + "BoneMineralDensity"
    assert [(r["biomarker"], r["condition"], r["source"]) for r in SNAP["relevance"]] == [(B + "BoneMineralDensity", "Osteoporosis", "MeSH:D010024")]
    assert "bone mass" in SNAP["relevance"][0]["scope_note"]


def test_no_other_design_carries_a_biomarker_link(kb):
    link = dict(SNAP["biomarker_links"][0])
    for design in ("MetaAnalysisOfRCTs", "RandomizedControlledTrial", "CohortStudy"):
        with pytest.raises(ValueError, match="not Mendelian randomization"):
            brl.assemble({**SNAP, "biomarker_links": [{**link, "design": design}]}, PATHWAYS, kb, CONF)
    with pytest.raises(ValueError, match="not verified"):
        brl.assemble({**SNAP, "biomarker_links": [{**link, "verified": {"ok": False, "problems": ["the quote is not in the PubMed record"]}}]},
                     PATHWAYS, kb, CONF)
    assert brl.check_record({**link, "quote": link["quote"] + " and more"}, link["quote"])["ok"] is False
    assert brl.check_record(link, "x " + link["quote"] + " y")["ok"] is True


def test_the_surrogate_refusals_stay_refused():
    """The pairs a sourcing agent proposed and the coordinating session refused, and the pairs whose Mendelian
    randomization is null: none may come back as a link without its reason being answered."""
    linked = {(b["biomarker"], b["outcome"]) for b in SNAP["biomarker_links"]}
    not_linked = {(r["biomarker"], r["outcome"]): r for r in SNAP["not_linked"]}
    for pair, word in (((B + "SystolicBloodPressure", "DiabetesMellitus"), "beta blockers"),     # trials: two classes RAISE it
                       ((B + "LDLCholesterol", "DiabetesMellitus"), "INVERSE"),                  # would make every LDL drug harmful
                       ((B + "LDLCholesterol", "PeripheralArterialDisease"), "remnant"),         # gone in multivariable MR
                       ((B + "HbA1c", "CongestiveHeartFailure"), "null"),
                       ((B + "BodyMassIndex", "Stroke"), "null"),
                       ((B + "SystolicBloodPressure", "AlzheimersDisease"), "paradoxical")):
        assert pair not in linked and word in not_linked[pair]["reason"], pair
    overruled = [r for r in SNAP["not_linked"] if r.get("decided_by")]
    assert len(overruled) == 8 and all(r["pmids"] for r in overruled)
    drug_links = {(d.get("compound"), d["biomarker"]) for d in SNAP["drug_effects"]}
    assert ("Metformin", B + "BodyMassIndex") not in drug_links      # see drug_not_linked: a null at the parent disease
    assert any("Metformin" in x["what"] and "28770324" in x["pmids"] for x in SNAP["drug_not_linked"])
    assert not any(d["biomarker"] == B + "LDLCholesterol" and (d.get("compound") or "").startswith(("Fenofibr", "Icosapent", "Volanesorsen"))
                   for d in SNAP["drug_effects"])                     # triglyceride drugs get no LDL link


def test_every_biomarker_and_risk_area_pair_has_a_decision(kb):
    biomarkers = sorted(kb["biomarkers"] | {b["symbol"] for b in SNAP["new_biomarkers"]})
    assert len(biomarkers) == 5
    linked = {(b["biomarker"], b["outcome"]) for b in SNAP["biomarker_links"]} | kb["biomarker_pairs"]
    refused = {(r["biomarker"], r["outcome"]) for r in SNAP["not_linked"]}
    assert not linked & refused
    missing = [(b, a) for a in AREAS for b in biomarkers if (b, a) not in linked and (b, a) not in refused]
    assert not missing, missing
    assert all(r["reason"].strip() for r in SNAP["not_linked"])
    # a condition the biomarker defines is never an outcome of it
    for b, cond in re.findall(r"^\(BiomarkerRelevance (\S+) (\S+)\)$",
                              (REPO / "atlas_biomarkers_cvd.metta").read_text(encoding="utf-8") + METTA.read_text(encoding="utf-8"), re.M):
        assert (b, cond) not in linked, (b, cond)


# ── drug -> biomarker ───────────────────────────────────────────────────────────

def test_every_drug_link_is_verified_randomized_evidence(kb, built):
    for d in SNAP["drug_effects"]:
        who = d.get("compound") or d.get("class")
        assert d["design"] in brl.DRUG_TIER and d["direction"] in brl.DRUG_SIGN, who
        assert d["verified"]["ok"] is True and 0 < len(d["quote"].split()) <= 40, who
        assert bool(d.get("compound")) != bool(d.get("class")), who
    signs = {(a, b): sign for a, b, sign, *_ in built["drug_links"]}
    assert {b for (_, b), sign in signs.items() if sign == "Pos"} == {B + "BoneMineralDensity"}     # the one marker a drug raises
    assert all(sign == "Pos" for (_, b), sign in signs.items() if b == B + "BoneMineralDensity")
    assert all(c in kb["candidates"] for c, _ in signs)
    assert not set(signs) & kb["biomarker_pairs"]                 # no link the cardiovascular file already states
    assert len(signs) == len(built["drug_links"]) >= 100


def test_a_class_estimate_goes_to_the_rules_members_only(kb, built):
    classes = {c["name"]: c for c in SNAP["drug_classes"]}
    for name, cls in classes.items():
        assert cls["members"] == brl.class_members(cls, kb) and cls["members"], name
        treated = set().union(*(kb["approved"].get(cond, set()) for cond in cls["approved_for"]))
        assert set(cls["members"]) <= treated, name
    links = {(a, b) for a, b, *_ in built["drug_links"]}
    sbp, hba = B + "SystolicBloodPressure", B + "HbA1c"
    # ophthalmic beta blockers are not Approved for hypertension, so the class estimate does not reach them
    assert ("Atenolol", sbp) in links and ("Timolol", sbp) not in links and ("Carteolol", sbp) not in links
    # an alpha-2 eye drop filed under (ocular) hypertension gets nothing: no class of it was sourced
    assert ("Brimonidine", sbp) not in links
    # the abstract's own exceptions are honoured
    assert ("Sitagliptin", hba) in links and classes["DPP-4 inhibitors"]["exclude"]["Alogliptin"]
    assert ("Dulaglutide", sbp) not in links and ("Albiglutide", B + "BodyMassIndex") not in links
    assert ("Liraglutide", sbp) in links and ("Exenatide", B + "BodyMassIndex") in links
    # a class with no single target gene is named by its ATC subgroup
    assert classes["sulfonylureas"]["atc_prefix"] == "A10BB" and ("Glimepiride", hba) in links
    # a compound's own record wins over its class's
    by_pair = {(a, b): ref for a, b, *_, ref, _t in built["drug_links"]}
    assert "PMID:9135927" in by_pair[("Glyburide", hba)] and "class estimate" not in by_pair[("Glyburide", hba)]
    assert "class estimate (sulfonylureas)" in by_pair[("Glimepiride", hba)]
    stale = {**SNAP, "drug_classes": [{**classes["loop diuretics"], "members": ["Furosemide"]}]}
    with pytest.raises(ValueError, match="frozen member list differs"):
        brl.assemble(stale, PATHWAYS, kb, CONF)


def test_links_from_one_trial_carry_one_evidence_id():
    ids = _ids()
    risks = _ids(REPO / "atlas_compounds_risks.metta")
    # SCALE: the 56-week weight report and the 3-year diabetes report that grades liraglutide's indication link
    assert ("Liraglutide", B + "BodyMassIndex", "PMID:28237263") in ids and ("Liraglutide", "DiabetesMellitus", "PMID:28237263") in risks
    # the fracture trials state the bone-density gain in the same abstract as the fracture result
    for comp, pmid in (("Raloxifene", "10517716"), ("Teriparatide", "11346808"), ("RisedronicAcid", "10527181"),
                       ("ZoledronicAcidAnhydrous", "17476007")):
        assert (comp, B + "BoneMineralDensity", f"PMID:{pmid}") in ids, comp
        assert any(c == comp and sid == f"PMID:{pmid}" for c, _, sid in risks), comp


# ── on the real knowledge base ──────────────────────────────────────────────────

def _rank(disease: str, group: str, window: str, **kw) -> dict:
    return ar.rank_atlas(ar.AtlasRequest(disease, group[-1], (group,), window, **kw))


def _item(r: dict, name: str):
    return next((it for it in r["items"] if it["name"] == name), None)


def _through(item, node: str) -> list[dict]:
    return [ro for ro in (item or {}).get("routes", ()) if node in ro["nodes"][1:-1]]


@real_kb
def test_the_pc_rows_decide_which_stroke_routes_count():
    """PC1M early lists hypertension and hypercholesterolemia; PC19M early lists neither (diabetes, coronary disease)."""
    one, other = _rank("Stroke", "PC1M", "early"), _rank("Stroke", "PC19M", "early")
    assert one["engine"]["complete"] and other["engine"]["complete"] and not one["engine"]["warnings"]
    assert {B + "SystolicBloodPressure", B + "LDLCholesterol"} <= set(one["relevant_biomarkers"])
    assert not {B + "SystolicBloodPressure", B + "LDLCholesterol"} & set(other["relevant_biomarkers"])
    # inclisiran has no stroke evidence of its own: it is ranked where the row lists the condition its marker defines
    inc = _item(one, "Inclisiran")
    assert inc and inc["section"] == "investigational" and inc["evidence_kinds"] == ["biomarker"] and inc["score"] > 0.1
    assert _through(inc, B + "LDLCholesterol")[0]["nodes"][-1] == "Stroke"
    assert _item(other, "Inclisiran") is None
    # an approved drug keeps its approval's value: the weaker surrogate route never lowers a side below its best route
    assert _item(other, "Ramipril") is None  # generic blood-pressure label is not a stroke indication
    statin1, statin2 = _item(one, "Atorvastatin"), _item(other, "Atorvastatin")
    assert _through(statin1, B + "LDLCholesterol") and not _through(statin2, B + "LDLCholesterol")
    assert statin1["score"] == pytest.approx(statin2["score"]) == pytest.approx(0.37875235)
    # so the two answers differ, where before this layer a stroke request gave one answer whatever the PC group
    s1 = {it["name"]: it["score"] for it in one["items"]}
    s2 = {it["name"]: it["score"] for it in other["items"]}
    assert s1 != s2


@real_kb
def test_a_route_through_bone_mineral_density_is_protective_and_says_so():
    r = _rank("HipFracture", "PC2F", "late")          # the row lists osteoporosis, the condition the marker defines
    assert B + "BoneMineralDensity" in r["relevant_biomarkers"]
    item = _item(r, "Denosumab")
    (route,) = _through(item, B + "BoneMineralDensity")
    assert route["sign"] == "Neg" and route["kind"] == "biomarker"       # Pos (raises the marker) x Neg (the marker protects)
    assert [e["sign"] for e in route["evidence"]] == ["Pos", "Neg"]
    assert route["strength"] == pytest.approx(0.25)
    text = " ".join(item["explanation"]["bullets"])
    assert "higher bone mineral density lowers the risk of" in text and "raises the risk of" not in text
    # the fracture trial's own bone-density report is not a second piece of evidence
    zol = _item(r, "ZoledronicAcidAnhydrous")
    assert all(ro["combined"] is False for ro in _through(zol, B + "BoneMineralDensity"))
    assert zol["score"] > item["score"]               # the hip-fracture trial still orders the list


@real_kb
def test_a_measured_harm_outweighs_the_surrogate_route():
    """Semaglutide lowers HbA1c, and glycaemia raises diabetic retinopathy (Mendelian randomization); SUSTAIN-6 measured
    retinopathy complications and found more of them. The harm is its own link, so the score is negative."""
    rows = [(g, w) for g, w in (("PC1M", "early"), ("PC5M", "early"), ("PC6M", "early"), ("PC1F", "early"), ("PC2F", "early"))]
    seen = False
    for group, window in rows:
        try:
            r = _rank("DiabeticRetinopathy", group, window)
        except ar.AtlasError:
            continue
        sema = _item(r, "Semaglutide")
        assert sema is not None and sema["harmful"]["value"] == pytest.approx(0.35) and sema["score"] < 0
        if B + "HbA1c" in r["relevant_biomarkers"]:
            seen = True
            assert _through(sema, B + "HbA1c") and sema["protective"]["value"] < sema["harmful"]["value"]
    assert seen, "no tested row lists diabetes mellitus"


@real_kb
def test_a_neutral_outcome_trial_halves_the_surrogate_route_at_the_root_and_is_not_seen_at_a_subtype():
    """Sitagliptin takes the DPP-4 class's HbA1c link, and glycaemia raises coronary disease; TECOS measured cardiovascular
    events and found no difference. At the cardiovascular root the null revises the route down. A request for a subtype
    does not see a null filed at the parent: a known limit of the read-out (CONTRACT.md), pinned here so that a decision
    about it shows up as a change of this test."""
    root = _rank("Cardiovascular disease including congestive cardiac failure", "PC1M", "early")
    sita = _item(root, "Sitagliptin")
    assert sita["section"] == "investigational" and sita["evidence_kinds"] == ["human_null", "biomarker"]
    assert sita["protective"]["supportive_value"] == pytest.approx(0.143438, abs=1e-5)
    assert sita["score"] == pytest.approx(0.0719, abs=1e-4)
    assert [(n["pmid"], n["applied"]) for n in sita["human_nulls"]] == [("26052984", True)]
    assert "no-effect finding" in sita["explanation"]["summary"]
    # insulin glargine has no biomarker link: nothing to revise, and the answer says a null is not an absence
    glargine = next(n for n in root["not_scored"] if n["name"] == "InsulinGlargine")
    assert "no-effect finding (PMID 22686416)" in glargine["reason"]
    # the 58 candidates of the cardiovascular file are untouched by the five additions
    assert _item(root, "Rosuvastatin")["score"] == pytest.approx(0.619, abs=1e-3)
    from core.atlas_sources import Fetcher
    req = ar.AtlasRequest("Ischemic heart disease", "M", ("PC19M",), "early", candidates=("sitagliptin",), audit=True)
    chd = ar.rank_atlas(req, fetcher=Fetcher("off"))
    assert _item(chd, "Sitagliptin")["human_nulls"] == [] and _item(chd, "Sitagliptin")["score"] == pytest.approx(0.143438, abs=1e-5)


@real_kb
def test_an_antiplatelets_mechanistic_route_needs_the_smoking_row():
    """Clopidogrel -> P2RY12 -> platelet aggregation -> vascular aging (smoking-related) -> peripheral arterial disease."""
    smoking = _rank("PeripheralArterialDisease", "PC31M", "early")
    assert "Mech_VascularAgingSmokingRelated" in smoking["relevant_mechanisms"]
    clo = _item(smoking, "Clopidogrel")
    routes = [ro for ro in clo["routes"] if ro["kind"] == "mechanistic"]
    assert routes and routes[0]["nodes"] == ["Clopidogrel", "Gene_P2RY12", "Pathway_PlateletAggregation",
                                              "Mech_VascularAgingSmokingRelated", "PeripheralArterialDisease"]
    assert routes[0]["sign"] == "Neg" and "mechanistic" in clo["evidence_kinds"]
    assert clo["score"] == pytest.approx(clo["protective"]["best_route"]["value"])     # a 4-link route does not move an approval
    other = [g for g in ("PC6M", "PC1M", "PC2M") if g != "PC31M"]
    for group in other:
        try:
            r = _rank("PeripheralArterialDisease", group, "early")
        except ar.AtlasError:
            continue
        if "Mech_VascularAgingSmokingRelated" not in r["relevant_mechanisms"]:
            assert not [ro for ro in _item(r, "Clopidogrel")["routes"] if ro["kind"] == "mechanistic"]
            return
    pytest.skip("every tested row names smoking-related vascular ageing")


@real_kb
def test_an_audited_compound_outside_the_pool_is_scored_through_the_layers():
    """ALIS's own candidates arrive as free text in audit mode. A statin is not in the stroke pool's investigational part; a
    TNF inhibitor is not in the kidney pool. Each is scored from what the layers hold, and only where the PC row makes the
    node relevant."""
    from core.atlas_sources import Fetcher
    req = ar.AtlasRequest("Chronic kidney disease", "M", ("PC1M",), "late", candidates=("adalimumab", "orlistat"), audit=True)
    r = ar.rank_atlas(req, fetcher=Fetcher("off"))
    ada = _item(r, "Adalimumab")
    assert ada and [ro["nodes"][1:-1] for ro in ada["routes"]] == [["Gene_TNF", "Pathway_NFKBSignaling", "Mech_Inflammation"]]
    assert ada["routes"][0]["sign"] == "Neg" and 0 < ada["score"] < 0.05           # a hypothesis, weighted as one
    orl = _item(r, "Orlistat")
    assert orl and _through(orl, B + "BodyMassIndex") and orl["score"] == pytest.approx(0.118125)
    verdicts = {c["input"]: c for c in r["audit"]["candidates"]}
    assert verdicts["adalimumab"]["status"] == verdicts["orlistat"]["status"] == "scored"
    assert verdicts["adalimumab"]["origin"] == "kb"
