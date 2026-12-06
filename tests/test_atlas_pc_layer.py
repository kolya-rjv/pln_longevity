"""Atlas workstream A: the LinAge2 PC layer and the pathway layer (docs/atlas_pln/CONTRACT.md).

What is under test:

* the shared naming rule (`term_symbol`; workstream B uses the same rule, so its examples are pinned here);
* the build is offline and deterministic, and the committed .metta files are what it writes;
* every Effect atom has its EffectSource on the next line, with a tier whose confidence (epistemic_calibration.metta)
  is the Effect's confidence; the strength is the existing `effect->strength` rule; no confidence of 1.0;
* every Mech_ / Pathway_ symbol follows the rule; every CVD-listing PC row's mechanisms resolve to a pathway or are
  listed as unmapped; every CVD-relevant mechanism and each of its pathways has a signed link or a stated refusal;
* the files parse and load on the real PeTTa (skipped where PeTTa is not installed) and answer the facts;
* the atlas files are in no existing stack (`_INFERENCE_STACK`, DrugAge, CellAge, NHANES, LinAge2).

No test calls a model or the network.

    pytest tests/test_atlas_pc_layer.py -q
"""
from __future__ import annotations

import ast
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
PLN_CHAT = REPO / "pln_chat"
if str(PLN_CHAT) not in sys.path:
    sys.path.insert(0, str(PLN_CHAT))

_spec = importlib.util.spec_from_file_location("build_pc_layer", REPO / "scripts" / "atlas" / "build_pc_layer.py")
bpl = importlib.util.module_from_spec(_spec)
sys.modules["build_pc_layer"] = bpl
_spec.loader.exec_module(bpl)

from core.metta_runtime import PettaRuntime, read_tier_table, split_top_level_forms  # noqa: E402

PC_METTA = REPO / "atlas_linage2_pc.metta"
PW_METTA = REPO / "atlas_pathways.metta"
ATLAS_FILES = ("atlas_linage2_pc.metta", "atlas_pathways.metta")
PC, PW = bpl.load_snapshots()
TIERS = bpl.tier_table()

EFFECT_RE = re.compile(r"^\(Effect (\S+) (\S+) (Pos|Neg) \(stv ([0-9.]+) ([0-9.]+)\)\)$")
SOURCE_RE = re.compile(r'^\(EffectSource (\S+) (\S+) (\S+) "([^"]+)" (\S+)\)$')


def _lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def _code(path: Path) -> str:
    return "\n".join(line.split(";")[0] for line in _lines(path))


# ═══════════════════════════════ the naming rule ═══════════════════════════════

@pytest.mark.parametrize("prefix, term, expected", [
    ("Pathway", "mTOR signaling", "Pathway_MTORSignaling"),
    ("Mech", "Vascular aging", "Mech_VascularAging"),
    ("Mech", "Vascular aging (smoking-related)", "Mech_VascularAgingSmokingRelated"),
    ("Mech", "Cardiac disease-related", "Mech_CardiacDiseaseRelated"),
    ("Pathway", "NF-kB signaling", "Pathway_NFKBSignaling"),
    ("Pathway", "senescence-associated secretory phenotype", "Pathway_SenescenceAssociatedSecretoryPhenotype"),
    ("Pathway", "DNA damage response", "Pathway_DNADamageResponse"),
    ("Pathway", "renin-angiotensin system", "Pathway_ReninAngiotensinSystem"),
    ("Lifestyle", "Increase exercise", "Lifestyle_IncreaseExercise"),
    ("Pathway", "  leading  and trailing  ", "Pathway_LeadingAndTrailing"),
])
def test_naming_rule(prefix, term, expected):
    assert bpl.term_symbol(prefix, term) == expected


def test_naming_rule_keeps_the_rest_of_each_token():
    # the first character is upper-cased; nothing else changes case
    assert bpl.pathway_symbol("cAMP signalling") == "Pathway_CAMPSignalling"
    assert bpl.mech_symbol("x-ray IL6") == "Mech_XRayIL6"


def test_naming_rule_refuses_an_empty_term():
    with pytest.raises(ValueError):
        bpl.term_symbol("Mech", " -() ")


# ═══════════════════════════════ build ═══════════════════════════════

def test_build_is_deterministic_and_committed():
    first, second = bpl.build(), bpl.build()
    assert first == second
    for path, text in first.items():
        assert path.read_text(encoding="utf-8") == text, f"{path.name} is stale: run scripts/atlas/build_pc_layer.py"


def test_check_flag_passes_on_the_committed_files():
    assert bpl.main(["--check"]) == 0


def test_files_are_balanced_forms_with_no_stray_text():
    for path in (PC_METTA, PW_METTA):
        text = path.read_text(encoding="utf-8")
        spans = split_top_level_forms(text)
        assert spans
        rest = text
        for start, end in reversed(spans):
            rest = rest[:start] + rest[end:]
        leftover = "\n".join(line.split(";")[0] for line in rest.splitlines()).strip()
        assert leftover == "", f"{path.name}: text outside forms: {leftover[:80]!r}"
        assert text.count("(") == text.count(")")


def test_snapshots_carry_their_source():
    for snap in (PC, PW):
        src = snap["metadata"]["source"]
        assert src["commit"] == "2b492e4" and src["retrieved"] and src["url"].startswith("https://")
        assert src["query"].startswith("curl -sL ")
    v = PC["metadata"]["verification"]
    assert v["verified_against_main_text"] and v["not_verifiable"]


def test_snapshot_reader_never_executes(tmp_path):
    bad = tmp_path / "evil.py"
    bad.write_text("X = 1\nimport os\n", encoding="utf-8")
    with pytest.raises(ValueError):
        bpl.read_python_literals(bad)
    ok = tmp_path / "ok.py"
    ok.write_text('"""doc"""\n_A = {"k": [1]}\nB: dict = {"a": [_A]}\n', encoding="utf-8")
    assert bpl.read_python_literals(ok)["B"] == {"a": [{"k": [1]}]}


# ═══════════════════════════════ truth values ═══════════════════════════════

def _effect_pairs() -> list[tuple[re.Match, re.Match]]:
    lines = _lines(PW_METTA) + _lines(PC_METTA)
    pairs = []
    for i, line in enumerate(lines):
        if line.startswith("(Effect "):
            m = EFFECT_RE.match(line)
            assert m, f"Effect not on one line in the contract form: {line}"
            s = SOURCE_RE.match(lines[i + 1]) if i + 1 < len(lines) else None
            assert s, f"no EffectSource on the line after: {line}"
            pairs.append((m, s))
    return pairs


def test_every_effect_has_its_source_on_the_next_line():
    pairs = _effect_pairs()
    assert len(pairs) == len(PW["signed_links"]) > 0
    for e, s in pairs:
        assert (e.group(1), e.group(2)) == (s.group(1), s.group(2))
        assert s.group(3) in bpl.SOURCE_KINDS
        assert re.fullmatch(r"PMID:[0-9]+", s.group(4))


def test_confidence_is_the_tier_of_the_source():
    for e, s in _effect_pairs():
        tier = s.group(5)
        assert tier in TIERS, tier
        assert float(e.group(5)) == pytest.approx(TIERS[tier], abs=1e-9)


def test_strength_is_the_existing_rule():
    by_pair = {(l["from"], l["to"]): l for l in PW["signed_links"]}
    for e, _ in _effect_pairs():
        link = by_pair[(e.group(1), e.group(2))]
        assert float(e.group(4)) == pytest.approx(bpl.link_strength(link), abs=1e-9)
        assert link["sign"] == e.group(3)


def test_the_strength_rule_reads_only_per_unit_ratios():
    """evidence_calibration.metta documents effect->strength for a per-unit HR; any other cited size gets the floor."""
    floor = bpl.effect_to_strength(1.0)
    for link in PW["signed_links"]:
        size = link.get("effect_size")
        if size is None:
            continue
        assert size["scale"] in bpl.EFFECT_SCALES, link["from"]
        if size["scale"] != "per_unit":
            assert bpl.link_strength(link) == floor, link["from"]
    big = {"from": "A", "to": "B", "effect_size": {"metric": "relative_risk", "value": 2.35, "scale": "categorical"}}
    assert bpl.link_strength(big) == floor
    big["effect_size"]["scale"] = "per_unit"
    assert bpl.link_strength(big) == pytest.approx(0.70)
    big["effect_size"].pop("scale")
    with pytest.raises(ValueError):
        bpl.link_strength(big)
    vasc = next(l for l in PW["signed_links"] if (l["from"], l["to"]) == ("Mech_VascularAging", "CardiovascularDisease"))
    assert vasc["effect_size"]["scale"] == "per_unit" and bpl.link_strength(vasc) == pytest.approx(0.60)


def test_each_mechanism_node_means_one_thing_on_both_sides():
    """Review findings: a node's incoming links must not borrow a meaning its outgoing link is not cited for."""
    signed = {(l["from"], l["to"]) for l in PW["signed_links"]}
    refused = {(r["from"], r["to"]) for r in PW["refused_links"]}
    # Metabolic aging is the metabolic-syndrome axis (Mottillo); the geroscience mTOR link is refused, like insulin
    assert ("Pathway_MTORSignaling", "Mech_MetabolicAging") in refused
    assert not any(b == "Mech_MetabolicAging" for _, b in signed)
    # NO signalling has a harmful NOS2 arm in its own source; stiffness is a readout of vascular ageing
    for pair in (("Pathway_NitricOxideSignaling", "Mech_VascularAging"),
                 ("Pathway_ArterialStiffness", "Mech_VascularAging"),
                 ("Pathway_ArterialStiffness", "Mech_VascularAgingSmokingRelated")):
        assert pair in refused and pair not in signed
    warned = {w["pathway"] for w in PW["term_id_warnings"]}
    assert {"Pathway_NitricOxideSignaling", "Pathway_ArterialStiffness", "Pathway_EndothelialFunction"} <= warned
    # the definitional refusal stays, and its dead end is written down
    cardiac = next(r for r in PW["refused_links"] if r["from"] == "Mech_CardiacDiseaseRelated")
    assert {d.split(" -> ")[0] for d in cardiac["dead_end"]} == \
        {a for a, b in signed if b == "Mech_CardiacDiseaseRelated"}


def test_no_supporting_quote_is_padding():
    for link in PW["signed_links"]:
        for s in link.get("supporting", []):
            assert s["pmid"] in PW["sources"] and len(s["quote"].split()) >= 6, (link["from"], s["pmid"])


def test_complications_are_not_subtypes_and_vaccination_is_not_lifestyle():
    code = _code(PC_METTA)
    assert "(Inheritance DiabeticComplications DiabetesMellitus)" not in code
    assert "(ComplicationOf DiabeticComplications DiabetesMellitus)" in code
    assert "Lifestyle_ConsiderAgeAppropriateVaccinations" not in code
    assert re.search(r"^\(PCPreventiveCare PC1M EarlyWindow Preventive_ConsiderAgeAppropriateVaccinations\)$", code, re.M)
    assert "the table gives no window" not in PC_METTA.read_text(encoding="utf-8")


def test_no_confidence_of_one_anywhere_in_the_atlas_files():
    for path in (PC_METTA, PW_METTA):
        for m in re.finditer(r"\(stv\s+([0-9.]+)\s+([0-9.]+)\)", _code(path)):
            assert 0.0 < float(m.group(1)) < 1.0 and 0.0 < float(m.group(2)) < 1.0, m.group(0)
    assert all(t != "RCT_Human" for t in (l["evidence_category"] for l in PW["signed_links"]))


def test_tier_table_reader_agrees_with_the_runtime_adapter():
    text = (REPO / "epistemic_calibration.metta").read_text(encoding="utf-8")
    assert {k: float(v) for k, v in read_tier_table(text).items()} == TIERS
    assert TIERS["MechanisticReview"] == pytest.approx(0.55)
    assert TIERS["AnimalStudies_Single"] < TIERS["MechanisticReview"] < TIERS["Epidemiological"]


def test_tier_policy_follows_the_kind_of_source():
    # CohortStudy (one prospective cohort) came with the per-area links of 2026-12-06
    kind_tier = {"ReviewArticle": "MechanisticReview", "MetaAnalysis": "Epidemiological", "CohortStudy": "Epidemiological",
                 "RandomizedTrial": "SingleHumanTrial"}
    assert kind_tier == bpl.SOURCE_TIER
    for link in PW["signed_links"]:
        assert link["evidence_category"] == kind_tier[link["source_kind"]], link["from"]


def test_every_signed_link_has_a_quoted_pubmed_source():
    for link in PW["signed_links"]:
        assert link["pmid"] in PW["sources"]
        assert link["quote"].strip() and len(link["quote"].split()) <= 40
        assert link["doi"] == PW["sources"][link["pmid"]]["doi"]
    for r in PW["refused_links"]:
        assert r["reason"].strip() and r["reason_short"].strip()
        assert all(p in PW["sources"] for p in r["pmids"])


def test_no_pair_is_both_signed_and_refused():
    signed = {(l["from"], l["to"]) for l in PW["signed_links"]}
    refused = {(r["from"], r["to"]) for r in PW["refused_links"]}
    assert not signed & refused
    assert len(signed) == len(PW["signed_links"])


# ═══════════════════════════════ names and coverage ═══════════════════════════════

def _all_mech_terms() -> set[str]:
    terms = set(PW["mapping"])
    for r in PC["rows"]:
        terms |= {m for m in r["mechanisms"] if m not in PC["unmapped_mechanisms"]}
    return terms


def test_mechanism_and_pathway_symbols_follow_the_rule():
    mech_ok = {bpl.mech_symbol(t) for t in _all_mech_terms()}
    path_ok = {bpl.pathway_symbol(row["pathway"]) for rows in PW["mapping"].values() for row in rows}
    text = _code(PC_METTA) + "\n" + _code(PW_METTA)
    mechs = set(re.findall(r"\bMech_[A-Za-z0-9]+", text))
    paths = set(re.findall(r"\bPathway_[A-Za-z0-9]+", text))
    assert mechs and mechs <= mech_ok, mechs - mech_ok
    assert paths and paths == path_ok, paths ^ path_ok
    for s in mechs | paths:
        assert re.fullmatch(r"(Mech|Pathway)_[A-Z][A-Za-z0-9]*", s), s


def test_every_symbol_is_plain_camel_case():
    text = _code(PC_METTA) + "\n" + _code(PW_METTA)
    text = re.sub(r'"[^"]*"', "", text)
    for tok in re.findall(r"[^\s()]+", text):
        if tok in (":", "->") or re.fullmatch(r"[0-9.]+", tok):
            continue
        assert re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", tok), tok


def test_pc_group_names_and_windows():
    for r in PC["rows"]:
        assert re.fullmatch(r"PC[1-9][0-9]*[MF]", r["pc_group"])
        assert r["risk_window"] in bpl.WINDOW_SYMBOL
    rows = {(r["pc_group"], r["risk_window"]) for r in PC["rows"]}
    assert len(rows) == len(PC["rows"]) == 56
    code = _code(PC_METTA)
    assert len(re.findall(r"^\(PCGroupWindow ", code, re.M)) == 56


def test_every_free_text_is_mapped():
    for r in PC["rows"]:
        for t in r["diseases"]:
            e = PC["disease_map"][t]
            assert e.get("diseases") or e.get("factors"), t
        for t in r["causes_of_death"]:
            assert t in PC["cause_of_death_map"], t
        for t in r["interventions"]:
            bpl.intervention_symbol(PC, t)


def test_cvd_listing_rows_resolve_to_pathways_or_are_unmapped():
    rows = bpl.cvd_rows(PC)
    assert rows
    assert {("PC1M", "early"), ("PC31M", "early"), ("PC1F", "late"), ("PC33M", "unspecified")} <= \
        {(r["pc_group"], r["risk_window"]) for r in rows}
    for r in rows:
        for m in r["mechanisms"]:
            assert m in PC["unmapped_mechanisms"] or PW["mapping"].get(m), (r["pc_group"], m)


def test_the_alis_risk_area_string_is_a_cvd_disease():
    entry = PC["disease_map"][PC["metadata"]["cvd_scope"]["alis_risk_area_string"]]
    assert "CardiovascularDisease" in entry["diseases"]
    for sub in ("CoronaryHeartDisease", "CongestiveHeartFailure", "Angina", "AcuteMyocardialInfarction"):
        assert bpl.is_cardiovascular(PC, sub)
    assert not bpl.is_cardiovascular(PC, "Stroke") and not bpl.is_cardiovascular(PC, "Hypertension")
    # the exclusion is by scope (separate ALIS risk areas), and the notes say where the table heads them under CVD
    for name in ("Stroke", "Hypertension"):
        assert "separate ALIS risk area" in PC["disease_map"][name]["note"]
        assert "Cardiovascular disease" in PC["disease_map"][name]["note"]


def test_every_cvd_mechanism_and_its_pathways_are_signed_or_refused():
    decided = {(l["from"], l["to"]) for l in PW["signed_links"]} | {(r["from"], r["to"]) for r in PW["refused_links"]}
    for term in bpl.cvd_mechanism_terms(PC):
        mech = bpl.mech_symbol(term)
        assert (mech, "CardiovascularDisease") in decided, term
        for row in PW["mapping"][term]:
            assert (bpl.pathway_symbol(row["pathway"]), mech) in decided, (row["pathway"], term)


def _co_listed() -> set[tuple[str, str]]:
    """(mechanism symbol, disease symbol) for every pair one PC row lists together: the disease as an associated disease or
    as a cause of death."""
    out: set[tuple[str, str]] = set()
    for r in PC["rows"]:
        diseases = {s for t in r["diseases"] for s in PC["disease_map"][t].get("diseases", [])}
        diseases |= {PC["cause_of_death_map"][t] for t in r["causes_of_death"] if PC["cause_of_death_map"][t]}
        for m in r["mechanisms"]:
            if m not in PC["unmapped_mechanisms"]:
                out |= {(bpl.mech_symbol(m), d) for d in diseases}
    return out


def test_signed_links_stay_in_their_scope():
    """The links of the cardiovascular build (no `added`) stay where they were: the mechanisms of the cardiovascular rows,
    to CardiovascularDisease. A link of the per-area build (2026-12-06, `added`) joins a pathway to a mechanism ALIS maps it
    to, or a mechanism to a disease that a PC row lists with it; a co-listing alone signs nothing (each has its source)."""
    cvd_mechs = {bpl.mech_symbol(t) for t in bpl.cvd_mechanism_terms(PC)}
    mapped = {(bpl.pathway_symbol(row["pathway"]), bpl.mech_symbol(term)) for term, rows in PW["mapping"].items() for row in rows}
    co_listed = _co_listed()
    seen_added = False
    for link in PW["signed_links"]:
        pair = (link["from"], link["to"])
        if link.get("added"):
            seen_added = True
            assert pair in (mapped if link["from"].startswith("Pathway_") else co_listed), pair
            assert link["to"] != "CardiovascularDisease", pair
            assert link["verified"]["ok"] is True and link["verified"]["date"] >= link["added"], pair
        else:
            assert not seen_added, "the cardiovascular-scope links come first"
            if link["from"].startswith("Pathway_"):
                assert link["to"] in cvd_mechs
            else:
                assert link["from"] in cvd_mechs and link["to"] == "CardiovascularDisease"
    assert seen_added


def test_every_co_listed_mechanism_and_risk_area_is_signed_or_refused():
    """Since 2026-12-06 every pair of a mechanism and a disease that one PC row lists together has a decision: a signed
    link, or a refusal with its reason (definitional, reverse, confounded, contradicted by a randomized trial, no source).
    And every mapped pathway of every mechanism has one too."""
    decided = {(l["from"], l["to"]) for l in PW["signed_links"]} | {(r["from"], r["to"]) for r in PW["refused_links"]}
    missing = sorted(_co_listed() - decided)
    assert not missing, missing
    for term, rows in PW["mapping"].items():
        for row in rows:
            assert (bpl.pathway_symbol(row["pathway"]), bpl.mech_symbol(term)) in decided, (row["pathway"], term)
    # a refusal the coordinating session made against a sourcing proposal says so, and names what contradicts the link
    overruled = [r for r in PW["refused_links"] if r.get("decided_by")]
    assert len(overruled) == 17 and all(r["pmids"] and r["reason"].strip() for r in overruled)
    by_pair = {(r["from"], r["to"]): r for r in PW["refused_links"]}
    for pair, pmid in ((("Mech_Inflammation", "DiabetesMellitus"), "29544870"), (("Mech_Inflammation", "Hypertension"), "31884854"),
                       (("Mech_Inflammation", "CongestiveHeartFailure"), "12796126")):
        assert pmid in by_pair[pair]["pmids"], pair       # the randomized trial that was null or harmful


def test_a_per_unit_odds_ratio_does_not_grade_a_link():
    """The strength rule is documented for a hazard ratio or relative risk per unit of the exposure; an odds ratio is
    recorded and the link keeps the floor."""
    link = next(l for l in PW["signed_links"] if (l["from"], l["to"]) == ("Mech_Inflammation", "ChronicKidneyDisease"))
    assert link["effect_size"]["metric"] == "odds_ratio" and link["effect_size"]["scale"] == "per_unit"
    assert bpl.link_strength(link) == 0.50
    stroke = next(l for l in PW["signed_links"] if (l["from"], l["to"]) == ("Mech_VascularAging", "Stroke"))
    assert stroke["effect_size"]["metric"] == "hazard_ratio" and bpl.link_strength(stroke) == 0.60


# ═══════════════════════════════ stacks ═══════════════════════════════

def _literal_list(path: Path, name: str) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        target = node.target if isinstance(node, ast.AnnAssign) else (node.targets[0] if isinstance(node, ast.Assign) else None)
        if isinstance(target, ast.Name) and target.id == name:
            return list(ast.literal_eval(node.value))
    raise AssertionError(f"{name} not found in {path}")


def test_atlas_files_join_no_existing_stack():
    for mod in ("api.py", "app.py"):
        stack = _literal_list(PLN_CHAT / mod, "_INFERENCE_STACK")
        assert not set(ATLAS_FILES) & set(stack)
    from core import pln_runner
    for name in ("DRUGAGE_STACK", "CELLAGE_STACK", "NHANES_PATIENT_STACK", "LINAGE2_PATIENT_STACK"):
        names = {Path(p).name for p in getattr(pln_runner, name)}
        assert not set(ATLAS_FILES) & names, name
    for name in ("PATIENT_STACK_EXCLUDED", "GENERIC_STACK_EXCLUDED"):
        assert not set(ATLAS_FILES) & set(getattr(pln_runner, name))


# ═══════════════════════════════ the real PeTTa ═══════════════════════════════

def _real_petta_available() -> bool:
    try:
        rt = PettaRuntime()
        return rt.available() and rt.run_program("", ["!(+ 1 2)"]) == [["3"]]
    except Exception:
        return False


REAL_PETTA = _real_petta_available()
requires_petta = pytest.mark.skipif(not REAL_PETTA, reason="PeTTa is not installed here")

STACK = ["system_types.metta", "logical_predicates.metta", "epistemic_calibration.metta",
         "evidence_calibration.metta", *ATLAS_FILES]


def _kb() -> str:
    return "\n".join((REPO / f).read_text(encoding="utf-8") for f in STACK)


@pytest.mark.petta
@requires_petta
def test_loads_and_answers_on_petta():
    rt = PettaRuntime()
    out = rt.run_program(_kb(), [
        "!(collapse (match &self (PCMechanism PC1M EarlyWindow $m) $m))",
        "!(collapse (match &self (Effect $a $b $s $tv) $a))",
        "!(collapse (match &self (EffectSource $a $b $k $r $t) $t))",
        "!(collapse (match &self (Inheritance Angina $p) $p))",
        "!(collapse (match &self (MechanismPathway Mech_VascularAging $p $r) $p))",
        "!(evidence-confidence MechanisticReview)",
        "!(collapse (match &self (PCGroupWindow $g $w) $g))",
        "!(collapse (match &self (Effect Mech_Inflammation CardiovascularDisease $s (stv $x $c)) ($s $x $c)))",
        "!(collapse (match &self (LifestyleText Lifestyle_QuitSmoking $t) $t))",
    ])
    mechs = out[0][0]
    for m in ("Mech_VascularAging", "Mech_MetabolicAging", "Mech_Inflammation", "Mech_Neurodegeneration"):
        assert m in mechs
    assert out[1][0].count("Pathway_") + out[1][0].count("Mech_") == len(PW["signed_links"])
    assert out[2][0].count("MechanisticReview") == sum(l["evidence_category"] == "MechanisticReview" for l in PW["signed_links"])
    assert "CoronaryHeartDisease" in out[3][0]
    assert out[4][0].count("Pathway_") == 4
    assert float(out[5][0]) == pytest.approx(0.55)
    assert out[6][0].count("PC") == 56
    # CANTOS is a treatment contrast, not a per-unit ratio: the rule's floor, at the single-trial tier
    assert out[7][0].replace(" ", "") in ("((Pos0.50.7))", "((Pos0.500.70))")
    assert out[8][0] == '("Quit smoking")'


@pytest.mark.petta
@requires_petta
@pytest.mark.parametrize("ratio", [0.9, 1.0, 1.1, 1.18, 1.5, 2.26, 2.35])
def test_python_strength_rule_is_the_metta_rule(ratio):
    rt = PettaRuntime()
    (got,), = rt.run_program(_kb(), [f'!(effect->strength "hazard_ratio" {ratio})'])
    assert float(got) == pytest.approx(bpl.effect_to_strength(ratio))
