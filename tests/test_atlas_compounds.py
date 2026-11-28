"""Atlas workstream B: the cardiovascular-disease candidate pool and compound-side evidence (atlas_compounds_cvd.metta).

What is checked, cheapest first:

* the generated file equals a fresh offline build of the committed snapshot (data/atlas/compounds_cvd.json);
* every `Effect` is on one line and is followed on the next line by its `EffectSource`, same endpoints, and the
  confidence is exactly `(evidence-confidence <Category>)` of epistemic_calibration.metta; no confidence is 1.0;
* every sign has a stated source: a ChEMBL action type in the contract's table, a curated Gene -> Pathway role with a
  quote, a phase-4 C14 indication, or a human study in the snapshot with its PMID and quote;
* every candidate is linked or listed as unlinked with a reason; every reported null is a `HumanNull` atom and a
  JSON record D's harness reads;
* pathway symbols follow workstream A's naming rule over the ALIS mapping, and the three pathways whose Reactome id
  does not measure the term carry membership only;
* compound names are the KB's names where the KB has one (`resolve_compounds` over the DrugAge build regenerated
  from the committed zip, as tests/test_drugage_fold.py does);
* the file is in no existing stack (`_INFERENCE_STACK`, pln_runner's stacks) and scans clean for PeTTa's refused forms;
* on the real PeTTa (`-m petta`), the file loads alone and its facts read back.

No test calls a model or the network.

    pytest tests/test_atlas_compounds.py -q
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
import zipfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
PLN_CHAT = REPO / "pln_chat"
if str(PLN_CHAT) not in sys.path:
    sys.path.insert(0, str(PLN_CHAT))

ATLAS = REPO / "atlas_compounds_cvd.metta"
SNAPSHOT = REPO / "data" / "atlas" / "compounds_cvd.json"


def _load_builder():
    spec = importlib.util.spec_from_file_location("build_compounds", REPO / "scripts" / "atlas" / "build_compounds.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["build_compounds"] = mod
    spec.loader.exec_module(mod)
    return mod


B = _load_builder()
TEXT = ATLAS.read_text(encoding="utf-8")
LINES = TEXT.split("\n")
SNAP = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
CONF = B.load_confidences()
ASSEMBLED = B.assemble(SNAP, CONF)

EFFECT_RE = re.compile(r"^\(Effect (\S+) (\S+) (Pos|Neg) \(stv ([0-9.]+) ([0-9.]+)\)\)$")
SOURCE_RE = re.compile(r'^\(EffectSource (\S+) (\S+) (\S+) "([^"]*)" (\S+)\)$')


def _effects():
    out = []
    for i, line in enumerate(LINES):
        if line.startswith("(Effect "):
            m = EFFECT_RE.match(line)
            assert m, f"line {i + 1} is not a one-line Effect: {line}"
            out.append((i, m))
    return out


def _facts(head: str) -> list[str]:
    return [l for l in LINES if l.startswith(f"({head} ")]


# ══════════════════════════════ reproducibility ════════════════════════════════

def test_the_file_is_a_fresh_build_of_the_snapshot():
    assert B.build() == TEXT, "atlas_compounds_cvd.metta is stale: run python scripts/atlas/build_compounds.py"


def test_the_build_is_deterministic_and_offline(monkeypatch):
    import socket

    def _no_net(*a, **k):
        raise AssertionError("the builder tried to open a socket")

    monkeypatch.setattr(socket, "socket", _no_net)
    assert B.build() == B.build()


def test_every_external_fact_in_the_snapshot_names_its_retrieval():
    assert SNAP["retrieved"] == "2026-11-29"
    for name, rec in SNAP["chembl"].items():
        assert rec["queries"], name
    for t, rec in SNAP["targets"].items():
        assert rec["query"].startswith("https://www.ebi.ac.uk/chembl/api/data/target.json"), t
    for mid, rec in SNAP["mesh"].items():
        assert rec["query"].endswith(f"{mid}.json") and rec["tree_numbers"], mid
    for g, rec in SNAP["genes"].items():
        assert rec["query"]["variables"]["e"] == rec["ensembl_id"], g
    for pid, rec in SNAP["reactome_ancestors"].items():
        assert "ReactomePathwaysRelation.txt" in rec["query"] and rec["ancestors"] is not None, pid
    for h in SNAP["human_evidence"]:
        assert h["pmid"] and h["quote"] and h["retrieved"] == "2026-11-29", h
        if h["use"] == "link":
            assert h["query"] and h["title"], h


# ══════════════════════════════ Effect / EffectSource ══════════════════════════

def test_every_effect_is_followed_by_its_source_with_the_tier_confidence():
    effects = _effects()
    assert len(effects) > 50
    for i, m in effects:
        src = SOURCE_RE.match(LINES[i + 1])
        assert src, f"line {i + 2} must be the EffectSource of line {i + 1}"
        assert (src.group(1), src.group(2)) == (m.group(1), m.group(2))
        cat = src.group(5)
        assert cat in CONF, cat
        assert float(m.group(5)) == pytest.approx(CONF[cat], abs=1e-12), (LINES[i], LINES[i + 1])
    assert len(_facts("EffectSource")) == len(effects)


def test_no_confidence_is_one_and_rct_human_is_never_used():
    for _, m in _effects():
        assert float(m.group(5)) < 1.0
        assert 0.0 <= float(m.group(4)) <= 1.0
    assert not [l for l in LINES if not l.startswith(";") and re.search(r"\bRCT_Human\b", l)]


def test_strengths_follow_the_one_rule_per_link_kind():
    for e in ASSEMBLED["effects"]:
        if e["layer"] == "compound_gene":
            assert e["s"] in (B.STRENGTH["compound_gene_direct"], B.STRENGTH["compound_gene_indirect"])
        elif e["layer"] == "gene_pathway":
            assert e["s"] == B.STRENGTH["gene_pathway"]
        else:
            assert e["s"] in (0.5, 0.6, 0.7)
    assert B.hr_strength(None) == 0.5 and B.hr_strength(0.51) == 0.7 and B.hr_strength(0.86) == 0.6
    assert B.hr_strength(0.98) == 0.5 and B.hr_strength(1.6) == 0.7


def test_compound_gene_signs_come_from_the_contract_table():
    assert B.ACTION_SIGN == {"INHIBITOR": "Neg", "ANTAGONIST": "Neg", "BLOCKER": "Neg", "NEGATIVE MODULATOR": "Neg",
                             "AGONIST": "Pos", "ACTIVATOR": "Pos", "POSITIVE MODULATOR": "Pos", "OPENER": "Pos"}
    for e in ASSEMBLED["effects"]:
        if e["layer"] != "compound_gene":
            continue
        chembl_id, action, target, gene = e["ref"].split(":")
        assert B.ACTION_SIGN[action] == e["sign"], e
        assert e["to"] == B.gene_symbol(gene)
        assert e["kind"] == "ChEMBLMechanism"
    # an action type outside the table gives no link and is listed
    nl = {(n["compound"], n["ref"].split(":")[1]) for n in ASSEMBLED["not_linked_mech"]}
    assert ("Inclisiran", "RNAI INHIBITOR") in nl
    assert ("Ticagrelor", "NEGATIVE ALLOSTERIC MODULATOR") in nl       # the table names NEGATIVE MODULATOR only
    assert not [e for e in ASSEMBLED["effects"] if e["from"] == "Inclisiran"]


def test_a_multi_subunit_complex_is_not_counted_once_per_subunit():
    """Metformin's complex I (50 subunits) and colchicine's tubulin give no gene link; the Na/K-ATPase links only its
    curated catalytic alpha subunits."""
    genes = {(e["from"], e["to"]) for e in ASSEMBLED["effects"] if e["layer"] == "compound_gene"}
    assert not [g for f, g in genes if f == "Metformin" and g.startswith("Gene_NDUF")]
    assert not [g for f, g in genes if f == "Colchine"]
    assert {g for f, g in genes if f == "Digoxin"} == {"Gene_ATP1A1", "Gene_ATP1A2", "Gene_ATP1A3", "Gene_ATP1A4"}
    assert ("Metformin", "Gene_GPD2") in genes and ("Atorvastatin", "Gene_HMGCR") in genes


def test_every_signed_gene_pathway_link_has_a_quoted_role_and_a_membership():
    members = {(m["gene"], m["pathway"]) for m in ASSEMBLED["memberships"]}
    roles = {(B.gene_symbol(r["gene"]), r["pathway"]): r for r in SNAP["gene_pathway_roles"]}
    for e in ASSEMBLED["effects"]:
        if e["layer"] != "gene_pathway":
            continue
        assert (e["from"], e["to"]) in members
        r = roles[(e["from"], e["to"])]
        assert r["quote"] and r["source"] in ("UniProtFunction", "Reactome") and r["sign"] == e["sign"]
        assert e["to"] not in B.NO_SIGN_PATHWAYS


def test_the_three_mismeasured_pathways_carry_membership_only():
    signed = {e["to"] for e in ASSEMBLED["effects"] if e["layer"] == "gene_pathway"}
    assert not signed & B.NO_SIGN_PATHWAYS
    assert B.NO_SIGN_PATHWAYS == {"Pathway_OxidativeStress", "Pathway_AirwayInflammation", "Pathway_ArterialStiffness"}


def test_pathway_symbols_follow_workstream_a_naming_over_the_alis_mapping():
    assert B.pathway_symbol("mTOR signaling") == "Pathway_MTORSignaling"
    assert B.pathway_symbol("NF-kB signaling") == "Pathway_NFKBSignaling"
    assert B.pathway_symbol("renin-angiotensin system") == "Pathway_ReninAngiotensinSystem"
    mapped = {B.pathway_symbol(r["pathway"]) for r in SNAP["alis_pathway_mapping"]["rows"]}
    used = {l.split()[2].rstrip(")") for l in _facts("GeneInPathway")}
    assert used and used <= mapped


def test_compound_disease_links_have_a_human_source():
    he = {(h["compound"], f"PMID:{h['pmid']}"): h for h in SNAP["human_evidence"]}
    approved = {a["compound"] for a in ASSEMBLED["approved"]}
    for e in ASSEMBLED["effects"]:
        if e["layer"] != "compound_disease":
            continue
        assert e["to"] == "CardiovascularDisease"
        if e["kind"] == "ChEMBLIndication":
            assert e["from"] in approved and e["sign"] == "Neg"
        else:
            h = he[(e["from"], e["ref"])]
            assert h["use"] == "link" and h["direction"] in ("benefit", "harm")
            assert e["cat"] == h["tier"] == B.DESIGN_CATEGORY[h["design"]]
            # an approved compound's human link is its indication only (its trials would be counted twice)
            assert e["from"] not in approved, e


def test_approved_means_a_phase4_cardiovascular_indication_in_chembl():
    approved = {a["compound"] for a in ASSEMBLED["approved"]}
    assert {"Atorvastatin", "Ramipril", "Metoprolol", "Aspirin", "Empagliflozin", "Sacubitril"} <= approved
    assert not approved & {"Metformin", "Canagliflozin", "Semaglutide", "Colchine", "Inclisiran", "Rapamycin"}
    for a in ASSEMBLED["approved"]:
        assert f"(Approved {a['compound']} CardiovascularDisease)" in LINES
    assert len(_facts("Approved")) == len(approved) == len(_facts("ApprovedSource"))
    assert "FDA" not in "".join(_facts("ApprovedSource"))


# ══════════════════════════════ pool, nulls, unlinked ══════════════════════════

def test_every_candidate_is_linked_or_listed_as_unlinked_with_a_reason():
    names = [c["name"] for c in SNAP["candidates"]]
    assert len(names) == len(set(names))
    assert {f"(CandidateFor CardiovascularDisease {n})" for n in names} == set(_facts("CandidateFor"))
    linked = {m.group(1) for _, m in _effects()}
    unlinked = {l.split()[2]: l for l in _facts("CandidateUnlinked")}
    for n in names:
        assert (n in linked) != (n in unlinked), n
        if n in unlinked:
            assert re.search(r'"[^"]{20,}"\)$', unlinked[n]), unlinked[n]
    parts = {c["part"] for c in SNAP["candidates"]}
    assert parts == {"ApprovedCVDDrug", "Geroprotector", "CardiovascularDrugClass"}


def test_every_reported_null_is_a_human_null_atom_and_a_json_record():
    nulls = [h for h in SNAP["human_evidence"] if h["result"] == "ReportedNull" and h["use"] == "link"]
    assert {(h["compound"], h["pmid"]) for h in nulls} >= {("Metformin", "28770324"), ("Acarbose", "28917545"),
                                                          ("Aspirin", "30221597")}
    for h in nulls:
        assert f'(HumanNull {h["compound"]} CardiovascularDisease "{h["pmid"]}" {h["tier"]})' in LINES
        assert not [e for e in ASSEMBLED["effects"] if e["layer"] == "compound_disease" and e["ref"] == f"PMID:{h['pmid']}"]
    for rec in SNAP["human_nulls"]:
        assert {"compound", "result", "pmid", "outcome"} <= set(rec)
        assert rec["result"] == "ReportedNull" and rec["outcome"] == "CardiovascularDisease"
    assert len(SNAP["human_nulls"]) == len(nulls) == len(_facts("HumanNull"))


def test_a_planned_trial_carries_no_tier_and_no_link():
    planned = [h for h in SNAP["human_evidence"] if h["result"] == "NotYetReported"]
    assert planned and all(h["tier"] is None and h["use"] == "context" for h in planned)


def test_compound_names_resolve_to_the_kb_names(tmp_path_factory):
    """Where the KB (the DrugAge build) has a compound, the candidate carries the KB's name, so the DrugAge fold and the
    lifespan evidence attach. The build is regenerated from the committed zip, as tests/test_drugage_fold.py does."""
    pytest.importorskip("pandas")
    zip_path = REPO / "data" / "drugage" / "dataset.zip"
    if not zip_path.exists():
        pytest.skip("data/drugage/dataset.zip is not here")
    tmp = tmp_path_factory.mktemp("drugage_build_atlas")
    csv_path = tmp / "drugage.csv"
    with zipfile.ZipFile(zip_path) as z:
        csv_path.write_bytes(z.read("drugage.csv"))
    spec = importlib.util.spec_from_file_location("drugage_etl_for_atlas", REPO / "drugage_etl.py")
    etl = importlib.util.module_from_spec(spec)
    sys.modules["drugage_etl_for_atlas"] = etl
    spec.loader.exec_module(etl)
    out = tmp / "drugage_etl.metta"
    etl.generate(csv_path, out)
    from core.drugage_router import resolve_compounds
    from ontology.drugage_selector import load_vocabulary
    vocab = set(load_vocabulary(out))
    checked = 0
    for c in SNAP["candidates"]:
        r = c["kb_resolution"]
        if r is None:
            continue
        got = resolve_compounds([r["query"]], source=out)[0]
        assert got.matched == r["matched"], (c["name"], got)
        if got.matched:
            assert c["name"] == got.matched and c["name"] in vocab, c["name"]
            checked += 1
    assert checked >= 30
    for kb in ("Rapamycin", "Metformin", "N_17alphaestradiol", "Nicotinamide_mononucleotide", "Candesartan_cilexetil"):
        assert kb in {c["name"] for c in SNAP["candidates"]}


# ══════════════════════════════ isolation ═════════════════════════════════════

def test_the_file_joins_no_existing_stack():
    import api
    import app
    from core import pln_runner
    assert ATLAS.name not in api._INFERENCE_STACK and ATLAS.name not in app._INFERENCE_STACK
    for name in dir(pln_runner):
        if name.endswith("STACK") and name != "ATLAS_STACK":
            val = getattr(pln_runner, name)
            if isinstance(val, (list, tuple)):
                assert ATLAS.name not in {Path(str(p)).name for p in val}, name
    assert ATLAS.name not in pln_runner.PATIENT_STACK_EXCLUDED + pln_runner.GENERIC_STACK_EXCLUDED


def test_the_file_scans_clean_for_petta_refused_forms():
    from core.metta_runtime import petta_refused_forms_in_kb
    assert petta_refused_forms_in_kb(TEXT) == []
    assert TEXT.isascii()


# ══════════════════════════════ the real PeTTa ════════════════════════════════

def _real_petta_available() -> bool:
    try:
        from core.metta_runtime import PettaRuntime
        rt = PettaRuntime()
        return rt.available() and rt.run_program("", ["!(+ 1 2)"]) == [["3"]]
    except Exception:
        return False


requires_petta = pytest.mark.skipif(not _real_petta_available(), reason="PeTTa is not installed here")


@pytest.mark.petta
@requires_petta
def test_the_file_loads_on_petta_and_reads_back():
    from core.metta_runtime import PettaRuntime
    out = PettaRuntime().run_program(TEXT, [
        "!(match &self (Effect $a $b $s $tv) $a)",
        "!(match &self (CandidateFor CardiovascularDisease $c) $c)",
        "!(match &self (Effect Atorvastatin Gene_HMGCR $s $tv) ($s $tv))",
        "!(match &self (HumanNull $c CardiovascularDisease $p $t) $c)",
    ], deadline_s=120)
    assert len(out[0]) == len(_effects())
    assert sorted(out[1]) == sorted(c["name"] for c in SNAP["candidates"])
    assert len(out[2]) == 1 and out[2][0].startswith("(Neg (stv 0.9 0.85")
    assert len(out[3]) == len(_facts("HumanNull"))
