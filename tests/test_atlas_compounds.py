"""Atlas workstream B: the cardiovascular-disease candidate pool and compound-side evidence (atlas_compounds_cvd.metta).

What is checked, cheapest first:

* the generated file equals a fresh offline build of the committed snapshot (data/atlas/compounds_cvd.json);
* every `Effect` is on one line and is followed on the next line by its `EffectSource`, same endpoints, and the
  confidence is exactly `(evidence-confidence <Category>)` of epistemic_calibration.metta; no confidence is 1.0;
* every sign has a stated source: a ChEMBL action type in the contract's table, a curated Gene -> Pathway role with a
  quote, a phase-4 C14 indication, or a human study in the snapshot with its PMID and quote;
* every outcome effect (`outcome_effects`) has a PMID and a quote containing its ratio; an approved compound's outcome
  trial grades its one indication link (strength = the hazard-ratio rule on 1/HR, tier = the approval tier MultipleHumanTrials, the
  trial's design in the reference; never c = 1.0)
  or the snapshot says why the link keeps the floor; the smooth alternative is not wired in;
* every candidate whose KB symbol is not its INN has a `DisplayName`;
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
import math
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
            assert 0.0 < e["s"] < 1.0 and (e["s"] == B.FLOOR or e.get("outcome_pmid") or e["ref"].startswith("PMID:"))
    k = K["k"]
    # x = |ln r|, s = x / (x + k): a ratio and its reciprocal give the same s; x = k gives 0.5; monotone in |ln r|
    assert B.hr_strength_saturating(0.8, k) == pytest.approx(B.hr_strength_saturating(1.25, k), abs=1e-12)
    assert B.hr_strength_saturating(math.exp(-k), k) == pytest.approx(0.5, abs=1e-12)
    assert B.hr_strength_saturating(0.56, k) > B.hr_strength_saturating(0.64, k) > B.hr_strength_saturating(0.936, k)
    with pytest.raises(ValueError):
        B.hr_strength_saturating(0.0, k)


# ══════════════════════════════ the saturating rule and its k ══════════════════

K = B.saturation_k(SNAP)


def test_k_is_the_median_effect_of_the_approved_drugs_and_the_file_states_it():
    """Recomputed here from the snapshot, independently of the builder's helper: the median |ln ratio| over the
    ChEMBL-approved compounds whose indication link an outcome ratio grades (the FDA-label approvals do not move k)."""
    approved = {a["compound"] for a in ASSEMBLED["approved"] if a["kind"] == "ChEMBLIndication"}
    xs = sorted(abs(math.log(r["hr"])) for r in OUTCOMES if r["use"] == "indication" and r["compound"] in approved)
    n = len(xs)
    med = xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2
    assert (K["n"], K["k"]) == (n, round(med, 6)) and n >= 20
    assert f"(OutcomeRatioHalfSaturation {B.num(K['k'])})" in LINES
    assert f";; k of the saturating rule = {B.num(K['k'])}: the MEDIAN of x = |ln ratio| over the n = {n} ChEMBL-approved" in TEXT
    for name, ratio, x in K["rows"]:                     # the derivation list is in the file
        assert f"{name} {B.num(ratio)} {x:.4f}" in TEXT
    # half the grading drugs sit above the floor and half below: the floor reads "a typical proven effect"
    s = sorted(B.hr_strength_saturating(math.exp(-x), K["k"]) for x in xs)
    assert sum(v > 0.5 for v in s) == sum(v < 0.5 for v in s) == n // 2


def test_the_metta_function_gives_the_builders_strengths_on_petta():
    """evidence_calibration.metta (hr->strength-saturating ratio k) evaluated on the real PeTTa equals the builder."""
    if not _real_petta_available():
        pytest.skip("PeTTa is not installed here")
    from core.metta_runtime import PettaRuntime
    ratios = [0.56, 0.69, 0.8, 0.87, 0.936, 1.25, 1.6]
    kb = (REPO / "kb/rules/evidence_calibration.metta").read_text(encoding="utf-8")
    out = PettaRuntime().run_program(kb, [f"!(hr->strength-saturating {r} {B.num(K['k'])})" for r in ratios], deadline_s=120)
    for r, got in zip(ratios, out):
        assert len(got) == 1 and float(got[0]) == pytest.approx(B.hr_strength_saturating(r, K["k"]), abs=1e-12), (r, got)
    # and the emitted strengths are those values to 6 decimals
    for e in ASSEMBLED["effects"]:
        if e.get("outcome_pmid"):
            oe = B.indication_outcome(SNAP, e["from"])
            assert f"(Effect {e['from']} CardiovascularDisease Neg (stv {B.num(B.hr_strength_saturating(oe['hr'], K['k']))} 0.85))" in LINES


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
        if e["kind"] in INDICATION_KINDS:
            assert e["from"] in approved and e["sign"] == "Neg"
            oe = B.indication_outcome(SNAP, e["from"])
            if oe is None:
                assert (e["s"], e["cat"]) == (0.5, B.INDICATION_CATEGORY), e
            else:
                assert (e["s"], e["cat"]) == (B.hr_strength_saturating(oe["hr"], K["k"]), B.INDICATION_CATEGORY), e
                assert f"PMID:{oe['pmid']}; {oe['trial']}; {B.DESIGN_LABEL[oe['design']]};" in e["ref"]
        else:
            h = he[(e["from"], e["ref"])]
            assert h["use"] == "link" and h["direction"] in ("benefit", "harm")
            assert e["cat"] == h["tier"] == B.DESIGN_CATEGORY[h["design"]]
            # an approved compound's human link is its indication only (its trials would be counted twice)
            assert e["from"] not in approved, e


# ══════════════════════════════ outcome trials grade the indication link ═══════

OUTCOMES = SNAP["outcome_effects"]["records"]
INDICATION_KINDS = ("ChEMBLIndication", "FDALabelIndication")
RATIO_MEASURES = {"hazard ratio", "relative risk", "risk ratio", "rate ratio"}


def _dot(s: str) -> str:
    return s.replace("·", ".")


def test_every_outcome_effect_has_a_pmid_and_a_quote_containing_its_ratio():
    assert SNAP["outcome_effects"]["retrieved"] == "2026-11-29"
    for r in OUTCOMES:
        assert re.fullmatch(r"[0-9]{6,9}", r["pmid"]), r
        assert r["trial"] and r["endpoint"] and r["population"] and r["comparator"] and r["query"], r
        assert r["comparator_kind"] in ("placebo", "active") and r["design"] in B.DESIGN_CATEGORY, r
        assert r["retrieved"] == "2026-11-29" and r["use"] in B.OUTCOME_USES, r
        lo, hi = B.outcome_interval(r)
        assert lo <= r["hr"] <= hi, r
        assert r["stated"] in r["quote"], (r["compound"], r["stated"])
        if r["measure"] in RATIO_MEASURES:
            # the ratio as the source prints it is in the quote, and is the ratio used
            assert float(_dot(r["stated"])) == r["hr"] and r["ratio_derivation"] is None, r
            assert _dot(r["stated"]) in _dot(r["quote"])
        else:
            # a source that states only a relative risk reduction: ratio = 1 - RRR, labelled as such
            assert r["measure"] == "relative risk reduction" and r["ratio_derivation"], r
            pct = float(r["stated"].split()[0])
            assert r["hr"] == pytest.approx(1 - pct / 100, abs=1e-9), r
    # an outcome record that does not grade a link says why
    for r in OUTCOMES:
        if r["use"] != "indication":
            assert len(r["why"]) > 40, r


def test_every_approved_compound_is_graded_by_an_outcome_trial_or_says_why_not():
    approved = {a["compound"] for a in ASSEMBLED["approved"]}
    graded = {r["compound"] for r in OUTCOMES if r["use"] == "indication"}
    floored = ({r["compound"] for r in OUTCOMES if r["use"] == "indication_floor"}
               | {f["compound"] for f in SNAP["outcome_effects"]["floor"]})
    assert graded <= approved and floored <= approved and not graded & floored
    assert graded | floored == approved
    for f in SNAP["outcome_effects"]["floor"]:
        assert len(f["reason"]) > 40 and f["query"] and f["date"] == "2026-11-29", f
    # a null primary endpoint never grades the link
    for r in OUTCOMES:
        if B.outcome_interval(r)[1] >= 1.0:
            assert r["use"] != "indication", r
    assert {"Digoxin", "Fenofibrate", "Sacubitril", "Hydralazine"} <= floored
    assert {"Atorvastatin", "Rosuvastatin", "Ticagrelor"} <= graded


def test_outcome_strengths_follow_the_hazard_ratio_rule_on_the_one_link():
    """One compound -> disease link per approved compound (the outcome trial is not a second link), strength from
    the saturating rule on the ratio, tier the approval tier, no confidence of 1.0."""
    by = {}
    for e in ASSEMBLED["effects"]:
        if e["layer"] == "compound_disease":
            by.setdefault(e["from"], []).append(e)
    approved = {a["compound"] for a in ASSEMBLED["approved"]}
    for r in OUTCOMES:
        if r["use"] == "indication":
            (e,) = by[r["compound"]]
            assert e["kind"] in INDICATION_KINDS and e["sign"] == "Neg"
            assert e["s"] == B.hr_strength_saturating(r["hr"], K["k"])
            assert e["s"] == pytest.approx(B.hr_strength_saturating(1.0 / r["hr"], K["k"]), abs=1e-12)
            assert e["cat"] == "MultipleHumanTrials" and e["c"] == CONF["MultipleHumanTrials"] < 1.0
            assert e["outcome_pmid"] == r["pmid"]
        elif r["use"] == "human_evidence":
            # not Approved: its human_evidence record of the same PMID is its one link, never doubled
            assert r["compound"] not in approved
            links = [e for e in by[r["compound"]] if e["ref"] == f"PMID:{r['pmid']}"]
            h = next(h for h in SNAP["human_evidence"] if h["pmid"] == r["pmid"])
            assert len(links) == 1 and links[0]["s"] == B.human_strength(h, K["k"])
            assert h["hr"] == r["hr"] and _dot(r["stated"]) in _dot(h["quote"])
    # no outcome PMID of an approved compound is an Effect reference of its own
    pmids = {f"PMID:{r['pmid']}" for r in OUTCOMES if r["use"] != "human_evidence"}
    assert not [e for e in ASSEMBLED["effects"] if e["ref"] in pmids]
    tv = {e["from"]: (e["s"], e["cat"]) for e in ASSEMBLED["effects"] if e["kind"] in INDICATION_KINDS}
    assert tv["Furosemide"] == (0.5, "MultipleHumanTrials") and tv["Sacubitril"] == (0.5, "MultipleHumanTrials")
    assert tv["Rosuvastatin"][0] > tv["Atorvastatin"][0] > 0.5 > tv["Aspirin"][0] > tv["Ezetimibe"][0]
    # the approved drugs no longer tie at a few buckets: only identical ratios (and the floor) share a strength
    by_s = {}
    for n, (s, _) in tv.items():
        by_s.setdefault(s, set()).add(n)
    ratio = {r["compound"]: r["hr"] for r in OUTCOMES if r["use"] == "indication"}
    for s, names in by_s.items():
        if s != B.FLOOR:
            assert len({ratio[n] for n in names}) == 1, names
    assert len(by_s) >= 15
    # not approved: the tier still follows the design
    he = {e["from"]: e["cat"] for e in ASSEMBLED["effects"] if e["kind"] == "PubMedRandomizedControlledTrial"}
    assert he["Canagliflozin"] == he["Acarbose"] == "SingleHumanTrial" and "Semaglutide" not in he


def test_an_effect_size_comes_only_from_a_primary_endpoint():
    """A secondary or modified-ITT endpoint supports the direction and gets the strength floor; every ratio says which
    endpoint it comes from; only primary endpoints grade an indication link."""
    for r in OUTCOMES:
        assert r["endpoint_role"] in ("primary", "secondary"), r
        if r["use"] == "indication":
            assert r["endpoint_role"] == "primary", r
    for h in SNAP["human_evidence"]:
        if h.get("hr") is not None:
            assert h["endpoint_role"] in ("primary", "secondary"), h
    for e in ASSEMBLED["effects"]:
        if e["layer"] == "compound_disease" and e["ref"].startswith("PMID:"):
            h = next(h for h in SNAP["human_evidence"] if f"PMID:{h['pmid']}" == e["ref"])
            want = (B.hr_strength_saturating(h["hr"], K["k"]) if h.get("hr") is not None
                    and h.get("endpoint_role", "primary") == "primary" and h["design"] in B.RANDOMIZED_DESIGNS else 0.5)
            assert e["s"] == want, e
    # an observational cohort's ratio is confounded: direction only, at the floor, its ratio kept as data
    cohort = [e for e in ASSEMBLED["effects"] if e["kind"] == "PubMedObservationalCohort"]
    assert cohort and all(e["s"] == B.FLOOR and e["cat"] == "Epidemiological" for e in cohort)
    assert next(h for h in SNAP["human_evidence"] if h["pmid"] == "36249217")["hr"] == 0.68
    # STOP-NIDDM: secondary, modified-ITT -> the floor at its design tier; ACE (primary, HR 0.98) stays the HumanNull
    stop = [e for e in ASSEMBLED["effects"] if e["ref"] == "PMID:12876091"]
    assert len(stop) == 1 and (stop[0]["s"], stop[0]["cat"]) == (0.5, "SingleHumanTrial")
    assert '(HumanNull Acarbose CardiovascularDisease "28917545" SingleHumanTrial)' in LINES
    # Ticagrelor: PEGASUS-TIMI 54, placebo on aspirin, the 60 mg arm, not the active-controlled PLATO
    t = next(r for r in OUTCOMES if r["compound"] == "Ticagrelor")
    assert (t["pmid"], t["hr"], t["comparator_kind"], t["use"]) == ("25773268", 0.84, "placebo", "indication")
    assert "60 mg" in t["quote"] and "PMID:19717846" not in TEXT
    # a combination's ratio is not the drug's: Sacubitril floored like Hydralazine
    sac = next(r for r in OUTCOMES if r["compound"] == "Sacubitril")
    assert sac["use"] == "indication_floor" and "combination" in sac["why"]


def test_the_old_buckets_are_left_alone_for_the_other_stacks():
    """effect->strength (the GrimAge stack, the hyperon goldens) is unchanged; the atlas rule is a new function."""
    src = (REPO / "kb/rules/evidence_calibration.metta").read_text(encoding="utf-8")
    assert """(= (effect->strength "hazard_ratio" $hr)
   (if (> $hr 1.5) 0.70
       (if (> $hr 1.1) 0.60 0.50)))""" in src
    assert "(= (hr->strength-saturating $hr $k)" in src
    assert not hasattr(B, "hr_strength_smooth")


def test_display_names_are_present_and_the_symbols_unchanged():
    disp = {l.split()[1]: l.split(" ", 2)[2][1:-2] for l in _facts("DisplayName")}
    assert disp["Colchine"] == "Colchicine" and disp["Candesartan_cilexetil"] == "Candesartan cilexetil"
    assert disp["N_17alphaestradiol"] == "Alfatradiol" and disp["Rapamycin"] == "Sirolimus"
    names = {c["name"] for c in SNAP["candidates"]}
    assert set(disp) <= names and {"Colchine", "Candesartan_cilexetil", "N_17alphaestradiol"} <= names
    norm = lambda x: re.sub(r"[^a-z0-9]", "", x.lower())
    for c in SNAP["candidates"]:
        pref = SNAP["chembl"].get(c["name"], {}).get("chembl_pref_name")
        if "_" in c["name"] or (pref and norm(pref) != norm(c["name"])):
            assert c["name"] in disp, c["name"]
    assert all(disp[s] != s for s in disp)


def test_approved_means_a_phase4_cardiovascular_indication_in_chembl_or_an_fda_label():
    approved = {a["compound"] for a in ASSEMBLED["approved"]}
    chembl = {a["compound"] for a in ASSEMBLED["approved"] if a["kind"] == "ChEMBLIndication"}
    fda = {a["compound"] for a in ASSEMBLED["approved"] if a["kind"] == "FDALabel"}
    assert {"Atorvastatin", "Ramipril", "Metoprolol", "Aspirin", "Empagliflozin", "Sacubitril"} <= chembl
    assert fda == {"Colchine", "Semaglutide"} and not chembl & fda and len(chembl) == 35
    assert not approved & {"Metformin", "Canagliflozin", "Inclisiran", "Rapamycin"}
    for a in ASSEMBLED["approved"]:
        assert f"(Approved {a['compound']} CardiovascularDisease)" in LINES
    assert len(_facts("Approved")) == len(approved) == len(_facts("ApprovedSource"))
    src = {l.split()[1]: l for l in _facts("ApprovedSource")}
    for name in fda:
        assert f"(ApprovedSource {name} CardiovascularDisease FDALabel " in src[name]
    for name in chembl:
        assert " ChEMBLIndication " in src[name] and "FDA" not in src[name]


def test_fda_labels_are_snapshotted_with_their_query_and_quote():
    labels = SNAP["fda_labels"]["labels"]
    assert {l["set_id"] for l in labels} == {"ff06d68f-d65f-d097-e053-6294a90a7e5f", "f5e548d0-cc79-4c34-a3f5-e20a5b8b6564",
                                             "42bdd912-2393-44c4-b7e0-47672ca28991"}
    for l in labels:
        assert l["query"] == f"https://api.fda.gov/drug/label.json?search=set_id:%22{l['set_id']}%22&limit=1"
        assert re.fullmatch(r"20[0-9]{6}", l["effective_time"]) and l["retrieved"] == "2026-11-29"
        assert "cardiovascular" in l["indication_quote"] and l["use"] in ("approval", "recorded")
        if l["use"] == "approval":
            assert f"set_id:{l['set_id']}" in TEXT
    # the trial grades the label's indication link once: no second link of its own
    for comp, pmid in (("Colchine", "32865380"), ("Semaglutide", "37952131")):
        links = [e for e in ASSEMBLED["effects"] if e["from"] == comp and e["layer"] == "compound_disease"]
        assert len(links) == 1 and links[0]["kind"] == "FDALabelIndication" and links[0]["outcome_pmid"] == pmid
        assert links[0]["c"] == CONF["MultipleHumanTrials"]
        h = next(h for h in SNAP["human_evidence"] if h["pmid"] == pmid)
        assert h["use"] == "subsumed"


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
    assert {(h["compound"], h["pmid"]) for h in nulls} >= {("Metformin", "28770324"), ("Acarbose", "28917545")}
    # ASPREE: cardiovascular disease was a secondary endpoint, contradicted by ATT 2009's primary-prevention benefit
    aspree = next(h for h in SNAP["human_evidence"] if h["pmid"] == "30221597")
    assert aspree["use"] == "not_used" and aspree["endpoint_role"] == "secondary" and "ATT" in aspree["why"]
    assert not [l for l in _facts("HumanNull") if l.startswith("(HumanNull Aspirin ")]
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

def test_the_file_is_discovered():
    from core.knowledge_base import full_kb_paths
    assert ATLAS in full_kb_paths()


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
        "!(match &self (DisplayName Colchine $n) $n)",
        "!(match &self (Effect Rosuvastatin CardiovascularDisease $s $tv) ($s $tv))",
    ], deadline_s=120)
    assert len(out[0]) == len(_effects())
    assert sorted(out[1]) == sorted(c["name"] for c in SNAP["candidates"])
    assert len(out[2]) == 1 and out[2][0].startswith("(Neg (stv 0.9 0.85")
    assert len(out[3]) == len(_facts("HumanNull"))
    assert out[4] == ['"Colchicine"']
    assert len(out[5]) == 1 and out[5][0].startswith(f"(Neg (stv {B.num(B.hr_strength_saturating(0.56, K['k']))} 0.85")


def test_generated_outcome_notes_distinguish_arm_measure_and_interval():
    by_trial = {r["trial"]: r for r in OUTCOMES}
    assert "rivaroxaban plus aspirin vs aspirin alone" in B.outcome_note(by_trial["COMPASS"])
    assert "60 mg twice daily" in B.outcome_note(by_trial["PEGASUS-TIMI 54"])
    for trial in ("SAVE", "SOLVD-Treatment", "WARIS"):
        note = B.outcome_note(by_trial[trial])
        assert note.startswith("relative risk 0.") and "death from any cause" in note
    valsartan = by_trial["Val-HeFT"]
    assert "ci95" not in valsartan
    assert "97.5% CI 0.77-0.97" in B.outcome_note(valsartan)
    with pytest.raises(ValueError, match="interval"):
        B.outcome_interval(dict(valsartan, ci95=valsartan["ci"]))


def test_no_production_tier_claims_certainty():
    values = B.load_confidences()
    assert "RCT_Human" not in values
    assert all(0 < c < 1 for c in values.values())
