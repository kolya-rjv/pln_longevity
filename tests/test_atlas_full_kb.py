"""Integration invariants for PeTTa, generated HAGR facts and Atlas citations."""
from pathlib import Path

import pytest

from core import atlas_ranker as ar, pln_chainer as pc
from core.knowledge_base import full_kb_paths
from core.metta_runtime import PettaRuntime
from ontology.compound_names import CompoundResolver


def test_one_claim_retains_two_distinct_sources_and_repeated_citation_counts_once():
    claim = "(Effect A B Neg (stv 0.5 0.6))"
    blocks = [("example.metta", "".join(
        f'{claim}\n(EffectSource A B Cohort "PMID:{paper}" Epidemiological)\n'
        for paper in [12345678, 12345678, 23456789]))]
    assert ar.engine_text(blocks).count(claim) == 1
    sources, errors = ar.effect_sources(blocks)
    assert not errors
    links = [pc.Link("A", "B", "Neg", .5, .6, source="example.metta:1", id=1)]
    ar._attach_support(links, blocks, sources)
    assert [sources[link.source].reference for link in links] == ["PMID:12345678", "PMID:23456789"]
    assert len({link.id for link in links}) == 2


def test_no_second_drugage_table_and_no_automatic_rediscovery(tmp_path):
    path = tmp_path / "drugage_etl.metta"
    path.write_text("(UsesIntervention DrugAgeRow_0 A)\n")
    blocks, info = ar.assemble_application([path], path)
    assert blocks == [(path.name, path.read_text())]
    assert info["drugage_rows"] == 1


def test_drugage_names_remain_searchable():
    resolver = CompoundResolver(["Intervention_GDF11", "N_18alpha_Glycyrrhetinic_acid"])
    assert resolver.resolve("GDF11").matched == "Intervention_GDF11"
    assert resolver.resolve("18α Glycyrrhetinic acid").matched == "N_18alpha_Glycyrrhetinic_acid"


@pytest.mark.petta
def test_generated_kb_distinguishes_gene_and_intervention_and_matches_scoped_scores():
    root = Path(__file__).resolve().parents[1]
    if not (root / "build/genage_human_etl.metta").exists() or not PettaRuntime().available():
        pytest.skip("Needs scripts/run_etl.sh and PeTTa")
    from core import pln_runner
    gene = (root / "build/genage_human_etl.metta").read_text()
    drug = (root / "build/drugage_etl.metta").read_text()
    assert '(: Gene_GDF11 Gene)' in gene and '(GeneSymbol Gene_GDF11 "GDF11")' in gene
    assert " Intervention_GDF11)" in drug and " N_18alpha_Glycyrrhetinic_acid)" in drug
    req = dict(disease="CardiovascularDisease", sex="M", pc_groups=["PC1M", "PC5M"], risk_window="early")
    baseline = ar.rank(req, kb_files=pln_runner.atlas_stack())
    actual = ar.rank(req)
    assert actual["engine"]["complete"]
    assert {p.name for p in full_kb_paths()} <= set(actual["engine"]["kb_files"])
    assert actual["engine"]["drugage_rows"] == drug.count("(UsesIntervention ")
    assert [(x["name"], x["score"]) for x in actual["items"]] == [
        (x["name"], x["score"]) for x in baseline["items"]]


@pytest.mark.petta
def test_atlas_disease_nodes_are_usable_as_grimage_outcomes():
    if not PettaRuntime().available():
        pytest.skip("Needs PeTTa")
    from core.pln_runner import run_query
    answer = run_query("!(predict-risk-patient &self Patient001)")
    assert answer.ok, answer.error
    assert any("(RiskPrediction Patient001 CoronaryHeartDisease " in r.atom for r in answer.results)
