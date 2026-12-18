import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pln_chat"))
from ontology.gene_index import GeneRecord, gene_index
from ontology.valuation import Reliability, Valuation, factors


def test_reliability_is_applied_once_or_kept_separate():
    factor = Reliability(0.7, "test")
    assert factor.apply("tier") == 0.7
    assert factor.apply("separate") is None
    assert factor.apply("separate", count=20, k=20) == 0.5
    assert factor.apply("discount", count=20, k=20) == 0.35
    for mode, count, k in [("tier", 1, 1), ("discount", None, 1), ("discount", 2, 0),
                            ("discount", -1, 3), ("separate", 1, float("nan"))]:
        with pytest.raises(ValueError):
            factor.apply(mode, count=count, k=k)


def test_factor_configuration_has_provenance_and_is_local():
    original = factors()
    assert len([k for k in original if not k.startswith("selection.")]) == 12
    settings = {"InVitro": {"value": 0.25, "source": "sensitivity test"}}
    row = GeneRecord("cellage_curated", 0, "A", senescence_direction="Increases")
    assert Valuation(settings).gene(row)["confidence"] == 0.25
    assert Valuation().gene(row)["confidence"] == 0.35
    assert Valuation(mode="separate").gene(row)["confidence"] is None
    assert factors() == original
    for invalid in [{"bad": settings["InVitro"]}, {"InVitro": {"value": 0.8}},
                    {"InVitro": {"value": 1, "source": "test"}}, {"InVitro": {"value": 0.9, "source": ""}}]:
        with pytest.raises(ValueError):
            factors(invalid)


def test_valuation_preserves_source_semantics():
    v = Valuation()
    records = gene_index().lookup("GHR")[0]
    by_source = {r.source: v.gene(r) for r in records}
    human = by_source["genage_human"]
    assert human["reliability"]["value"] == 0.65 and human["strength"] is human["confidence"] is None
    mouse = by_source["genage_models"]
    assert mouse["strength"] == pytest.approx(2/3)
    assert mouse["measured_direction"] == "Increase" and mouse["direction"] == "Decreases"
    assert mouse["tier"] == "AnimalStudies_Single"
    assert v.gene(GeneRecord("genage_models", 1, "X", longevity_influence="Unclear",
                             avg_lifespan_change_percent=20))["strength"] is None
    assert v.gene(GeneRecord("cellage_curated", 1, "X"))["confidence"] is None
    for p in [1e-10, 0.04]:
        result = v.gene(GeneRecord("cellage_expression", 1, "X", p_value=p, expression_direction="Overexpressed"))
        assert result["confidence"] == 0.35 and result["kind"] == "expression_association"
    associations = list(v.grimage())
    assert len(associations) == 4
    assert all(r["valuation"]["confidence"] == 0.60 and r["record"]["EffectScale"] for r in associations)


def test_gene_api_keeps_legacy_rows_and_adds_valuation_on_request():
    import api
    legacy = api.gene_lookup("GHR").records
    valued = api.gene_lookup("GHR", valuation="separate").records
    assert legacy and all("valuation" not in r for r in legacy)
    assert all(r.pop("valuation")["confidence"] is None for r in valued)
    assert legacy == valued
