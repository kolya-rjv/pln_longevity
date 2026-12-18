import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pln_chat"))
from ontology.valuation import Reliability, factors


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
    assert factors(settings)["InVitro"].value == 0.25
    assert factors() == original
    for invalid in [{"bad": settings["InVitro"]}, {"InVitro": {"value": 0.8}},
                    {"InVitro": {"value": 1, "source": "test"}}, {"InVitro": {"value": 0.9, "source": ""}}]:
        with pytest.raises(ValueError):
            factors(invalid)
