"""Human-evidence forms run alongside the other layers in PeTTa."""

import pytest

from core.pln_runner import run_query
from runtime_harness import require_runtime


QUERIES = [
    ("!(human-evidence &self Metformin)", "(HumanEvidence Bannister2014_Metformin_Survival Metformin"),
    ("!(human-evidence &self Rapamycin)", "(NoHumanEvidenceRecord Rapamycin"),
    ("!(human-evidence &self Berberine)", "(NoHumanEvidenceRecord Berberine"),
    ("!(human-evidence &self Omega3)", "(HumanEvidenceCrossReferenced Omega3"),
    ("!(human-evidence-interventions &self)", "Metformin"),
]


@pytest.mark.petta
@pytest.mark.parametrize("query, needle", QUERIES)
def test_human_evidence_shares_the_application_kb(query, needle):
    require_runtime()
    result = run_query(query + "\n!(predict-risk-patient &self Patient001)")
    assert result.status == "ok", result.error
    assert any(atom.expr_index == 0 and needle in atom.atom for atom in result.results)
    assert any(atom.expr_index == 1 and atom.atom.startswith("(RiskPrediction ")
               for atom in result.results)
