"""Generic queries against the complete application KB."""

import pytest

from core.pln_runner import run_query
from runtime_harness import require_runtime


QUERIES = [
    ("(match &self (TargetsHallmark $i $h) (pair $i $h))", 16),
    ("(match &self (SupportedByPublication $i $p) $i)", 45),
    ("(match &self (PartOf $component GrimAge) (pair $component (match &self (Reflects $component $what) $what)))", 7),
    ("(match &self (, (EvidenceIntervention $r $i) (EvidenceSpeciesModel $r $s) (EvidenceHallmark $r $h)) "
     "(pair $i (pair $s $h)))", 14),
    ("(match &self (, (TargetsHallmark Metformin $h) (SupportedByPublication Metformin $p)) (pair $h $p))", 1),
    ("(match &self (HallmarkComponent $c $h) (foo $c $h))", 71),
    ("(match &self (Interaction $a $b $n) (pair $a $b))", 1),
    ("(human-evidence &self Metformin)\n(hallmarks-of &self Metformin)", 3),
]

@pytest.mark.petta
@pytest.mark.parametrize("program, count", QUERIES)
def test_generic_queries_use_the_full_kb(program, count):
    require_runtime()
    result = run_query(program)
    assert result.status == "ok", result.error
    assert len(result.results) == count
