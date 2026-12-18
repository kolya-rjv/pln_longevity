from dataclasses import replace
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pln_chat"))
from ontology.drugage_selector import DrugAgeRow
from ontology.drugage_species import pool_species


def row(i, paper, change):
    return DrugAgeRow(f"Row_{i}", "A", "Mouse", False, None, change, f"(ReportedIn Row_{i} PMID_{paper})")


def test_signed_change_is_averaged_by_paper_before_species():
    rows = [row(1, 1, 20), row(2, 1, -4), row(3, 2, 0), row(4, 3, None)]
    result, = pool_species(rows)
    assert result.change_pct == 4
    assert [p.change_pct for p in result.papers] == [8, 0]
    assert result.papers[0].row_ids == ("Row_1", "Row_2")
    assert pool_species(reversed(rows + rows[:1])) == [result]
    assert pool_species(rows[:2])[0].change_pct == 8
    assert pool_species(rows[2:])[0].change_pct == 0
    assert pool_species(rows[3:]) == []


def test_compounds_and_species_stay_separate():
    effects = pool_species([row(1, 1, -8), replace(row(2, 1, 5), species="Worm"),
                            replace(row(3, 1, 9), compound="B")])
    assert [(x.compound, x.species, x.change_pct) for x in effects] == [
        ("A", "Mouse", -8), ("A", "Worm", 5), ("B", "Mouse", 9)]


def test_missing_provenance_and_conflicting_rows_fail():
    with pytest.raises(ValueError, match="PMID"):
        pool_species([replace(row(1, 1, 0), block="")])
    with pytest.raises(ValueError, match="conflicting"):
        pool_species([row(1, 1, 2), row(1, 1, 4)])
