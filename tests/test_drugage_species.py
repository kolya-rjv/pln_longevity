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


def test_signed_fold_preserves_nulls_and_isolates_species():
    from ontology.drugage_species import signed_fold

    def entry(i, paper, change, species="Mouse"):
        return {"compound": "X", "target": "Lifespan", "rows": [str(i)], "papers": [paper],
                "species": species, "change": change, "confidence": 0.5, "strength": 0.2,
                "direction": "Neg" if change < 0 else "Pos"}

    report = {}
    items = [entry(1, "A", -20), entry(2, "A", 10), entry(3, "B", 0), entry(4, "C", 80, "Fly")]
    link, = signed_fold(items, "Mouse", 20, report)
    assert link["direction"] == "Neg" and link["change_pct"] == -2.5
    assert link["confidence"] == pytest.approx(2/3)
    assert link["strength"] == pytest.approx(2.5/22.5)
    assert link["papers"] == ("A", "B")
    assert signed_fold(items[2:], "Mouse", 20, report) == []
    assert report["X"]["change_pct"] == 0
    assert signed_fold(items, "Worm", 20, {}) == []
