"""Descriptive DrugAge effects before assigning a PLN strength or confidence."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from statistics import fmean
from typing import Iterable

from ontology.drugage_selector import DrugAgeRow


@dataclass(frozen=True)
class PaperEffect:
    pmid: str
    row_ids: tuple[str, ...]
    change_pct: float


@dataclass(frozen=True)
class SpeciesEffect:
    compound: str
    species: str
    papers: tuple[PaperEffect, ...]

    @property
    def change_pct(self) -> float:
        return fmean(p.change_pct for p in self.papers)


def pool_species(rows: Iterable[DrugAgeRow]) -> list[SpeciesEffect]:
    """Average signed percentages within paper, then equally across papers.

    A reported zero participates once. Missing changes cannot contribute.
    Refuse unidentified papers/species instead of treating rows as studies.
    """
    groups = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        if row.avg_change is None:
            continue
        pmid = row.pmid
        if not pmid or not row.species:
            raise ValueError(f"{row.row_id}: pooling requires a PMID and species")
        changes = groups[row.compound, row.species][pmid]
        if changes.setdefault(row.row_id, row.avg_change) != row.avg_change:
            raise ValueError(f"{row.row_id}: conflicting lifespan changes")
    results = []
    for (compound, species), studies in sorted(groups.items()):
        papers = tuple(PaperEffect(pmid, tuple(sorted(changes)), fmean(changes.values()))
                       for pmid, changes in sorted(studies.items()))
        results.append(SpeciesEffect(compound, species, papers))
    return results
