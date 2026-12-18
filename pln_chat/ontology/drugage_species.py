"""Descriptive DrugAge effects before assigning a PLN strength or confidence."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from statistics import fmean
from typing import Iterable

from ontology.valuation import lifespan_strength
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


def signed_fold(items: list[dict], species: str, halfsat: float, report: dict) -> list[dict]:
    """Adapt one compound's PeTTa lifts to the Atlas link format.

    Reuse the live tier and significance gates. Average confidence within
    each paper before combining paper weights with the existing revision rule.
    """
    from ontology.drugage_fold import _lifted_from_item, fold_truth_values

    selected = [item for item in items if item["species"] == species]
    if not selected:
        return []
    lifted = [_lifted_from_item(item, evidence_unit="paper", chain_discount=1.0) for item in selected]
    if any(l.row.avg_change is None for l in lifted) or halfsat <= 0:
        raise ValueError("Signed pooling needs measured changes and positive half-saturation")
    effect, = pool_species(l.row for l in lifted)
    confidence = {l.row.row_id: l.native_confidence for l in lifted}
    papers = [{"pmid": p.pmid, "rows": list(p.row_ids), "change_pct": p.change_pct,
               "confidence": fmean(confidence[r] for r in p.row_ids)} for p in effect.papers]
    _, pooled = fold_truth_values([(0.0, p["confidence"]) for p in papers])
    change = effect.change_pct
    strength = lifespan_strength(change, halfsat)
    report[effect.compound] = dict(change_pct=change, strength=strength, confidence=pooled, papers=papers)
    if change == 0:
        return []  # preserve the neutral observation in the report without asserting either sign
    return [dict(compound=effect.compound, target=selected[0]["target"], direction="Pos" if change > 0 else "Neg",
                 strength=strength, confidence=pooled, rows=tuple(sorted(confidence)),
                 papers=tuple(p.pmid for p in effect.papers), species=species, change_pct=change)]
