"""Source-level valuations. Never infer an observation count from a source tier."""
from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path

KB = Path(__file__).resolve().parents[2] / "kb"
TIERS = KB / "rules/epistemic_calibration.metta"


def lifespan_strength(percent: float, halfsat: float) -> float:
    magnitude = abs(percent)
    return magnitude / (magnitude + halfsat) if magnitude + halfsat else 0.0


def legacy_cellage(effect: str, sen_type: str, context: str) -> tuple[float, float]:
    """The historical ETL numbers, retained for reproducible exports."""
    strength = 0.82 if effect == "Induces" else 0.78
    confidence = 0.78
    if sen_type == "UnspecifiedSenescenceType":
        confidence -= 0.08
    if context == "CancerCellContext":
        confidence -= 0.05
    return strength, confidence


def legacy_expression(p_value: float) -> tuple[float, float]:
    return 0.65, max(0.55, min(0.95, 1.0 - p_value))


@dataclass(frozen=True)
class Reliability:
    value: float
    source: str

    def __post_init__(self):
        if (isinstance(self.value, bool) or not isinstance(self.value, (int, float))
                or not 0 < self.value < 1 or not isinstance(self.source, str) or not self.source.strip()):
            raise ValueError("Reliability needs a value strictly between zero and one and a source")

    def apply(self, mode: str, *, count: float | None = None, k: float | None = None) -> float | None:
        """Separate leaves reliability outside the count-based confidence."""
        if mode == "tier" and count is None and k is None:
            return self.value
        if mode not in ("discount", "separate"):
            raise ValueError("Choose tier without counts, discount or separate")
        if mode == "separate" and count is None and k is None:
            return None
        if any(isinstance(x, bool) or not isinstance(x, (float, int)) or not math.isfinite(x)
               for x in (count, k)) or count < 0 or k <= 0:
            raise ValueError("Supply a nonnegative count and positive k")
        confidence = count / (count + k)
        return confidence * self.value if mode == "discount" else confidence


def factors(overrides: dict | None = None) -> dict[str, Reliability]:
    """Read all factors from the curated declarations, retaining the exact source line."""
    result = {}
    for number, line in enumerate(TIERS.read_text(encoding="utf-8").splitlines(), 1):
        m = re.match(r"^\(= \((evidence-confidence|selection-basis-confidence) (\w+)\)\s+([0-9.]+)\)", line)
        if m:
            key = ("selection." if m[1].startswith("selection") else "") + m[2]
            result[key] = Reliability(float(m[3]), f"kb/rules/{TIERS.name}:{number}")
    if overrides is not None:
        if not isinstance(overrides, dict):
            raise ValueError("Expected a mapping of tier names to value and source")
        for key, entry in overrides.items():
            if key not in result or not isinstance(entry, dict) or set(entry) != {"value", "source"}:
                raise ValueError(f"Unknown or malformed reliability setting: {key}")
            result[key] = Reliability(**entry)
    return result


class Valuation:
    """Opt-in, source-specific statements with a common representation and explicit gaps."""

    def __init__(self, overrides=None, mode="tier"):
        from ontology.drugage_scoring import load_knobs
        self.factors = factors(overrides)
        self.knobs = load_knobs()
        if mode not in ("tier", "separate"):
            raise ValueError("Source rows do not supply an agreed observation count")
        self.mode = mode
        text = (KB / "rules/cellage_calibration.metta").read_text(encoding="utf-8")
        self.cell_strength = float(re.search(r"(?m)^\(= \(cellage-curated-strength\) ([0-9.]+)\)", text)[1])
        self.cell_tier = re.search(r"(?m)^\(= \(cellage-evidence-tier\) (\w+)\)", text)[1]

    def statement(self, kind, tier, strength, direction, **details):
        factor = self.factors[tier] if tier else None
        return dict(policy="source_v1", mode=self.mode, kind=kind, direction=direction, strength=strength,
                    tier=tier, reliability=asdict(factor) if factor else None,
                    confidence=factor.apply(self.mode) if factor and strength is not None else None, **details)

    def gene(self, row):
        if row.source == "cellage_curated":
            return self.statement("cell_intervention", self.cell_tier,
                                  self.cell_strength if row.senescence_direction else None,
                                  row.senescence_direction)
        if row.source == "cellage_expression":
            # Keep the descriptive association strength. The p-value stays on the record.
            return self.statement("expression_association", "InVitro", 0.65, row.expression_direction)
        if row.source == "genage_human":
            reasons = ["selection." + b for b in row.selection_basis]
            best = max(reasons, key=lambda b: self.factors[b].value, default=None)
            return self.statement("selection_only", best, None, None)
        if row.source != "genage_models":
            raise ValueError(f"Unsupported gene source: {row.source}")
        species = (row.organism or "").replace(" ", "_")
        clade = self.knobs.species_clade.get(species)
        tier = self.knobs.clade_categories.get(clade, self.knobs.untaxonomised_category)
        change = row.avg_lifespan_change_percent
        direction = {"Pro-Longevity": "Increases", "Anti-Longevity": "Decreases"}.get(row.longevity_influence)
        strength = lifespan_strength(change, self.knobs.halfsat) if direction and change is not None else None
        return self.statement("model_gene_influence", tier, strength, direction, clade=clade,
                              measured_direction=row.lifespan_effect)

    def grimage(self):
        """Read the Lu associations, preserving predictor, unit, endpoint and publication."""
        from core.pln_chainer import parse_sexpr
        records = {}
        path = KB / "evidence/grim_age_lu2019_evidence.metta"
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.startswith("("):
                continue
            atom = parse_sexpr(line)
            if len(atom) == 3 and atom[0] in {"HasPredictor", "HasOutcome", "EffectValue", "EffectMetric",
                                            "EffectScale", "SupportedByPublication"}:
                records.setdefault(atom[1], {})[atom[0]] = atom[2].strip('"')
        for key, record in records.items():
            if record["EffectMetric"] != "hazard_ratio":
                raise ValueError(f"Unsupported GrimAge metric for {key}")
            hr = float(record["EffectValue"])
            # The existing effect->strength buckets in kb/rules/evidence_calibration.metta.
            strength = 0.70 if hr > 1.5 else 0.60 if hr > 1.1 else 0.50
            yield dict(source="grimage", id=key, record=record,
                       valuation=self.statement("observational_association", "Epidemiological", strength,
                                                "Increases" if hr > 1 else "Decreases" if hr < 1 else None))
