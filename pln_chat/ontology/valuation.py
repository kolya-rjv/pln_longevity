"""Source-level valuations. Never infer an observation count from a source tier."""
from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path

KB = Path(__file__).resolve().parents[2] / "kb"
TIERS = KB / "rules/epistemic_calibration.metta"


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
