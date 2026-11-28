"""Paths, stable hashing and seeds shared by the harness modules."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
EVAL_DOCS = REPO / "docs" / "atlas_pln" / "eval"
RUNS_DIR = EVAL_DOCS / "runs"
FIXTURES = Path(__file__).resolve().parent / "fixtures"

# The disease string ALIS sends for this risk area (pc_chunks.py and atlas_v2.py use it verbatim).
CVD_REQUEST_DISEASE = "Cardiovascular disease including congestive cardiac failure"

# The KB symbol of this risk area. Which diseases count as "the disease or a subtype" when the harness
# reads evidence itself is the ranker's own answer (`disease_targets` in its output); when an output
# lacks it, the harness uses the same rule as the ranker (atlas_ranking.metta: the disease and its
# Inheritance subtypes, at most four levels down), over the KB it loaded (kb.KBIndex.disease_targets).
CVD_ROOT = "CardiovascularDisease"

DEFAULT_SEED = 20261129


def stable_int(*parts: object) -> int:
    """A process-independent integer from the parts (Python's hash() is salted per process)."""
    text = "\x1f".join(str(p) for p in parts)
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")


def dump_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, ensure_ascii=False, sort_keys=False) + "\n", encoding="utf-8")


def strip_prefix(symbol: str) -> str:
    """Gene_HMGCR -> HMGCR, Pathway_MTORSignaling -> MTORSignaling, Mech_VascularAging -> VascularAging."""
    for prefix in ("Gene_", "Pathway_", "Mech_", "Lifestyle_"):
        if symbol.startswith(prefix):
            return symbol[len(prefix):]
    return symbol
