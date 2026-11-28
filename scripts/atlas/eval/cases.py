"""The evaluation cases: cardiovascular disease x sex x the PC-group rows that list it.

Source of the rows, in order of preference:
1. data/atlas/pc_groups.json (workstream A), when it exists;
2. docs/atlas_pln/eval/pc_chunks_snapshot.json, a snapshot of ALIS data/pc_chunks.py at 2b492e4
   (LinAge2 Supplementary Table 5 as ALIS transcribed it), taken 2026-11-29.

Cases, per sex and per window (early, late), in the order the rows appear in the table:
- every row that lists a cardiovascular disease, alone;
- the first two two-group combinations by row order: (row1, row2) and (row1, row3).
  "Top-2 combinations by the order rows appear" is read as these two pairs; COMBOS_PER_WINDOW
  changes how many are taken.

Case ids are deterministic: cvd-<sex>-<window>-<PC>[+<PC>].
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

from .common import CVD_REQUEST_DISEASE, EVAL_DOCS, REPO

PC_GROUPS_JSON = REPO / "data" / "atlas" / "pc_groups.json"
SNAPSHOT = EVAL_DOCS / "pc_chunks_snapshot.json"

# The disease strings (ALIS normalisation) that count as cardiovascular disease for this risk area.
# Stroke (cerebrovascular) and peripheral arterial disease are left out on purpose: the risk area is
# "Cardiovascular disease including congestive cardiac failure", and ALIS keeps Stroke as its own risk.
CVD_NAMES = (
    "Cardiovascular disease including congestive cardiac failure",
    "Ischemic heart disease",
    "Congestive cardiac failure",
)
# The same, as KB symbols, for PC rows written with symbols (data/atlas/pc_groups.json). This only picks
# which PC rows become cases; which evidence counts for the disease is the ranker's disease_targets.
CVD_ROW_SYMBOLS = frozenset({"CardiovascularDisease", "CoronaryHeartDisease", "CongestiveHeartFailure"})
WINDOWS = ("early", "late")
COMBOS_PER_WINDOW = 2


def norm(text: str) -> str:
    """atlas_v2.py:620, the normalisation ALIS uses to match a disease name to a PC row."""
    return " ".join("".join(ch if ch.isalnum() else " " for ch in text.lower()).split())


_CVD_NORMS = {norm(n) for n in CVD_NAMES}


@dataclass
class PCRow:
    pc_group: str
    sex: str
    window: str
    diseases: list[str]
    mechanisms: list[str]
    order: int

    def cvd_listed(self) -> list[str]:
        return [d for d in self.diseases if norm(d) in _CVD_NORMS or d in CVD_ROW_SYMBOLS]


@dataclass
class Case:
    case_id: str
    sex: str
    window: str
    pc_groups: list[str]
    listed_as: list[str]
    mechanisms: list[str]
    kind: str  # "single" | "combination"
    request: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"case_id": self.case_id, "sex": self.sex, "window": self.window,
                "pc_groups": self.pc_groups, "listed_as": self.listed_as,
                "mechanisms": self.mechanisms, "kind": self.kind, "request": self.request}

    def title(self) -> str:
        sex = {"M": "male", "F": "female"}.get(self.sex, self.sex)
        return (f"Cardiovascular disease, {sex}, {self.window} risk window, "
                f"PC group{'s' if len(self.pc_groups) > 1 else ''} {', '.join(self.pc_groups)}")


def _window(value: str) -> str:
    v = (value or "").lower().replace("window", "").strip()
    return v or "unspecified"


def _rows_from(data) -> list[dict]:
    if isinstance(data, dict):
        for key in ("rows", "pc_groups", "groups", "records"):
            if isinstance(data.get(key), list):
                return data[key]
        raise ValueError("pc_groups JSON: no list under rows / pc_groups / groups / records")
    if isinstance(data, list):
        return data
    raise ValueError("pc_groups JSON: expected a list or an object holding one")


def _pick(row: dict, *keys, default=None):
    for k in keys:
        if k in row and row[k] is not None:
            return row[k]
    return default


def load_pc_rows(path: Path | None = None) -> tuple[list[PCRow], str]:
    """The PC rows and a one-line description of where they came from."""
    if path is None:
        path = PC_GROUPS_JSON if PC_GROUPS_JSON.exists() else SNAPSHOT
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    raw = _rows_from(data)
    rows = []
    for i, r in enumerate(raw):
        pc = str(_pick(r, "pc_group", "pc", "group", "id", default=""))
        if not pc:
            continue
        sex = str(_pick(r, "sex", default=pc[-1:])).upper()[:1]
        diseases = _pick(r, "diseases", "associated_diseases", "disease_names", default=[]) or []
        mechanisms = _pick(r, "mechanisms", "biological_mechanisms", default=[]) or []
        rows.append(PCRow(pc, sex, _window(str(_pick(r, "risk_window", "window", default=""))),
                          [str(d) for d in diseases], [str(m) for m in mechanisms], i))
    try:
        shown = str(Path(path).resolve().relative_to(REPO))
    except ValueError:
        shown = str(path)
    meta = data if isinstance(data, dict) else {}
    source = shown + (f" (snapshot of {meta['source']}, retrieved {meta['retrieved']})"
                      if meta.get("source") and meta.get("retrieved") else "")
    return rows, source


def cvd_rows(rows: list[PCRow]) -> list[PCRow]:
    return [r for r in rows if r.window in WINDOWS and r.cvd_listed()]


def build_request(pc_groups: list[str], sex: str, window: str) -> dict:
    """The request ALIS would send for this risk (contract, Input). pc_contributions is left out."""
    return {"disease": CVD_REQUEST_DISEASE, "sex": sex, "pc_groups": list(pc_groups), "risk_window": window}


def case_id(sex: str, window: str, pc_groups: list[str]) -> str:
    return f"cvd-{sex}-{window}-{'+'.join(pc_groups)}"


def build_cases(rows: list[PCRow] | None = None, combos_per_window: int = COMBOS_PER_WINDOW) -> list[Case]:
    if rows is None:
        rows, _ = load_pc_rows()
    chosen = cvd_rows(rows)
    cases: list[Case] = []
    for sex in ("M", "F"):
        for window in WINDOWS:
            group = [r for r in chosen if r.sex == sex and r.window == window]
            for r in group:
                cases.append(Case(case_id(sex, window, [r.pc_group]), sex, window, [r.pc_group],
                                  r.cvd_listed(), [m for m in r.mechanisms if m != "Indeterminate"],
                                  "single", build_request([r.pc_group], sex, window)))
            for a, b in list(combinations(group, 2))[:combos_per_window]:
                pcs = [a.pc_group, b.pc_group]
                mechs = list(dict.fromkeys(m for m in a.mechanisms + b.mechanisms if m != "Indeterminate"))
                listed = list(dict.fromkeys(a.cvd_listed() + b.cvd_listed()))
                cases.append(Case(case_id(sex, window, pcs), sex, window, pcs, listed, mechs,
                                  "combination", build_request(pcs, sex, window)))
    ids = [c.case_id for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate case ids")
    return cases
