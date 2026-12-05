"""The evaluation cases: a risk area x sex x the PC-group rows that list it.

Source of the rows, in order of preference:
1. data/atlas/pc_groups.json (workstream A), when it exists;
2. docs/atlas_pln/eval/pc_chunks_snapshot.json, a snapshot of ALIS data/pc_chunks.py at 2b492e4
   (LinAge2 Supplementary Table 5 as ALIS transcribed it), taken 2026-11-29.

Cases, per sex and per window (early, late), in the order the rows appear in the table:
- every row that lists the risk area, alone;
- the first two two-group combinations by row order: (row1, row2) and (row1, row3).
  "Top-2 combinations by the order rows appear" is read as these two pairs; COMBOS_PER_WINDOW
  changes how many are taken.

Case ids are deterministic: <slug>-<sex>-<window>-<PC>[+<PC>].

Cardiovascular disease (build_cases, slug cvd) is the first risk area the harness covered and keeps
its own row rule: the rows that list one of CVD_NAMES. Every other risk area of
data/atlas/risk_areas.json goes through build_area_cases: the rows whose `diseases` map to the area's
KB symbol through the table's `disease_map`; when no row associates it, the rows that list it among
the causes of death (`cause_of_death_map`); when neither does, no case and a stated reason. The
request's `disease` is the first of the area's `alis_names`, the label ALIS sends.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

from .common import CVD_REQUEST_DISEASE, CVD_ROOT, EVAL_DOCS, REPO

PC_GROUPS_JSON = REPO / "data" / "atlas" / "pc_groups.json"
RISK_AREAS_JSON = REPO / "data" / "atlas" / "risk_areas.json"
SNAPSHOT = EVAL_DOCS / "pc_chunks_snapshot.json"
CVD_WORDS = "Cardiovascular disease"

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

# Short stable slugs for the case ids, one per risk area of data/atlas/risk_areas.json (2026-12-05).
# A slug never changes once cases were run under it; a symbol not listed here gets its own name in
# lower case (area_slug).
AREA_SLUGS = {
    "CardiovascularDisease": "cvd", "CoronaryHeartDisease": "chd", "AcuteMyocardialInfarction": "ami",
    "Angina": "angina", "CongestiveHeartFailure": "chf", "PeripheralArterialDisease": "pad", "Stroke": "stroke",
    "Hypertension": "htn", "Hypercholesterolemia": "hchol", "Hyperlipidemia": "hlip", "DiabetesMellitus": "dm",
    "DiabeticComplications": "dmc", "DiabeticPeripheralNeuropathy": "dpn", "DiabeticRetinopathy": "dr",
    "DiabeticFootUlcer": "dfu", "Obesity": "obesity", "ChronicKidneyDisease": "ckd", "ChronicLungDisease": "cld",
    "Asthma": "asthma", "Emphysema": "emph", "ChronicBronchitis": "cbr", "Pneumonia": "pneu",
    "CognitiveImpairment": "cog", "AlzheimersDisease": "alz", "ChronicLiverDisease": "liver", "Anemia": "anemia",
    "ThyroidDisease": "thyroid", "Arthritis": "arth", "Osteoporosis": "osteo", "HipFracture": "hipfx",
    "SpineFracture": "spinefx", "WristFracture": "wristfx", "Fracture": "fx", "VisualImpairment": "vis",
    "Falls": "falls", "Cancer": "cancer",
}
# Area names that start with a proper noun keep their capital inside a sentence.
_PROPER_FIRST_WORDS = ("Alzheimer",)


def norm(text: str) -> str:
    """atlas_v2.py:620, the normalisation ALIS uses to match a disease name to a PC row."""
    return " ".join("".join(ch if ch.isalnum() else " " for ch in text.lower()).split())


_CVD_NORMS = {norm(n) for n in CVD_NAMES}


def area_slug(symbol: str) -> str:
    return AREA_SLUGS.get(symbol) or symbol.lower()


@dataclass(frozen=True)
class Area:
    """One risk area: its KB disease symbol, the label a request sends for it, and how it is written."""
    symbol: str
    label: str      # the request's `disease`: the first of the area's alis_names
    words: str      # the area in plain words, for titles ("Chronic kidney disease")
    slug: str       # the case-id prefix

    @property
    def is_cvd(self) -> bool:
        return self.symbol == CVD_ROOT

    @property
    def phrase(self) -> str:
        """The area inside a sentence: 'chronic kidney disease', "Alzheimer's disease"."""
        if self.words.startswith(_PROPER_FIRST_WORDS):
            return self.words
        return self.words[:1].lower() + self.words[1:]

    def to_dict(self) -> dict:
        return {"symbol": self.symbol, "label": self.label, "words": self.words, "slug": self.slug}


CVD_AREA = Area(CVD_ROOT, CVD_REQUEST_DISEASE, CVD_WORDS, "cvd")


@dataclass
class PCRow:
    pc_group: str
    sex: str
    window: str
    diseases: list[str]
    mechanisms: list[str]
    order: int
    causes_of_death: list[str] = field(default_factory=list)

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
    # The risk area. The defaults are cardiovascular disease, whose cases read exactly as before.
    area: str = CVD_ROOT            # KB disease symbol
    area_words: str = CVD_WORDS     # the area in plain words, for the title
    area_phrase: str | None = None  # the area inside a sentence; None = the cardiovascular wording
    listed_by: str = "disease"      # "disease" (the rows associate it) | "cause_of_death" (they list it as one)

    def to_dict(self) -> dict:
        out = {"case_id": self.case_id, "sex": self.sex, "window": self.window,
               "pc_groups": self.pc_groups, "listed_as": self.listed_as,
               "mechanisms": self.mechanisms, "kind": self.kind, "request": self.request}
        if self.area != CVD_ROOT:
            out.update(area=self.area, area_words=self.area_words, area_phrase=self.area_phrase,
                       listed_by=self.listed_by)
        return out

    def title(self) -> str:
        sex = {"M": "male", "F": "female"}.get(self.sex, self.sex)
        return (f"{self.area_words}, {sex}, {self.window} risk window, "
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
        causes = _pick(r, "causes_of_death", "cause_of_death", default=[]) or []
        rows.append(PCRow(pc, sex, _window(str(_pick(r, "risk_window", "window", default=""))),
                          [str(d) for d in diseases], [str(m) for m in mechanisms], i, [str(c) for c in causes]))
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


def build_request(pc_groups: list[str], sex: str, window: str, disease: str = CVD_REQUEST_DISEASE) -> dict:
    """The request ALIS would send for this risk (contract, Input). pc_contributions is left out."""
    return {"disease": disease, "sex": sex, "pc_groups": list(pc_groups), "risk_window": window}


def case_id(sex: str, window: str, pc_groups: list[str], slug: str = "cvd") -> str:
    return f"{slug}-{sex}-{window}-{'+'.join(pc_groups)}"


def _assemble(chosen: list[tuple[PCRow, list[str]]], area: Area, listed_by: str, combos_per_window: int) -> list[Case]:
    """The cases of one risk area from its listing rows (each with the strings that list the area), per sex
    and window: every row alone, then the first `combos_per_window` two-row combinations by row order."""
    extra = {} if area.is_cvd else {"area": area.symbol, "area_words": area.words, "area_phrase": area.phrase,
                                    "listed_by": listed_by}
    cases: list[Case] = []
    for sex in ("M", "F"):
        for window in WINDOWS:
            group = [(r, listed) for r, listed in chosen if r.sex == sex and r.window == window]
            for r, listed in group:
                cases.append(Case(case_id(sex, window, [r.pc_group], area.slug), sex, window, [r.pc_group],
                                  listed, [m for m in r.mechanisms if m != "Indeterminate"],
                                  "single", build_request([r.pc_group], sex, window, area.label), **extra))
            for (a, la), (b, lb) in list(combinations(group, 2))[:combos_per_window]:
                pcs = [a.pc_group, b.pc_group]
                mechs = list(dict.fromkeys(m for m in a.mechanisms + b.mechanisms if m != "Indeterminate"))
                listed = list(dict.fromkeys(la + lb))
                cases.append(Case(case_id(sex, window, pcs, area.slug), sex, window, pcs, listed, mechs,
                                  "combination", build_request(pcs, sex, window, area.label), **extra))
    ids = [c.case_id for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate case ids")
    return cases


def build_cases(rows: list[PCRow] | None = None, combos_per_window: int = COMBOS_PER_WINDOW) -> list[Case]:
    """The cardiovascular cases (ids cvd-<sex>-<window>-<PC>[+<PC>])."""
    if rows is None:
        rows, _ = load_pc_rows()
    return _assemble([(r, r.cvd_listed()) for r in cvd_rows(rows)], CVD_AREA, "disease", combos_per_window)


# ---------------------------------------------------------------- every other risk area

def load_areas(path: Path | None = None) -> list[Area]:
    """The risk areas of data/atlas/risk_areas.json, in the file's order. Without the file: cardiovascular
    disease alone (the one area the harness can name itself)."""
    path = RISK_AREAS_JSON if path is None else Path(path)
    if not path.exists():
        return [CVD_AREA]
    areas = []
    for a in json.loads(path.read_text(encoding="utf-8")).get("areas", []):
        symbol, names = str(a.get("symbol") or ""), [str(n) for n in a.get("alis_names") or []]
        if not symbol or not names:
            continue
        if symbol == CVD_ROOT:
            areas.append(CVD_AREA)       # the label, words and slug the cardiovascular cases always had
            continue
        areas.append(Area(symbol, names[0], str(a.get("alis_entry") or names[0]), area_slug(symbol)))
    slugs = [a.slug for a in areas]
    if len(slugs) != len(set(slugs)):
        raise ValueError("two risk areas share a case-id slug: " + ", ".join(sorted({x for x in slugs if slugs.count(x) > 1})))
    return areas


def select_areas(spec: str | None, areas: list[Area] | None = None) -> list[Area]:
    """`spec`: None (cardiovascular disease only), "all", or symbols separated by commas (a slug or the
    request label is accepted too, case-insensitively). Unknown names raise ValueError naming the known ones."""
    if spec is None or not spec.strip():
        return [CVD_AREA]
    areas = load_areas() if areas is None else areas
    if spec.strip().lower() == "all":
        return list(areas)
    by_key: dict[str, Area] = {}
    for a in areas:
        for key in (a.symbol, a.slug, a.label, a.words):
            by_key.setdefault(norm(key), a)
    chosen, unknown = [], []
    for name in (x.strip() for x in spec.split(",")):
        if not name:
            continue
        a = by_key.get(norm(name))
        if a is None:
            unknown.append(name)
        elif a not in chosen:
            chosen.append(a)
    if unknown or not chosen:
        raise ValueError(f"unknown risk area(s) {', '.join(unknown) or '(none given)'}; known: "
                         + ", ".join(a.symbol for a in areas))
    return chosen


def _symbols(value) -> list[str]:
    """The KB symbols a map entry names, whatever its shape: 'Stroke', ['Stroke'], {'diseases': ['Stroke']},
    None. (data/atlas/pc_groups.json: disease_map entries are objects with a `diseases` list and sometimes
    `factors`, which are not diseases; cause_of_death_map entries are one symbol or null.)"""
    if isinstance(value, dict):
        value = value.get("diseases", value.get("disease"))
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value if v]
    return []


def load_pc_maps(path: Path | None = None) -> dict:
    """{"disease": {table string: [symbols]}, "cause_of_death": {table string: [symbols]}} from the PC rows
    file (data/atlas/pc_groups.json). A file without the maps (the ALIS snapshot) gives two empty maps, and
    then only rows written in symbols can list an area."""
    if path is None:
        path = PC_GROUPS_JSON if PC_GROUPS_JSON.exists() else SNAPSHOT
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    data = data if isinstance(data, dict) else {}
    return {"disease": {str(k): _symbols(v) for k, v in (data.get("disease_map") or {}).items()},
            "cause_of_death": {str(k): _symbols(v) for k, v in (data.get("cause_of_death_map") or {}).items()}}


def area_rows(rows: list[PCRow], symbol: str, maps: dict) -> tuple[list[tuple[PCRow, list[str]]], str | None]:
    """The early / late rows that list the area, each with the table strings that do, and how they list it:
    "disease" (a string of the row's `diseases` maps to the symbol), else "cause_of_death" (a string of its
    `causes_of_death` does), else ([], None). A row written in symbols lists the symbol itself."""
    in_window = [r for r in rows if r.window in WINDOWS]
    for by, attr in (("disease", "diseases"), ("cause_of_death", "causes_of_death")):
        table = maps.get(by) or {}
        hits = [(r, [x for x in getattr(r, attr) if x == symbol or symbol in table.get(x, ())]) for r in in_window]
        hits = [(r, listed) for r, listed in hits if listed]
        if hits:
            return hits, by
    return [], None


def build_area_cases(area: Area, rows: list[PCRow] | None = None, maps: dict | None = None,
                     combos_per_window: int = COMBOS_PER_WINDOW, limit: int | None = None) -> tuple[list[Case], dict]:
    """The cases of one risk area and what was done: {symbol, label, words, slug, rows_by, rows, built, cases,
    reason}. `limit` keeps the first N cases in order (None or 0: all). Cardiovascular disease goes through
    build_cases, so its cases are the ones the harness always ran. `reason` says why an area has no case."""
    if rows is None:
        rows, _ = load_pc_rows()
    if area.is_cvd:
        built, by, n_rows = build_cases(rows, combos_per_window), "disease", len(cvd_rows(rows))
    else:
        chosen, by = area_rows(rows, area.symbol, load_pc_maps() if maps is None else maps)
        built, n_rows = _assemble(chosen, area, by or "disease", combos_per_window), len(chosen)
    kept = built[:limit] if limit else built
    reason = None if built else (f"no early or late PC row lists {area.symbol}, as an associated disease or as a "
                                 "cause of death")
    return kept, {**area.to_dict(), "rows_by": by if built else None, "rows": n_rows, "built": len(built),
                  "cases": len(kept), "reason": reason}


def build_all_cases(areas: list[Area], rows: list[PCRow] | None = None, maps: dict | None = None,
                    combos_per_window: int = COMBOS_PER_WINDOW, per_area: int | None = None) -> tuple[list[Case], list[dict]]:
    """Every area's cases, area after area, and one info record per area (build_area_cases)."""
    if rows is None:
        rows, _ = load_pc_rows()
    cases, infos = [], []
    for area in areas:
        built, info = build_area_cases(area, rows, maps, combos_per_window, per_area)
        cases += built
        infos.append(info)
    ids = [c.case_id for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate case ids across risk areas")
    return cases, infos
