"""A read-only index of the knowledge-base facts the atlas-v2 baseline needs.

Nothing here decides an order. It reads the contract's fact and link atoms (CONTRACT.md, Facts and
Chaining links) from the atlas .metta files, the human study records of human_evidence.metta, the
DrugAge release CSV, and the GenAge / CellAge gene lists, so that the baseline sees the same
evidence the PLN ranker sees.
"""
from __future__ import annotations

import csv
import io
import json
import re
import zipfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from .common import CVD_SYMBOLS, REPO

DRUGAGE_ZIP = REPO / "data" / "drugage" / "dataset.zip"
GENAGE_HUMAN_ZIP = REPO / "data" / "genage" / "human_genes.zip"
GENAGE_MODELS_ZIP = REPO / "data" / "genage" / "models_genes.zip"
CELLAGE_ZIP = REPO / "data" / "cellage" / "cellAge.zip"
CELLAGE_SIGNATURES_ZIP = REPO / "data" / "cellage" / "cellSignatures.zip"
EPISTEMIC = REPO / "epistemic_calibration.metta"
HUMAN_EVIDENCE = REPO / "human_evidence.metta"
ATLAS_DATA = REPO / "data" / "atlas"

# Atlas KB files by the contract's file table (A and B); missing ones are skipped.
ATLAS_METTA = ("atlas_linage2_pc.metta", "atlas_pathways.metta", "atlas_compounds_cvd.metta")


# ---------------------------------------------------------------- s-expressions

_TOKEN = re.compile(r'\s+|;[^\n]*|"(?:[^"\\]|\\.)*"|[()]|[^\s()";]+')


def parse_sexprs(text: str) -> list:
    """Top-level expressions as nested lists; strings keep their quotes stripped."""
    stack: list[list] = [[]]
    for m in _TOKEN.finditer(text):
        tok = m.group(0)
        if tok[0].isspace() or tok[0] == ";":
            continue
        if tok == "(":
            stack.append([])
        elif tok == ")":
            if len(stack) == 1:
                raise ValueError("unbalanced ')'")
            done = stack.pop()
            stack[-1].append(done)
        elif tok[0] == '"':
            stack[-1].append(Str(tok[1:-1].replace('\\"', '"').replace("\\\\", "\\")))
        else:
            stack[-1].append(tok)
    if len(stack) != 1:
        raise ValueError("unbalanced '('")
    return stack[0]


class Str(str):
    """A MeTTa string literal (kept apart from symbols)."""


def _num(tok) -> float | None:
    try:
        return float(tok)
    except (TypeError, ValueError):
        return None


def _field(rec: list, name: str):
    for part in rec:
        if isinstance(part, list) and part and part[0] == name:
            return part[1] if len(part) > 1 else None
    return None


# ---------------------------------------------------------------- names

def name_key(name: str) -> str:
    """Case- and punctuation-insensitive key: 'Lactic_acid' == 'Lactic acid' == 'lactic-acid'."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


def camel_words(name: str) -> str:
    """'VitaminE' -> 'vitamin e', 'Candesartan_cilexetil' -> 'candesartan cilexetil'."""
    s = name.replace("_", " ")
    s = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", s)
    return s.lower().strip()


NULL_RESULTS = {"reportednull", "null", "no_effect", "noeffect", "no effect"}

# INN / KB name -> DrugAge spelling, where the two differ (stated, small, extendable).
DRUGAGE_SYNONYMS = {
    "sirolimus": "rapamycin",
    "acetylsalicylicacid": "aspirin",
    "candesartan": "candesartan cilexetil",
    "omega3": "fish oil",
}


@dataclass
class Effect:
    src: str
    dst: str
    sign: str
    strength: float
    confidence: float
    line: str = ""
    sources: list = field(default_factory=list)   # the EffectSource atoms paired with this Effect


@dataclass
class KBIndex:
    approved: set = field(default_factory=set)               # (compound, disease)
    candidates: dict = field(default_factory=lambda: defaultdict(list))   # disease -> [compound]
    effects: list = field(default_factory=list)              # [Effect]
    effect_sources: dict = field(default_factory=lambda: defaultdict(list))  # (src,dst) -> [dict]
    gene_in_pathway: dict = field(default_factory=lambda: defaultdict(set))  # pathway -> {gene}
    mechanism_pathway: dict = field(default_factory=lambda: defaultdict(set))  # mech -> {pathway}
    pc_mechanism: dict = field(default_factory=lambda: defaultdict(list))   # (pc, window) -> [mech]
    inheritance: dict = field(default_factory=lambda: defaultdict(set))    # child -> {parent}
    human_records: dict = field(default_factory=lambda: defaultdict(list))  # compound -> [dict]
    pmid_year: dict = field(default_factory=dict)            # pmid -> year
    tier_confidence: dict = field(default_factory=dict)      # EvidenceCategory -> float
    drugage: dict = field(default_factory=lambda: defaultdict(list))  # name_key -> [row]
    aging_genes: dict = field(default_factory=dict)          # HGNC symbol -> [field]
    human_nulls: dict = field(default_factory=lambda: defaultdict(list))  # compound -> [dict] from JSON snapshots
    files: list = field(default_factory=list)

    # ---------------------------------------------------------- loading

    @classmethod
    def load(cls, metta_files: list[Path] | None = None, *, drugage: bool = True,
             genes: bool = True, scan_json: bool = True) -> "KBIndex":
        kb = cls()
        if EPISTEMIC.exists():
            kb._read_epistemic(EPISTEMIC.read_text(encoding="utf-8"))
        if metta_files is None:
            metta_files = [REPO / f for f in ATLAS_METTA if (REPO / f).exists()]
            if HUMAN_EVIDENCE.exists():
                metta_files.append(HUMAN_EVIDENCE)
        for path in metta_files:
            kb.add_metta(Path(path))
        if drugage and DRUGAGE_ZIP.exists():
            kb._read_drugage()
        if genes:
            kb._read_genes()
        if scan_json and ATLAS_DATA.exists():
            for p in sorted(ATLAS_DATA.glob("*.json")):
                try:
                    kb._scan_json(json.loads(p.read_text(encoding="utf-8")))
                except (OSError, ValueError):
                    continue
        return kb

    def _read_epistemic(self, text: str) -> None:
        for m in re.finditer(r"\(=\s*\(evidence-confidence\s+(\w+)\)\s+([0-9.]+)\)", text):
            self.tier_confidence[m.group(1)] = float(m.group(2))

    def add_metta(self, path: Path) -> None:
        text = path.read_text(encoding="utf-8")
        self.files.append(path.name)
        line_of = _line_index(text)
        pubs: dict[str, dict] = defaultdict(dict)
        record_pub: dict[str, str] = {}
        last_effect: Effect | None = None
        for expr, start in _top_level_with_offsets(text):
            if not isinstance(expr, list) or not expr or not isinstance(expr[0], str):
                continue
            head, args = expr[0], expr[1:]
            where = f"{path.name}:{line_of(start)}"
            if head == "Approved" and len(args) >= 2:
                self.approved.add((args[0], args[1]))
            elif head == "CandidateFor" and len(args) >= 2:
                if args[1] not in self.candidates[args[0]]:
                    self.candidates[args[0]].append(args[1])
            elif head == "Effect" and len(args) == 4 and isinstance(args[3], list):
                stv = args[3]
                s, c = (_num(stv[1]), _num(stv[2])) if len(stv) == 3 else (None, None)
                last_effect = Effect(args[0], args[1], args[2], s or 0.0, c or 0.0, where)
                self.effects.append(last_effect)
                continue
            elif head == "EffectSource" and len(args) >= 5:
                src = {"source": args[2], "reference": str(args[3]), "tier": args[4], "file": where}
                self.effect_sources[(args[0], args[1])].append(src)
                # The contract puts each EffectSource on the line after its Effect; pair them by
                # adjacency, so two Effects of opposite sign between one pair keep their own sources.
                if last_effect is not None and (last_effect.src, last_effect.dst) == (args[0], args[1]):
                    last_effect.sources.append(src)
                    continue
            elif head == "GeneInPathway" and len(args) >= 2:
                self.gene_in_pathway[args[1]].add(args[0])
            elif head == "MechanismPathway" and len(args) >= 2:
                self.mechanism_pathway[args[0]].add(args[1])
            elif head == "PCMechanism" and len(args) >= 3:
                key = (args[0], args[1])
                if args[2] not in self.pc_mechanism[key]:
                    self.pc_mechanism[key].append(args[2])
            elif head == "Inheritance" and len(args) == 2 and all(isinstance(a, str) for a in args):
                self.inheritance[args[0]].add(args[1])
            elif head == "HumanEvidence" and len(args) >= 3:
                rec = {"id": args[0], "intervention": args[1], "outcome": args[2],
                       "design": _field(args, "design"), "result": _field(args, "result"),
                       "tier": _field(args, "tier"), "pmid": str(_field(args, "pmid") or ""),
                       "found": str(_field(args, "found") or ""), "file": where}
                self.human_records[args[1]].append(rec)
            elif head == "PubMedID" and len(args) == 2:
                pubs[args[0]]["pmid"] = str(args[1])
            elif head == "PublicationYear" and len(args) == 2:
                pubs[args[0]]["year"] = _num(args[1])
            elif head == "SupportedByPublication" and len(args) == 2:
                record_pub[args[0]] = args[1]
            last_effect = None
        for pub in pubs.values():
            if pub.get("pmid") and pub.get("year"):
                self.pmid_year[pub["pmid"]] = int(pub["year"])
        for recs in self.human_records.values():
            for rec in recs:
                pub = pubs.get(record_pub.get(rec["id"], ""), {})
                if not rec["pmid"] and pub.get("pmid"):
                    rec["pmid"] = pub["pmid"]
                if pub.get("year"):
                    rec["year"] = int(pub["year"])

    def _scan_json(self, value) -> None:
        """Collect {pmid: year} from any object carrying both, and human null results recorded as
        {"compound"|"name"|"intervention": ..., "result": "ReportedNull"|"null"} (snapshot files of A and B)."""
        if isinstance(value, dict):
            who = value.get("compound") or value.get("intervention") or value.get("name")
            if isinstance(who, str) and str(value.get("result", "")).lower() in NULL_RESULTS:
                self.human_nulls[who].append({k: value.get(k) for k in ("pmid", "result", "outcome", "title")})
            pmid, year = value.get("pmid"), value.get("year") or value.get("publication_year")
            if pmid and year:
                try:
                    self.pmid_year.setdefault(str(pmid), int(str(year)[:4]))
                except ValueError:
                    pass
            for v in value.values():
                self._scan_json(v)
        elif isinstance(value, list):
            for v in value:
                self._scan_json(v)

    def _read_drugage(self) -> None:
        with zipfile.ZipFile(DRUGAGE_ZIP) as z:
            text = z.read("drugage.csv").decode("utf-8")
        for row in csv.DictReader(io.StringIO(text)):
            self.drugage[name_key(row["compound_name"])].append(row)

    def _read_genes(self) -> None:
        def csv_rows(zpath, member, delim=","):
            if not zpath.exists():
                return []
            with zipfile.ZipFile(zpath) as z:
                return list(csv.DictReader(io.StringIO(z.read(member).decode("utf-8", "replace")), delimiter=delim))
        for r in csv_rows(GENAGE_HUMAN_ZIP, "genage_human.csv"):
            self.aging_genes.setdefault(r["symbol"].upper(), []).append("human_aging_link")
        for r in csv_rows(GENAGE_MODELS_ZIP, "genage_models.csv"):
            self.aging_genes.setdefault(r["symbol"].upper(), []).append("model_organism_link")
        for r in csv_rows(CELLAGE_ZIP, "cellage3.tsv", "\t"):
            self.aging_genes.setdefault(r["Gene symbol"].upper(), []).append("senescence_effect")
        for r in csv_rows(CELLAGE_SIGNATURES_ZIP, "signatures1.csv", ";"):
            self.aging_genes.setdefault(r["gene_symbol"].upper(), []).append("senescence_expression")

    # ---------------------------------------------------------- queries

    def is_cvd(self, disease: str) -> bool:
        seen, todo = set(), [disease]
        while todo:
            d = todo.pop()
            if d in CVD_SYMBOLS:
                return True
            if d in seen:
                continue
            seen.add(d)
            todo.extend(self.inheritance.get(d, ()))
        return False

    def is_approved_cvd(self, compound: str) -> bool:
        return any(c == compound and self.is_cvd(d) for c, d in self.approved)

    def targets(self, compound: str) -> set[str]:
        """Genes a compound acts on: its signed Effect links to Gene_* (ChEMBL mechanism targets)."""
        return {e.dst for e in self.effects if e.src == compound and e.dst.startswith("Gene_")}

    def drugage_rows(self, compound: str) -> list[dict]:
        for key in (name_key(compound), name_key(camel_words(compound))):
            rows = self.drugage.get(key) or self.drugage.get(name_key(DRUGAGE_SYNONYMS.get(key, "")))
            if rows:
                return rows
        return []

    def human_cvd_records(self, compound: str) -> list[dict]:
        return [r for r in self.human_records.get(compound, []) if self.is_cvd(r["outcome"])]


def _line_index(text: str):
    starts = [0] + [m.end() for m in re.finditer("\n", text)]

    def line_of(offset: int) -> int:
        lo, hi = 0, len(starts) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if starts[mid] <= offset:
                lo = mid
            else:
                hi = mid - 1
        return lo + 1
    return line_of


def _top_level_with_offsets(text: str):
    """Yield (expression, start offset) for each top-level expression."""
    depth, start = 0, None
    in_str = False
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if in_str:
            if ch == "\\":
                i += 2
                continue
            if ch == '"':
                in_str = False
        elif ch == ";":
            j = text.find("\n", i)
            i = n if j < 0 else j
            continue
        elif ch == '"':
            in_str = True
        elif ch == "(":
            if depth == 0:
                start = i
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0 and start is not None:
                exprs = parse_sexprs(text[start:i + 1])
                if exprs:
                    yield exprs[0], start
                start = None
        i += 1
