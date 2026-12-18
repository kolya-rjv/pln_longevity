"""A read-only index of the knowledge-base facts the atlas-v2 baseline needs.

Nothing here decides an order. It reads the contract's fact and link atoms (CONTRACT.md, Facts and
Chaining links) from the atlas .metta files, the human study records of human_evidence.metta, the
DrugAge rows, and the GenAge / CellAge gene lists.

DrugAge rows come from the file the ranker itself read, as its response names it
(`engine.drugage_source`, `engine.drugage_rows`): `use_ranker_drugage` loads that file and checks
the ranker's own row ids against it, or raises DrugAgeSourceError, and the run refuses to go on.
The rows are matched to compound names exactly as the ranker matches them
(ontology/drugage_selector._norm: lower case, separators dropped), with no synonym table, so the
baseline cannot see rows the ranker did not.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import zipfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from .common import CVD_ROOT, REPO

DRUGAGE_ZIP = REPO / "data" / "drugage" / "dataset.zip"
GENAGE_HUMAN_ZIP = REPO / "data" / "genage" / "human_genes.zip"
GENAGE_MODELS_ZIP = REPO / "data" / "genage" / "models_genes.zip"
CELLAGE_ZIP = REPO / "data" / "cellage" / "cellAge.zip"
CELLAGE_SIGNATURES_ZIP = REPO / "data" / "cellage" / "cellSignatures.zip"
EPISTEMIC = REPO / "kb/rules/epistemic_calibration.metta"
HUMAN_EVIDENCE = REPO / "kb/evidence/human_evidence.metta"
ATLAS_DATA = REPO / "data" / "atlas"

# Atlas KB files by the contract's file table (A and B); missing ones are skipped. The last one holds the
# pools and compound evidence of every risk area other than the cardiovascular root, and of the
# cardiovascular subtypes (the ranker's stack loads it for every request, pln_runner.ATLAS_DATA_FILES).
ATLAS_METTA = ("atlas_linage2_pc.metta", "atlas_pathways.metta", "atlas_compounds_cvd.metta",
               "atlas_compounds_risks.metta")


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
HARM_RESULTS = {"reportedharm", "harm"}

# ---------------------------------------------------------------- DrugAge rows

class DrugAgeSourceError(RuntimeError):
    """The baseline cannot read the DrugAge rows the ranker used; the run must not go on."""


_ETL_ROW_SPLIT = re.compile(r"(?=^\(InstanceOf\s+\S+\s+Experiment\))", re.M)
_ETL = {k: re.compile(v) for k, v in {
    "row_id": r"\(InstanceOf\s+(\S+)\s+Experiment\)",
    "compound_name": r"\(UsesIntervention\s+\S+\s+([^\s()]+)\)",
    "species": r"\(UsesSpecies\s+\S+\s+([^\s()]+)\)",
    "gender": r"\(HasSex\s+\S+\s+([^\s()]+)\)",
    "pubmed_id": r"\(ReportedIn\s+\S+\s+([^\s()]+)\)",
    "avg_lifespan_change_percent": r"\(AvgLifespanChangePercent\s+\S+\s+([-\d.eE]+)\)",
    "avg_lifespan_significance": r"\(AvgLifespanSignificance\s+\S+\s+([^\s()]+)\)",
}.items()}
_ETL_ITP = re.compile(r"\(IsITPStudy\s+\S+\)")
# The ETL's significance words -> the release CSV's codes (what ALIS's chunks carry).
_SIGNIFICANCE = {"Significant": "S", "NotSignificant": "NS", "Unreported": "NA"}


def _etl_rows(text: str) -> list[dict]:
    """Rows of a DrugAge ETL file (build/drugage_etl.metta, its sample, or a fixture in that shape), in
    the release CSV's column names so baseline.lifespan_findings reads both alike."""
    rows = []
    for part in _ETL_ROW_SPLIT.split(text):
        got = {k: (m.group(1) if (m := rx.search(part)) else "") for k, rx in _ETL.items()}
        if not (got["row_id"] and got["compound_name"]):
            continue
        got["species"] = got["species"].replace("_", " ")
        pmid = got["pubmed_id"]
        got["pubmed_id"] = pmid[5:] if pmid.startswith("PMID_") else pmid
        got["avg_lifespan_significance"] = _SIGNIFICANCE.get(got["avg_lifespan_significance"],
                                                             got["avg_lifespan_significance"] or "NA")
        got["ITP"] = "Yes" if _ETL_ITP.search(part) else "No"
        rows.append(got)
    return rows


def _csv_rows(text: str, name: str) -> list[dict]:
    rows = list(csv.DictReader(io.StringIO(text)))
    for i, row in enumerate(rows):
        row["row_id"] = f"{name}:{i + 2}"          # the CSV line (header is line 1)
    return rows


def load_drugage_rows(path: Path) -> list[dict]:
    """Every row of a DrugAge source: the release zip / CSV or an ETL .metta file."""
    path = Path(path)
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            return _csv_rows(z.read("drugage.csv").decode("utf-8"), "drugage.csv")
    text = path.read_text(encoding="utf-8")
    return _csv_rows(text, path.name) if path.suffix == ".csv" else _etl_rows(text)


def itp_validated(rows: list[dict]) -> bool:
    """ALIS's chunk flag itp_validated (atlas_v2.py:323, "ITP-validated (mouse, replicated in three labs)"),
    read from the rows: an ITP row that reports a significant lifespan gain. An ITP row with a null or
    negative result does not validate anything."""
    for r in rows:
        if r.get("ITP") != "Yes" or r.get("avg_lifespan_significance") != "S":
            continue
        try:
            if float(r.get("avg_lifespan_change_percent")) > 0:
                return True
        except (TypeError, ValueError):
            continue
    return False


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _ranker_row_ids(item: dict) -> set[str]:
    """The DrugAge row ids the ranker cites for an item (its animal_lifespan routes' evidence)."""
    animal = item.get("animal_lifespan") if isinstance(item, dict) else None
    out: set[str] = set()
    if isinstance(animal, dict):
        for route in animal.get("routes") or []:
            for ev in (route or {}).get("evidence") or []:
                out.update(str(r) for r in (ev or {}).get("rows") or [])
    return out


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
    null_facts: dict = field(default_factory=lambda: defaultdict(list))  # compound -> [{disease, pmid, tier, file}]
    files: list = field(default_factory=list)
    drugage_source: str | None = None                        # the file self.drugage was read from
    _drugage_cache: dict = field(default_factory=dict)       # resolved path -> (rows, sha256)

    # ---------------------------------------------------------- loading

    @classmethod
    def load(cls, metta_files: list[Path] | None = None, *, drugage: Path | bool | None = None,
             genes: bool = True, scan_json: bool = True) -> "KBIndex":
        """`drugage`: a DrugAge source file to read now (tests); by default none is read here, and a run
        takes the rows from the file the ranker names (use_ranker_drugage)."""
        kb = cls()
        if EPISTEMIC.exists():
            kb._read_epistemic(EPISTEMIC.read_text(encoding="utf-8"))
        if metta_files is None:
            metta_files = [REPO / f for f in ATLAS_METTA if (REPO / f).exists()]
            if HUMAN_EVIDENCE.exists():
                metta_files.append(HUMAN_EVIDENCE)
        for path in metta_files:
            kb.add_metta(Path(path))
        if drugage is True:
            drugage = DRUGAGE_ZIP
        if drugage:
            kb.set_drugage(Path(drugage))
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
            elif head == "HumanNull" and len(args) >= 3:
                # (HumanNull <compound> <disease> "<pmid>" <tier>): a trial that reported no effect
                self.null_facts[args[0]].append({"disease": args[1], "pmid": str(args[2]),
                                                 "tier": args[3] if len(args) > 3 else None, "file": where})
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

    def set_drugage(self, path: Path | None) -> None:
        """Index the rows of one DrugAge source by name key (None: no DrugAge rows at all)."""
        self.drugage = defaultdict(list)
        self.drugage_source = None if path is None else str(path)
        if path is None:
            return
        key = str(Path(path).resolve())
        if key not in self._drugage_cache:
            self._drugage_cache[key] = (load_drugage_rows(Path(path)), _file_sha256(Path(path)))
        for row in self._drugage_cache[key][0]:
            self.drugage[name_key(row["compound_name"])].append(row)

    def use_ranker_drugage(self, output: dict, pool: list[str], override: Path | None = None) -> dict:
        """Point the baseline at the DrugAge file the ranker read for `output`, and check it.

        Reads `engine.drugage_source` (a path; a bare file name is looked up at the repository root and
        in build/) and `engine.drugage_rows`. `override` is a local copy to use when the ranker's path
        is not readable here (a remote server); its file name must equal the ranker's. Then checks that
        every DrugAge row id the ranker cites for an item is a row of that compound in the file read.
        Returns what was checked; raises DrugAgeSourceError when the rows cannot be the same.

        Row counts: the ranker reports the rows of every compound of any pool in its stack
        (atlas_ranker.assemble_kb). When the stack holds one pool, that is this pool's count (`level`
        "pool"). When it holds several, the count is compared with the rows the baseline matches for
        every candidate of the KB files it read (`level` "stack"). Either match is "checked"."""
        engine = output.get("engine") or {}
        if "drugage_source" not in engine:
            raise DrugAgeSourceError(
                "the ranker's response does not report engine.drugage_source, so the baseline cannot read the "
                "DrugAge rows the ranker used; refusing to compare arms that may see different animal evidence")
        reported = engine.get("drugage_source")
        n_ranker = next((engine[k] for k in ("drugage_rows", "drugage_row_count", "drugage_n_rows")
                         if isinstance(engine.get(k), int)), None)
        if reported in (None, ""):
            if n_ranker:
                raise DrugAgeSourceError(f"the ranker reports {n_ranker} DrugAge rows but no drugage_source")
            self.set_drugage(None)
            return {"source": None, "ranker_rows": n_ranker or 0, "harness_rows": 0, "status": "no DrugAge rows",
                    "detail": "the ranker loaded no DrugAge rows; the baseline uses none either"}
        rp = Path(str(reported))
        tried = [rp] if rp.is_absolute() else [REPO / rp, REPO / "build" / rp.name, REPO / rp.name]
        path = next((p for p in tried if p.is_file()), None)
        via = "the ranker's path"
        if path is None and override is not None:
            if Path(override).name != rp.name:
                raise DrugAgeSourceError(f"--drugage-source {override} is not the file the ranker read ({reported})")
            if not Path(override).is_file():
                raise DrugAgeSourceError(f"--drugage-source {override} does not exist")
            path, via = Path(override), "a local copy given with --drugage-source"
        if path is None:
            raise DrugAgeSourceError(
                f"the ranker read DrugAge from {reported}, which is not readable here (tried "
                f"{', '.join(str(p) for p in tried)}); pass --drugage-source with a copy of that file")
        self.set_drugage(path)
        sha = self._drugage_cache[str(path.resolve())][1]
        missing: dict[str, list[str]] = {}
        for item in output.get("items") or []:
            cited = _ranker_row_ids(item)
            if not cited:
                continue
            have = {str(r.get("row_id")) for r in self.drugage_rows(item.get("name", ""))}
            lost = sorted(cited - have)
            if lost:
                missing[item.get("name", "?")] = lost
        if missing:
            raise DrugAgeSourceError(
                f"the ranker cites DrugAge rows that {path} does not hold for the same compounds: "
                + "; ".join(f"{n}: {', '.join(v[:5])}" for n, v in missing.items()))
        n_harness = sum(len(self.drugage_rows(n)) for n in pool)
        same_count = n_ranker is not None and n_harness == n_ranker
        stack = {c for compounds in self.candidates.values() for c in compounds}
        n_stack = sum(len(self.drugage_rows(c)) for c in sorted(stack)) if stack else None
        same_stack = not same_count and n_ranker is not None and n_stack == n_ranker
        out = {"source": str(path), "reported": str(reported), "via": via, "sha256": sha,
               "ranker_rows": n_ranker, "harness_rows": n_harness}
        if same_count:
            return {**out, "status": "checked", "level": "pool",
                    "detail": (f"same file; the ranker's {n_ranker} rows and the baseline's {n_harness} rows for the pool "
                               "agree, and every row the ranker cites is in it")}
        if same_stack:
            return {**out, "status": "checked", "level": "stack", "stack_rows": n_stack,
                    "detail": (f"same file; the ranker's {n_ranker} rows cover the candidates of every pool in its stack, "
                               f"and the baseline matches {n_stack} rows for those {len(stack)} candidates ({n_harness} "
                               "of them for this pool); every row the ranker cites is in it")}
        return {**out, "status": "row count differs", "stack_rows": n_stack,
                "detail": (f"same file, but the ranker reports {n_ranker} rows for its stack's candidates and the "
                           f"baseline matched {n_harness} for this pool (the stack may hold other pools' candidates); "
                           "every row the ranker cites is in it")}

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

    def disease_targets(self, disease: str = CVD_ROOT, depth: int = 4) -> list[str]:
        """The disease and its Inheritance subtypes, at most `depth` levels down: atlas_ranking.metta's rule
        (atlas-disease-target), used only when a ranker output carries no disease_targets."""
        children: dict[str, set] = defaultdict(set)
        for child, parents in self.inheritance.items():
            for p in parents:
                children[p].add(child)
        out, level = [disease], [disease]
        for _ in range(depth):
            level = sorted({c for d in level for c in children.get(d, ())} - set(out))
            out += level
        return out

    def is_approved_for(self, compound: str, targets) -> bool:
        return any(c == compound and d in targets for c, d in self.approved)

    def targets(self, compound: str) -> set[str]:
        """Genes a compound acts on: its signed Effect links to Gene_* (ChEMBL mechanism targets)."""
        return {e.dst for e in self.effects if e.src == compound and e.dst.startswith("Gene_")}

    def drugage_rows(self, compound: str) -> list[dict]:
        """The compound's rows, matched as the ranker matches them (drugage_selector._norm == name_key)."""
        return list(self.drugage.get(name_key(compound), []))

    def human_records_for(self, compound: str, targets) -> list[dict]:
        return [r for r in self.human_records.get(compound, []) if r["outcome"] in targets]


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
