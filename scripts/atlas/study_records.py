#!/usr/bin/env python3
"""Study records: one record per paper the atlas knowledge base cites (docs/atlas_pln/STUDY_RECORDS.md).

A record says what the paper's PubMed abstract states about the study itself: its design, species, how many
participants, the arms and their sizes, each reported outcome with its effect, interval, p-value and the events per arm,
the follow-up, the population and the registry id. Every filled field keeps the sentence it was read from. A field the
abstract does not state is absent.

The abstracts were read by a model, field by field (the standing rule of this repository: free text is read by the
model, never by regular expressions). This script does not read abstracts and never fills a field. It does the parts
that are mechanical:

    collect   which papers the atlas `.metta` files at the repository root cite, and which links each one supports
    fetch     the PubMed abstract of every cited paper into a local cache (NCBI E-utilities; only PMIDs are sent)
    check     generic checks of the records against the abstracts, the knowledge base and a second, independent read
    render    docs/atlas_pln/STUDY_RECORDS.md, every table generated from data/atlas/study_records.json

    python scripts/atlas/study_records.py collect [--check]
    python scripts/atlas/study_records.py fetch   [--cache FILE]
    python scripts/atlas/study_records.py check   [--cache FILE]
    python scripts/atlas/study_records.py render  [--check]

The checks are generic: a number must be written in the sentence quoted for it, a quote must be in the abstract, an
effect must equal the one the knowledge base states for the same link. None of them knows how a paper phrases a result.

No `.metta` file is written by this script. The record format is a proposal (item B1 of the 11 Dec 2026 action points).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

ROOT = Path(__file__).resolve().parents[2]
RECORDS = ROOT / "data" / "atlas" / "study_records.json"
SECOND_READ = ROOT / "data" / "atlas" / "study_records_second_read.json"
DOC = ROOT / "docs" / "atlas_pln" / "STUDY_RECORDS.md"
#: the fetched abstracts; git-ignored (`.cache`), rebuilt by `fetch`
CACHE = ROOT / "data" / "atlas" / ".cache" / "study_abstracts.json"
SNAPSHOTS = ROOT / "data" / "atlas"
EPISTEMIC = ROOT / "epistemic_calibration.metta"
ATLAS_GLOB = "atlas_*.metta"

SCHEMA = "atlas-study-records/1"
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
USER_AGENT = "pln-atlas-evidence/1 (public-data client; no contact address configured)"


# ── s-expressions ───────────────────────────────────────────────────────────────────────────────────────────────

class Str(str):
    """A MeTTa string literal (kept apart from symbols)."""


_TOKEN = re.compile(r'\s+|;[^\n]*|"(?:[^"\\]|\\.)*"|[()]|[^\s()";]+')
#: a PubMed identifier as the knowledge base writes it inside a string or a comment: PMID:123, PMID 123
_PMID_TOKEN = re.compile(r"PMID[:\s]\s*([0-9]{1,9})(?![0-9])")
_BARE_PMID = re.compile(r"^[0-9]{1,9}\Z")


def parse_atoms(text: str) -> tuple[list[list], list[str]]:
    """(top-level expressions as nested lists, comment lines). Strings are `Str` with their quotes stripped."""
    stack: list[list] = [[]]
    comments: list[str] = []
    for m in _TOKEN.finditer(text):
        tok = m.group(0)
        if tok[0].isspace():
            continue
        if tok[0] == ";":
            comments.append(tok)
        elif tok == "(":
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
    return stack[0], comments


def pmids_in(text: str) -> list[str]:
    """The PubMed ids written in a string, in order, each once."""
    seen: list[str] = []
    for m in _PMID_TOKEN.finditer(text):
        if m.group(1) not in seen:
            seen.append(m.group(1))
    return seen


def _strings(atom: list) -> Iterator[Str]:
    for part in atom:
        if isinstance(part, list):
            yield from _strings(part)
        elif isinstance(part, Str):
            yield part


def _unparse(atom: Any) -> str:
    if isinstance(atom, list):
        return "(" + " ".join(_unparse(a) for a in atom) + ")"
    if isinstance(atom, Str):
        return '"' + atom.replace("\\", "\\\\").replace('"', '\\"') + '"'
    return str(atom)


def _stv(part: Any) -> Optional[list[float]]:
    if isinstance(part, list) and len(part) == 3 and part[0] == "stv":
        try:
            return [float(part[1]), float(part[2])]
        except ValueError:
            return None
    return None


# ── collect ─────────────────────────────────────────────────────────────────────────────────────────────────────

def tier_constants(path: Path = EPISTEMIC) -> dict[str, float]:
    """{evidence category: confidence} as epistemic_calibration.metta states them."""
    atoms, _ = parse_atoms(path.read_text(encoding="utf-8"))
    out: dict[str, float] = {}
    for a in atoms:
        if (len(a) == 3 and a[0] == "=" and isinstance(a[1], list) and len(a[1]) == 2
                and a[1][0] == "evidence-confidence" and isinstance(a[2], str)):
            try:
                out[a[1][1]] = float(a[2])
            except ValueError:
                pass
    return out


def collect(root: Path = ROOT, files: Optional[Iterable[Path]] = None) -> dict:
    """Every paper the atlas files cite, and what cites it.

    A link is one `(Effect from to sign (stv s c))` atom with the `(EffectSource from to kind "note" category)` that
    follows it. A paper supports a link when the link's note names its PMID, or an `(EvidenceId from to "PMID:n")` atom
    does. Where two links join the same pair, an EvidenceId goes to the link whose note names the paper, and to all of
    them when none does. Other atoms that name a paper (HumanNull, CandidateReason, ...) are kept as `facts`; a paper
    named only in a comment is listed under `comment_only`.
    """
    paths = sorted(files) if files is not None else sorted(root.glob(ATLAS_GLOB))
    links: list[dict] = []
    by_pair: dict[tuple[str, str], list[dict]] = defaultdict(list)
    evidence_ids: list[tuple[str, str, str, str]] = []
    facts: dict[str, list[dict]] = defaultdict(list)
    in_comments: dict[str, set[str]] = defaultdict(set)
    for path in paths:
        atoms, comments = parse_atoms(path.read_text(encoding="utf-8"))
        name = path.name
        for c in comments:
            for pmid in pmids_in(c):
                in_comments[pmid].add(name)
        last: Optional[dict] = None
        for a in atoms:
            head = a[0] if a and isinstance(a[0], str) else None
            if head == "Effect" and len(a) == 5 and _stv(a[4]) is not None:
                last = {"from": a[1], "to": a[2], "sign": a[3], "stv": _stv(a[4]), "file": name,
                        "source_kind": None, "category": None, "note": None}
                links.append(last)
                by_pair[(a[1], a[2])].append(last)
            elif head == "EffectSource" and len(a) == 6:
                if last is None or (last["from"], last["to"]) != (a[1], a[2]) or last["note"] is not None:
                    raise ValueError(f"{name}: EffectSource {a[1]} {a[2]} does not follow its Effect")
                last.update(source_kind=a[3], note=str(a[4]), category=a[5])
            elif head == "EvidenceId" and len(a) == 4:
                for pmid in pmids_in(a[3]):
                    evidence_ids.append((a[1], a[2], pmid, name))
            elif head == "HumanNull" and len(a) == 5 and _BARE_PMID.match(a[3]):
                facts[str(a[3])].append({"kind": head, "file": name, "atom": _unparse(a)})
            elif head is not None:
                for pmid in {p for s in _strings(a) for p in pmids_in(s)}:
                    facts[pmid].append({"kind": head, "file": name, "atom": _unparse(a)})

    support: dict[str, dict[int, set[str]]] = defaultdict(lambda: defaultdict(set))
    for link in links:
        for pmid in pmids_in(link["note"] or ""):
            support[pmid][id(link)].add("EffectSource")
    unattached: list[dict] = []
    for frm, to, pmid, name in evidence_ids:
        pair = by_pair.get((frm, to), [])
        named = [l for l in pair if pmid in pmids_in(l["note"] or "")]
        for link in (named or pair):
            support[pmid][id(link)].add("EvidenceId")
        if not pair:
            unattached.append({"from": frm, "to": to, "pmid": pmid, "file": name})
    by_id = {id(l): l for l in links}
    papers: dict[str, dict] = {}
    for pmid in sorted(set(support) | set(facts), key=int):
        supported = []
        for lid, where in support.get(pmid, {}).items():
            link = dict(by_id[lid])
            link["cited_in"] = sorted(where)
            supported.append(link)
        supported.sort(key=lambda l: (l["file"], l["from"], l["to"], l["note"] or ""))
        papers[pmid] = {"links": supported,
                        "facts": sorted(facts.get(pmid, []), key=lambda f: (f["file"], f["atom"]))}
    comment_only = {p: sorted(fs) for p, fs in sorted(in_comments.items(), key=lambda kv: int(kv[0])) if p not in papers}
    return {"files": [p.name for p in paths], "papers": papers, "comment_only": comment_only,
            "evidence_ids_without_link": unattached,
            "counts": {"links": len(links), "links_with_a_paper": len({lid for s in support.values() for lid in s}),
                       "papers": len(papers)}}


# ── the knowledge base's own structured effects (the snapshots the notes are generated from) ────────────────────

def snapshot_effects(folder: Path = SNAPSHOTS) -> list[dict]:
    """Every effect with an interval that a snapshot JSON states for a PMID: {pmid, from, value, ci_low, ci_high,
    measure, per, where}. Found by walking the files, not by their layout: an object with a `pmid` and either `hr` +
    `ci95` or an `effect` object holding `value` + `ci95`."""
    out: list[dict] = []

    def visit(node: Any, where: str) -> None:
        if isinstance(node, dict):
            pmid = node.get("pmid")
            eff = node.get("effect") if isinstance(node.get("effect"), dict) else None
            frm = node.get("compound") or node.get("symbol") or node.get("biomarker")
            if pmid and frm:
                if node.get("hr") is not None and node.get("ci95"):
                    out.append({"pmid": str(pmid), "from": frm, "value": float(node["hr"]),
                                "ci_low": float(node["ci95"][0]), "ci_high": float(node["ci95"][1]),
                                "measure": node.get("measure"), "per": None,
                                "derivation": node.get("ratio_derivation"), "quote": node.get("quote"),
                                "quote_location": node.get("quote_location"), "where": where})
                elif eff and eff.get("value") is not None and eff.get("ci95"):
                    out.append({"pmid": str(pmid), "from": frm, "value": float(eff["value"]),
                                "ci_low": float(eff["ci95"][0]), "ci_high": float(eff["ci95"][1]),
                                "measure": eff.get("metric"), "per": eff.get("per"),
                                "derivation": None, "quote": node.get("quote"),
                                "quote_location": node.get("quote_location"), "where": where})
            for k, v in node.items():
                visit(v, f"{where}.{k}")
        elif isinstance(node, list):
            for i, v in enumerate(node):
                visit(v, f"{where}[{i}]")

    for path in sorted(folder.glob("*.json")):
        if path.name.startswith("study_records"):
            continue
        visit(json.loads(path.read_text(encoding="utf-8")), path.name)
    return out


def kb_effect_of(link: dict, pmid: str, effects: list[dict]) -> Optional[dict]:
    """The structured effect the knowledge base states for this link and paper: the snapshot effect of the same PMID
    and source node whose value and both bounds are written in the link's note. None when the note states none."""
    note = link.get("note") or ""
    found = []
    for e in effects:
        if e["pmid"] != pmid or e["from"] != link["from"]:
            continue
        if all(_number_written(e[k], note) for k in ("value", "ci_low", "ci_high")):
            key = (e["value"], e["ci_low"], e["ci_high"])
            if key not in [(f["value"], f["ci_low"], f["ci_high"]) for f in found]:
                found.append(e)
    if not found:
        return None
    if len(found) > 1:
        raise ValueError(f"{link['from']} -> {link['to']} (PMID {pmid}): the note matches {len(found)} snapshot effects")
    e = found[0]
    return {k: e[k] for k in ("measure", "value", "ci_low", "ci_high", "per", "derivation", "quote_location", "where")}


# ── numbers and sentences ───────────────────────────────────────────────────────────────────────────────────────

_ODD_SPACES = dict.fromkeys(map(ord, "\u00a0\u2007\u2008\u2009\u200a\u202f"), " ")
#: a number as an abstract prints it: 17,802  0.56  .003  42; never the digits inside a word (HbA1c, NCT00239681)
_NUMBER = re.compile(r"(?<![A-Za-z0-9.])(?:[0-9]{1,3}(?:,[0-9]{3})+(?![0-9])(?:\.[0-9]+)?|[0-9]+\.[0-9]+|\.[0-9]+|[0-9]+)")
#: thousands grouped by spaces: 67 259
_SPACED = re.compile(r"(?<![A-Za-z0-9.,])[0-9]{1,3}(?: [0-9]{3})+(?![0-9.,])")


def numbers_in(text: str) -> list[float]:
    """Every number written in `text`. The raised decimal point of the Lancet is a decimal point; a comma or a space
    between groups of three digits is a thousands separator (a space-grouped number is returned joined and in parts,
    since `67 259` may also be two numbers). Signs are not read: a hyphen before a number is as often a range."""
    flat = text.translate(_ODD_SPACES).replace("\u00b7", ".")
    out = [float(m.group(0).replace(",", "")) for m in _NUMBER.finditer(flat)]
    out += [float(m.group(0).replace(" ", "")) for m in _SPACED.finditer(flat)]
    return out


def _number_written(x: float, text: str) -> bool:
    """`x` is written in `text` as a number (0.70 is 0.7; the sign is not compared)."""
    return any(abs(n - abs(float(x))) < 1e-9 for n in numbers_in(text))


_ABBREVIATIONS = frozenset({"vs", "e.g", "i.e", "approx", "al", "fig", "no", "resp", "ca", "cf", "dr", "st", "etc"})
_BOUNDARY = re.compile(r"[.!?][\"')\]]*\s+(?=[A-Z0-9(\[\"'])")


def split_sentences(text: str) -> list[str]:
    """`text` cut after a full stop, question mark or exclamation mark that is followed by a space and a capital, a
    digit or an opening bracket, except after a short list of abbreviations. A reading aid: a record quotes one or
    more of these units, and the checks only ask that a quote is in the abstract."""
    out: list[str] = []
    start = 0
    for m in _BOUNDARY.finditer(text):
        head = text[start:m.start()]
        last = head.rsplit(None, 1)[-1].lower() if head.split() else ""
        if last.strip("(") in _ABBREVIATIONS:
            continue
        out.append(text[start:m.end()].strip())
        start = m.end()
    if text[start:].strip():
        out.append(text[start:].strip())
    return out


def abstract_sentences(entry: dict) -> list[dict]:
    """[{label, text}]: the sentences of an abstract in order, each with the label of the part it is in."""
    return [{"label": p["label"], "text": s} for p in entry.get("abstract", []) for s in split_sentences(p["text"])]


# ── fetch (PubMed abstracts; only PMIDs leave this machine) ─────────────────────────────────────────────────────

def _text(node: Optional[ET.Element]) -> str:
    return " ".join("".join(node.itertext()).split()) if node is not None else ""


def parse_pubmed_xml(xml: str) -> dict[str, dict]:
    """{pmid: {title, journal, year, doi, publication_types, databanks, abstract: [{label, text}]}} of an efetch answer.
    The abstract is kept as PubMed sections it: one entry per labelled part, inline markup flattened to its text."""
    out: dict[str, dict] = {}
    for art in ET.fromstring(xml).iter("PubmedArticle"):
        cit = art.find("MedlineCitation")
        if cit is None:
            continue
        pmid = _text(cit.find("PMID"))
        article = cit.find("Article")
        if article is None:
            continue
        year = _text(article.find("Journal/JournalIssue/PubDate/Year")) or _text(
            article.find("Journal/JournalIssue/PubDate/MedlineDate"))[:4]
        doi = ""
        for aid in art.findall("PubmedData/ArticleIdList/ArticleId"):     # the article's own ids, not its references
            if aid.get("IdType") == "doi":
                doi = _text(aid)
        parts = [{"label": (p.get("Label") or "").strip(), "text": _text(p)}
                 for p in article.findall("Abstract/AbstractText")]
        out[pmid] = {
            "title": _text(article.find("ArticleTitle")),
            "journal": _text(article.find("Journal/ISOAbbreviation")) or _text(article.find("Journal/Title")),
            "year": int(year) if year.isdigit() else None,
            "doi": doi or None,
            "publication_types": [_text(t) for t in article.findall("PublicationTypeList/PublicationType")],
            "databanks": sorted({f"{_text(b.find('DataBankName'))}:{_text(a)}"
                                 for b in article.findall("DataBankList/DataBank")
                                 for a in b.findall("AccessionNumberList/AccessionNumber")}),
            "abstract": [p for p in parts if p["text"]],
        }
    return out


def abstract_text(entry: dict) -> str:
    """The abstract as one text: each part as `LABEL: text`, parts joined by a space, whitespace collapsed."""
    return " ".join((f"{p['label']}: " if p["label"] else "") + p["text"] for p in entry.get("abstract", []))


def abstract_sha(entry: dict) -> str:
    return hashlib.sha256(abstract_text(entry).encode("utf-8")).hexdigest()[:16]


def fetch_abstracts(pmids: Iterable[str], *, batch: int = 100, pause_s: float = 0.4, timeout_s: float = 60,
                    transport: Any = None) -> dict:
    """PubMed records of `pmids` through NCBI efetch. The request carries the PMIDs and nothing else (a generic client
    name as the User-Agent, no address, no key). `transport` is for tests (an httpx mock transport)."""
    import httpx

    todo = sorted({str(p) for p in pmids}, key=int)
    for p in todo:
        if not _BARE_PMID.match(p):
            raise ValueError(f"not a PMID: {p!r}")
    out: dict[str, dict] = {}
    with httpx.Client(timeout=timeout_s, transport=transport, headers={"User-Agent": USER_AGENT}) as client:
        for i in range(0, len(todo), batch):
            form = {"db": "pubmed", "id": ",".join(todo[i:i + batch]), "retmode": "xml"}
            for attempt in range(4):
                try:
                    resp = client.post(EUTILS, data=form)
                    resp.raise_for_status()
                    out.update(parse_pubmed_xml(resp.text))
                    break
                except httpx.HTTPError:                          # a transient NCBI refusal: wait and ask again
                    if attempt == 3:
                        raise
                    time.sleep(2.0 * (attempt + 1))
            if transport is None:
                time.sleep(pause_s)
    return out


def load_cache(path: Path = CACHE) -> dict[str, dict]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def cmd_fetch(args) -> int:
    got = collect()
    pmids = list(got["papers"]) + list(got["comment_only"])
    cache = load_cache(args.cache)
    missing = [p for p in pmids if p not in cache] if not args.refresh else pmids
    if missing:
        fetched = fetch_abstracts(missing)
        today = time.strftime("%Y-%m-%d")
        for pmid, entry in fetched.items():
            entry["retrieved"] = today
            cache[pmid] = entry
        args.cache.parent.mkdir(parents=True, exist_ok=True)
        args.cache.write_text(json.dumps(cache, indent=1, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    absent = [p for p in pmids if p not in cache]
    empty = [p for p in pmids if p in cache and not cache[p]["abstract"]]
    print(f"{len(pmids)} cited PMIDs; fetched {len(missing) - len(absent)} now; {len(absent)} not in PubMed's answer; "
          f"{len(empty)} without an abstract")
    for p in absent:
        print(f"  not returned: {p}")
    for p in empty:
        print(f"  no abstract: {p}  {cache[p]['title'][:90]}")
    return 0


# ── the record ──────────────────────────────────────────────────────────────────────────────────────────────────
#
# record = {pmid, pubmed: {title, journal, year, doi, publication_types, databanks, abstract_sha, retrieved},
#           read: {design, species, participants, studies, cases, controls, arms[], outcomes[], follow_up, population,
#                  registry_id},                      <- read by the model from the abstract; every field has a quote
#           links: [...], facts: [...]}               <- regenerated by `collect`; `outcome` is the reader's pointer
#
# Vocabularies are closed so that two readers can be compared field by field.

DESIGNS = ("randomised_trial", "secondary_analysis_of_trial", "non_randomised_trial", "meta_analysis_of_trials",
           "meta_analysis_of_observational_studies", "meta_analysis", "cohort", "case_control", "cross_sectional",
           "mendelian_randomisation", "genetic_association", "animal_study", "in_vitro", "narrative_review", "other")
MEASURES = {  # measure -> the scale its value is on
    "hazard_ratio": "ratio", "relative_risk": "ratio", "odds_ratio": "ratio", "rate_ratio": "ratio",
    "relative_reduction_percent": "percent_reduction",    # "reduced the risk by 19 percent": ratio = 1 - value/100
    "relative_increase_percent": "percent_increase",      # "a 48% excess risk": ratio = 1 + value/100
    "absolute_difference": "difference", "mean_difference": "difference", "percent_change": "percent_change",
    "standardised_mean_difference": "difference", "regression_coefficient": "difference", "other": "other"}
ARM_ROLES = ("intervention", "control", "exposed", "unexposed")  # the last two: the groups of an observational study
OUTCOME_ROLES = ("primary", "secondary", "safety", "other")
READ_FIELDS = ("design", "species", "participants", "studies", "cases", "controls", "arms", "outcomes", "follow_up",
               "population", "registry_id")
VERDICTS = ("reader_error", "knowledge_base_error", "not_in_abstract")


def _quotes(field: dict) -> list[str]:
    q = field.get("quote")
    return [q] if isinstance(q, str) else list(q or [])


def _flat(text: str) -> str:
    return " ".join(text.split())


def quoted_fields(read: dict) -> Iterator[tuple[str, dict, list[str]]]:
    """(path, field, the quotes that cover it) for every object under `read` that holds values: an object's quotes are
    its own `quote`, or those of the nearest object above it that has one."""
    def walk(node: Any, path: str, inherited: list[str]) -> Iterator[tuple[str, dict, list[str]]]:
        if isinstance(node, dict):
            own = _quotes(node) or inherited
            yield path, node, own
            for k, v in node.items():
                if k != "quote":
                    yield from walk(v, f"{path}.{k}", own)
        elif isinstance(node, list):
            for i, v in enumerate(node):
                yield from walk(v, f"{path}[{i}]", inherited)
    for name in READ_FIELDS:
        if name in read:
            yield from walk(read[name], name, [])


def _leaf_numbers(field: dict) -> Iterator[tuple[str, float]]:
    """(key, number) for the numbers a field states itself: its numeric values and the numbers inside its strings."""
    for k, v in field.items():
        if k in ("quote", "written", "arm", "sum_of"):
            continue
        if isinstance(v, bool) or v is None:
            continue
        if isinstance(v, (int, float)):
            yield k, float(v)
        elif isinstance(v, str):
            for n in numbers_in(v):
                yield k, n


def check_numbers(record: dict) -> list[str]:
    """Every number in a record is written in the sentence quoted for it. A number the abstract spells out in words
    carries `written` (the words), and then the words must be in the quote."""
    problems: list[str] = []
    for path, field, quotes in quoted_fields(record.get("read") or {}):
        text = " ".join(quotes)
        nums = list(_leaf_numbers(field))
        if "written" in field:
            if _flat(str(field["written"])).lower() not in _flat(text).lower():
                problems.append(f"{path}: {field['written']!r} is not in the quote")
            nums = [(k, n) for k, n in nums if k != "value"]
        if "sum_of" in field:                      # a total the abstract gives only as its parts
            parts = field["sum_of"]
            if not isinstance(parts, list) or len(parts) < 2 or sum(parts) != field.get("value"):
                problems.append(f"{path}: value is not the sum of sum_of")
            for part in parts if isinstance(parts, list) else []:
                if not _number_written(part, text):
                    problems.append(f"{path}.sum_of: {part:g} is not written in the quote")
            nums = [(k, n) for k, n in nums if k != "value"]
        if nums and not quotes:
            problems.append(f"{path}: numbers without a quote")
            continue
        for k, n in nums:
            if not _number_written(n, text):
                problems.append(f"{path}.{k}: {n:g} is not written in the quote")
    return problems


def check_quotes(record: dict, entry: Optional[dict]) -> list[str]:
    """Every quote is in the PubMed abstract (whitespace collapsed), and the abstract is the one that was read."""
    if entry is None:
        return ["the abstract is not in the cache (run `fetch`)"]
    problems: list[str] = []
    if record.get("pubmed", {}).get("abstract_sha") != abstract_sha(entry):
        problems.append("the cached abstract is not the one this record was read from (abstract_sha differs)")
    text = _flat(abstract_text(entry))
    for path, field, _ in quoted_fields(record.get("read") or {}):
        for q in _quotes(field):
            if _flat(q) not in text:
                problems.append(f"{path}: the quote is not in the abstract: {q[:70]!r}")
    return problems


def check_shape(record: dict) -> list[str]:
    """The record uses the closed vocabularies, every value has a quote, and an arm index names an arm."""
    problems: list[str] = []
    read = record.get("read") or {}
    for name in read:
        if name not in READ_FIELDS:
            problems.append(f"unknown field {name}")
    for name in ("design", "species", "participants", "studies", "cases", "controls", "follow_up", "population",
                 "registry_id"):
        f = read.get(name)
        if f is None:
            continue
        if "value" not in f or f["value"] in (None, ""):
            problems.append(f"{name}: no value")
        if not _quotes(f):
            problems.append(f"{name}: no quote")
    if "design" in read and read["design"].get("value") not in DESIGNS:
        problems.append(f"design: {read['design'].get('value')!r} is not in the vocabulary")
    for name in ("participants", "studies", "cases", "controls"):
        if name in read and not isinstance(read[name].get("value"), int):
            problems.append(f"{name}: not a whole number")
    arms = read.get("arms") or []
    for i, a in enumerate(arms):
        if a.get("role") not in ARM_ROLES:
            problems.append(f"arms[{i}]: role {a.get('role')!r}")
        if not a.get("label"):
            problems.append(f"arms[{i}]: no label")
        if "n" in a and not isinstance(a["n"], int):
            problems.append(f"arms[{i}].n: not a whole number")
    for i, o in enumerate(read.get("outcomes") or []):
        if not o.get("name"):
            problems.append(f"outcomes[{i}]: no name")
        if o.get("role") not in OUTCOME_ROLES:
            problems.append(f"outcomes[{i}]: role {o.get('role')!r}")
        if not _quotes(o):
            problems.append(f"outcomes[{i}]: no quote")
        eff = o.get("effect")
        if eff is not None:
            if eff.get("measure") not in MEASURES:
                problems.append(f"outcomes[{i}].effect: measure {eff.get('measure')!r}")
            if not isinstance(eff.get("value"), (int, float)):
                problems.append(f"outcomes[{i}].effect: no value")
            if ("ci_low" in eff) != ("ci_high" in eff):
                problems.append(f"outcomes[{i}].effect: half an interval")
            if "ci_low" in eff and not eff["ci_low"] <= eff["ci_high"]:
                problems.append(f"outcomes[{i}].effect: interval bounds out of order")
        for j, pa in enumerate(o.get("per_arm") or []):
            if not isinstance(pa.get("arm"), int) or not 0 <= pa["arm"] < len(arms):
                problems.append(f"outcomes[{i}].per_arm[{j}]: arm {pa.get('arm')!r} is not an index into arms")
            if "events" in pa and not isinstance(pa["events"], int):
                problems.append(f"outcomes[{i}].per_arm[{j}].events: not a whole number")
    n_out = len(read.get("outcomes") or [])
    for kind in ("links", "facts"):
        for i, l in enumerate(record.get(kind) or []):
            if "outcome" not in l:
                problems.append(f"{kind}[{i}]: no outcome pointer")
            elif l["outcome"] is None:
                if not l.get("outcome_note"):
                    problems.append(f"{kind}[{i}]: no outcome and no reason")
            elif not isinstance(l["outcome"], int) or not 0 <= l["outcome"] < n_out:
                problems.append(f"{kind}[{i}]: outcome {l['outcome']!r} is not an index into outcomes")
    return problems


# ── agreement with the knowledge base ───────────────────────────────────────────────────────────────────────────

def ratio_forms(effect: dict) -> list[tuple[float, Optional[float], Optional[float]]]:
    """The (value, low, high) a read effect stands for on the ratio scale: itself, and for a stated percentage
    reduction (increase) 1 - x/100 (1 + x/100), with the interval bounds carried through."""
    v, lo, hi = effect.get("value"), effect.get("ci_low"), effect.get("ci_high")
    if not isinstance(v, (int, float)):
        return []
    scale = MEASURES.get(effect.get("measure"), "other")
    if scale == "percent_reduction":
        f = lambda x: None if x is None else round(1 - x / 100.0, 6)   # noqa: E731
        return [(f(v), f(hi), f(lo))]
    if scale == "percent_increase":
        g = lambda x: None if x is None else round(1 + x / 100.0, 6)   # noqa: E731
        return [(g(v), g(lo), g(hi))]
    return [(float(v), lo, hi)]


def _same(a: Optional[float], b: Optional[float], tol: float = 5e-4) -> bool:
    return a is not None and b is not None and abs(float(a) - float(b)) <= tol


def agrees_with_kb(effect: Optional[dict], kb: dict) -> bool:
    """The read effect is the knowledge base's: value and both interval bounds equal as numbers."""
    if not effect:
        return False
    return any(_same(v, kb["value"]) and _same(lo, kb["ci_low"]) and _same(hi, kb["ci_high"])
               for v, lo, hi in ratio_forms(effect))


def kb_disagreements(record: dict) -> list[dict]:
    """One entry per link whose note states an effect with an interval that the record's outcome for that link does
    not state: {pmid, link, kb, read}."""
    out: list[dict] = []
    outcomes = (record.get("read") or {}).get("outcomes") or []
    for l in record.get("links") or []:
        kb = l.get("kb_effect")
        if not kb:
            continue
        o = outcomes[l["outcome"]] if isinstance(l.get("outcome"), int) and l["outcome"] < len(outcomes) else None
        eff = (o or {}).get("effect")
        if not agrees_with_kb(eff, kb):
            out.append({"pmid": record["pmid"], "link": f"{l['from']}>{l['to']}",
                        "kb": {k: kb[k] for k in ("measure", "value", "ci_low", "ci_high")},
                        "read": ({k: eff[k] for k in ("measure", "value", "ci_low", "ci_high") if k in eff}
                                 if eff else None)})
    return out


# ── the stored document ─────────────────────────────────────────────────────────────────────────────────────────

def link_key(link: dict) -> tuple:
    return (link.get("file"), link.get("from"), link.get("to"), link.get("note") or "")


def fact_key(fact: dict) -> tuple:
    return (fact.get("file"), fact.get("atom"))


def cited_links(paper: dict, pmid: str, effects: list[dict], pointers: dict[tuple, dict]) -> tuple[list, list]:
    """(links, facts) of one paper as the knowledge base cites it now: each link with the structured effect its note
    states (`kb_effect`, when it states one) and the reader's pointer to the outcome it rests on, kept by key."""
    links, facts = [], []
    for l in paper["links"]:
        link = dict(l)
        kb = kb_effect_of(l, pmid, effects)
        if kb:
            link["kb_effect"] = kb
        link.update(pointers.get(link_key(l), {}))
        links.append(link)
    for f in paper["facts"]:
        fact = dict(f)
        fact.update(pointers.get(fact_key(f), {}))
        facts.append(fact)
    return links, facts


def _pointers(record: dict) -> dict[tuple, dict]:
    out: dict[tuple, dict] = {}
    for l in record.get("links") or []:
        out[link_key(l)] = {k: l[k] for k in ("outcome", "outcome_note") if k in l}
    for f in record.get("facts") or []:
        out[fact_key(f)] = {k: f[k] for k in ("outcome", "outcome_note") if k in f}
    return out


def refresh(doc: dict, collected: dict, effects: list[dict]) -> dict:
    """`doc` with every record's links and facts set to what the knowledge base cites now. A record's reading is not
    touched; a link that is still there keeps the reader's outcome pointer; a newly cited paper gets an entry in
    `unread`, and a paper no longer cited is dropped from the links (its record stays, with no links)."""
    out = dict(doc)
    records = []
    for rec in doc.get("records", []):
        rec = dict(rec)
        paper = collected["papers"].get(rec["pmid"], {"links": [], "facts": []})
        rec["links"], rec["facts"] = cited_links(paper, rec["pmid"], effects, _pointers(rec))
        records.append(rec)
    out["records"] = sorted(records, key=lambda r: int(r["pmid"]))
    have = {r["pmid"] for r in records} | {n["pmid"] for n in doc.get("no_record", [])}
    cited = list(collected["papers"]) + list(collected["comment_only"])
    out["unread"] = sorted((p for p in cited if p not in have), key=int)
    out["files"] = collected["files"]
    return out


def load_doc(path: Path = RECORDS) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def dump_doc(doc: dict, path: Path = RECORDS) -> None:
    path.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def cmd_collect(args) -> int:
    doc = load_doc(args.records) if args.records.is_file() else {"schema": SCHEMA, "records": [], "no_record": []}
    fresh = refresh(doc, collect(), snapshot_effects())
    if args.check:
        if fresh != doc:
            print(f"{args.records.relative_to(ROOT)} is not what the knowledge base cites now: run `collect`")
            return 1
        print(f"{args.records.relative_to(ROOT)}: links and facts are current")
        return 0
    dump_doc(fresh, args.records)
    n_links = sum(len(r["links"]) for r in fresh["records"])
    print(f"wrote {args.records.relative_to(ROOT)}: {len(fresh['records'])} records, {n_links} links, "
          f"{len(fresh['unread'])} cited papers not read yet")
    return 0
