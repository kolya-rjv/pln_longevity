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
    python scripts/atlas/study_records.py fetch   [--cache FILE] [--refresh]
    python scripts/atlas/study_records.py check   [--cache FILE] [--offline]
    python scripts/atlas/study_records.py render  [--check]

The checks are generic: a number must be written in the sentence quoted for it, a quote must be in the abstract, an
effect must equal the one the knowledge base states for the same link. None of them knows how a paper phrases a result.

No `.metta` file is written by this script. The record format is a proposal (item B1 of the 11 Dec 2026 action points).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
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
EPISTEMIC = ROOT / "kb/rules/epistemic_calibration.metta"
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
            # EvidenceId can prevent double counting without supplying an outcome.
            # Preserve the ranker's study grouping while exposing that distinction.
            note = link.get("note") or ""
            if f"overlaps the null outcome study PMID:{pmid}" in note:
                link["citation_role"] = "overlap_only"
            elif "class estimate (" in note:
                link["citation_role"] = "class_estimate"
            elif "bounded by its landmark trial in the parent risk area" in note:
                link["citation_role"] = "parent_ceiling"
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
    `ci95` (or `ci` with `ci_level`) or an `effect` object holding `value` + `ci95`."""
    out: list[dict] = []

    def visit(node: Any, where: str) -> None:
        if isinstance(node, dict):
            pmid = node.get("pmid")
            eff = node.get("effect") if isinstance(node.get("effect"), dict) else None
            frm = node.get("compound") or node.get("symbol") or node.get("biomarker")
            if pmid and frm:
                bounds = node.get("ci") or node.get("ci95")
                if node.get("hr") is not None and bounds:
                    out.append({"pmid": str(pmid), "from": frm, "value": float(node["hr"]),
                                "ci_low": float(bounds[0]), "ci_high": float(bounds[1]),
                                **({"ci_level": 100 * node["ci_level"]} if "ci" in node else {}),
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
    result = {k: e[k] for k in ("measure", "value", "ci_low", "ci_high", "per", "derivation", "quote_location", "where")}
    if "ci_level" in e:
        result["ci_level"] = e["ci_level"]
    return result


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

DESIGNS = ("randomised_trial", "controlled_trial", "secondary_analysis_of_trial", "non_randomised_trial", "meta_analysis_of_trials",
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
FOLLOW_UP_STATISTICS = ("median", "mean", "duration", "minimum", "maximum", "range")
FOLLOW_UP_UNITS = ("days", "weeks", "months", "years")
#: what looking at a disagreement with the knowledge base can conclude
VERDICTS = ("reader_error", "knowledge_base_error", "not_in_abstract")

_VALUE_KEYS = frozenset({"value", "quote", "written", "sum_of"})
_ARM_KEYS = frozenset({"label", "role", "n", "quote"})
_OUTCOME_KEYS = frozenset({"name", "role", "effect", "direction", "events_total", "participants", "studies", "controls",
                           "per_arm", "quote"})
_EFFECT_KEYS = frozenset({"measure", "value", "ci_low", "ci_high", "ci_level", "p_value", "per", "unit"})
_PER_ARM_KEYS = frozenset({"arm", "events", "n", "percent", "rate", "rate_unit", "value", "unit", "quote"})
_FOLLOW_UP_KEYS = frozenset({"value", "value_to", "unit", "statistic", "written", "quote"})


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


_P_SIGNS = ("<", "=", ">", "\u2264", "\u2265")


def _p_value_ok(p: Any) -> bool:
    """A p-value is a text: a comparison sign and the number as the abstract prints it ('<0.001', '=0.03',
    '=1.1 × 10-19'). No words: what a second p-value is for (non-inferiority, an interim adjustment) goes in the
    outcome's `direction`."""
    return (isinstance(p, str) and p[:1] in _P_SIGNS and bool(numbers_in(p)) and not any(ch.isalpha() for ch in p))


def _whole(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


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
        for k in sorted(set(f) - (_FOLLOW_UP_KEYS if name == "follow_up" else _VALUE_KEYS)):
            problems.append(f"{name}: unknown key {k}")
    fu = read.get("follow_up")
    if fu is not None:
        if fu.get("unit") not in FOLLOW_UP_UNITS:
            problems.append(f"follow_up: unit {fu.get('unit')!r} is not in the vocabulary")
        if "statistic" in fu and fu["statistic"] not in FOLLOW_UP_STATISTICS:
            problems.append(f"follow_up: statistic {fu['statistic']!r} is not in the vocabulary")
        for k in ("value", "value_to"):
            if k in fu and (isinstance(fu[k], bool) or not isinstance(fu[k], (int, float))):
                problems.append(f"follow_up.{k}: not a number")
    if "design" in read and read["design"].get("value") not in DESIGNS:
        problems.append(f"design: {read['design'].get('value')!r} is not in the vocabulary")
    for name in ("participants", "studies", "cases", "controls"):
        if name in read and not _whole(read[name].get("value")):
            problems.append(f"{name}: not a whole number")
    arms = read.get("arms") or []
    for i, a in enumerate(arms):
        if a.get("role") not in ARM_ROLES:
            problems.append(f"arms[{i}]: role {a.get('role')!r}")
        if not a.get("label"):
            problems.append(f"arms[{i}]: no label")
        if "n" in a and not _whole(a["n"]):
            problems.append(f"arms[{i}].n: not a whole number")
        for k in sorted(set(a) - _ARM_KEYS):
            problems.append(f"arms[{i}]: unknown key {k}")
    for i, o in enumerate(read.get("outcomes") or []):
        if not o.get("name"):
            problems.append(f"outcomes[{i}]: no name")
        if o.get("role") not in OUTCOME_ROLES:
            problems.append(f"outcomes[{i}]: role {o.get('role')!r}")
        if not _quotes(o):
            problems.append(f"outcomes[{i}]: no quote")
        for k in sorted(set(o) - _OUTCOME_KEYS):
            problems.append(f"outcomes[{i}]: unknown key {k}")
        for k in ("events_total", "participants", "studies", "controls"):
            if k in o and not _whole(o[k]):
                problems.append(f"outcomes[{i}].{k}: not a whole number")
        if "direction" in o and not (isinstance(o["direction"], str) and o["direction"].strip()):
            problems.append(f"outcomes[{i}].direction: not a text")
        eff = o.get("effect")
        if eff is not None:
            if eff.get("measure") not in MEASURES:
                problems.append(f"outcomes[{i}].effect: measure {eff.get('measure')!r}")
            if not _number(eff.get("value")):
                problems.append(f"outcomes[{i}].effect: no value")
            if ("ci_low" in eff) != ("ci_high" in eff):
                problems.append(f"outcomes[{i}].effect: half an interval")
            if "ci_low" in eff and "ci_high" in eff and not (_number(eff["ci_low"]) and _number(eff["ci_high"])
                                                             and eff["ci_low"] <= eff["ci_high"]):
                problems.append(f"outcomes[{i}].effect: interval bounds out of order")
            if "ci_level" in eff and not (_number(eff["ci_level"]) and 50 <= eff["ci_level"] < 100):
                problems.append(f"outcomes[{i}].effect.ci_level: {eff['ci_level']!r}")
            if "ci_level" in eff and "ci_low" not in eff:
                problems.append(f"outcomes[{i}].effect: an interval level without an interval")
            if "p_value" in eff and not _p_value_ok(eff["p_value"]):
                problems.append(f"outcomes[{i}].effect.p_value: {eff['p_value']!r} (a sign and a number, such as "
                                f"'<0.001' or '=0.03', and no words)")
            for k in ("per", "unit"):
                if k in eff and not (isinstance(eff[k], str) and eff[k].strip()):
                    problems.append(f"outcomes[{i}].effect.{k}: not a text")
            for k in sorted(set(eff) - _EFFECT_KEYS):
                problems.append(f"outcomes[{i}].effect: unknown key {k}")
        for j, pa in enumerate(o.get("per_arm") or []):
            if not _whole(pa.get("arm")) or not 0 <= pa["arm"] < len(arms):
                problems.append(f"outcomes[{i}].per_arm[{j}]: arm {pa.get('arm')!r} is not an index into arms")
            for k in ("events", "n"):
                if k in pa and not _whole(pa[k]):
                    problems.append(f"outcomes[{i}].per_arm[{j}].{k}: not a whole number")
            for k in ("percent", "rate", "value"):
                if k in pa and not _number(pa[k]):
                    problems.append(f"outcomes[{i}].per_arm[{j}].{k}: not a number")
            size = pa.get("n")
            if size is None and "participants" not in o and _whole(pa.get("arm")) and 0 <= pa["arm"] < len(arms):
                size = arms[pa["arm"]].get("n")
            if _whole(pa.get("events")) and _whole(size) and pa["events"] > size:
                problems.append(f"outcomes[{i}].per_arm[{j}]: more with the event than the group has members")
            if ("rate" in pa) != ("rate_unit" in pa):
                problems.append(f"outcomes[{i}].per_arm[{j}]: a rate needs its unit, and a rate unit a rate")
            if "unit" in pa and "value" not in pa:
                problems.append(f"outcomes[{i}].per_arm[{j}]: a unit without a value")
            if not set(pa) & {"events", "percent", "rate", "value"}:
                problems.append(f"outcomes[{i}].per_arm[{j}]: states nothing")
            for k in sorted(set(pa) - _PER_ARM_KEYS):
                problems.append(f"outcomes[{i}].per_arm[{j}]: unknown key {k}")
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
    """Compare ratio, bounds and, when both readings specify it, coverage in percent."""
    if not effect:
        return False
    if "ci_level" in kb and "ci_level" in effect and not _same(effect["ci_level"], kb["ci_level"]):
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

#: the parts of the stored document, in the order they are written (the records last: they are the bulk)
DOCUMENT_KEYS = ("schema", "reading", "collection", "unread", "no_record", "kb_disagreements", "kb_observations",
                 "records")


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


def refresh(doc: dict, collected: dict, effects: list[dict], tiers: Optional[dict[str, float]] = None) -> dict:
    """`doc` with every record's links and facts set to what the knowledge base cites now. A record's reading is not
    touched; a link that is still there keeps the reader's outcome pointer; a newly cited paper gets an entry in
    `unread`, and a paper no longer cited is dropped from the links (its record stays, with no links). `collection`
    keeps what the collector counted and the tier constants of the day, so that `render` needs this file alone."""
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
    out.pop("files", None)
    out["collection"] = {"files": collected["files"], "counts": collected["counts"],
                         "comment_only": collected["comment_only"],
                         "evidence_ids_without_link": collected["evidence_ids_without_link"],
                         "tier_constants": dict(sorted((tiers if tiers is not None else tier_constants()).items()))}
    for name in ("kb_disagreements", "kb_observations", "no_record"):
        out.setdefault(name, [])
    first = [k for k in DOCUMENT_KEYS if k in out]
    return {k: out[k] for k in first + [k for k in out if k not in first]}


def load_doc(path: Path = RECORDS) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def dump_doc(doc: dict, path: Path = RECORDS) -> None:
    path.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def cmd_collect(args) -> int:
    doc = load_doc(args.records) if args.records.is_file() else {"schema": SCHEMA, "records": [], "no_record": []}
    fresh = refresh(doc, collect(), snapshot_effects())
    if args.check:
        if fresh != doc:
            print(f"{_rel(args.records)} is not what the knowledge base cites now: run `collect`")
            return 1
        print(f"{_rel(args.records)}: links and facts are current")
        return 0
    dump_doc(fresh, args.records)
    n_links = sum(len(r["links"]) for r in fresh["records"])
    print(f"wrote {_rel(args.records)}: {len(fresh['records'])} records, {n_links} links, "
          f"{len(fresh['unread'])} cited papers not read yet")
    return 0


# ── what a record gives downstream ──────────────────────────────────────────────────────────────────────────────

TREATED_ROLES = ("intervention", "exposed")
COMPARISON_ROLES = ("control", "unexposed")
DESIGN_GROUPS = (
    ("trials", ("randomised_trial", "controlled_trial", "secondary_analysis_of_trial", "non_randomised_trial")),
    ("meta-analyses", ("meta_analysis_of_trials", "meta_analysis_of_observational_studies", "meta_analysis")),
    ("observational", ("cohort", "case_control", "cross_sectional")),
    ("genetic", ("mendelian_randomisation", "genetic_association")),
    ("other", ("animal_study", "in_vitro", "narrative_review", "other")),
)
#: the two readings of "how many observations is full confidence worth" compared in the document:
#: lib_pln's count-to-confidence (k = 1) and PeTTaChainer's default (k = 800)
K_LIBPLN, K_PETTACHAINER = 1.0, 800.0
#: the levels of `two_sided`, best first
TWO_SIDED_LEVELS = ("counts_and_sizes", "counts", "percent_and_sizes", "percent", "rates")


def count_to_confidence(n: float, k: float) -> float:
    """c = n / (n + k), as `pln_chat/core/tv_policy.py` writes it."""
    return n / (n + k)


def design_group(record: dict) -> str:
    design = ((record.get("read") or {}).get("design") or {}).get("value")
    for name, members in DESIGN_GROUPS:
        if design in members:
            return name
    return "other"


def side_of(role: Optional[str]) -> Optional[str]:
    if role in TREATED_ROLES:
        return "treated"
    if role in COMPARISON_ROLES:
        return "comparison"
    return None


def study_size(record: dict) -> Optional[dict]:
    """{n, basis}: how many people the study's analysis is of, as the abstract states it. The stated number of
    participants; else cases plus controls; else the largest number stated for one of its outcomes."""
    read = record.get("read") or {}
    if "participants" in read:
        return {"n": read["participants"]["value"], "basis": "participants"}
    if "cases" in read and "controls" in read:
        return {"n": read["cases"]["value"] + read["controls"]["value"], "basis": "cases + controls"}
    sizes = [o["participants"] for o in read.get("outcomes") or [] if "participants" in o]
    if sizes:
        return {"n": max(sizes), "basis": "largest outcome"}
    return None


def outcome_of(record: dict, pointer: dict) -> Optional[dict]:
    """The outcome a link or a fact of the record points at; None when it points at none."""
    outcomes = (record.get("read") or {}).get("outcomes") or []
    i = pointer.get("outcome")
    return outcomes[i] if isinstance(i, int) and not isinstance(i, bool) and 0 <= i < len(outcomes) else None


def arm_results(record: dict, outcome: dict) -> list[dict]:
    """The per-arm entries of an outcome, each with its arm's label, side and size: the size stated with the result,
    else the size of the arm. An outcome that states its own number of participants was analysed in fewer people than
    were enrolled, so there the arm's size is not the denominator and is not used."""
    arms = (record.get("read") or {}).get("arms") or []
    whole_arms = "participants" not in outcome
    out = []
    for pa in outcome.get("per_arm") or []:
        arm = arms[pa["arm"]] if 0 <= pa.get("arm", -1) < len(arms) else {}
        row = {"arm": pa.get("arm"), "label": arm.get("label"), "side": side_of(arm.get("role")),
               "n": pa.get("n", arm.get("n") if whole_arms else None)}
        row.update({k: pa[k] for k in ("events", "percent", "rate", "rate_unit", "value", "unit") if k in pa})
        out.append(row)
    return out


def two_sided(record: dict, outcome: Optional[dict]) -> Optional[dict]:
    """What the abstract gives towards a rule stated on both sides (the outcome with the treatment and without it):
    {level, treated: [...], comparison: [...]}, or None. Levels, best first:

        counts_and_sizes   the number with the event and the size, for a treated and a comparison arm
        counts             the number with the event for both, a size missing
        percent_and_sizes  the percentage with the event and the size for both (a count would be derived, not stated)
        percent            the percentage with the event for both
        rates              a rate per person-time for both
    """
    if not outcome:
        return None
    rows = arm_results(record, outcome)
    for key, with_sizes, without in (("events", "counts_and_sizes", "counts"),
                                     ("percent", "percent_and_sizes", "percent"), ("rate", None, "rates")):
        treated = [r for r in rows if r["side"] == "treated" and key in r]
        comparison = [r for r in rows if r["side"] == "comparison" and key in r]
        if treated and comparison:
            sized = with_sizes and all(r.get("n") is not None for r in treated + comparison)
            return {"level": with_sizes if sized else without, "treated": treated, "comparison": comparison}
    return None


# ── the second, independent read ────────────────────────────────────────────────────────────────────────────────

SAMPLE_FRACTION = 0.2
SAMPLE_SALT = "atlas-study-records/second-read/1"
SECOND_SCHEMA = "atlas-study-records-second-read/1"


def sample_pmids(pmids: Iterable[str], fraction: float = SAMPLE_FRACTION) -> list[str]:
    """The papers a second reader reads: the first ceil(fraction * N) of the PMIDs ordered by sha256(salt:pmid). The
    same papers every time for the same set, and nothing in a record can influence the choice."""
    ids = sorted({str(p) for p in pmids}, key=int)
    ranked = sorted(ids, key=lambda p: hashlib.sha256(f"{SAMPLE_SALT}:{p}".encode("utf-8")).hexdigest())
    return sorted(ranked[:math.ceil(fraction * len(ids) - 1e-9)], key=int)


def _value(read: dict, name: str) -> Any:
    return (read.get(name) or {}).get("value")


_WORD = re.compile(r"[a-z]+")
_ID_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]*[0-9][A-Za-z0-9-]*")


def _species_of(read: dict) -> Optional[frozenset]:
    v = _value(read, "species")
    return frozenset(w for w in _WORD.findall(str(v).lower()) if w not in ("and", "or")) if v else None


def _registry_of(read: dict) -> Optional[frozenset]:
    v = _value(read, "registry_id")
    return frozenset(m.group(0).upper() for m in _ID_TOKEN.finditer(str(v))) if v else None


def _follow_up_of(read: dict) -> Optional[tuple]:
    f = read.get("follow_up")
    return (float(f["value"]), float(f["value_to"]) if "value_to" in f else None, f.get("unit")) if f else None


def _arm_sizes_of(read: dict) -> Optional[tuple]:
    sizes = sorted((side_of(a.get("role")) or "", a["n"]) for a in read.get("arms") or [] if "n" in a)
    return tuple(sizes) or None


def _quoted_sentences(field: Optional[dict]) -> Optional[frozenset]:
    if not field:
        return None
    return frozenset(_flat(s) for q in _quotes(field) for s in split_sentences(q))


def _p_text(p: Optional[str]) -> Any:
    """A p-value as it is compared: (sign, number) when it is one number ('<.001' is '<0.001'), else its text."""
    if not p:
        return None
    flat = "".join(str(p).split()).lower()
    nums = numbers_in(flat[1:])
    return (flat[0], nums[0]) if len(nums) == 1 and not any(ch.isalpha() for ch in flat) else flat


def _close(x: Any, y: Any) -> bool:
    if isinstance(x, tuple) and isinstance(y, tuple):
        return len(x) == len(y) and all(_close(a, b) for a, b in zip(x, y))
    if _number(x) and _number(y):
        return _same(x, y)
    return x == y


def _overlap(x: frozenset, y: frozenset) -> bool:
    return bool(x & y)


#: (field, what is compared) for one paper; the value is None when the reader left the field empty
STUDY_FIELDS: tuple = (
    ("design", lambda r: _value(r, "design"), _close),
    ("species", _species_of, _close),
    ("participants", lambda r: _value(r, "participants"), _close),
    ("studies", lambda r: _value(r, "studies"), _close),
    ("cases", lambda r: _value(r, "cases"), _close),
    ("controls", lambda r: _value(r, "controls"), _close),
    ("arm sizes", _arm_sizes_of, _close),
    ("follow-up (value and unit)", _follow_up_of, _close),
    ("follow-up statistic", lambda r: (r.get("follow_up") or {}).get("statistic"), _close),
    ("population (same sentence quoted)", lambda r: _quoted_sentences(r.get("population")), _overlap),
    ("registry id", _registry_of, _close),
)


def _per_arm_of(record: dict, outcome: Optional[dict], keys: tuple) -> Optional[tuple]:
    if not outcome:
        return None
    rows = sorted((r["side"] or "", k, float(r[k])) for r in arm_results(record, outcome) for k in keys if k in r)
    return tuple(rows) or None


def _effect_of(outcome: Optional[dict], key: str) -> Any:
    return ((outcome or {}).get("effect") or {}).get(key)


def _interval_of(outcome: Optional[dict]) -> Optional[tuple]:
    eff = (outcome or {}).get("effect") or {}
    return (float(eff["ci_low"]), float(eff["ci_high"])) if "ci_low" in eff else None


#: (field, what is compared) for the outcome one link (or fact) of a paper rests on
LINK_FIELDS: tuple = (
    ("an outcome named for the link", lambda rec, o: True if o is not None else None, _close),
    ("effect measure", lambda rec, o: _effect_of(o, "measure"), _close),
    ("effect value", lambda rec, o: _effect_of(o, "value"), _close),
    ("interval", lambda rec, o: _interval_of(o), _close),
    ("interval level", lambda rec, o: _effect_of(o, "ci_level"), _close),
    ("p-value", lambda rec, o: _p_text(_effect_of(o, "p_value")), _close),
    ("events per arm", lambda rec, o: _per_arm_of(rec, o, ("events",)), _close),
    ("other per-arm figures", lambda rec, o: _per_arm_of(rec, o, ("percent", "rate", "value")), _close),
    ("events in all arms together", lambda rec, o: (o or {}).get("events_total"), _close),
    ("the outcome's own number of participants", lambda rec, o: (o or {}).get("participants"), _close),
)


def _anchors(record: dict) -> list[tuple[str, tuple, dict]]:
    """(label, key, pointer) of every link and fact of a record. A link's key is its file and its two ends (with its
    place among the links that join the same pair), so that a reworded note does not separate the two reads."""
    out: list[tuple[str, tuple, dict]] = []
    seen: dict[tuple, int] = defaultdict(int)
    for l in record.get("links") or []:
        pair = (l.get("file"), l.get("from"), l.get("to"))
        out.append((f"{l['from']}>{l['to']}", ("link",) + pair + (seen[pair],), l))
        seen[pair] += 1
    out += [(f["atom"], ("fact",) + fact_key(f), f) for f in record.get("facts") or []]
    return out


def first_read_as_compared(doc: dict, second: dict) -> dict[str, dict]:
    """{pmid: record} of the first read as the second reader's records were compared with it: a record corrected
    afterwards is taken as it was (`second["corrected_after"]` keeps it)."""
    before = {c["pmid"]: c["before"] for c in second.get("corrected_after") or []}
    first = {r["pmid"]: before.get(r["pmid"], r) for r in doc.get("records") or []}
    # Retired attributions still belong in the historical reader-agreement comparison.
    for pmid, links in second.get("retired_links_first_read", {}).items():
        record = first[pmid]
        first[pmid] = {**record, "links": record["links"] + links}
    return first


def agreement(first: dict[str, dict], second: dict, pmids: Optional[Iterable[str]] = None) -> dict:
    """Field by field, how often the two reads say the same thing, over the papers read twice (study fields) and
    over their links and facts (outcome fields). `pmids` keeps the count to those papers.

    For each field: `units`, `both_empty`, `same`, `differ` (both filled, not the same), `first_only`, `second_only`.
    `differences` lists every unit that is not `same` or `both_empty`. The last row asks a looser question of the
    effect value: is the first read's value for a link stated by the second read for any outcome of the paper?
    """
    def tally() -> dict:
        return {"units": 0, "both_empty": 0, "same": 0, "differ": 0, "first_only": 0, "second_only": 0}

    def show(v: Any) -> Any:
        if isinstance(v, frozenset):
            return sorted(v)
        if isinstance(v, tuple):
            return [show(x) for x in v]
        return v

    rows = {name: tally() for name, _, _ in STUDY_FIELDS + LINK_FIELDS}
    anywhere = tally()
    differences: list[dict] = []

    def count(name: str, a: Any, b: Any, same: Any, pmid: str, anchor: Optional[str]) -> None:
        row = rows[name]
        row["units"] += 1
        if a is None and b is None:
            row["both_empty"] += 1
            return
        if a is not None and b is not None and same(a, b):
            row["same"] += 1
            return
        kind = "differ" if a is not None and b is not None else ("first_only" if b is None else "second_only")
        row[kind] += 1
        differences.append({"pmid": pmid, "anchor": anchor, "field": name, "kind": kind,
                            "first": show(a), "second": show(b)})

    only = None if pmids is None else {str(p) for p in pmids}
    for rec2 in second.get("records") or []:
        rec1 = first.get(rec2["pmid"])
        if rec1 is None or (only is not None and rec2["pmid"] not in only):
            continue
        r1, r2 = rec1.get("read") or {}, rec2.get("read") or {}
        for name, get, same in STUDY_FIELDS:
            count(name, get(r1), get(r2), same, rec2["pmid"], None)
        by_key = {key: pointer for _, key, pointer in _anchors(rec2)}
        for label, key, p1 in _anchors(rec1):
            p2 = by_key.get(key)
            if p2 is None:
                continue
            o1, o2 = outcome_of(rec1, p1), outcome_of(rec2, p2)
            for name, get, same in LINK_FIELDS:
                count(name, get(rec1, o1), get(rec2, o2), same, rec2["pmid"], label)
            v1 = _effect_of(o1, "value")
            if v1 is not None:
                anywhere["units"] += 1
                stated = [_effect_of(o, "value") for o in r2.get("outcomes") or []]
                anywhere["same" if any(v is not None and _same(v, v1) for v in stated) else "first_only"] += 1
    fields = [dict(field=name, level="paper", **rows[name]) for name, _, _ in STUDY_FIELDS]
    fields += [dict(field=name, level="link", **rows[name]) for name, _, _ in LINK_FIELDS]
    fields.append(dict(field="effect value, stated for any outcome of the paper", level="link", **anywhere))
    return {"fields": fields, "differences": differences}


def agreement_rate(row: dict) -> Optional[float]:
    """Of the units where at least one reader filled the field, the share where both state the same."""
    filled = row["units"] - row["both_empty"]
    return row["same"] / filled if filled else None


# ── check ───────────────────────────────────────────────────────────────────────────────────────────────────────

#: what reading an abstract can turn up about the link that cites it (kind -> how the document heads it)
OBSERVATION_KINDS = {
    "outcome_differs": "The number is for another outcome than the link's",
    "exposure_or_comparison": "The treatment, the exposure or the comparison is not what the link or its note says",
    "interval_level": "The interval is not a 95% one",
    "evidence_kind": "The stored evidence kind does not fit what the abstract describes",
    "paper_does_not_report_it": "The abstract does not report what the link says",
    "stated_for_the_opposite_change": "The estimate is for the opposite change; the link's direction is consistent with it",
    "source_of_the_number": "Where the stored number comes from",
    "other": "Other",
}


def record_problems(doc: dict, cache: Optional[dict[str, dict]]) -> list[str]:
    """Shape, numbers and (when `cache` is given) quotes of every record."""
    out: list[str] = []
    seen: set[str] = set()
    for rec in doc.get("records") or []:
        pmid = rec.get("pmid", "?")
        if pmid in seen:
            out.append(f"{pmid}: two records")
        seen.add(pmid)
        probs = check_shape(rec) + check_numbers(rec)
        if cache is not None:
            probs += check_quotes(rec, cache.get(pmid))
        out += [f"{pmid}: {p}" for p in probs]
    return out


def coverage_problems(doc: dict, collected: dict) -> list[str]:
    """Every cited PMID has a record, or an entry under `no_record` that says why it has none."""
    out: list[str] = []
    records = {r["pmid"] for r in doc.get("records") or []}
    excused = {}
    for n in doc.get("no_record") or []:
        if not n.get("pmid") or not str(n.get("reason") or "").strip():
            out.append(f"no_record: an entry without a pmid or a reason: {n!r}")
        excused[n.get("pmid")] = n
    for pmid in list(collected["papers"]) + list(collected["comment_only"]):
        if pmid not in records and pmid not in excused:
            out.append(f"{pmid}: cited, with no record and no stated reason")
    for pmid in sorted(records & set(excused)):
        out.append(f"{pmid}: has a record and a reason for having none")
    return out


def _disagreement_key(d: dict) -> tuple:
    kb, read = d.get("kb") or {}, d.get("read") or {}
    return (d.get("pmid"), d.get("file"), d.get("link"), kb.get("value"), kb.get("ci_low"), kb.get("ci_high"),
            read.get("measure"), read.get("value"), read.get("ci_low"), read.get("ci_high"))


def all_kb_disagreements(doc: dict) -> list[dict]:
    """Every link whose note states an effect with an interval that the record's outcome for the link does not state."""
    out = []
    for rec in doc.get("records") or []:
        files = {f"{l['from']}>{l['to']}": l.get("file") for l in rec.get("links") or []}
        for d in kb_disagreements(rec):
            out.append(dict(d, file=files.get(d["link"])))
    return out


def kb_comparison_counts(doc: dict) -> dict:
    """How many paper-link pairs carry an effect with an interval in the knowledge base, and how many the record agrees with."""
    pairs = stated = 0
    for rec in doc.get("records") or []:
        for l in rec.get("links") or []:
            pairs += 1
            stated += 1 if l.get("kb_effect") else 0
    differ = len(all_kb_disagreements(doc))
    return {"pairs": pairs, "with_kb_effect": stated, "agree": stated - differ, "differ": differ}


def disagreement_problems(doc: dict) -> list[str]:
    """Each disagreement with the knowledge base has been looked at: it is in `kb_disagreements` with a verdict and a
    note. A reader error is corrected in the record, so it is logged as `resolved` and no longer found."""
    out: list[str] = []
    found = {_disagreement_key(d): d for d in all_kb_disagreements(doc)}
    logged: dict[tuple, dict] = {}
    for e in doc.get("kb_disagreements") or []:
        if e.get("verdict") not in VERDICTS:
            out.append(f"{e.get('pmid')} {e.get('link')}: verdict {e.get('verdict')!r}")
        if not str(e.get("note") or "").strip():
            out.append(f"{e.get('pmid')} {e.get('link')}: a verdict without a note")
        if e.get("resolved"):
            if e.get("verdict") != "reader_error":
                out.append(f"{e.get('pmid')} {e.get('link')}: only a reader error can be resolved in the record")
            continue
        if e.get("verdict") == "reader_error":
            out.append(f"{e.get('pmid')} {e.get('link')}: a reader error still in the record")
        logged[_disagreement_key(e)] = e
    for key, d in found.items():
        if key not in logged:
            out.append(f"{d['pmid']} {d['link']}: differs from the knowledge base and has no verdict "
                       f"(kb {d['kb']}, read {d['read']})")
    for key, e in logged.items():
        if key not in found:
            out.append(f"{e.get('pmid')} {e.get('link')}: logged as a disagreement that is no longer found")
    return out


def observation_problems(doc: dict) -> list[str]:
    out: list[str] = []
    records = {r["pmid"]: r for r in doc.get("records") or []}
    for o in doc.get("kb_observations") or []:
        if o.get("kind") not in OBSERVATION_KINDS:
            out.append(f"{o.get('pmid')}: observation kind {o.get('kind')!r}")
        if not str(o.get("text") or "").strip():
            out.append(f"{o.get('pmid')}: an observation without a text")
        rec = records.get(o.get("pmid"))
        if rec is None:
            out.append(f"{o.get('pmid')}: an observation about a paper with no record")
        elif o.get("link") and o["link"] not in {f"{l['from']}>{l['to']}" for l in rec.get("links") or []}:
            out.append(f"{o.get('pmid')}: an observation about a link the paper does not support: {o['link']}")
    return out


_RATIO_SCALES = ("ratio", "percent_reduction", "percent_increase")


def effect_direction(effect: Optional[dict]) -> Optional[str]:
    """'Pos' when a read effect says the outcome is higher or more frequent in the treated or exposed group, 'Neg' when
    lower, None when it has no direction (no value, exactly no difference, a scale without a sign)."""
    if not effect or not _number(effect.get("value")):
        return None
    scale = MEASURES.get(effect.get("measure"))
    if scale in _RATIO_SCALES:
        x = ratio_forms(effect)[0][0] - 1.0
    elif scale in ("difference", "percent_change"):
        x = float(effect["value"])
    else:
        return None
    return "Pos" if x > 0 else "Neg" if x < 0 else None


def direction_counts(doc: dict) -> dict:
    """Of the paper-link pairs whose read effect has a direction, how many point the way the link's sign does."""
    agree = 0
    differ: list[dict] = []
    for rec in doc.get("records") or []:
        for l in rec.get("links") or []:
            eff = (outcome_of(rec, l) or {}).get("effect")
            d = effect_direction(eff)
            if not d or l.get("sign") not in ("Pos", "Neg"):
                continue
            if d == l["sign"]:
                agree += 1
            else:
                differ.append({"pmid": rec["pmid"], "link": f"{l['from']}>{l['to']}", "sign": l["sign"],
                               "read": {k: eff[k] for k in ("measure", "value") if k in eff}})
    return {"with_direction": agree + len(differ), "agree": agree, "differ": differ}


def direction_problems(doc: dict) -> list[str]:
    """A read effect that points against its link's sign is not an error in itself (an estimate may be stated for a
    decrease of the exposure), but each one is explained: an observation of kind `stated_for_the_opposite_change`
    names the paper and the link, and every such observation is about such a link."""
    found = {(d["pmid"], d["link"]) for d in direction_counts(doc)["differ"]}
    explained = {(o.get("pmid"), o.get("link")) for o in doc.get("kb_observations") or []
                 if o.get("kind") == "stated_for_the_opposite_change"}
    out = [f"{pmid} {link}: the read effect points against the link's sign and no observation explains it"
           for pmid, link in sorted(found - explained, key=str)]
    out += [f"{pmid} {link}: explained as stated for the opposite change, but the read effect does not point against "
            f"the link" for pmid, link in sorted(explained - found, key=str)]
    return out


def null_facts(doc: dict) -> list[dict]:
    """Every `HumanNull` fact with the ratio the record reads for it: {pmid, atom, value, ci_low, ci_high,
    includes_one}; the last is None when the record gives no ratio with an interval."""
    out = []
    for rec in doc.get("records") or []:
        for f in rec.get("facts") or []:
            if f.get("kind") != "HumanNull":
                continue
            eff = (outcome_of(rec, f) or {}).get("effect") or {}
            v = lo = hi = None
            if MEASURES.get(eff.get("measure")) in _RATIO_SCALES and _number(eff.get("value")):
                v, lo, hi = ratio_forms(eff)[0]
            out.append({"pmid": rec["pmid"], "atom": f["atom"], "value": v, "ci_low": lo, "ci_high": hi,
                        "includes_one": None if lo is None or hi is None else lo <= 1.0 <= hi})
    return out


def null_fact_problems(doc: dict) -> list[str]:
    """A fact that says a trial found no effect is not contradicted by the record: where the record gives the ratio
    with its interval, the interval includes 1."""
    return [f"{n['pmid']}: {n['atom']}: the interval read ({n['ci_low']:g}-{n['ci_high']:g}) does not include 1"
            for n in null_facts(doc) if n["includes_one"] is False]


NOTE_COMPARISONS = ("the effect size read is written in the note", "a per-group figure read is written in the note",
                    "the note states no number", "the record states no number for the outcome",
                    "the record names no outcome for the link", "neither number is in the other")


def note_number_agreement(doc: dict) -> dict[str, list[tuple[str, str]]]:
    """For the paper-link pairs whose note names the paper but states no effect with an interval (so there is no
    `kb_effect` to compare): is a number the record reads for the link written in the note? {comparison: [(pmid,
    link)]}. Informational: a note may give a number in another form than the abstract does."""
    out: dict[str, list[tuple[str, str]]] = {name: [] for name in NOTE_COMPARISONS}
    for rec in doc.get("records") or []:
        for l in rec.get("links") or []:
            if l.get("kb_effect") or "EffectSource" not in (l.get("cited_in") or []):
                continue
            note = _PMID_TOKEN.sub(" ", l.get("note") or "")
            o = outcome_of(rec, l)
            eff = (o or {}).get("effect") or {}
            values = [v for v, _, _ in ratio_forms(eff)] + ([eff["value"]] if _number(eff.get("value")) else [])
            figures = [pa[k] for pa in (o or {}).get("per_arm") or []
                       for k in ("events", "percent", "rate", "value") if k in pa]
            if not numbers_in(note):
                name = NOTE_COMPARISONS[2]
            elif o is None:
                name = NOTE_COMPARISONS[4]
            elif any(_number_written(v, note) for v in values):
                name = NOTE_COMPARISONS[0]
            elif any(_number_written(v, note) for v in figures):
                name = NOTE_COMPARISONS[1]
            elif not values and not figures:
                name = NOTE_COMPARISONS[3]
            else:
                name = NOTE_COMPARISONS[5]
            out[name].append((rec["pmid"], f"{l['from']}>{l['to']}"))
    return out


#: why two reads of the same abstract differ (cause -> how the document words it)
REVIEW_CAUSES = {
    "first_read_corrected": "The first read was wrong or incomplete, and has been corrected",
    "second_read_error": "The second read was wrong",
    "link_rests_on_the_notes_outcome": ("Both reads hold the same numbers. The first rests the link on the outcome its "
                                        "note uses; the second reader, who did not see the note, chose another"),
    "rule_not_in_the_guide": "Both reads hold the same numbers. The reading rules left the choice open",
    "judgement": "A judgement on a field that is a text or a category",
}


def review_units(second: dict) -> list[tuple[tuple, dict]]:
    """[((pmid, anchor, field), review entry)] for every difference an entry of `review` covers."""
    return [((e.get("pmid"), anchor, field), e) for e in second.get("review") or []
            for anchor in (e.get("anchors") or [None]) for field in (e.get("fields") or [])]


def holds_outcome(record: dict, outcome: dict) -> bool:
    """`record` states the result of `outcome` (an outcome of the other read) for one of its own outcomes: the same
    estimate, with the same interval where `outcome` has one; or, where `outcome` has no estimate, every figure it
    gives per arm."""
    def estimate(o: dict) -> list:
        return [_effect_of(o, k) for k in ("value", "ci_low", "ci_high")]

    def per_arm(o: dict) -> list[float]:
        return [float(a[k]) for a in o.get("per_arm") or [] for k in ("events", "percent", "rate", "value") if k in a]

    want, figures = estimate(outcome), per_arm(outcome)
    for own in (record.get("read") or {}).get("outcomes") or []:
        if want[0] is not None:
            if all(w is None or _same(w, g) for w, g in zip(want, estimate(own))):
                return True
        elif figures and all(any(_same(f, g) for g in per_arm(own)) for f in figures):
            return True
    return False


def other_outcome_links(doc: dict, second: dict) -> list[dict]:
    """The links and facts whose differences have the cause `link_rests_on_the_notes_outcome`. For each: `named`, the
    second reader rested it on an outcome (and not on none); `held_then` and `held_now`, the first read stated that
    outcome's result when the two reads were compared, and states it now."""
    now = {r["pmid"]: r for r in doc.get("records") or []}
    then = first_read_as_compared(doc, second)
    twice = {r["pmid"]: r for r in second.get("records") or []}
    out: list[dict] = []
    seen: set[tuple] = set()
    for (pmid, anchor, _), entry in review_units(second):
        if entry.get("cause") != "link_rests_on_the_notes_outcome" or (pmid, anchor) in seen or pmid not in twice:
            continue
        seen.add((pmid, anchor))
        pointer = next((p for label, _, p in _anchors(twice[pmid]) if label == anchor), None)
        chosen = outcome_of(twice[pmid], pointer) if pointer else None
        out.append({"pmid": pmid, "anchor": anchor, "named": chosen is not None,
                    "held_then": chosen is not None and pmid in then and holds_outcome(then[pmid], chosen),
                    "held_now": chosen is not None and pmid in now and holds_outcome(now[pmid], chosen)})
    return out


def review_problems(doc: dict, second: dict) -> list[str]:
    """Every difference between the two reads has been looked at: one entry of `review` gives it a cause and a note."""
    out: list[str] = []
    corrected = {c.get("pmid") for c in second.get("corrected_after") or []}
    for e in second.get("review") or []:
        if e.get("cause") not in REVIEW_CAUSES:
            out.append(f"review: {e.get('pmid')}: cause {e.get('cause')!r}")
        if not str(e.get("note") or "").strip():
            out.append(f"review: {e.get('pmid')}: a cause without a note")
        if e.get("cause") == "first_read_corrected" and e.get("pmid") not in corrected:
            out.append(f"review: {e.get('pmid')}: said to be corrected, but `corrected_after` does not keep the record as it was")
    found = {(d["pmid"], d["anchor"], d["field"])
             for d in agreement(first_read_as_compared(doc, second), second)["differences"]}
    units = [u for u, _ in review_units(second)]
    for u in sorted(set(units), key=str):
        if units.count(u) > 1:
            out.append(f"review: {u[0]} {u[1] or ''} {u[2]}: looked at twice")
    out += [f"{pmid} {anchor or ''} {field}: a difference between the two reads that has not been looked at"
            for pmid, anchor, field in sorted(found - set(units), key=str)]
    out += [f"{pmid} {anchor or ''} {field}: reviewed as a difference, but the two reads do not differ there"
            for pmid, anchor, field in sorted(set(units) - found, key=str)]
    out += [f"{l['pmid']} {l['anchor']}: said to differ only in the outcome the link rests on, but the first read does "
            "not state the result of the outcome the second reader chose"
            for l in other_outcome_links(doc, second) if l["named"] and not l["held_now"]]
    return out


def second_rounds(second: dict) -> list[tuple[str, list[str]]]:
    """[(name, pmids)] of the rounds of the second read: the hash sample, then (`rest`) the papers read after it."""
    rounds = [("sample", list((second.get("sample") or {}).get("pmids") or []))]
    rest = list((second.get("rest") or {}).get("pmids") or [])
    return rounds + ([("rest", rest)] if rest else [])


def second_read_problems(doc: dict, second: Optional[dict], cache: Optional[dict[str, dict]]) -> list[str]:
    """The second read covers the sample (and the papers it lists as read after it), points every link of its papers
    at an outcome (or says why not), and its records pass the same checks as the first read's."""
    if second is None:
        return [f"no second read ({_rel(SECOND_READ)})"]
    out: list[str] = []
    records = {r["pmid"]: r for r in doc.get("records") or []}
    want = sample_pmids(records)
    if sorted(second.get("sample", {}).get("pmids") or [], key=int) != want:
        out.append("the sample is not the first fifth of the records' PMIDs in hash order (`sample_pmids`)")
    got = {r["pmid"]: r for r in second.get("records") or []}
    for pmid in want:
        if pmid not in got:
            out.append(f"{pmid}: in the sample, not read a second time")
    rest = list((second.get("rest") or {}).get("pmids") or [])
    for pmid in rest:
        if pmid in want:
            out.append(f"{pmid}: listed under `rest`, but it is in the sample")
        if pmid not in got:
            out.append(f"{pmid}: listed under `rest`, not read a second time")
    if len(set(rest)) != len(rest):
        out.append("`rest` names a paper twice")
    for pmid, rec2 in got.items():
        if pmid not in records:
            out.append(f"{pmid}: read a second time, no first record")
            continue
        if pmid not in want and pmid not in rest:
            out.append(f"{pmid}: read a second time, but in neither the sample nor `rest`")
        keys2 = {key for _, key, _ in _anchors(rec2)}
        # A newly generated candidate reason can repeat an already reviewed study link.
        derived = second.get("derived_candidate_reasons", {}).get(pmid, {})
        for label, key, pointer in _anchors(records[pmid]):
            if label == derived.get("atom") and any(
                name == derived["link"] and source in keys2 and link.get("outcome") == pointer.get("outcome")
                for name, source, link in _anchors(records[pmid])
            ):
                continue
            if key not in keys2:
                out.append(f"{pmid}: the second read has no pointer for {label}")
    out += [f"second read {p}" for p in record_problems({"records": list(got.values())}, cache)]
    for c in second.get("corrected_after") or []:
        if c.get("pmid") not in got or not c.get("before") or not str(c.get("what") or "").strip():
            out.append(f"corrected_after: {c.get('pmid')}: needs a pmid that was read twice, `before` and `what`")
    return out + review_problems(doc, second)


def load_second(path: Path = SECOND_READ) -> Optional[dict]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def run_checks(doc: dict, second: Optional[dict], cache: Optional[dict[str, dict]],
               collected: Optional[dict] = None, effects: Optional[list[dict]] = None) -> list[tuple[str, list[str]]]:
    """[(what was checked, its problems)]. `cache` None leaves the quotes unchecked against the abstracts; `collected`
    None leaves the comparison with the `.metta` files to `collect --check`."""
    checks: list[tuple[str, list[str]]] = []
    if collected is not None:
        fresh = refresh(doc, collected, effects if effects is not None else snapshot_effects())
        stale = [] if fresh == doc else ["the links, facts or collection counts are not what the knowledge base cites now: "
                                         "run `collect`"]
        checks.append(("the stored links are what the knowledge base cites", stale))
        checks.append(("every cited PMID has a record or a stated reason",
                       coverage_problems(doc, collected) + [f"{p}: not read yet" for p in doc.get("unread") or []]))
    what = "every record: vocabulary and shape; every number written in its quote"
    checks.append((what + ("; every quote in the abstract" if cache is not None else ""), record_problems(doc, cache)))
    checks.append(("every disagreement with a note of the knowledge base has a verdict", disagreement_problems(doc)))
    checks.append(("the observations name cited papers and links", observation_problems(doc)))
    checks.append(("every read effect that points against its link's sign is explained", direction_problems(doc)))
    checks.append(("no null fact is contradicted by the interval read", null_fact_problems(doc)))
    checks.append(("the second read covers the papers it names, passes the same checks, and every difference has been "
                   "looked at",
                   second_read_problems(doc, second, cache)))
    return checks


def cmd_check(args) -> int:
    doc = load_doc(args.records)
    second = load_second(args.second)
    cache = None if args.offline else load_cache(args.cache)
    if cache is not None and not cache:
        print(f"no abstracts in {_rel(args.cache)}: run `fetch`, or pass --offline to leave the quotes unchecked")
        return 1
    bad = 0
    for what, problems in run_checks(doc, second, cache, collect(), snapshot_effects()):
        print(f"{'ok  ' if not problems else 'FAIL'}  {what}")
        for p in problems[:40]:
            print(f"        {p}")
        if len(problems) > 40:
            print(f"        ... and {len(problems) - 40} more")
        bad += len(problems)
    if args.offline:
        print("note  --offline: the quotes were not compared with the abstracts")
    counts = kb_comparison_counts(doc)
    print(f"\n{len(doc.get('records') or [])} records; {counts['with_kb_effect']} of {counts['pairs']} paper-link pairs "
          f"have an effect with an interval in the knowledge base: {counts['agree']} agree, {counts['differ']} differ")
    if second is not None:
        as_compared = first_read_as_compared(doc, second)
        for name, pmids in second_rounds(second):
            result = agreement(as_compared, second, pmids)
            who = second.get("reader", "?") if name == "sample" else (second.get("rest") or {}).get("reader", "?")
            print(f"second read, the {name}: {len(pmids)} papers ({who}); agreement where either reader filled the field:")
            for row in result["fields"]:
                rate = agreement_rate(row)
                print(f"  {row['field']:<52} {'-' if rate is None else format(rate, '.0%'):>5}   "
                      f"{row['same']} of {row['units'] - row['both_empty']}")
    return 1 if bad else 0


# ── render: docs/atlas_pln/STUDY_RECORDS.md, every number taken from the two JSON files ─────────────────────────

#: the record the document shows in full
EXAMPLE_PMID = "38785209"

FORMAT_FIELDS = (
    ("`pmid`", "The PubMed id, as the knowledge base cites it."),
    ("`pubmed`", "Fetched, not read: title, journal, year, DOI, PubMed's publication types, the registry numbers PubMed "
                 "indexes (`databanks`), the date fetched, and a hash of the abstract that was read (`abstract_sha`). "
                 "The abstract's text is not stored in the repository."),
    ("`read.design`", "One of " + ", ".join(f"`{d}`" for d in DESIGNS) + ". Left out when no sentence says what kind of "
                      "paper it is."),
    ("`read.species`", "`human`, or the animals named."),
    ("`read.participants`", "How many people the analysis is of: those randomised, enrolled or included; for a "
                            "meta-analysis, those pooled."),
    ("`read.studies`", "For a meta-analysis or a pooled analysis: how many studies."),
    ("`read.cases`, `read.controls`", "For case-control and genetic studies, when stated for the study as a whole."),
    ("`read.arms[]`", "Every group that is compared: `label`, `role` (" + ", ".join(f"`{r}`" for r in ARM_ROLES) + ") "
                      "and its size `n` when stated. An active comparator is a `control`."),
    ("`read.outcomes[]`", "The primary outcome or outcomes and every outcome a link or a fact rests on: `name`, `role` "
                          "(`primary` or `secondary` only when the abstract says so, else `safety` or `other`), then "
                          "whatever is stated of `effect`, `per_arm[]`, `events_total`, `direction`, and the outcome's "
                          "own `participants`, `studies` or `controls` when they differ from the study's."),
    ("`effect`", "`measure` (" + ", ".join(f"`{m}`" for m in MEASURES) + "), `value`, `ci_low`, `ci_high`, `ci_level` "
                 "(only when the sentence states it), `p_value` (a sign and a number), `per` (the difference in "
                 "exposure a ratio is per), `unit` (of a difference)."),
    ("`per_arm[]`", "Per group, by its index in `arms`: `events` (the number with the event), `n` (the denominator "
                    "printed with it), `percent`, `rate` with `rate_unit`, `value` with `unit` (a level, or a change "
                    "within the group)."),
    ("`direction`", "A result stated without an effect size, in the abstract's words; also what a second p-value is for."),
    ("`read.follow_up`", "`value`, `unit` (" + ", ".join(FOLLOW_UP_UNITS) + "), `statistic` ("
                         + ", ".join(FOLLOW_UP_STATISTICS) + "), `value_to` for a range."),
    ("`read.population`", "Who was studied, in the abstract's words."),
    ("`read.registry_id`", "The trial or protocol registration, only when it is in the abstract's text."),
    ("`remarks`", "Free text for the next reader: which analysis was taken, what the abstract leaves out."),
    ("`links[]`", "Regenerated by `collect`, never typed: each link the paper supports (`from`, `to`, `sign`, `stv`, "
                  "`file`, `source_kind`, `category`, `note`), where it is cited (`cited_in`), the effect its note "
                  "states (`kb_effect`), and the reader's pointer `outcome`: the index of the outcome the link rests "
                  "on, or `null` with an `outcome_note` that says why there is none."),
    ("`facts[]`", "Other atoms that name the paper (`HumanNull`, `CandidateReason`), with the same pointer."),
)

READING_RULES = (
    "Only the abstract's text is read: not the title, not PubMed's indexing, not the full paper, and nothing from "
    "memory of the study.",
    "A field the abstract does not state is absent. Nothing is calculated, with one exception: a total that is given "
    "only as its parts is their sum, and the parts are kept (`sum_of`).",
    "Every value comes with the sentence or sentences it was read from (`quote`). Every number in a field, including "
    "numbers inside its texts, must be written in that quote; a number spelt in words carries the words (`written`).",
    "Ratios are recorded as stated. A stated percentage reduction stays one (`relative_reduction_percent`); it is not "
    "turned into a ratio.",
    "A difference between groups is treatment minus comparison, so a reduction is negative. `percent_change` is the "
    "treated group's own change and is used when the abstract gives no figure for the comparison group; when both "
    "groups' changes are given they go into `per_arm`.",
    "`ci_level` is filled only when the quoted sentence states it. `p_value` is the p-value printed with the estimate; "
    "a non-inferiority p-value, or one adjusted for interim analyses, goes in `direction`.",
    "A link is pointed at the outcome its note uses, so that the two can be compared. A link whose note names no "
    "number is pointed at the closest outcome the abstract reports; with several doses, at the first one reported. "
    "When the abstract reports the link's outcome only in parts (cancer by site), the link gets no outcome and the "
    "reason.",
)

OPEN_QUESTIONS = (
    "**Which number is the count of observations.** The confidence table above uses the study's total. A rule stated on both "
    "sides would take each group's own size, and for an outcome that few people reach the number of events may be the "
    "better count. Genetic studies and meta-analyses report hundreds of thousands of people, which at any k reads as "
    "certainty; whether their count means the same as a trial's is a decision for the PLN team.",
    "**A link with several papers.** The record is per paper. How the sizes of two papers that support one link "
    "combine (add, take the largest, revise one with the other) is not decided here.",
    "**The outcome a link rests on.** Where a note carries the result for another outcome than the link's (death from "
    "any cause on a heart failure link), the record follows the note so that the two can be compared, and holds the "
    "closer outcome beside it. Moving the note to the closer outcome is a change to the knowledge base, listed above "
    "as an observation and not made.",
    "**People or events.** `events` holds what the abstract prints, which is nearly always the number of people with "
    "the event but can be the number of events. The format has no field that says which.",
    "**Several results for one link.** An abstract may give a result per dose, per route, for each sex or at several "
    "levels of adjustment, and the record holds every one. A link rests on the one its note uses. Where the note has "
    "no number, the only rule is the first dose printed, and the second read met cases it does not settle: the two "
    "sexes, groups by the number of risk factors, levels of adjustment, a dose that the abstract's own conclusion "
    "singles out.",
    "**Rules the second read showed are missing.** Whether the denominators printed with an outcome ('386 of 2373 "
    "patients') are also the groups' sizes; what the participants of a two-sample genetic study are when only the "
    "size of the exposure data is given; where the number of cases of one outcome goes; how a p-value printed in "
    "power-of-ten notation is entered. Each is in the table of differences as 'rule not in the guide'.",
    "**Abstract or full text.** An abstract often leaves out the group sizes and nearly always the events of secondary "
    "outcomes. Reading the full text where it is open would fill many of the gaps counted above, at the price of a "
    "longer read and a check that can no longer run against PubMed alone.",
    "**Papers of two kinds, and reviews.** The design vocabulary has no value for a paper that is both an animal "
    "experiment and a human cohort, and a review has no size at all; what confidence a review-backed link gets from a "
    "count-based rule is open.",
    "**Quoted sentences.** A record keeps the sentences its values were read from, not the abstract. That is what "
    "makes every number checkable; whether quoting at this length suits a public repository is for its owner to say.",
)

GROUP_LABELS = {"trials": "Trials", "meta-analyses": "Meta-analyses", "observational": "Observational",
                "genetic": "Genetic", "other": "Reviews and other"}
LEVEL_LABELS = {
    "counts_and_sizes": "The number with the event and the size of the group, on both sides",
    "counts": "The number with the event on both sides; a group size is not in the abstract",
    "percent_and_sizes": "The percentage with the event and the size of the group, on both sides",
    "percent": "The percentage with the event on both sides",
    "rates": "An event rate per person-time on both sides",
}


def _num(x: Any) -> str:
    if isinstance(x, int) and not isinstance(x, bool):
        return f"{x:,}"
    if isinstance(x, float) and x.is_integer() and abs(x) >= 1000:
        return f"{int(x):,}"
    return f"{x:g}"


def _of(a: int, b: int) -> str:
    return f"{a} of {b}" + (f" ({a / b:.0%})" if b else "")


def _short(text: str, limit: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit - 1].rstrip() + "…"


def _table(header: list[str], rows: Iterable[Iterable[Any]], right: Iterable[int] = ()) -> list[str]:
    right = set(right)
    out = ["| " + " | ".join(header) + " |",
           "|" + "|".join(" ---: " if i in right else " --- " for i in range(len(header))) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(v).replace("|", "\\|").replace("\n", " ") for v in row) + " |")
    return out


def _outcomes(record: dict) -> list[dict]:
    return (record.get("read") or {}).get("outcomes") or []


def _effect_has(outcome: Optional[dict], key: str) -> bool:
    return key in ((outcome or {}).get("effect") or {})


def _sizes_on_both_sides(record: dict) -> bool:
    arms = (record.get("read") or {}).get("arms") or []
    return all(any(side_of(a.get("role")) == side and "n" in a for a in arms) for side in ("treated", "comparison"))


def best_level(record: dict) -> Optional[str]:
    """The best `two_sided` level any outcome of the record reaches."""
    levels = [t["level"] for t in (two_sided(record, o) for o in _outcomes(record)) if t]
    return min(levels, key=TWO_SIDED_LEVELS.index) if levels else None


_COUNT_LEVELS = ("counts_and_sizes", "counts")

#: (what a record states, test) for the coverage table
RECORD_COVERAGE: tuple = (
    ("a design", lambda r: "design" in r["read"]),
    ("the study's size", lambda r: study_size(r) is not None),
    ("the size of a treated and of a comparison group", _sizes_on_both_sides),
    ("an effect size for at least one outcome", lambda r: any(_effect_has(o, "value") for o in _outcomes(r))),
    ("an interval for it", lambda r: any(_effect_has(o, "ci_low") for o in _outcomes(r))),
    ("a p-value for it", lambda r: any(_effect_has(o, "p_value") for o in _outcomes(r))),
    ("the number with the event in a treated and in a comparison group", lambda r: best_level(r) in _COUNT_LEVELS),
    ("the same, with both groups' sizes", lambda r: best_level(r) == "counts_and_sizes"),
    ("a follow-up time", lambda r: "follow_up" in r["read"]),
    ("a population", lambda r: "population" in r["read"]),
    ("a registry id", lambda r: "registry_id" in r["read"]),
)

#: (what the record states for one link of a paper, test(record, outcome)) for the coverage table per link
PAIR_COVERAGE: tuple = (
    ("an outcome the link rests on", lambda r, o: o is not None),
    ("an effect size for it", lambda r, o: _effect_has(o, "value")),
    ("an interval", lambda r, o: _effect_has(o, "ci_low")),
    ("a p-value", lambda r, o: _effect_has(o, "p_value")),
    ("the number with the event on both sides", lambda r, o: (two_sided(r, o) or {}).get("level") in _COUNT_LEVELS),
    ("the same, with both groups' sizes", lambda r, o: (two_sided(r, o) or {}).get("level") == "counts_and_sizes"),
    ("the study's size", lambda r, o: study_size(r) is not None),
)


def _paper(record: dict) -> str:
    pub = record.get("pubmed") or {}
    return " ".join(str(x) for x in (pub.get("journal"), pub.get("year")) if x)


def stored_confidences(record: dict, tiers: dict[str, float]) -> list[tuple[str, float]]:
    """[(evidence category, the confidence stored today)] of a record's links and null facts, each once."""
    stored = {(l["category"], float(l["stv"][1])) for l in record.get("links") or [] if l.get("category")}
    for f in record.get("facts") or []:
        category = f["atom"].rstrip(")").split()[-1] if f.get("kind") == "HumanNull" else None
        if category in tiers:
            stored.add((category, float(tiers[category])))
    return sorted(stored, key=lambda s: (-s[1], s[0]))


def confidence_rows(doc: dict) -> list[dict]:
    """One row per record that states a size: the size, the confidence it gives at k = 1 and k = 800, and the
    confidence its links carry today. Largest study first."""
    tiers = (doc.get("collection") or {}).get("tier_constants") or {}
    rows = []
    for rec in doc.get("records") or []:
        size = study_size(rec)
        if size is None:
            continue
        rows.append({"pmid": rec["pmid"], "paper": _paper(rec), "group": design_group(rec),
                     "design": _value(rec.get("read") or {}, "design"), "n": size["n"], "basis": size["basis"],
                     "c1": count_to_confidence(size["n"], K_LIBPLN),
                     "c800": count_to_confidence(size["n"], K_PETTACHAINER),
                     "stored": stored_confidences(rec, tiers)})
    return sorted(rows, key=lambda r: (-r["n"], int(r["pmid"])))


def two_sided_rows(doc: dict) -> list[dict]:
    """Every link and null fact whose outcome the abstract states for a treated and a comparison group:
    {pmid, kind, anchor, outcome, level, treated, comparison}; `kind` is "link" or "fact". Facts other than
    `HumanNull` say why a compound is a candidate and repeat a null fact's paper, so they are left out."""
    rows = []
    for rec in doc.get("records") or []:
        for label, key, pointer in _anchors(rec):
            if key[0] == "fact" and pointer.get("kind") != "HumanNull":
                continue
            outcome = outcome_of(rec, pointer)
            both = two_sided(rec, outcome)
            if both:
                rows.append(dict(both, pmid=rec["pmid"], kind=key[0], anchor=label, outcome=outcome["name"]))
    return rows


def _side_text(rows: list[dict], level: str) -> str:
    parts = []
    for r in rows:
        if level in _COUNT_LEVELS:
            text = _num(r["events"])
            if r.get("n") is not None:
                text += f" of {_num(r['n'])} ({r['events'] / r['n']:.1%})"
        elif level in ("percent_and_sizes", "percent"):
            text = f"{r['percent']:g}%" + (f" of {_num(r['n'])}" if r.get("n") is not None else "")
        else:
            text = f"{r['rate']:g}{'' if str(r['rate_unit']).startswith('%') else ' '}{r['rate_unit']}"
        parts.append(f"{_short(r.get('label') or '?', 34)}: {text}")
    return "; ".join(parts)


def _median(values: list[float]) -> float:
    s = sorted(values)
    return s[len(s) // 2] if len(s) % 2 else (s[len(s) // 2 - 1] + s[len(s) // 2]) / 2


def check_counts(doc: dict) -> dict:
    """How much the number and quote checks cover: {numbers, quotes}."""
    numbers = quotes = 0
    for rec in doc.get("records") or []:
        for _, field, _ in quoted_fields(rec.get("read") or {}):
            numbers += sum(1 for _ in _leaf_numbers(field))
            quotes += len(_quotes(field))
    return {"numbers": numbers, "quotes": quotes}


def render(doc: dict, second: Optional[dict]) -> str:
    """docs/atlas_pln/STUDY_RECORDS.md. Every count and every table row comes from `doc` and `second`."""
    records = doc.get("records") or []
    by_pmid = {r["pmid"]: r for r in records}
    col = doc.get("collection") or {}
    tiers: dict[str, float] = col.get("tier_constants") or {}
    reading = doc.get("reading") or {}
    pairs = [(r, l) for r in records for l in r.get("links") or []]
    n_facts = sum(len(r.get("facts") or []) for r in records)
    groups = [g for g, _ in DESIGN_GROUPS]
    in_group = {g: [r for r in records if design_group(r) == g] for g in groups}
    conf = confidence_rows(doc)
    sided = two_sided_rows(doc)
    kb = kb_comparison_counts(doc)
    L: list[str] = []
    add = L.append

    best_of_link: dict[str, str] = {}          # a link supported by two papers counts once, at its best level
    for row in sided:
        if row["kind"] == "link":
            held = best_of_link.get(row["anchor"])
            if held is None or TWO_SIDED_LEVELS.index(row["level"]) < TWO_SIDED_LEVELS.index(held):
                best_of_link[row["anchor"]] = row["level"]

    def distinct_links(levels: tuple) -> int:
        return sum(1 for level in best_of_link.values() if level in levels)

    add("# Study records: what each cited paper's abstract says about the study")
    add("")
    add("**Status: a proposal for review.** This is item B2 and a first draft of item B1 of the action points of "
        "11 Dec 2026. Nothing here changes a truth value, a `.metta` file or the ranker. The record format is for a "
        "colleague to review, not a decision.")
    add("")
    add("This page is generated by `python scripts/atlas/study_records.py render` from `data/atlas/study_records.json` "
        "and `data/atlas/study_records_second_read.json`. Edit those, or the script, and not this page.")
    add("")
    add("## Why")
    add("")
    jupiter = study_size(by_pmid["18997196"]) if "18997196" in by_pmid else None
    example = (f" (the example raised on the call: JUPITER, {_num(jupiter['n'])} people, carries the same constant as "
               f"any other single trial)" if jupiter else "")
    add("Every link of the atlas carries `(stv strength confidence)`, and the confidence is a constant per evidence "
        f"tier{example}. PeTTaChainer reads a confidence as a count of observations, and it wants a rule stated on both "
        "sides: the outcome with the treatment and the outcome without it. Both need something the knowledge base "
        "does not hold today: how large each cited study was, and how many people in each group had the event. A study "
        "record holds that, per cited paper, as far as the paper's PubMed abstract states it.")
    add("")

    # ── in short
    sized = [r for r in records if study_size(r) is not None]
    trial_sized = [r for r in in_group["trials"] if study_size(r) is not None]
    add("## In short")
    add("")
    add(f"- The {len(col.get('files') or [])} atlas files cite **{len(records) + len(doc.get('no_record') or []) + len(doc.get('unread') or [])} papers** "
        f"for {col.get('counts', {}).get('links_with_a_paper', '?')} links ({len(pairs)} paper-link pairs) and {n_facts} "
        f"other facts. {len(records)} have a record"
        + (f", {len(doc.get('no_record') or [])} have a stated reason for none" if doc.get("no_record") else "")
        + (f", {len(doc.get('unread') or [])} are not read yet" if doc.get("unread") else "") + ".")
    add(f"- **Size:** {_of(len(sized), len(records))} records state the study's size; among trials, "
        f"{_of(len(trial_sized), len(in_group['trials']))}.")
    with_interval = [r for r in records if any(_effect_has(o, "ci_low") for o in _outcomes(r))]
    add(f"- **Interval:** {_of(len(with_interval), len(records))} records state an effect with its interval.")
    counted = [r for r in records if best_level(r) in _COUNT_LEVELS]
    counted_sized = [r for r in records if best_level(r) == "counts_and_sizes"]
    add(f"- **Events per group:** {_of(len(counted), len(records))} records state the number with the event in a treated "
        f"and in a comparison group; {len(counted_sized)} of them with both groups' sizes.")
    full = [row for row in sided if row["kind"] == "link" and row["level"] == "counts_and_sizes"]
    add(f"- **Two-sided rules:** {distinct_links(('counts_and_sizes',))} links could be stated on both sides with counts "
        f"today: the abstract gives both groups' event counts and sizes for the outcome the link's note rests on. "
        f"They rest on {len({(row['pmid'], row['outcome']) for row in full})} results from "
        f"{len({row['pmid'] for row in full})} "
        f"{'trials' if all(design_group(by_pmid[row['pmid']]) == 'trials' for row in full) else 'papers'}, because "
        f"several links of one drug share one result, which is often a composite and not the single disease a link "
        f"names. {distinct_links(('counts',))} more links have both event counts but not the group sizes.")
    add(f"- **Against the knowledge base:** {kb['with_kb_effect']} of the {kb['pairs']} paper-link pairs carry an effect "
        f"with an interval in their note. The record agrees with {kb['agree']} of them; the other {kb['differ']} are "
        "listed below with what was found.")
    if second:
        as_compared = first_read_as_compared(doc, second)
        raw = agreement(as_compared, second)
        row_of = {row["field"]: row for row in raw["fields"]}
        loose = raw["fields"][-1]
        causes = defaultdict(int)
        for _, entry in review_units(second):
            causes[entry.get("cause")] += 1
        rounds = second_rounds(second)
        twice = len(second.get("records") or [])

        def same(field: str) -> str:
            row = row_of[field]
            return f"{row['same']} of {row['units'] - row['both_empty']}"

        scope = (f"every paper (a {len(rounds[0][1])}-paper sample first, then the other {len(rounds[1][1])})"
                 if len(rounds) > 1 and twice == len(records) else f"{twice} papers ({twice / len(records):.0%})")
        anywhere = (f"Every effect size the first read uses for a link was also read by the second reader for some "
                    f"outcome of the paper ({loose['same']} of {loose['units']})" if loose["same"] == loose["units"] else
                    f"The effect size the first read uses for a link was also read by the second reader, for some "
                    f"outcome of the paper, in {loose['same']} of {loose['units']} cases")
        add(f"- **A second, independent read** of {scope}, counted where either reader filled the field: "
            f"the same study size in {same('participants')}, the same group sizes in {same('arm sizes')}, the same "
            f"events per group in {same('events per arm')}, the same effect size in {same('effect value')} and the "
            f"same interval in {same('interval')}. {anywhere}. Of the "
            f"{len(raw['differences'])} differences, {causes.get('link_rests_on_the_notes_outcome', 0)} come from the "
            f"two readers resting a link on different outcomes of the same abstract, and "
            f"{causes.get('first_read_corrected', 0)} were errors or omissions of the first read. "
            f"{len(second.get('corrected_after') or [])} of its records were corrected after the second read; "
            f"the list is in the section on it.")
    add("")

    # ── what was collected
    add("## What was collected")
    add("")
    counts = col.get("counts") or {}
    add(f"`collect` reads the atlas files at the repository root ({', '.join(f'`{f}`' for f in col.get('files') or [])}). "
        f"They hold {_num(counts.get('links', 0))} `Effect` links, of which {counts.get('links_with_a_paper', 0)} name a "
        "paper: in the note of their `EffectSource`, in an `EvidenceId` atom, or both. A paper named by another atom "
        "(`HumanNull`, `CandidateReason`) is kept with that atom as a fact.")
    add("")
    comment_only = col.get("comment_only") or {}
    if comment_only:
        add("Named only in a comment, and so supporting no link: "
            + ", ".join(f"PMID {p} (`{'`, `'.join(fs)}`)" for p, fs in comment_only.items()) + ". It has a record too.")
        add("")
    orphan = col.get("evidence_ids_without_link") or []
    add(f"`EvidenceId` atoms whose two ends match no link: {len(orphan)}.")
    add("")
    add(f"The abstracts were fetched from {reading.get('source', 'PubMed')}. The request carries PubMed ids and nothing "
        "else. They are kept in a local cache that is not committed; a record keeps the sentences it quotes and a hash "
        "of the abstract it was read from, so `check` can tell when PubMed's text has changed.")
    add("")

    # ── the proposed record
    add("## The proposed record")
    add("")
    add(f"Read by {reading.get('reader', '?')} on {reading.get('date', '?')}, one abstract at a time, into typed fields. "
        "No regular expression reads an abstract: the script only checks what was read.")
    add("")
    L.extend(_table(["Field", "What it holds"], FORMAT_FIELDS))
    add("")
    add("A value that is read is an object: `{\"value\": ..., \"quote\": ...}`.")
    add("")
    add("Rules of the reading:")
    add("")
    L.extend(f"{i}. {rule}" for i, rule in enumerate(READING_RULES, 1))
    add("")
    ex = by_pmid.get(EXAMPLE_PMID) or (records[0] if records else None)
    if ex:
        shown = {k: ex[k] for k in ("pmid", "pubmed", "read", "remarks") if k in ex}
        shown["links"] = (ex.get("links") or [])[:1]
        shown["facts"] = ex.get("facts") or []
        more = len(ex.get("links") or []) - len(shown["links"])
        add(f"One filled record, PMID {ex['pmid']}" + (f" (its first link; {more} more are left out here)" if more else "") + ":")
        add("")
        add("```json")
        L.extend(json.dumps(shown, indent=1, ensure_ascii=False).splitlines())
        add("```")
        add("")

    # ── coverage
    add("## Coverage")
    add("")
    designs = defaultdict(int)
    for r in records:
        designs[_value(r.get("read") or {}, "design") or "(not stated in the abstract)"] += 1
    add("Records by design, as the abstract describes the paper:")
    add("")
    L.extend(_table(["Design", "Records"], sorted(designs.items(), key=lambda kv: (-kv[1], kv[0])), right=[1]))
    add("")
    add("How many records state each thing, by kind of study:")
    add("")
    head = ["The abstract states"] + [f"{GROUP_LABELS[g]} ({len(in_group[g])})" for g in groups] + [f"All ({len(records)})"]
    rows = []
    for name, test in RECORD_COVERAGE:
        cells = [sum(1 for r in in_group[g] if test(r)) for g in groups]
        rows.append([name] + cells + [f"{sum(cells)} ({sum(cells) / len(records):.0%})" if records else "0"])
    L.extend(_table(head, rows, right=range(1, len(head))))
    add("")
    basis = defaultdict(int)
    for row in conf:
        basis[row["basis"]] += 1
    add("The study's size is " + "; ".join(f"{name} in {n}" for name, n in sorted(basis.items(), key=lambda kv: -kv[1]))
        + "." + (" \"Largest outcome\" means that the abstract gives a number of people only for an outcome's own "
                 "analysis." if "largest outcome" in basis else ""))
    add("")
    add("The same per paper-link pair, by the evidence category the link is stored under (its confidence today in "
        "brackets):")
    add("")
    cats = sorted({l.get("category") or "?" for _, l in pairs}, key=lambda c: (-tiers.get(c, 0), c))
    in_cat = {c: [(r, l) for r, l in pairs if (l.get("category") or "?") == c] for c in cats}
    head = ["The record states"] + [f"{c} [{tiers.get(c, '?')}] ({len(in_cat[c])})" for c in cats] + [f"All ({len(pairs)})"]
    rows = []
    for name, test in PAIR_COVERAGE:
        cells = [sum(1 for r, l in in_cat[c] if test(r, outcome_of(r, l))) for c in cats]
        rows.append([name] + cells + [f"{sum(cells)} ({sum(cells) / len(pairs):.0%})" if pairs else "0"])
    L.extend(_table(head, rows, right=range(1, len(head))))
    add("")

    # ── checks
    add("## Checks")
    add("")
    add("`python scripts/atlas/study_records.py check` runs all of them; each is generic, and none knows how a paper "
        "phrases a result.")
    add("")
    cc = check_counts(doc)
    add("### Numbers and quotes")
    add("")
    add(f"Every number in a record must be written in the sentence quoted for it, and every quote must be in the cached "
        f"abstract: {_num(cc['numbers'])} numbers and {_num(cc['quotes'])} quotes in {len(records)} records, all "
        "passing. The vocabularies are closed and the shape of every record is checked.")
    add("")
    add("### Against the notes of the knowledge base")
    add("")
    add(f"Where a link's note states an effect with an interval, the outcome the record gives for that link must state "
        f"the same three numbers (a stated percentage reduction of 19% is the ratio 0.81). {kb['with_kb_effect']} pairs "
        f"have such a note; {kb['agree']} agree.")
    add("")
    verdict_text = {"reader_error": "reader error", "knowledge_base_error": "knowledge-base error",
                    "not_in_abstract": "not in the abstract"}
    log = doc.get("kb_disagreements") or []
    if log:
        grouped: dict[tuple, list[str]] = {}
        for e in log:
            k = e.get("kb") or {}
            r = e.get("read")
            key = (e["pmid"], f"{k.get('measure')} {k.get('value'):g} ({k.get('ci_low'):g}-{k.get('ci_high'):g})",
                   "no effect stated" if not r else f"{r.get('measure')} {r.get('value')}",
                   verdict_text.get(e.get("verdict"), e.get("verdict")) + (" (corrected)" if e.get("resolved") else ""),
                   e.get("note", ""))
            grouped.setdefault(key, []).append(f"`{e['link']}`")
        rows = [[key[0], ", ".join(links)] + list(key[1:]) for key, links in grouped.items()]
        L.extend(_table(["PMID", "Links", "Knowledge base", "Read from the abstract", "Verdict", "What was found"], rows))
        add("")
    tally = defaultdict(int)
    for e in log:
        tally[e.get("verdict")] += 1
    add(f"Reader errors: {tally.get('reader_error', 0)}. Knowledge-base errors: {tally.get('knowledge_base_error', 0)}. "
        f"Not checkable against the abstract: {tally.get('not_in_abstract', 0)}.")
    add("")
    notes = note_number_agreement(doc)
    n_notes = sum(len(v) for v in notes.values())
    add(f"The other notes that name their paper state no interval ({n_notes} pairs). For those there is nothing that "
        "must agree, but the same question can be asked loosely: is a number the record reads written in the note?")
    add("")
    L.extend(_table(["Comparison", "Pairs"], [[name[0].upper() + name[1:], len(notes[name])] for name in NOTE_COMPARISONS], right=[1]))
    add("")
    loose_end = notes[NOTE_COMPARISONS[5]]
    if loose_end:
        add("Neither number in the other: " + ", ".join(f"PMID {p} `{l}`" for p, l in loose_end)
            + ". See the observations below.")
        add("")
    add("### Directions and null facts")
    add("")
    dc = direction_counts(doc)
    add(f"A link has a sign, and a read effect a direction. Of the {dc['with_direction']} pairs where the effect has one, "
        f"{dc['agree']} point the way the link does. The other {len(dc['differ'])} are estimates stated for the opposite "
        "change (a decrease of the exposure, a drug that lowers it), each listed in the observations below; `check` "
        "fails on one that is not explained.")
    add("")
    nulls = null_facts(doc)
    with_ci = [n for n in nulls if n["includes_one"] is not None]
    add(f"A `HumanNull` fact says that a trial found no effect. {len(with_ci)} of the {len(nulls)} such facts rest on an "
        f"outcome whose ratio and interval the record holds; the interval includes 1 in "
        f"{sum(1 for n in with_ci if n['includes_one'])} of them.")
    add("")
    if second:
        add("### A second, independent read")
        add("")
        sample = second.get("sample") or {}
        later = second.get("rest") or {}
        add(f"{len(sample.get('pmids') or [])} of the {len(records)} papers ({sample.get('fraction', 0):.0%}) were read a "
            f"second time by {second.get('reader', '?')}. The sample is the first fifth of the PubMed ids in the order "
            "of a hash, so nothing in a record can influence it. " + second.get("given", ""))
        add("")
        if len(rounds) > 1:
            add(f"The other {len(rounds[1][1])} papers were then read a second time as well, by "
                f"{later.get('reader', '?')}. " + later.get("given", ""))
            add("")
        add("Agreement is counted where at least one reader filled the field, against the first read as it stood when "
            "that second read began. The last column is the first read as it is now, after the corrections listed "
            "below.")
        add("")
        now = agreement({r["pmid"]: r for r in records}, second)
        per_round = [agreement(as_compared, second, pmids)["fields"] for _, pmids in rounds]
        titles = ["The sample", "The rest"][:len(rounds)]
        rows = []
        for i, b in enumerate(now["fields"]):
            a = per_round[0][i]
            row = [a["field"][0].upper() + a["field"][1:], "per paper" if a["level"] == "paper" else "per link"]
            for fields in per_round:
                r = agreement_rate(fields[i])
                row += [f"{fields[i]['same']} of {fields[i]['units'] - fields[i]['both_empty']}",
                        "-" if r is None else f"{r:.0%}"]
            rb = agreement_rate(b)
            rows.append(row + ["-" if rb is None else f"{rb:.0%}"])
        header = ["Field", "Counted"]
        for title in titles:
            header += [f"{title}: same", "Rate"]
        L.extend(_table(header + ["All, after corrections"], rows, right=list(range(2, len(header) + 1))))
        add("")
        add("The per-link rows compare the outcome each reader rested the link on, so they fall when the two readers "
            "chose different outcomes of the same abstract. The last row asks the looser question: was the first read's "
            "effect size for the link read by the second reader for any outcome of the paper?")
        add("")
        add(f"All {len(raw['differences'])} differences were looked at:")
        add("")
        units = review_units(second)
        members = [set(pmids) for _, pmids in rounds]
        rows = [[text] + [sum(1 for u, e in units if e.get("cause") == cause and u[0] in ids) for ids in members]
                for cause, text in REVIEW_CAUSES.items()]
        L.extend(_table(["What the difference is"] + (titles if len(rounds) > 1 else ["Differences"]), rows,
                        right=list(range(1, len(rounds) + 1))))
        add("")
        others = other_outcome_links(doc, second)
        if others:
            named = [l for l in others if l["named"]]
            added = sum(1 for l in named if not l["held_then"])
            text = (f"The differences of the third kind are on {len(others)} links and facts. For {len(named)} the "
                    "second reader named another outcome of the abstract, and the first read states the result of every "
                    "one of them")
            if added:
                text += (f"; {added} it did not state when the two reads were compared, and they were added (see the "
                         "corrections below), the link still resting on the outcome its note uses")
            text += "."
            if len(named) < len(others):
                text += (f" For the other {len(others) - len(named)} the second reader named no outcome, the abstract "
                         "having no result for exactly what the link names.")
            add(text)
            add("")
        rows = []
        for e in sorted(second.get("review") or [], key=lambda e: int(e["pmid"])):
            anchors = e.get("anchors") or []
            where = ", ".join(f"`{_short(a, 60)}`" for a in anchors) if anchors else "the paper"
            rows.append([e["pmid"], where, ", ".join(e.get("fields") or []), e.get("cause", "").replace("_", " "),
                         e.get("note", "")])
        L.extend(_table(["PMID", "Where", "Fields", "Cause", "Note"], rows))
        add("")
        fixed = second.get("corrected_after") or []
        if fixed:
            add(f"Corrections to the first read that the second read led to ({len(fixed)} of the "
                f"{twice} records read twice):")
            add("")
            L.extend(f"- PMID {c['pmid']}: {c['what']}" for c in sorted(fixed, key=lambda c: int(c["pmid"])))
            add("")
        once = len(records) - twice
        if once:
            add(f"The other {once} records were read once. The p-value rule is now a check on every record, and the "
                "search for a stated total of events that a record leaves out was run on all of them. A missed closer "
                "outcome, or a measure taken for the wrong kind of difference, can only be found by reading again; at "
                "the rate seen in the sample, a second read of the rest would be expected to find a few more of each.")
        else:
            add("Every record has now been read by two readers. What two reads cannot show is an error both readers "
                "make in the same way, and the outcome a link rests on stays the first read's choice, made with the "
                "note in view; where the second reader chose another, the table above says so.")
        add("")

    # ── size and confidence
    add("## What a study's size would give as confidence")
    add("")
    add("`c = n / (n + k)`, as `pln_chat/core/tv_policy.py` computes it, with n the study's size as the abstract states "
        f"it. k = {K_LIBPLN:g} is lib_pln's reading and k = {K_PETTACHAINER:g} PeTTaChainer's default. The last column is "
        "what the paper's links carry today.")
    add("")
    if conf:
        add(f"- At k = {K_LIBPLN:g} every one of the {len(conf)} records with a size gets at least "
            f"{min(r['c1'] for r in conf):.3f}: the count stops telling studies apart.")
        below = sum(1 for r in conf if r["stored"] and r["c800"] < min(c for _, c in r["stored"]))
        above = sum(1 for r in conf if r["stored"] and r["c800"] >= max(c for _, c in r["stored"]))
        with_stored = sum(1 for r in conf if r["stored"])
        add(f"- At k = {K_PETTACHAINER:g} the range is {min(r['c800'] for r in conf):.3f} to "
            f"{max(r['c800'] for r in conf):.3f}. Of the {with_stored} records whose links carry a tier constant, the "
            f"count gives less than every constant the paper has today in {below} and at least as much as every one in "
            f"{above}.")
        used = {cat for r in conf for cat, _ in r["stored"]}
        need = [(cat, c, c * K_PETTACHAINER / (1 - c)) for cat, c in sorted(tiers.items(), key=lambda kv: -kv[1])
                if c < 1 and cat in used]
        add(f"- A study needs this many people to reach a tier's constant at k = {K_PETTACHAINER:g}: "
            + "; ".join(f"{cat} ({c:g}): {_num(math.ceil(n - 1e-9))}" for cat, c, n in need) + ".")
        add("")
        rows = []
        for g in groups:
            mine = [r for r in conf if r["group"] == g]
            if mine:
                ns = [r["n"] for r in mine]
                rows.append([GROUP_LABELS[g], _of(len(mine), len(in_group[g])), _num(min(ns)), _num(int(_median(ns))),
                             _num(max(ns)), f"{_median([r['c800'] for r in mine]):.3f}"])
        L.extend(_table(["Kind of study", "Records with a size", "Smallest", "Median", "Largest",
                         f"Median c at k = {K_PETTACHAINER:g}"], rows, right=[1, 2, 3, 4, 5]))
        add("")
        add("Every record with a size, largest first:")
        add("")
        rows = [[r["pmid"], r["paper"], (r["design"] or "-").replace("_", " "), _num(r["n"]), r["basis"],
                 f"{r['c1']:.4f}", f"{r['c800']:.3f}",
                 "; ".join(f"{cat} {c:g}" for cat, c in r["stored"]) or "-"] for r in conf]
        L.extend(_table(["PMID", "Paper", "Design", "n", "n is", f"c at k = {K_LIBPLN:g}", f"c at k = {K_PETTACHAINER:g}",
                         "Stored today"], rows, right=[3, 5, 6]))
        add("")
        unsized = [r for r in records if study_size(r) is None]
        add(f"{len(unsized)} records state no size: " + ", ".join(
            f"{GROUP_LABELS[g].lower()} {sum(1 for r in unsized if design_group(r) == g)}" for g in groups
            if any(design_group(r) == g for r in unsized)) + ".")
        add("")

    # ── two-sided rules
    add("## Links that could become two-sided rules")
    add("")
    add("A two-sided rule needs the outcome's frequency with the treatment (or exposure) and without it. The tables "
        "list every link and null fact for which the abstract gives a figure for both sides of the outcome the link "
        "rests on, by what the abstract gives. Only the first table has counts on both sides with their group sizes; "
        "the shares in it are computed here from those two stated numbers.")
    add("")
    add("Two cautions. The outcome is the one the link's note uses, shown in the third column: it is often a trial's "
        "composite, or death from any cause, and not the single disease the link names, and several links of one drug "
        "share it. And a group's size is taken as the denominator only when the abstract does not say that the "
        "outcome was analysed in fewer people than were enrolled; where it says so, the link is in the second table.")
    add("")
    for level in TWO_SIDED_LEVELS:
        mine = [row for row in sided if row["level"] == level]
        if not mine:
            continue
        n_links = len({row["anchor"] for row in mine if row["kind"] == "link"})
        n_null = len({(row["pmid"], row["anchor"]) for row in mine if row["kind"] == "fact"})
        add(f"### {LEVEL_LABELS[level]}")
        add("")
        add(f"{n_links} link{'s' if n_links != 1 else ''}"
            + (f" and {n_null} null fact{'s' if n_null != 1 else ''}" if n_null else "") + ".")
        add("")
        rows = [[f"`{_short(row['anchor'], 78)}`", row["pmid"], _short(row["outcome"], 80),
                 _side_text(row["treated"], level), _side_text(row["comparison"], level)]
                for row in sorted(mine, key=lambda row: (row["kind"] != "link", row["anchor"], int(row["pmid"])))]
        L.extend(_table(["Link or null fact", "PMID", "The outcome the figures are of", "Treated or exposed",
                         "Comparison"], rows))
        add("")

    # ── observations
    observations = doc.get("kb_observations") or []
    add("## What the reading turned up about the knowledge base")
    add("")
    add(f"{len(observations)} original observations. See [the review](EVIDENCE_REVIEW.md) for "
        "corrections and pending decisions. The observations below preserve the original readings.")
    add("")
    for kind, heading in OBSERVATION_KINDS.items():
        mine = [o for o in observations if o.get("kind") == kind]
        if not mine:
            continue
        add(f"### {heading}")
        add("")
        for o in sorted(mine, key=lambda o: int(o["pmid"])):
            add(f"- PMID {o['pmid']}" + (f", `{o['link']}`" if o.get("link") else "") + f": {o['text']}")
        add("")

    # ── open questions, regenerating
    add("## Open questions for the reviewer")
    add("")
    L.extend(f"{i}. {q}" for i, q in enumerate(OPEN_QUESTIONS, 1))
    add("")
    add("## Regenerating")
    add("")
    add("```bash")
    add("python scripts/atlas/study_records.py collect   # the links and facts each paper supports, from the .metta files")
    add("python scripts/atlas/study_records.py fetch     # the abstracts, into a local cache (PubMed ids only are sent)")
    add("python scripts/atlas/study_records.py check     # every check on this page")
    add("python scripts/atlas/study_records.py render    # this page")
    add("```")
    add("")
    add("The reading itself is not re-run by the script. A newly cited paper appears under `unread` after `collect`, and "
        "`check` fails until it has a record or a stated reason for none; a link added to a paper that has a record "
        "fails until the reader points it at an outcome.")
    return "\n".join(L).rstrip() + "\n"


def cmd_render(args) -> int:
    text = render(load_doc(args.records), load_second(args.second))
    if args.check:
        if not args.doc.is_file() or args.doc.read_text(encoding="utf-8") != text:
            print(f"{_rel(args.doc)} is not what `render` writes now: run `render`")
            return 1
        print(f"{_rel(args.doc)}: up to date")
        return 0
    args.doc.parent.mkdir(parents=True, exist_ok=True)
    args.doc.write_text(text, encoding="utf-8")
    print(f"wrote {_rel(args.doc)} ({len(text.splitlines())} lines)")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("collect", help="set every record's links and facts to what the .metta files cite now")
    p.add_argument("--records", type=Path, default=RECORDS)
    p.add_argument("--check", action="store_true", help="write nothing; fail if the stored links are stale")
    p.set_defaults(run=cmd_collect)
    p = sub.add_parser("fetch", help="fetch the abstracts of the cited papers into the local cache (PMIDs only are sent)")
    p.add_argument("--cache", type=Path, default=CACHE)
    p.add_argument("--refresh", action="store_true", help="fetch again what is already cached")
    p.set_defaults(run=cmd_fetch)
    p = sub.add_parser("check", help="run the checks on the records and on the second read")
    p.add_argument("--records", type=Path, default=RECORDS)
    p.add_argument("--second", type=Path, default=SECOND_READ)
    p.add_argument("--cache", type=Path, default=CACHE)
    p.add_argument("--offline", action="store_true", help="do not compare the quotes with the cached abstracts")
    p.set_defaults(run=cmd_check)
    p = sub.add_parser("render", help="write docs/atlas_pln/STUDY_RECORDS.md from the two JSON files")
    p.add_argument("--records", type=Path, default=RECORDS)
    p.add_argument("--second", type=Path, default=SECOND_READ)
    p.add_argument("--doc", type=Path, default=DOC)
    p.add_argument("--check", action="store_true", help="write nothing; fail if the page is not up to date")
    p.set_defaults(run=cmd_render)
    args = ap.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
