"""One reading of a study id, however it was written.

The knowledge base names a PubMed paper three ways:

* the Atlas files quote it with its scheme: `(EvidenceId Colchine CoronaryHeartDisease "PMID:32865380")`, and inside the
  free text of an `EffectSource` reference (`"PMID:27841876"`, `"...; PMID:18997196; JUPITER; RCT; ..."`);
* a `HumanNull` holds the bare number: `(HumanNull Metformin CardiovascularDisease "28770324" MultipleHumanTrials)`;
* the DrugAge build writes a symbol: `(ReportedIn DrugAgeRow_2126 PMID_27841876)` (drugage_etl.py).

The engine never compares these: it hands them to Python as text (the `EvidenceId`, `HumanNull` and `ReportedIn`
matches), and Python decides which links rest on one study and gives the engine integer evidence units
(core/atlas_ranker.py `_evidence_units`). So this is where the spellings have to meet. Item G13 of
docs/atlas_pln/ACTION_POINTS.md; the inventory of every place an id is compared is in
docs/atlas_pln/eval/STUDY_ID_REPORT.md.

    study_id("PMID:27841876") == study_id("PMID_27841876") == study_id(" pmid: 27841876 ") == study_id("27841876")
    study_key("PMID_27841876") == "PMID:27841876"
    cited_pubmed_ids("...; PMID:18997196; JUPITER; RCT") == ["18997196"]

An id of another scheme (`CHEMBL13:phase4`, `FDA set_id:ff06...`, `NCT00000001`) is returned as written, stripped.

No import of the engine or of the ranker: scripts and tests use it on stored text.
"""
from __future__ import annotations

import re
from typing import Any, Optional

__all__ = ["study_id", "pubmed_id", "study_key", "same_study", "cited_pubmed", "cited_pubmed_ids", "cites"]

#: one or more leading "PMID" marks, each followed by a colon, an underscore, a hyphen or whitespace (any case):
#: `PMID:`, `PMID_`, `PMID `, `pmid: `, and the doubled `PMID_PMID_` an old CellAge build wrote
_PREFIX = re.compile(r"^(?:pmid(?:\s*[:_\-]\s*|\s+))+", re.I)
#: a PubMed id cited inside free text, in any of the spellings above
_CITED = re.compile(r"(?<![A-Za-z0-9])PMID(?:\s*[:_\-]\s*|\s+)([0-9]{1,9})(?![0-9])", re.I)


def study_id(sid: Any) -> str:
    """The id with surrounding whitespace and every leading "PMID" mark dropped: what two spellings of one study have in
    common. `PMID:28770324`, `PMID_28770324`, `pmid: 28770324` and `28770324` all give `28770324`; an id of another
    scheme is returned stripped and otherwise as written."""
    return _PREFIX.sub("", str(sid).strip()).strip()


def pubmed_id(sid: Any) -> Optional[str]:
    """The PubMed number of an id that is one (with or without a "PMID" mark), else None."""
    s = study_id(sid)
    return s if s.isdigit() and 1 <= len(s) <= 9 else None


def study_key(sid: Any) -> str:
    """One canonical spelling to use as a dictionary key: `PMID:<number>` for a PubMed paper, the stripped id otherwise."""
    number = pubmed_id(sid)
    return f"PMID:{number}" if number is not None else study_id(sid)


def same_study(a: Any, b: Any) -> bool:
    """Whether two ids name one study."""
    return study_id(a) == study_id(b)


def cited_pubmed(text: Any) -> list[tuple[str, str]]:
    """The PubMed papers a free text cites (an `EffectSource` reference): (number, the citation as written), each number
    once, in the order written."""
    seen: dict[str, str] = {}
    for m in _CITED.finditer(str(text or "")):
        seen.setdefault(m.group(1), m.group(0))
    return list(seen.items())


def cited_pubmed_ids(text: Any) -> list[str]:
    """The PubMed numbers a free text cites, each once, in the order written."""
    return [number for number, _ in cited_pubmed(text)]


def cites(reference: Any, sid: Any) -> bool:
    """Whether the free text `reference` cites the study `sid`. A PubMed paper is found by its number in any spelling,
    and `PMID:123` is not found inside `PMID:1234`; an id of another scheme is found as a substring, as written."""
    text = str(reference or "")
    number = pubmed_id(sid)
    if number is not None:
        return number in cited_pubmed_ids(text)
    wanted = study_id(sid)
    return bool(wanted) and wanted in text
