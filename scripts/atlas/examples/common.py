"""What the recorder and the page builder share: where things are, the cases, and a reader for one-line atoms.

Nothing here imports an engine.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Iterator, Optional

REPO = Path(__file__).resolve().parents[3]
for _p in (str(REPO / "pln_chat"),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

#: the pages, the recorded traces they are built from, and the chainer cases with their answers
PAGES_DIR = REPO / "docs" / "pln_examples"
RECORDED_DIR = PAGES_DIR / "recorded"
CHAINER_DIR = PAGES_DIR / "chainer"
CHAINER_CASES = CHAINER_DIR / "cases"
CHAINER_OUTPUT = CHAINER_DIR / "output"
#: the four cases of the PeTTaChainer spike (item A5): their committed answers are cited, never re-run here
SPIKE_OUTPUT = REPO / "docs" / "pettachainer_spike" / "output"
STUDY_RECORDS = REPO / "data" / "atlas" / "study_records.json"
PATHWAYS_SNAPSHOT = REPO / "data" / "atlas" / "pathways.json"
DRUGAGE_BUILD = REPO / "build" / "drugage_etl.metta"

#: sentences read from a paper's full text where the abstract does not carry the figure (written by hand, see its "how")
FULL_TEXT_QUOTES = RECORDED_DIR / "full_text_quotes.json"
#: the trials' own names, for the reader; figures never come from here
STUDY_NAMES = {"18997196": "JUPITER", "12686036": "ASCOT-LLA", "30403574": "ODYSSEY OUTCOMES"}

RECORD_SCHEMA = "pln-example-record/1"
K_VALUES = (800, 1)

#: One request per page. PC1M in the early window lists hypercholesterolaemia (which makes LDL cholesterol a relevant
#: biomarker) and names cardiovascular disease as a cause of death (which lets animal lifespan evidence into the score),
#: so one request shows every kind of route the two compounds have.
REQUEST = {"disease": "CardiovascularDisease", "sex": "M", "pc_groups": ["PC1M"], "risk_window": "early"}

CASES = {
    "rosuvastatin": {"compound": "Rosuvastatin", "request": REQUEST,
                     #: a lipid-lowering trial whose abstract states both groups' events and sizes (JUPITER's does not),
                     #: and the statin trial whose abstract states the events only
                     "count_illustration": "30403574", "events_only": "12686036"},
    "rapamycin": {"compound": "Rapamycin", "request": REQUEST},
    #: the page about the bookkeeping of the fold: the same rows pooled under each convention for a row that reports no
    #: change, for all species and for mice alone (scope name -> the species kept, None for all)
    "resveratrol": {"compound": "Resveratrol", "request": REQUEST,
                    "fold_scopes": {"all species": None, "mice only": "Mus_musculus"}},
}

#: The GenAge page is about a gene, not a compound: its record is written by `record_genage` and is not one of CASES.
#: GHR is record 1 of GenAge's human table with one stated reason, it has one model-organism record (the mouse gene Ghr),
#: and it is a gene node of the ranker's files because a drug acts on it (somatropin), so the page can show both the atoms
#: that exist and the route that does not. The request is the one disease that drug is a candidate for.
GENAGE = {"gene": "GHR", "compound": "Somatropin",
          "request": {"disease": "Obesity", "sex": "M", "pc_groups": ["PC1M"], "risk_window": "early"},
          #: the committed archives of the two GenAge tables, and the file each parser writes under build/ (scripts/run_etl.sh)
          "human": {"archive": "data/genage/human_genes.zip", "member": "genage_human.csv",
                    "parser": "genage_human_parser", "etl": "build/genage_human_etl.metta"},
          "models": {"archive": "data/genage/models_genes.zip", "member": "genage_models.csv",
                     "parser": "genage_models_parser", "etl": "build/genage_models_etl.metta"}}
GENAGE_RECORD = RECORDED_DIR / "genage.json"


def dump_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def load_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ── atoms ───────────────────────────────────────────────────────────────────────
# An atom is an s-expression. It is read token by token (a parenthesis, a quoted string, a symbol), never matched as
# text, so a reference string that happens to contain a parenthesis or a number cannot be mistaken for structure.

def tokens(text: str) -> Iterator[str]:
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
        elif ch in "()":
            yield ch
            i += 1
        elif ch == '"':
            j = i + 1
            while j < n and text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            yield text[i:j + 1]
            i = j + 1
        elif ch == ";":
            return                      # a comment runs to the end of the line
        else:
            j = i
            while j < n and not text[j].isspace() and text[j] not in '()"':
                j += 1
            yield text[i:j]
            i = j


def read_atoms(text: str) -> list:
    """Every top-level expression of `text` as nested lists; a quoted string keeps its quotes."""
    stack: list[list] = [[]]
    for tok in tokens(text):
        if tok == "(":
            stack.append([])
        elif tok == ")":
            if len(stack) < 2:
                raise ValueError(f"unbalanced expression: {text[:120]!r}")
            done = stack.pop()
            stack[-1].append(done)
        else:
            stack[-1].append(tok)
    if len(stack) != 1:
        raise ValueError(f"unbalanced expression: {text[:120]!r}")
    return stack[0]


def read_atom(line: str) -> Optional[list]:
    """The one atom on a line, or None for a blank line, a comment or anything that is not a single expression."""
    stripped = line.strip()
    if not stripped.startswith("("):
        return None
    try:
        atoms = read_atoms(stripped)
    except ValueError:
        return None
    return atoms[0] if len(atoms) == 1 and isinstance(atoms[0], list) else None


def unquote(token: str) -> str:
    return token[1:-1] if len(token) >= 2 and token[0] == token[-1] == '"' else token


def stv_of(atom: list) -> Optional[tuple[float, float]]:
    """(strength, confidence) of an `(Effect <from> <to> <sign> (stv s c))` atom."""
    if len(atom) == 5 and atom[0] == "Effect" and isinstance(atom[4], list) and len(atom[4]) == 3 and atom[4][0] == "stv":
        return float(atom[4][1]), float(atom[4][2])
    return None
