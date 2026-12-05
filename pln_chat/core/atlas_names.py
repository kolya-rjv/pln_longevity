"""Compound names: free text -> the knowledge base's symbol.

ALIS's atlas names its candidates in free text: an LLM's wording, a ChEMBL preferred name with its salt ("atorvastatin
calcium"), a trade name, a ChEMBL id, a DrugAge name. The ranker's symbols are the knowledge base's (`Atorvastatin`,
`Rapamycin`, `Colchine`). This module maps the one to the other with TABLES, never with guesses:

1. the text is a symbol of the knowledge base;
2. a name the sources record for a KB compound (`data/atlas/compound_names.json`, generated from ChEMBL: preferred
   names, synonyms such as INN / USAN / trade names, the names of salt and other forms, ChEMBL ids of the parent and
   its forms; plus the knowledge base's own display names and two stated aliases);
3. the same after trailing salt and hydrate words are dropped ("metoprolol succinate" -> "metoprolol");
4. a DrugAge compound name (`core/drugage_router.resolve_compounds`, the resolver the DrugAge ranking uses).

A name that two different compounds carry at the same step is ambiguous and not resolved by that step. There is no
fuzzy matching: "atorvastatine" is not "atorvastatin" unless a source lists it. What stays unresolved goes to the
online ChEMBL lookup of `core/atlas_audit.py`, or is reported as not recognised.
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

__all__ = ["NameIndex", "Resolution", "norm_name", "strip_salt", "NAMES_JSON", "SALT_WORDS", "MAX_NAME_CHARS",
           "DRUGAGE_TABLE_METHODS"]

_REPO = Path(__file__).resolve().parents[2]
NAMES_JSON = _REPO / "data" / "atlas" / "compound_names.json"
MAX_NAME_CHARS = 200

#: trailing words that name a salt, an ester or a hydrate, not the active compound (ChEMBL files those forms under one
#: parent; ALIS's `base_drug_name` drops the same kind of word). Used only at step 3, and only when what is left is a
#: recorded name.
SALT_WORDS = frozenset("""
hydrochloride dihydrochloride hcl hydrobromide bromide chloride iodide sodium disodium potassium calcium magnesium zinc
besylate besilate benzoate mesylate mesilate maleate fumarate hemifumarate phosphate diphosphate succinate tartrate
bitartrate citrate acetate sulfate sulphate bisulfate nitrate tosylate tosilate xinafoate pamoate embonate lactate
gluconate propionate dipropionate furoate valerate decanoate palmitate stearate pidolate lysine arginine tromethamine
medoxomil cilexetil axetil pivoxil etexilate marboxil anhydrous monohydrate dihydrate trihydrate hemihydrate hydrate
""".split())
#: the rungs of the DrugAge resolver that are table lookups (ontology/compound_names.py); its `fuzzy` rung is a guess
DRUGAGE_TABLE_METHODS = frozenset({"exact", "normalized", "synonym", "etl_artifact"})
#: a first word that is itself the active ion: "calcium carbonate", "sodium chloride" keep their last word
ION_WORDS = frozenset({"ferric", "ferrous", "iron", "zinc", "calcium", "magnesium", "potassium", "sodium", "lithium"})


def norm_name(text: str) -> str:
    """Lower case, accents dropped, every character that is not a letter or digit a space, spaces collapsed."""
    t = unicodedata.normalize("NFKD", str(text))
    t = "".join(ch for ch in t if not unicodedata.combining(ch)).lower()
    return " ".join("".join(ch if ch.isalnum() else " " for ch in t).split())


def strip_salt(normed: str) -> str:
    """`normed` (a `norm_name` result) without its trailing salt / hydrate words; unchanged when nothing is dropped."""
    words = normed.split()
    while len(words) > 1 and words[-1] in SALT_WORDS and not (len(words) == 2 and words[0] in ION_WORDS):
        words.pop()
    return " ".join(words)


def _symbol_words(symbol: str) -> str:
    """A CamelCase or snake_case KB symbol as words: IcosapentEthyl -> "Icosapent Ethyl", Alpha_ketoglutarate ->
    "Alpha ketoglutarate"."""
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", symbol.replace("_", " "))


@dataclass(frozen=True)
class Resolution:
    """What a name resolved to: the KB symbol (None when unresolved), how (`kb_symbol`, `name`, `salt_form`, `chembl_id`,
    `alias`, `salt_stripped`, `drugage_name`, `ambiguous`, `unresolved`), and the recorded name that matched."""
    text: str
    symbol: Optional[str]
    how: str
    matched: Optional[str] = None
    candidates: tuple[str, ...] = ()

    def as_dict(self) -> dict:
        out = {"input": self.text, "symbol": self.symbol, "match": self.how, "matched_name": self.matched}
        if self.candidates:
            out["ambiguous_between"] = list(self.candidates)
        return out


#: step order: an earlier kind wins over a later one for the same normalised name
_KIND_ORDER = ("name", "alias", "chembl_id", "salt_form")


class NameIndex:
    """The name tables, loaded once. `symbols` are the KB's compound symbols (exact, case-sensitive)."""

    def __init__(self, table: dict[str, dict[str, set]], symbols: Iterable[str], chembl_ids: dict[str, str],
                 drugage_source: Optional[Path] = None) -> None:
        self._table = table
        self.symbols = set(symbols)
        self.chembl_ids = dict(chembl_ids)
        self._drugage_source = drugage_source

    @classmethod
    def load(cls, path: Optional[Path] = None, *, kb_symbols: Iterable[str] = (), drugage_source: Optional[Path] = None) -> "NameIndex":
        """From `compound_names.json` (missing file: only `kb_symbols` and the DrugAge names resolve)."""
        table: dict[str, dict[str, set]] = {}
        symbols = set(kb_symbols)
        chembl_ids: dict[str, str] = {}

        def add(name: str, kind: str, symbol: str, shown: str) -> None:
            key = norm_name(name)
            if key:
                table.setdefault(key, {}).setdefault(kind, set()).add((symbol, shown))

        p = Path(path) if path is not None else NAMES_JSON
        if p.is_file():
            data = json.loads(p.read_text(encoding="utf-8"))
            for e in data.get("compounds", []):
                sym = e["symbol"]
                symbols.add(sym)
                add(sym.replace("_", " "), "name", sym, sym)
                for n in e.get("names", []):
                    add(n, "name", sym, n)
                for n in e.get("salt_form_names", []):
                    add(n, "salt_form", sym, n)
                for cid in e.get("chembl_ids", []):
                    add(cid, "chembl_id", sym, cid)
                    chembl_ids[cid] = sym
            for a in data.get("aliases", []):
                add(a["name"], "alias", a["symbol"], a["name"])
        for sym in symbols:
            add(sym.replace("_", " "), "name", sym, sym)
            add(_symbol_words(sym), "name", sym, sym)          # ZoledronicAcid -> "zoledronic acid"
        return cls(table, symbols, chembl_ids, drugage_source)

    def _lookup(self, key: str) -> Optional[tuple[Optional[str], str, Optional[str], tuple]]:
        kinds = self._table.get(key)
        if not kinds:
            return None
        for kind in _KIND_ORDER:
            hits = kinds.get(kind)
            if not hits:
                continue
            syms = sorted({s for s, _ in hits})
            if len(syms) > 1:
                # the name IS one compound's own symbol (Sevelamer) and only a synonym of the others: that one
                own = [s for s in syms if key in (norm_name(s), norm_name(_symbol_words(s)))]
                if len(own) == 1:
                    syms = own
            if len(syms) == 1:
                shown = sorted(n for s, n in hits if s == syms[0])[0]
                return syms[0], kind, shown, ()
            return None, "ambiguous", None, tuple(syms)
        return None

    def resolve(self, text: str, *, drugage: bool = True) -> Resolution:
        raw = " ".join(str(text).split())
        if not raw or len(raw) > MAX_NAME_CHARS:
            return Resolution(raw[:MAX_NAME_CHARS], None, "unresolved")
        if raw in self.symbols:
            return Resolution(raw, raw, "kb_symbol", raw)
        key = norm_name(raw)
        hit = self._lookup(key)
        if hit is not None:
            sym, kind, shown, amb = hit
            return Resolution(raw, sym, kind, shown, amb)
        base = strip_salt(key)
        if base != key:
            hit = self._lookup(base)
            if hit is not None and hit[0] is not None:
                return Resolution(raw, hit[0], "salt_stripped", hit[2])
        if drugage:
            name = self.drugage_name(raw) or (self.drugage_name(base) if base != key else None)
            if name:
                return Resolution(raw, name, "drugage_name", name)
        return Resolution(raw, None, "unresolved")

    def drugage_name(self, text: str) -> Optional[str]:
        """The DrugAge build's compound name for `text`, by the table rungs of the DrugAge resolver (exact, normalised,
        its synonym table, its ETL-artefact table; never its fuzzy rung), or None; None too when the build is not on this
        server."""
        try:
            from core.drugage_router import resolve_compounds
            res = resolve_compounds([text], source=self._drugage_source)[0]
        except Exception:                                # noqa: BLE001 - no DrugAge build: the other steps still stand
            return None
        if getattr(res, "method", "") in DRUGAGE_TABLE_METHODS and getattr(res, "matched", None):
            return str(res.matched)
        return None

    def by_chembl_id(self, chembl_id: str) -> Optional[str]:
        return self.chembl_ids.get(chembl_id)
