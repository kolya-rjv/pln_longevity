"""Audit mode of the atlas ranker: score the candidates ANOTHER system proposes (docs/atlas_pln/CONTRACT.md, "Audit mode").

ALIS's Intervention Atlas proposes interventions by free-text name (an LLM, plus ChEMBL / DrugAge / openFDA /
ClinicalTrials.gov lookups). With `audit: true`, `POST /atlas/rank` takes those names as `candidates` and gives every one
a verdict:

1. the name is normalised to a knowledge-base symbol (`core/atlas_names.py`: KB symbols, ChEMBL names, synonyms, salt
   forms and ids, DrugAge names);
2. a compound the curated pool of the risk area holds is scored from the curated evidence (`origin: curated`);
3. a compound the knowledge base holds no record of gets its evidence built now, from the sources the pools were built
   from and by the same rules (`core/atlas_sources.py`, `core/atlas_evidence.py`): the ChEMBL mechanism of action, the
   approved indication (ChEMBL phase 4 confirmed by NLM MED-RT or the FDA label), its DrugAge rows; registered outcome
   trials are found and reported, not scored (see atlas_evidence.py: a registry condition is a trial's population, not its
   outcome). The facts go into the request's knowledge base as one more block (`atlas_audit_evidence`), so the SAME
   read-out rule scores them (`origin: on_the_fly`);
4. whatever still has nothing the rule can count is returned as `no_evidence_in_kb`, with the reason.

Everything fetched is kept with its query and retrieval date (`ATLAS_AUDIT_CACHE_DIR`; the response lists the sources
of each on-the-fly candidate). Settings (environment):

    ATLAS_AUDIT_LOOKUP       online (default) | cache | off     whether a name the KB does not know may be looked up
    ATLAS_AUDIT_CACHE_DIR    where lookups are kept (default: <system temp>/pln_atlas_audit_cache)
    ATLAS_AUDIT_BUDGET_S     seconds all the lookups of one request may take together (default 20)
    ATLAS_AUDIT_MAX_LOOKUPS  names looked up per request (default 30); the rest are reported as not looked up

Nothing here ranks: this module resolves names, assembles facts and reads the ranker's answer back into verdicts.
"""
from __future__ import annotations

import hashlib
import os
import re
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

from core import atlas_evidence as ev
from core import atlas_names as names
from core import atlas_sources as src

__all__ = ["AuditPlan", "plan", "finish", "resolve_disease", "disease_targets", "lookup_mode", "AUDIT_BLOCK", "make_fetcher"]

AUDIT_BLOCK = "atlas_audit_evidence"
_LABEL_RE = re.compile(r'^[ \t]*\((DiseaseLabel|DiseaseText)\s+([A-Za-z][A-Za-z0-9_]*)\s+"([^"]*)"\s*\)', re.M)
_INHERIT_RE = re.compile(r"^[ \t]*\(Inheritance\s+([A-Za-z][A-Za-z0-9_]*)\s+([A-Za-z][A-Za-z0-9_]*)\s*\)", re.M)
_CANDIDATE_RE = re.compile(r"^[ \t]*\(CandidateFor\s+([A-Za-z][A-Za-z0-9_]*)\s+([A-Za-z][A-Za-z0-9_]*)\s*\)", re.M)
_PC_DISEASE_RE = re.compile(r"^[ \t]*\(PC(?:AssociatedDisease|CauseOfDeath)\s+\S+\s+\S+\s+([A-Za-z][A-Za-z0-9_]*)\s*\)", re.M)
_EXCLUDED_RE = re.compile(r'^[ \t]*\(CandidateExcluded\s+([A-Za-z][A-Za-z0-9_]*)\s+([A-Za-z][A-Za-z0-9_]*)\s+"([^"]*)"\s*\)', re.M)


def lookup_mode() -> str:
    mode = (os.environ.get("ATLAS_AUDIT_LOOKUP") or "online").strip().lower()
    return mode if mode in ("online", "cache", "off") else "off"


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name) or default)
    except ValueError:
        return default


_MEMORY_CACHE: dict[str, dict] = {}


def make_fetcher(mode: Optional[str] = None) -> src.Fetcher:
    """The Fetcher of one request: the configured mode, the lookup cache, the request's lookup budget."""
    cache_dir = os.environ.get("ATLAS_AUDIT_CACHE_DIR") or str(Path(tempfile.gettempdir()) / "pln_atlas_audit_cache")
    return src.Fetcher(mode or lookup_mode(), cache=_MEMORY_CACHE, cache_dir=Path(cache_dir),
                       timeout_s=8.0, budget_s=_env_float("ATLAS_AUDIT_BUDGET_S", 20.0), retries=1)


# ── what the loaded knowledge base says (read from the text, before the engine starts) ──────────────────────────

def resolve_disease(blocks: Sequence[tuple[str, str]], asked: str) -> Optional[str]:
    """The disease symbol a request names, by the ranker's own rule: a KB symbol the atlas knows, or a label
    (`DiseaseLabel` first, then `DiseaseText`), compared by ALIS's normalisation (`atlas_evidence.norm_label`)."""
    text = "\n".join(t for _, t in blocks)
    known = {m.group(1) for m in _CANDIDATE_RE.finditer(text)} | set(_PC_DISEASE_RE.findall(text))
    labels: dict[str, str] = {}
    rows = _LABEL_RE.findall(text)
    known |= {sym for head, sym, _ in rows if head == "DiseaseLabel"}
    for wanted in ("DiseaseLabel", "DiseaseText"):
        for head, sym, label in rows:
            if head == wanted and (head == "DiseaseLabel" or sym in known):
                labels.setdefault(ev.norm_label(label), sym)
    asked = asked.strip()
    if ev.SYMBOL_RE.match(asked) and asked in known:
        return asked
    return labels.get(ev.norm_label(asked))


def disease_targets(blocks: Sequence[tuple[str, str]], disease: str, depth: int = 4) -> list[str]:
    """The disease and its subtypes (`Inheritance <subtype> <disease>`), at most `depth` levels down."""
    text = "\n".join(t for _, t in blocks)
    children: dict[str, list[str]] = {}
    for sub, parent in _INHERIT_RE.findall(text):
        children.setdefault(parent, []).append(sub)
    out, frontier = [disease], [disease]
    for _ in range(depth):
        frontier = [c for p in frontier for c in children.get(p, []) if c not in out]
        out += [c for c in dict.fromkeys(frontier)]
    return out


def _pools(blocks: Sequence[tuple[str, str]]) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for _, text in blocks:
        for d, c in _CANDIDATE_RE.findall(text):
            out.setdefault(d, set()).add(c)
    return out


# ── the plan ────────────────────────────────────────────────────────────────────────────────────────────────────

@dataclass
class AuditPlan:
    disease: Optional[str]
    targets: list[str]
    #: the KB symbols to rank, in the order their first input came
    symbols: list[str]
    #: the request-time evidence, as one block of the knowledge base (None: nothing was built)
    block: Optional[tuple[str, str]]
    #: one entry per input name
    verdicts: list[dict]
    info: dict = field(default_factory=dict)


def _lookup_one(f: src.Fetcher, text: str, index: names.NameIndex, areas: Sequence[ev.RiskArea], area_terms: dict,
                conf: dict, k: float) -> dict:
    """The on-the-fly record of one name: {"symbol", "match", "assembled", "display", "lookup"} or {"unresolved": why}."""
    start = len(f.log)
    tried = [text]
    base = names.strip_salt(names.norm_name(text))
    if base and base != names.norm_name(text):
        tried.append(base)
    mol = None
    for t in tried:
        mol = src.chembl_find_molecule(f, t)
        if mol:
            break
    if mol is None:
        return {"unresolved": "no source knows a compound of this name: it is not a knowledge-base name, not a DrugAge "
                              "compound, and ChEMBL records no molecule with this preferred name, synonym or id (a drug "
                              "class or a description is not a compound: send its member drugs)"}
    existing = index.by_chembl_id(mol["molecule_chembl_id"])
    if existing:
        return {"symbol": existing, "match": "chembl_lookup", "matched_name": mol.get("pref_name"), "kb": True}
    rec = src.chembl_compound(f, mol["molecule_chembl_id"])
    pref = rec.get("chembl_pref_name") or mol.get("pref_name") or text
    stripped = names.strip_salt(names.norm_name(pref))
    query_names = list(dict.fromkeys(n for n in [pref, stripped if stripped != names.norm_name(pref) else None]
                                     + list(rec.get("synonyms") or [])[:3] if n))
    medrt = src.medrt_uses(f, query_names)
    rec["medrt"] = medrt["uses"]
    rec["fda"], rec["fda_classes"] = [], []
    hit_areas = [a for a in areas if any(float(i.get("max_phase_for_ind") or 0) >= 4 and a.covers(i.get("mesh_id"))
                                         for i in rec["indications"])]
    notes: list[str] = []
    if hit_areas:
        try:
            labels = src.fda_label_indications(f, list(dict.fromkeys(n for n in [pref, stripped, medrt["name"]] if n))[:3])
        except src.SourceUnavailable as exc:
            labels = []
            notes.append(f"the FDA label could not be read ({exc})")
        rec["fda_classes"] = sorted({c for l in labels for c in l.get("pharm_class_epc") or []})
        for a in hit_areas:
            terms, excl = area_terms.get(a.symbol, ((), ()))
            for lab in labels:
                hit = src.find_term_sentence(lab["text"], terms, excl)
                if hit:
                    rec["fda"].append({"area": a.symbol, "set_id": lab["set_id"], "brand": lab["brand"],
                                       "effective_time": lab["effective_time"], "term": hit["term"], "quote": hit["sentence"]})
                    break
    targets = src.chembl_targets(f, {m["target_chembl_id"] for m in rec["mechanisms"] if m.get("target_chembl_id")})
    symbol = index.drugage_name(pref) or index.drugage_name(text) or ev.compound_symbol(pref)
    if not symbol or not ev.SYMBOL_RE.match(symbol) or (symbol in index.symbols and index.drugage_name(pref) != symbol
                                                         and index.drugage_name(text) != symbol):
        symbol = f"{ev.compound_symbol(pref) or 'Compound'}_{mol['molecule_chembl_id']}"
    if rec.get("withdrawn"):
        notes.append("ChEMBL flags the molecule as withdrawn; no approval is taken from it")
    if ev.is_diagnostic(rec):
        notes.append("a diagnostic or contrast product; no approval is taken from it")
    usable = dict(rec, indications=[] if (rec.get("withdrawn") or ev.is_diagnostic(rec)) else rec["indications"])
    assembled = ev.assemble_compound(symbol, usable, targets, areas, conf, k)
    registered: list[dict] = []
    for a in areas[:1]:
        if not a.trial_condition:
            continue
        try:
            for r in src.ctgov_outcome_results(f, pref, a.trial_condition):
                if set(r["condition_mesh_ids"]) & set(a.descriptor_ids) or not a.descriptor_ids:
                    registered.append({kk: r[kk] for kk in ("nct", "title", "acronym", "outcome", "measure", "ratio", "ci95",
                                                            "enrollment", "result_pmids")})
        except src.SourceUnavailable as exc:
            notes.append(f"ClinicalTrials.gov could not be read ({exc})")
    used = f.log[start:]
    return {"symbol": symbol, "match": "chembl_lookup", "matched_name": pref, "kb": False, "assembled": assembled,
            "display": ev.norm_label(pref).capitalize() if pref else symbol,
            "lookup": {"chembl_id": mol["molecule_chembl_id"], "preferred_name": pref, "matched_by": mol.get("matched_by"),
                       "max_phase": rec.get("max_phase"), "approved_for": sorted(x["disease"] for x in assembled["approved"]),
                       "not_approved": assembled["not_approved"],
                       "mechanism_links": sum(1 for e in assembled["effects"] if e["layer"] == "compound_gene"),
                       "mechanisms_not_linked": [n["why"] for n in assembled["not_linked_mech"]],
                       "registered_trials": registered[:5],
                       "registered_trials_note": ("found in ClinicalTrials.gov and NOT scored: a registered ratio needs a "
                                                  "curator to confirm what its primary outcome measures and which direction "
                                                  "is benefit") if registered else None,
                       "notes": notes,
                       "retrieved": sorted({u.get("retrieved") for u in used if u.get("retrieved")}),
                       "sources": sorted({re.sub(r"^https://([^/]+)/.*", r"\1", u["url"]) for u in used}),
                       "queries": len(used)}}


def plan(candidates: Sequence[str], disease_text: str, blocks: Sequence[tuple[str, str]], *,
         fetcher: Optional[src.Fetcher] = None, index: Optional[names.NameIndex] = None,
         areas: Optional[dict[str, ev.RiskArea]] = None, area_terms: Optional[dict] = None,
         conf: Optional[dict] = None, k: Optional[float] = None, drugage_source: Optional[Path] = None,
         max_lookups: Optional[int] = None, add_to_pool: bool = True, names_path: Optional[Path] = None,
         areas_path: Optional[Path] = None) -> AuditPlan:
    """Resolve every candidate name, build the evidence of the ones the knowledge base has no record of, and say what to
    rank. `blocks` is the curated stack (name, text); nothing is loaded or run here. `add_to_pool=False` (a plain
    `candidates` filter, not an audit): names are resolved by the tables only, nothing is looked up, and no candidate
    joins the pool."""
    disease = resolve_disease(blocks, disease_text)
    targets = disease_targets(blocks, disease) if disease else []
    pools = _pools(blocks)
    pool = set().union(*(pools.get(t, set()) for t in targets)) if targets else set()
    everywhere = set().union(*pools.values()) if pools else set()
    if index is None:
        index = names.NameIndex.load(names_path, kb_symbols=everywhere, drugage_source=drugage_source)
    areas_file = Path(areas_path) if areas_path is not None else ev.RISK_AREAS_JSON
    if areas is None:
        areas = ev.load_risk_areas(areas_file) if areas_file.is_file() else {}
    if area_terms is None:
        area_terms = _area_terms(areas_file)
    if conf is None:
        conf = ev.load_confidences()
    if k is None:
        k = ev.read_k(next((t for n, t in blocks if "(OutcomeRatioHalfSaturation" in t), None))
    my_areas = [areas[t] for t in targets if t in areas]
    f = fetcher or make_fetcher()
    cap = max_lookups if max_lookups is not None else int(_env_float("ATLAS_AUDIT_MAX_LOOKUPS", 30))
    excluded = {}
    for _, text in blocks:
        for d, c, why in _EXCLUDED_RE.findall(text):
            if d in targets:
                excluded.setdefault(c, why)

    verdicts: list[dict] = []
    to_lookup: list[int] = []
    for raw in candidates:
        res = index.resolve(str(raw))
        v = {**res.as_dict(), "origin": None, "status": None, "reason": None}
        if res.symbol is None:
            if res.how == "ambiguous":
                v["reason"] = (f"the name is carried by more than one compound of the knowledge base "
                               f"({', '.join(res.candidates)}); send one of those symbols")
            else:
                to_lookup.append(len(verdicts))
        elif res.symbol in pool:
            v["origin"] = "curated"
        elif res.symbol in everywhere or res.how != "drugage_name":
            v["origin"] = "kb"                      # a recorded compound outside this risk area's pool
            if res.symbol in excluded:
                v["kb_note"] = excluded[res.symbol]
        else:
            v["origin"] = "drugage_only"            # a DrugAge name with no compound record: look its evidence up
            to_lookup.append(len(verdicts))
        verdicts.append(v)

    lookups: dict[int, dict] = {}
    if not add_to_pool:
        to_lookup_all, to_lookup = to_lookup, []
        for i in to_lookup_all:
            if verdicts[i]["origin"] != "drugage_only":
                verdicts[i]["reason"] = ("not a name the knowledge base records (only audit mode looks an unknown name up: "
                                         "send audit=true)")
    skipped = to_lookup[cap:] if f.mode == "online" else []
    todo = to_lookup[:cap]
    if todo and f.mode != "off" and disease:
        def one(i: int) -> tuple[int, dict]:
            try:
                return i, _lookup_one(f, verdicts[i]["input"], index, my_areas, area_terms, conf, k)
            except src.SourceUnavailable as exc:
                return i, {"unavailable": str(exc)}
            except (ev.EvidenceRuleError, ValueError, KeyError, TypeError) as exc:
                return i, {"unavailable": f"the lookup's answer could not be used ({type(exc).__name__}: {exc})"[:200]}
        with ThreadPoolExecutor(max_workers=min(6, len(todo))) as ex:
            lookups = dict(ex.map(one, todo))

    lines: list[str] = []
    built: dict[str, dict] = {}
    for i in to_lookup:
        v = verdicts[i]
        got = lookups.get(i)
        if got is None:
            why = ("lookups are off on this server (ATLAS_AUDIT_LOOKUP=off)" if f.mode == "off" else
                   "the lookup cap of this request was reached; send fewer unknown names" if i in skipped else
                   "the request's disease is not one the atlas knows, so nothing was looked up")
            if v["origin"] != "drugage_only":
                v["reason"] = f"not a name the knowledge base records, and it was not looked up: {why}"
            else:
                v["lookup_note"] = f"its ChEMBL evidence was not looked up: {why}"
            continue
        if "unavailable" in got:
            if v["origin"] != "drugage_only":
                v["reason"] = f"not a name the knowledge base records, and the lookup did not finish: {got['unavailable']}"
            else:
                v["lookup_note"] = f"its ChEMBL evidence could not be looked up: {got['unavailable']}"
            continue
        if "unresolved" in got:
            if v["origin"] != "drugage_only":
                v["reason"] = got["unresolved"]
            else:
                v["lookup_note"] = "ChEMBL records no molecule of this name; only its DrugAge rows are in the knowledge base"
            continue
        if got.get("kb"):
            v.update(symbol=got["symbol"], match="chembl_lookup", matched_name=got.get("matched_name"),
                     origin="curated" if got["symbol"] in pool else "kb")
            continue
        sym = v["symbol"] if v["origin"] == "drugage_only" else got["symbol"]
        if v["origin"] == "drugage_only" and got["symbol"] != sym:
            # the DrugAge name is the symbol the rows attach to: re-file the looked-up facts under it
            got["assembled"] = _rename(got["assembled"], got["symbol"], sym)
        v.update(symbol=sym, match=v["match"] if v["origin"] == "drugage_only" else "chembl_lookup",
                 matched_name=got.get("matched_name") or v.get("matched_name"), origin="on_the_fly", lookup=got["lookup"])
        if sym not in built:
            built[sym] = got

    # candidates the pool does not hold join it for this request (the DrugAge slice and the engine read CandidateFor)
    seen: set[str] = set()
    symbols: list[str] = []
    for v in verdicts:
        sym = v["symbol"]
        if not sym or sym in seen:
            continue
        seen.add(sym)
        symbols.append(sym)
        if disease and sym not in pool and add_to_pool:
            got = built.get(sym)
            why = (f"audit candidate, sent as '{v['input']}'; " +
                   ("evidence built at request time from ChEMBL, NLM MED-RT, the FDA label and DrugAge" if got else
                    "a compound of the knowledge base outside this risk area's curated pool"))
            lines += ev.render_evidence(got["assembled"] if got else _EMPTY,
                                        candidates=[{"disease": disease, "name": sym, "part": "AuditCandidate", "why": why}],
                                        display=([{"symbol": sym, "display": got["display"]}]
                                                 if got and got.get("display") and got["display"] != sym else []))
    block = None
    if lines:
        header = [f";; {AUDIT_BLOCK}: facts of this request's audit candidates, built by core/atlas_audit.py at request time",
                  ";; with the rules of core/atlas_evidence.py; not part of the curated knowledge base."]
        block = (AUDIT_BLOCK, "\n".join(header + lines) + "\n")
    info = {"lookup": f.mode, "candidates": len(candidates), "resolved": len(symbols),
            "on_the_fly": sorted(built), "looked_up": len(todo), "queries": len(f.log), "fetched": f.fetched,
            "block_sha256": hashlib.sha256(block[1].encode("utf-8")).hexdigest() if block else None}
    return AuditPlan(disease=disease, targets=targets, symbols=symbols, block=block, verdicts=verdicts, info=info)


_EMPTY = {"approved": [], "effects": [], "evidence_ids": [], "nulls": [], "not_linked_mech": []}


def _rename(assembled: dict, old: str, new: str) -> dict:
    def fix(x: Any) -> Any:
        if isinstance(x, dict):
            return {kk: (new if (kk in ("from", "to", "compound") and vv == old) else fix(vv)) for kk, vv in x.items()}
        if isinstance(x, list):
            return [fix(i) for i in x]
        return x
    return fix(assembled)


def _area_terms(path: Optional[Path] = None) -> dict[str, tuple[list[str], list[str]]]:
    """{risk area: (terms, exclude_terms)} of data/atlas/risk_areas.json (the vocabulary the FDA label is searched with)."""
    import json
    path = Path(path) if path is not None else ev.RISK_AREAS_JSON
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {a["symbol"]: (a.get("terms") or [], a.get("exclude_terms") or []) for a in data.get("areas", [])}


# ── reading the ranking back ────────────────────────────────────────────────────────────────────────────────────

def finish(p: AuditPlan, result: dict, audit: bool = True) -> dict:
    """Add the audit verdicts to the ranker's answer: `audit` (one entry per input name), `origin` on every item, and a
    `no_evidence_in_kb` entry in `not_scored` for every candidate that could not be scored, with the reason.

    With `audit=False` (a plain `candidates` filter) only the name resolution is reported (`candidate_resolution`) and a
    name that resolved to nothing is listed in `not_scored`; no status is rewritten."""
    if not audit:
        for v in p.verdicts:
            if not v["symbol"]:
                result.setdefault("not_scored", []).append(
                    {"name": v["input"], "reason": v.get("reason") or "not a name the knowledge base records",
                     "display_name": v["input"]})
        result["candidate_resolution"] = [{kk: v.get(kk) for kk in ("input", "symbol", "match", "matched_name")}
                                          for v in p.verdicts]
        return result
    # a blocked item (a patient-safety contraindication, core/atlas_safety.py) is scored too: it is listed apart
    items = {it["name"]: it for it in list(result.get("items", [])) + list(result.get("blocked") or [])}
    unscored = {n["name"]: n for n in result.get("not_scored", [])}
    status = (result.get("engine") or {}).get("candidates") or {}
    by_symbol: dict[str, list[dict]] = {}
    for v in p.verdicts:
        if v["symbol"]:
            by_symbol.setdefault(v["symbol"], []).append(v)
    for sym, it in items.items():
        vs = by_symbol.get(sym, [])
        origins = {v["origin"] for v in vs}
        # curated: this risk area's pool holds it; on_the_fly: its evidence was built for this request; kb: a compound of
        # the knowledge base outside this area's pool, scored from what the knowledge base holds
        it["origin"] = ("on_the_fly" if "on_the_fly" in origins else "curated" if "curated" in origins or not origins else "kb")
        it["audit_inputs"] = [v["input"] for v in vs]
    extra: list[dict] = []
    for v in p.verdicts:
        sym = v["symbol"]
        if sym and sym in items:
            it = items[sym]
            v.update(status="scored", rank=it["rank"], score=it["score"], section=it["section"],
                     display_name=it.get("display_name", sym))
            if it.get("blocked"):
                v["blocked"] = True
            if v["origin"] in ("kb", "drugage_only"):
                v["origin_note"] = ("scored from what the knowledge base holds about it; it is outside this risk area's "
                                    "curated pool")
            continue
        if sym and sym in unscored:
            n = unscored[sym]
            failed = status.get(sym, {}).get("status") in ("refused", "failed", "partial")
            bits = [n.get("reason") or ""]
            if v.get("kb_note"):
                bits.append(f"not approved for it: {v['kb_note']}")
            look = v.get("lookup") or {}
            for area, why in sorted((look.get("not_approved") or {}).items()):
                if area == p.disease:
                    bits.append(f"looked up now: {why}")
            if look.get("registered_trials"):
                bits.append(f"{len(look['registered_trials'])} registered placebo-controlled trial result(s) were found and "
                            f"are not scored until curated")
            if v.get("lookup_note"):
                bits.append(v["lookup_note"])
            v.update(status="derivation_failed" if failed else "no_evidence_in_kb",
                     reason="; ".join(b for b in bits if b), display_name=n.get("display_name", sym))
            n["status"] = v["status"]
            n["reason"] = v["reason"]
            n["audit_inputs"] = [x["input"] for x in by_symbol.get(sym, [])]
            continue
        v["status"] = "no_evidence_in_kb"
        v["reason"] = v.get("reason") or "the name was not resolved to a compound"
        extra.append({"name": v["input"], "status": "no_evidence_in_kb", "reason": v["reason"], "display_name": v["input"],
                      "audit_inputs": [v["input"]]})
    result.setdefault("not_scored", [])
    result["not_scored"] += extra
    for n in result["not_scored"]:
        n.setdefault("status", "no_evidence_in_kb")
    result["audit"] = {"mode": True, **p.info, "candidates": p.verdicts,
                       "statuses": {s: sum(1 for v in p.verdicts if v["status"] == s)
                                    for s in ("scored", "no_evidence_in_kb", "derivation_failed")}}
    return result
